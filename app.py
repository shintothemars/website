# ================================================================
#  app.py — DermaLy Flask Backend
#  Pipeline: Skin Validator → SwinTV2 (Grad-CAM) → ResNet50 (Grad-CAM)
#
#  Model files yang dibutuhkan di folder models/:
#    models/skin_gatekeeper_best.pth
#    models/swin_best.pth
#    models/resnet_best.pth
#
#  Jalankan:
#    python app.py
#  Server: http://localhost:5000
# ================================================================

import io
import os
import time
import base64
import traceback

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from PIL import Image
from torchvision import models, transforms
import timm

app = Flask(__name__)
CORS(app)

# ----------------------------------------------------------------
#  PATH MODEL — sesuaikan jika nama file berbeda
# ----------------------------------------------------------------
PATH_VALIDATOR = "models/skin_gatekeeper_best.pth"
PATH_SWIN      = "models/swin_best.pth"
PATH_RESNET    = "models/resnet_best.pth"

# ----------------------------------------------------------------
#  KONFIGURASI
# ----------------------------------------------------------------
DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"
IMG_SIZE     = 256          # SwinV2 tiny window8 pakai 256
IMG_SIZE_224 = 224          # untuk overlay heatmap & validator
THRESHOLD    = 0.85         # skin validator threshold
NUM_CLASSES  = 6
CLASS_NAMES  = ["acne", "carcinoma", "eczema", "keratosis", "milia", "rosacea"]

# Temperature scaling — nilai > 1 membuat confidence lebih realistis
# T=1.0 = tanpa scaling (default). T=2.0~4.0 cocok untuk ResNet overconfident.
TEMP_SWIN   = 1.0           # Swin biasanya sudah terkalibrasi
TEMP_RESNET = 2.5           # ResNet sering overconfident, scaling diperlukan

MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]

# Transform untuk inference (256 untuk Swin)
INFER_TF = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

# Transform validator (224)
VALID_TF = transforms.Compose([
    transforms.Resize((IMG_SIZE_224, IMG_SIZE_224)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

print(f"\n{'='*55}")
print(f"  DermaLy Backend — Starting")
print(f"  Device  : {DEVICE}")
print(f"  Classes : {CLASS_NAMES}")
print(f"{'='*55}")


# ================================================================
#  HELPER — AUTO-DETECT FORMAT CHECKPOINT
# ================================================================
def load_state_dict_auto(path: str, device: str) -> dict:
    """
    Load checkpoint dengan auto-detect format:
      1. state_dict langsung
      2. dict dengan key 'state_dict'
      3. dict dengan key 'model'
      4. dict dengan key 'model_state_dict'
    """
    ckpt = torch.load(path, map_location=device, weights_only=False)

    if isinstance(ckpt, dict):
        for key in ["state_dict", "model_state_dict", "model", "net"]:
            if key in ckpt:
                print(f"    Format: dict['{key}']")
                sd = ckpt[key]
                # Strip 'model.' prefix jika semua key diawali 'model.'
                if isinstance(sd, dict) and all(k.startswith("model.") for k in sd.keys()):
                    sd = {k[len("model."):]: v for k, v in sd.items()}
                    print(f"    ℹ️  Stripped 'model.' prefix dari semua keys")
                return sd
        # Cek apakah isi dict adalah state_dict langsung
        # (key pertama tidak mengandung titik = bukan state_dict layer)
        first_key = next(iter(ckpt))
        if "." in first_key or first_key in ["epoch", "acc", "val_acc", "optimizer"]:
            # Ini metadata dict, coba ambil semua kecuali metadata
            # Fallback: kembalikan ckpt dan biarkan strict=False handle
            print(f"    Format: metadata dict — mencoba strict=False")
            return ckpt
        # Ternyata isi dict adalah langsung parameter tensor
        print(f"    Format: state_dict langsung (dalam dict)")
        return ckpt
    else:
        # Bukan dict = state_dict langsung (OrderedDict)
        print(f"    Format: state_dict langsung")
        return ckpt


# ================================================================
#  BUILD & LOAD MODEL
# ================================================================

# ── 1. Skin Validator (MobileNetV2)
def build_validator():
    """
    Arsitektur disesuaikan dengan checkpoint skin_gatekeeper_best.pth.
    Terdeteksi: classifier.1 → Linear(1280,128), classifier.4 → Linear(128,2)
    Struktur: [0]Dropout [1]Linear(1280,128) [2]ReLU [3]Dropout [4]Linear(128,2)
    """
    m = models.mobilenet_v2(weights=None)
    m.classifier = nn.Sequential(
        nn.Dropout(0.3),           # [0]
        nn.Linear(m.last_channel, 128),  # [1] — 1280 → 128
        nn.ReLU(inplace=True),     # [2]
        nn.Dropout(0.2),           # [3]
        nn.Linear(128, 2),         # [4] — 128 → 2
    )
    return m


# ── 2. Swin Transformer V2 Tiny
def build_swin():
    m = timm.create_model(
        "swinv2_tiny_window8_256",
        pretrained=False,
        num_classes=NUM_CLASSES,
    )
    return m


# ── 3. ResNet50
def build_resnet():
    m = models.resnet50(weights=None)
    # Auto-detect head — dicoba beberapa arsitektur umum
    # (akan di-override setelah load state_dict)
    m.fc = nn.Linear(2048, NUM_CLASSES)
    return m


def _try_load(model, state_dict, model_name):
    """Load state_dict dengan fallback strict=False jika mismatch."""
    try:
        model.load_state_dict(state_dict, strict=True)
        print(f"    ✅ strict=True berhasil")
    except RuntimeError as e:
        print(f"    ⚠️  strict=True gagal: {str(e)[:120]}")
        print(f"    🔄 Mencoba strict=False...")
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing:
            print(f"    Missing keys  ({len(missing)}): {missing[:3]}...")
        if unexpected:
            print(f"    Unexpected    ({len(unexpected)}): {unexpected[:3]}...")
        print(f"    ✅ strict=False berhasil")
    return model


def load_all_models():
    print(f"\n[LOAD] Memuat model...")

    # Validator
    print(f"\n  [1/3] Skin Validator  → {PATH_VALIDATOR}")
    validator  = build_validator()
    sd_val     = load_state_dict_auto(PATH_VALIDATOR, DEVICE)
    validator  = _try_load(validator, sd_val, "Validator")
    validator  = validator.to(DEVICE).eval()
    print(f"    ✅ Skin Validator siap")

    # Swin V2
    print(f"\n  [2/3] Swin Trans. V2  → {PATH_SWIN}")
    swin       = build_swin()
    sd_swin    = load_state_dict_auto(PATH_SWIN, DEVICE)
    swin       = _try_load(swin, sd_swin, "SwinV2")
    swin       = swin.to(DEVICE).eval()
    print(f"    ✅ Swin Transformer V2 siap")

    # ResNet50
    print(f"\n  [3/3] ResNet50        → {PATH_RESNET}")
    resnet     = build_resnet()
    sd_res     = load_state_dict_auto(PATH_RESNET, DEVICE)

    # Auto-detect arsitektur fc head dari state_dict keys
    fc_keys = [k for k in sd_res.keys() if k.startswith("fc.")]
    print(f"    fc keys ditemukan: {fc_keys}")

    # Tentukan arsitektur fc berdasarkan key
    if any("fc.0" in k for k in fc_keys):
        # Sequential head — tentukan jumlah layer
        nums = sorted(set(int(k.split(".")[1]) for k in fc_keys if k.split(".")[1].isdigit()))
        last_num = max(nums)
        # Cari in_features dari fc.0.weight atau fc.1.weight
        for k in fc_keys:
            if k.endswith(".weight"):
                in_f = sd_res[k].shape[1]
                out_f = sd_res[k].shape[0]
                break
        # Bangun Sequential sesuai yang terdeteksi
        if last_num == 1:
            # Dropout → Linear
            resnet.fc = nn.Sequential(
                nn.Dropout(0.3),
                nn.Linear(in_f, out_f),
            )
        elif last_num == 3:
            # Dropout → Linear(2048,256) → ReLU → Linear(256,6)
            w0 = sd_res[[k for k in fc_keys if k == "fc.1.weight"][0]]
            resnet.fc = nn.Sequential(
                nn.Dropout(0.3),
                nn.Linear(w0.shape[1], w0.shape[0]),
                nn.ReLU(inplace=True),
                nn.Linear(sd_res["fc.3.weight"].shape[1],
                           sd_res["fc.3.weight"].shape[0]),
            )
        elif last_num >= 5:
            # Dropout → Linear → ReLU → Dropout → Linear
            w1 = sd_res[[k for k in fc_keys if "fc.1.weight" in k][0]]
            resnet.fc = nn.Sequential(
                nn.Dropout(0.3),
                nn.Linear(sd_res["fc.1.weight"].shape[1],
                           sd_res["fc.1.weight"].shape[0]),
                nn.ReLU(inplace=True),
                nn.Dropout(0.2),
                nn.Linear(sd_res["fc.4.weight"].shape[1],
                           sd_res["fc.4.weight"].shape[0]),
            )
        print(f"    fc Sequential terdeteksi: {last_num+1} sub-layers")
    else:
        # fc linear tunggal — rebuild dengan ukuran dari state_dict
        w = sd_res["fc.weight"]
        resnet.fc = nn.Linear(w.shape[1], w.shape[0])
        print(f"    fc Linear: in={w.shape[1]}, out={w.shape[0]}")

    resnet = _try_load(resnet, sd_res, "ResNet50")
    resnet = resnet.to(DEVICE).eval()
    print(f"    ✅ ResNet50 siap")

    print(f"\n[LOAD] ✅ Semua model berhasil dimuat!\n{'='*55}\n")
    return validator, swin, resnet


validator_model, swin_model, resnet_model = load_all_models()


# ================================================================
#  GRAD-CAM — Universal (works for ResNet & Swin)
# ================================================================
class GradCAM:
    def __init__(self, model, target_layer):
        self.model       = model
        self.activations = None
        self.gradients   = None
        self._handles    = []

        self._handles.append(
            target_layer.register_forward_hook(
                lambda m, i, o: setattr(self, "activations", o.detach())
            )
        )
        self._handles.append(
            target_layer.register_full_backward_hook(
                lambda m, gi, go: setattr(self, "gradients", go[0].detach())
            )
        )

    def remove(self):
        for h in self._handles:
            h.remove()

    def generate(self, tensor, class_idx=None, temperature=1.0):
        self.model.zero_grad()
        output = self.model(tensor)
        # Temperature scaling: logits / T sebelum softmax
        # T > 1 → distribusi lebih smooth, confidence lebih realistis
        probs  = F.softmax(output / temperature, dim=1)

        if class_idx is None:
            class_idx = output.argmax(dim=1).item()

        output[0, class_idx].backward()

        # Handle Swin output shape yang bisa 3D (B, N, C) atau 4D (B, C, H, W)
        act  = self.activations
        grad = self.gradients

        if act is None or grad is None:
            # Fallback jika hook tidak tertangkap
            return np.zeros((7, 7)), class_idx, probs[0, class_idx].item(), probs[0].detach().cpu().numpy()

        # Reshape jika 3D (transformer output: B, N, C)
        if act.dim() == 3:
            B, N, C = act.shape
            h = w = int(N ** 0.5)
            act  = act.reshape(B, h, w, C).permute(0, 3, 1, 2)
            grad = grad.reshape(B, h, w, C).permute(0, 3, 1, 2)

        weights = grad.mean(dim=[2, 3], keepdim=True)
        cam     = F.relu((weights * act).sum(dim=1, keepdim=True))
        cam     = cam.squeeze().cpu().numpy()

        if cam.ndim == 0:
            cam = np.array([[cam.item()]])

        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam, class_idx, probs[0, class_idx].item(), probs[0].detach().cpu().numpy()


# ── Tentukan target layer untuk Grad-CAM
def get_swin_target_layer(model):
    """Layer terakhir dari stage terakhir Swin V2."""
    try:
        return model.layers[-1].blocks[-1].norm2
    except Exception:
        try:
            return list(model.layers[-1].modules())[-1]
        except Exception:
            return model.norm


def get_resnet_target_layer(model):
    """Layer4 block terakhir ResNet50."""
    return model.layer4[-1]


swin_cam   = GradCAM(swin_model,   get_swin_target_layer(swin_model))
resnet_cam = GradCAM(resnet_model, get_resnet_target_layer(resnet_model))


# ================================================================
#  HELPER FUNCTIONS
# ================================================================

def overlay_heatmap(orig_img: Image.Image, heatmap: np.ndarray,
                    colormap=cv2.COLORMAP_JET, alpha=0.45) -> Image.Image:
    """Overlay Grad-CAM heatmap di atas gambar asli."""
    size    = IMG_SIZE
    img_np  = np.array(orig_img.resize((size, size))).astype(np.uint8)
    hm      = cv2.resize(heatmap.astype(np.float32), (size, size))
    hm_col  = cv2.applyColorMap(np.uint8(255 * hm), colormap)
    hm_col  = cv2.cvtColor(hm_col, cv2.COLOR_BGR2RGB)
    overlay = np.clip((1 - alpha) * img_np + alpha * hm_col, 0, 255).astype(np.uint8)
    return Image.fromarray(overlay)


def pil_to_b64(img: Image.Image, quality: int = 88) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def top3_predictions(probs_np: np.ndarray) -> list:
    idx = np.argsort(probs_np)[-3:][::-1]
    return [
        {"kelas": CLASS_NAMES[i], "confidence": round(float(probs_np[i]), 4)}
        for i in idx
    ]


def get_image_from_request() -> Image.Image:
    if "file" in request.files:
        return Image.open(request.files["file"].stream).convert("RGB")
    if request.is_json:
        data = request.get_json()
        if "image_base64" in data:
            b64 = data["image_base64"]
            if "," in b64:
                b64 = b64.split(",")[1]
            return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
    raise ValueError(
        "Kirim gambar via 'file' (multipart/form-data) "
        "atau JSON {'image_base64': '...'}"
    )


# ================================================================
#  FLASK ROUTES
# ================================================================

@app.route("/")
def index():
    """Serve halaman utama DermaLy."""
    return send_from_directory(".", "index.html")


@app.route("/diseases")
def diseases():
    """Serve halaman panduan penyakit."""
    return send_from_directory(".", "diseases.html")


@app.route("/<path:filename>")
def static_files(filename):
    """Serve file statis (gambar, logo, dll) dari direktori root."""
    return send_from_directory(".", filename)


@app.route("/api")
def api_info():
    return jsonify({"status": "DermaLy API running", "device": DEVICE})


@app.route("/health")
def health():
    return jsonify({
        "status":  "ok",
        "device":  DEVICE,
        "models":  ["skin_validator", "swinv2_tiny", "resnet50"],
        "classes": CLASS_NAMES,
    })


@app.route("/predict", methods=["POST"])
def predict():
    t_start = time.time()
    try:
        orig_img = get_image_from_request()

        # ── STAGE 1: Skin Validator ──────────────────────────
        t1 = time.time()
        with torch.no_grad():
            val_tensor = VALID_TF(orig_img).unsqueeze(0).to(DEVICE)
            val_out    = validator_model(val_tensor)
            val_probs  = F.softmax(val_out, dim=1)[0]
            skin_conf  = val_probs[1].item()

        if skin_conf < THRESHOLD:
            return jsonify({
                "success":         False,
                "ditolak":         True,
                "skin_confidence": round(skin_conf, 4),
                "threshold":       THRESHOLD,
                "pesan": (
                    "Image not detected as facial skin / "
                    "Gambar tidak terdeteksi sebagai kulit wajah. "
                    "Pastikan foto menampilkan wajah atau area kulit "
                    "dengan jelas dan pencahayaan yang cukup."
                ),
                "tips": [
                    "Foto menghadap langsung ke kamera / Face the camera directly",
                    "Pencahayaan cukup terang / Ensure adequate lighting",
                    "Jarak 20–50 cm dari kamera / Keep 20–50 cm distance",
                    "Hindari background ramai / Avoid cluttered background",
                ],
            }), 200

        # Tensor untuk model klasifikasi (256×256)
        tensor = INFER_TF(orig_img).unsqueeze(0).to(DEVICE)
        t_val  = round(time.time() - t1, 3)

        # ── STAGE 2: Swin Transformer V2 + Grad-CAM ─────────
        t2 = time.time()
        swin_cam_map, swin_pred, swin_conf, swin_probs = swin_cam.generate(tensor, temperature=TEMP_SWIN)
        swin_overlay = overlay_heatmap(
            orig_img, swin_cam_map,
            colormap=cv2.COLORMAP_VIRIDIS, alpha=0.50
        )
        t_swin = round(time.time() - t2, 3)

        # ── STAGE 3: ResNet50 + Grad-CAM ────────────────────
        t3 = time.time()
        res_cam_map, res_pred, res_conf, res_probs = resnet_cam.generate(tensor, temperature=TEMP_RESNET)
        res_overlay = overlay_heatmap(
            orig_img, res_cam_map,
            colormap=cv2.COLORMAP_JET, alpha=0.45
        )
        t_resnet = round(time.time() - t3, 3)

        # ── Kelas prediksi
        swin_class = CLASS_NAMES[swin_pred]
        res_class  = CLASS_NAMES[res_pred]
        sepakat    = (swin_class == res_class)
        t_total    = round(time.time() - t_start, 3)

        return jsonify({
            "success":         True,
            "ditolak":         False,
            "skin_confidence": round(skin_conf, 4),
            "sepakat":         sepakat,

            "swin": {
                "kelas":       swin_class,
                "confidence":  round(swin_conf, 4),
                "top3":        top3_predictions(swin_probs),
                "heatmap_b64": pil_to_b64(swin_overlay),
                "metode":      "Grad-CAM",
                "waktu_s":     t_swin,
            },
            "resnet": {
                "kelas":       res_class,
                "confidence":  round(res_conf, 4),
                "top3":        top3_predictions(res_probs),
                "heatmap_b64": pil_to_b64(res_overlay),
                "metode":      "Grad-CAM",
                "waktu_s":     t_resnet,
            },

            "waktu": {
                "validator_s": t_val,
                "swin_s":      t_swin,
                "resnet_s":    t_resnet,
                "total_s":     t_total,
            },

            "gambar_asli_b64": pil_to_b64(orig_img.resize((IMG_SIZE, IMG_SIZE))),
        }), 200

    except Exception as e:
        traceback.print_exc()
        return jsonify({"success": False, "error": str(e)}), 500


# ================================================================
#  MAIN
# ================================================================
if __name__ == "__main__":
    print(f"{'='*55}")
    print(f"  DermaLy API — Ready")
    print(f"  URL   : http://localhost:5000")
    print(f"  Device: {DEVICE}")
    print(f"{'='*55}\n")
    app.run(host="0.0.0.0", port=5000, debug=False)

# ================================================================
#  check_model.py — Verifikasi Model Sebelum Jalankan Server
#
#  Jalankan PERTAMA KALI sebelum app.py untuk memastikan
#  semua model bisa di-load dengan benar.
#
#  python check_model.py
# ================================================================

import torch
import torch.nn as nn
from torchvision import models
import timm
from pathlib import Path

# ── PATH MODEL
PATHS = {
    "Skin Validator": "models/skin_gatekeeper_best.pth",
    "SwinV2 Tiny":    "models/SwinTV2.pth",
    "ResNet50":       "models/ResNet50.pth",
}

NUM_CLASSES = 6
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"

print(f"\n{'='*60}")
print(f"  DermaLy — Model Checker")
print(f"  Device: {DEVICE}")
print(f"{'='*60}\n")


def check_file(path):
    p = Path(path)
    if not p.exists():
        print(f"  ❌ FILE TIDAK DITEMUKAN: {path}")
        return False
    size_mb = p.stat().st_size / 1024 / 1024
    print(f"  ✅ File ada  ({size_mb:.1f} MB): {path}")
    return True


def inspect_checkpoint(path):
    """Tampilkan isi checkpoint untuk debugging."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)

    print(f"\n  Tipe data  : {type(ckpt).__name__}")

    if isinstance(ckpt, dict):
        top_keys = list(ckpt.keys())
        print(f"  Top keys   : {top_keys[:8]}")

        # Jika ada key metadata
        for k in ["epoch", "val_acc", "acc", "best_acc"]:
            if k in ckpt:
                print(f"  {k:12s}: {ckpt[k]}")

        # Cari state_dict
        sd = None
        for k in ["state_dict", "model_state_dict", "model", "net"]:
            if k in ckpt:
                sd = ckpt[k]
                print(f"  State dict : ckpt['{k}']")
                break
        if sd is None:
            # Mungkin dict itu sendiri adalah state_dict
            first_key = top_keys[0]
            if "." in first_key:
                sd = ckpt
                print(f"  State dict : langsung (dict itu sendiri)")

        if sd is not None:
            sd_keys   = list(sd.keys())
            print(f"  SD keys    : {len(sd_keys)} parameter")
            print(f"  Contoh key : {sd_keys[:4]}")
            # Cek fc/head
            head_keys = [k for k in sd_keys if k.startswith(("fc.", "head.", "classifier."))]
            if head_keys:
                print(f"  Head keys  : {head_keys}")
                for k in head_keys:
                    if hasattr(sd[k], "shape"):
                        print(f"    {k}: shape={tuple(sd[k].shape)}")
    else:
        # OrderedDict langsung
        sd_keys = list(ckpt.keys())
        print(f"  SD keys    : {len(sd_keys)} parameter")
        head_keys = [k for k in sd_keys if k.startswith(("fc.", "head.", "classifier."))]
        if head_keys:
            print(f"  Head keys  : {head_keys}")
            for k in head_keys:
                if hasattr(ckpt[k], "shape"):
                    print(f"    {k}: shape={tuple(ckpt[k].shape)}")


# ── CEK FILE
print("[ 1 ] Cek keberadaan file:\n")
all_ok = True
for name, path in PATHS.items():
    print(f"  {name}:")
    ok = check_file(path)
    if not ok:
        all_ok = False

if not all_ok:
    print(f"\n  ⛔ Pindahkan file .pth ke folder 'models/' lalu jalankan ulang.\n")
    exit(1)


# ── INSPECT CHECKPOINT
print(f"\n{'─'*60}")
print("[ 2 ] Inspeksi isi checkpoint:\n")
for name, path in PATHS.items():
    print(f"\n  ── {name} ({path}) ──")
    try:
        inspect_checkpoint(path)
    except Exception as e:
        print(f"  ❌ Error: {e}")


# ── TEST LOAD SWIN
print(f"\n{'─'*60}")
print("[ 3 ] Test build & load SwinV2 Tiny:\n")
try:
    swin = timm.create_model("swinv2_tiny_window8_256",
                              pretrained=False, num_classes=NUM_CLASSES)
    ckpt = torch.load(PATHS["SwinV2 Tiny"], map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict):
        sd = ckpt.get("state_dict", ckpt.get("model_state_dict", ckpt.get("model", ckpt)))
    else:
        sd = ckpt
    miss, unex = swin.load_state_dict(sd, strict=False)
    print(f"  Missing keys  : {len(miss)}")
    print(f"  Unexpected    : {len(unex)}")
    if len(miss) == 0 and len(unex) == 0:
        print(f"  ✅ SwinV2 PERFECT load")
    elif len(miss) < 5:
        print(f"  ⚠️  Minor mismatch — masih bisa jalan")
    else:
        print(f"  ❌ Banyak missing keys — periksa arsitektur model")
except Exception as e:
    print(f"  ❌ Error: {e}")



# ── TEST LOAD VALIDATOR
print(f"\n  ── Test Skin Validator ──")
try:
    m = models.mobilenet_v2(weights=None)
    m.classifier = nn.Sequential(
        nn.Dropout(0.3),             # [0]
        nn.Linear(m.last_channel, 128),   # [1] — 1280 → 128
        nn.ReLU(inplace=True),       # [2]
        nn.Dropout(0.2),             # [3]
        nn.Linear(128, 2),           # [4] — 128 → 2
    )
    ckpt_val = torch.load(PATHS["Skin Validator"], map_location="cpu", weights_only=False)
    if isinstance(ckpt_val, dict):
        sd_val = ckpt_val.get("state_dict", ckpt_val.get("model_state_dict", ckpt_val.get("model", ckpt_val)))
    else:
        sd_val = ckpt_val
    miss_val, unex_val = m.load_state_dict(sd_val, strict=False)
    print(f"  Missing keys  : {len(miss_val)}")
    print(f"  Unexpected    : {len(unex_val)}")
    if len(miss_val) == 0 and len(unex_val) == 0:
        print(f"  ✅ Skin Validator PERFECT load")
    elif len(miss_val) < 5:
        print(f"  ⚠️  Minor mismatch — masih bisa jalan")
    else:
        print(f"  ❌ Banyak missing keys — periksa arsitektur classifier")
except Exception as e:
    print(f"  ❌ Error Validator: {e}")

# ── TEST LOAD RESNET
print(f"\n  ── Test ResNet50 ──")
try:
    ckpt = torch.load(PATHS["ResNet50"], map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict):
        sd = ckpt.get("state_dict", ckpt.get("model_state_dict", ckpt.get("model", ckpt)))
    else:
        sd = ckpt

    # Detect fc head dari keys
    fc_keys = [k for k in sd.keys() if k.startswith("fc.")]
    print(f"  FC keys: {fc_keys}")

    # Build resnet sesuai deteksi
    resnet = models.resnet50(weights=None)
    if fc_keys:
        if any("fc.1.weight" in k for k in fc_keys):
            # Sequential head
            if "fc.4.weight" in fc_keys or any("fc.4" in k for k in fc_keys):
                w1_shape = tuple(sd["fc.1.weight"].shape)
                w4_shape = tuple(sd["fc.4.weight"].shape)
                resnet.fc = nn.Sequential(
                    nn.Dropout(0.3),
                    nn.Linear(w1_shape[1], w1_shape[0]),
                    nn.ReLU(inplace=True),
                    nn.Dropout(0.2),
                    nn.Linear(w4_shape[1], w4_shape[0]),
                )
                print(f"  Head: Dropout→Linear{w1_shape}→ReLU→Dropout→Linear{w4_shape}")
            elif "fc.3.weight" in fc_keys or any("fc.3" in k for k in fc_keys):
                w1_shape = tuple(sd["fc.1.weight"].shape)
                w3_shape = tuple(sd["fc.3.weight"].shape)
                resnet.fc = nn.Sequential(
                    nn.Dropout(0.3),
                    nn.Linear(w1_shape[1], w1_shape[0]),
                    nn.ReLU(inplace=True),
                    nn.Linear(w3_shape[1], w3_shape[0]),
                )
                print(f"  Head: Dropout→Linear{w1_shape}→ReLU→Linear{w3_shape}")
            else:
                w1_shape = tuple(sd["fc.1.weight"].shape)
                resnet.fc = nn.Sequential(
                    nn.Dropout(0.3),
                    nn.Linear(w1_shape[1], w1_shape[0]),
                )
                print(f"  Head: Dropout→Linear{w1_shape}")
        else:
            # Linear langsung
            w_shape = tuple(sd["fc.weight"].shape)
            resnet.fc = nn.Linear(w_shape[1], w_shape[0])
            print(f"  Head: Linear{w_shape}")
    else:
        resnet.fc = nn.Linear(2048, NUM_CLASSES)

    miss, unex = resnet.load_state_dict(sd, strict=False)
    print(f"  Missing keys  : {len(miss)}")
    print(f"  Unexpected    : {len(unex)}")
    if len(miss) == 0 and len(unex) == 0:
        print(f"  ✅ ResNet50 PERFECT load")
    elif len(miss) < 5:
        print(f"  ⚠️  Minor mismatch — masih bisa jalan")
    else:
        print(f"  ❌ Banyak missing keys — periksa arsitektur classifier head")
        print(f"     Paste output ini ke chat untuk bantuan lebih lanjut")
except Exception as e:
    print(f"  ❌ Error: {e}")


# ── INFERENCE TEST
print(f"\n{'─'*60}")
print("[ 4 ] Test inference dummy (forward pass):\n")
import numpy as np
dummy = torch.randn(1, 3, 256, 256)

try:
    with torch.no_grad():
        out = swin(dummy)
    print(f"  ✅ SwinV2 output shape: {tuple(out.shape)}")
except Exception as e:
    print(f"  ❌ SwinV2 forward error: {e}")

try:
    dummy_res = torch.randn(1, 3, 256, 256)
    with torch.no_grad():
        out = resnet(dummy_res)
    print(f"  ✅ ResNet50 output shape: {tuple(out.shape)}")
except Exception as e:
    print(f"  ❌ ResNet50 forward error: {e}")

try:
    dummy_val = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        out = m(dummy_val)
    print(f"  ✅ Validator output shape: {tuple(out.shape)}")
except Exception as e:
    print(f"  ❌ Validator forward error: {e}")


print(f"\n{'='*60}")
print("  ✅ Check selesai! Jika tidak ada error merah,")
print("     jalankan: python app.py")
print(f"{'='*60}\n")

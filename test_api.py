# ================================================================
#  test_api.py — Uji API /predict tanpa browser
#
#  Jalankan SETELAH app.py berjalan:
#    python test_api.py --image path/foto.jpg
#    python test_api.py --image path/foto.jpg --url http://localhost:5000
# ================================================================

import sys
import json
import base64
import argparse
import urllib.request
import urllib.error

def test_predict(image_path: str, api_url: str = "http://localhost:5000"):
    print(f"\n{'='*55}")
    print(f"  DermaLy API Tester")
    print(f"  Image : {image_path}")
    print(f"  URL   : {api_url}/predict")
    print(f"{'='*55}\n")

    # ── Cek health
    print("[1] Health check...")
    try:
        with urllib.request.urlopen(f"{api_url}/health", timeout=5) as r:
            health = json.loads(r.read())
            print(f"  ✅ Server OK — device={health.get('device')}")
            print(f"     Models : {health.get('models')}")
            print(f"     Classes: {health.get('classes')}")
    except urllib.error.URLError as e:
        print(f"  ❌ Server tidak bisa dijangkau: {e}")
        print(f"     Pastikan app.py sudah dijalankan terlebih dahulu.")
        return

    # ── Baca gambar
    print(f"\n[2] Membaca gambar: {image_path}")
    try:
        with open(image_path, "rb") as f:
            b64 = "data:image/jpeg;base64," + base64.b64encode(f.read()).decode()
        print(f"  ✅ Gambar terbaca ({len(b64)//1024} KB base64)")
    except FileNotFoundError:
        print(f"  ❌ File tidak ditemukan: {image_path}")
        return

    # ── Kirim request
    print(f"\n[3] Mengirim ke /predict...")
    payload  = json.dumps({"image_base64": b64}).encode("utf-8")
    req      = urllib.request.Request(
        f"{api_url}/predict",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            data = json.loads(r.read())
    except urllib.error.HTTPError as e:
        print(f"  ❌ HTTP Error {e.code}: {e.read().decode()}")
        return
    except Exception as e:
        print(f"  ❌ Error: {e}")
        return

    # ── Tampilkan hasil
    print(f"\n{'─'*55}")
    print("  HASIL PREDIKSI")
    print(f"{'─'*55}")

    if not data.get("success") and data.get("ditolak"):
        print(f"  🚫 DITOLAK")
        print(f"     Skin confidence : {data.get('skin_confidence', 0):.1%}")
        print(f"     Threshold       : {data.get('threshold', 0.85):.0%}")
        print(f"     Pesan           : {data.get('pesan', '')[:80]}")
        return

    if not data.get("success"):
        print(f"  ❌ Error: {data.get('error', 'Unknown')}")
        return

    print(f"  ✅ BERHASIL")
    print(f"\n  Skin confidence : {data.get('skin_confidence', 0):.1%}")
    print(f"  Model sepakat   : {'✓ YA' if data.get('sepakat') else '✗ BERBEDA'}")

    # Swin
    swin = data.get("swin", {})
    print(f"\n  ── Swin Transformer V2 (Grad-CAM) ──")
    print(f"     Prediksi   : {swin.get('kelas', '?').upper()}")
    print(f"     Confidence : {swin.get('confidence', 0):.1%}")
    print(f"     Waktu      : {swin.get('waktu_s', '?')}s")
    print(f"     Top 3      :")
    for t in swin.get("top3", []):
        bar = "█" * int(t["confidence"] * 20)
        print(f"       {t['kelas']:12s} {bar:20s} {t['confidence']:.1%}")

    # ResNet
    resnet = data.get("resnet", {})
    print(f"\n  ── ResNet50 (Grad-CAM) ──")
    print(f"     Prediksi   : {resnet.get('kelas', '?').upper()}")
    print(f"     Confidence : {resnet.get('confidence', 0):.1%}")
    print(f"     Waktu      : {resnet.get('waktu_s', '?')}s")
    print(f"     Top 3      :")
    for t in resnet.get("top3", []):
        bar = "█" * int(t["confidence"] * 20)
        print(f"       {t['kelas']:12s} {bar:20s} {t['confidence']:.1%}")

    # Waktu total
    waktu = data.get("waktu", {})
    print(f"\n  ── Waktu Inference ──")
    print(f"     Validator : {waktu.get('validator_s', '?')}s")
    print(f"     SwinV2    : {waktu.get('swin_s', '?')}s")
    print(f"     ResNet50  : {waktu.get('resnet_s', '?')}s")
    print(f"     TOTAL     : {waktu.get('total_s', '?')}s")

    # Simpan heatmap
    print(f"\n[4] Menyimpan heatmap...")
    for name, key in [("swin_heatmap.jpg", "swin"), ("resnet_heatmap.jpg", "resnet")]:
        hm_b64 = data.get(key, {}).get("heatmap_b64", "")
        if hm_b64 and "," in hm_b64:
            with open(name, "wb") as f:
                f.write(base64.b64decode(hm_b64.split(",")[1]))
            print(f"  ✅ Tersimpan: {name}")

    print(f"\n{'='*55}")
    print("  Test selesai!")
    print(f"{'='*55}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DermaLy API Tester")
    parser.add_argument("--image", required=True, help="Path ke file gambar")
    parser.add_argument("--url", default="http://localhost:5000", help="URL API server")
    args = parser.parse_args()
    test_predict(args.image, args.url)

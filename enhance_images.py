# -*- coding: utf-8 -*-
"""
enhance_images.py
Tự động khử mờ, khử nhiễu nhẹ, cân bằng tương phản cục bộ dịu (CLAHE),
tăng độ sắc nét biên (Unsharp Mask) và nâng độ phân giải 2x (Lanczos) cho ảnh < 1000px.
"""
import importlib
import json
import os
import subprocess
import sys

def ensure_packages():
    needed = [("PIL", "pillow"), ("cv2", "opencv-python-headless"), ("numpy", "numpy")]
    for mod, pkg in needed:
        try:
            importlib.import_module(mod)
        except ImportError:
            print(f"Installing {pkg}...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", pkg])

ensure_packages()

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMG_DIR = os.path.join(BASE_DIR, "assets", "images")
SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def enhance_photo(path):
    # Read with Unicode-safe numpy + cv2.imdecode (important for Vietnamese folder paths on Windows!)
    raw_bytes = np.fromfile(path, dtype=np.uint8)
    bgr = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Cannot read image: {path}")

    orig_h, orig_w = bgr.shape[:2]

    # 1. Gentle denoising to remove grain without blurring facial features
    denoised = cv2.fastNlMeansDenoisingColored(
        bgr, None, h=3.2, hColor=3.2, templateWindowSize=7, searchWindowSize=21
    )

    # 2. Gentle CLAHE on L channel (LAB color space) to lift hazy veil on older photos
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.45, tileGridSize=(8, 8))
    l_clahe = clahe.apply(l_ch)
    # Blend 55% CLAHE + 45% original luminance for natural warm skin tones
    l_final = cv2.addWeighted(l_clahe, 0.55, l_ch, 0.45, 0)
    balanced_bgr = cv2.cvtColor(cv2.merge((l_final, a_ch, b_ch)), cv2.COLOR_LAB2BGR)

    # 3. Upscale 2x with Lanczos if width < 1000px + very light edge smoothing
    rgb = cv2.cvtColor(balanced_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    upscaled = False
    if orig_w < 1000:
        new_size = (orig_w * 2, orig_h * 2)
        pil_img = pil_img.resize(new_size, Image.Resampling.LANCZOS)
        # Subtle bilateral smoothing to suppress JPEG blockiness after 2x upscale
        up_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        smooth_bgr = cv2.bilateralFilter(up_bgr, d=5, sigmaColor=18, sigmaSpace=18)
        blended_bgr = cv2.addWeighted(smooth_bgr, 0.42, up_bgr, 0.58, 0)
        pil_img = Image.fromarray(cv2.cvtColor(blended_bgr, cv2.COLOR_BGR2RGB))
        upscaled = True

    # 4. Gentle Unsharp Mask for crisp eyes, smile, and fabric details
    pil_sharp = pil_img.filter(ImageFilter.UnsharpMask(radius=1.3, percent=68, threshold=3))

    # Subtle warmth / vibrance polish (+4% contrast, +3% color)
    pil_sharp = ImageEnhance.Contrast(pil_sharp).enhance(1.04)
    pil_sharp = ImageEnhance.Color(pil_sharp).enhance(1.04)

    final_w, final_h = pil_sharp.size

    # Save JPEG with high quality & optimize (Unicode path safe via open())
    with open(path, "wb") as f:
        pil_sharp.save(f, format="JPEG", quality=92, optimize=True, progressive=True)

    return {
        "file": os.path.basename(path),
        "orig_size": f"{orig_w}x{orig_h}",
        "final_size": f"{final_w}x{final_h}",
        "orig_width": orig_w,
        "final_width": final_w,
        "upscaled_2x": upscaled,
        "bytes": os.path.getsize(path),
    }


def make_hero_portrait():
    """Tạo ảnh chân dung cận cảnh thanh lịch từ moment-01.jpg (ảnh rõ mặt nhất, không đeo kính râm)."""
    src = os.path.join(IMG_DIR, "moment-01.jpg")
    dst = os.path.join(IMG_DIR, "portrait-hero.jpg")
    if not os.path.exists(src):
        return None
    with Image.open(src) as im:
        w, h = im.size
        # Cô sits slightly left-of-center; frame her head, warm smile and lace dress cleanly (4:5 portrait)
        left = int(w * 0.08)
        right = int(w * 0.58)
        top = int(h * 0.34)
        bottom = int(h * 0.88)
        crop = im.crop((left, top, right, bottom))
        # Ensure crisp size >= 720px wide
        if crop.width < 800:
            scale = 800 / crop.width
            crop = crop.resize((int(crop.width * scale), int(crop.height * scale)), Image.Resampling.LANCZOS)
        crop = crop.filter(ImageFilter.UnsharpMask(radius=1.1, percent=45, threshold=3))
        with open(dst, "wb") as f:
            crop.save(f, format="JPEG", quality=92, optimize=True, progressive=True)
        return {
            "file": "portrait-hero.jpg",
            "final_size": f"{crop.width}x{crop.height}",
            "bytes": os.path.getsize(dst),
        }


def main():
    report = []
    files = sorted(
        f for f in os.listdir(IMG_DIR)
        if os.path.splitext(f)[1].lower() in SUPPORTED_EXTS and f != "portrait-hero.jpg"
    )
    print(f"Found {len(files)} images to enhance in {IMG_DIR}")
    for fname in files:
        fpath = os.path.join(IMG_DIR, fname)
        info = enhance_photo(fpath)
        report.append(info)
        print(f"  OK {info['file']}: {info['orig_size']} -> {info['final_size']} (2x={info['upscaled_2x']}, {info['bytes']//1024} KB)")

    hero = make_hero_portrait()
    if hero:
        print(f"  OK {hero['file']}: cropped portrait -> {hero['final_size']} ({hero['bytes']//1024} KB)")
        report.append(hero)

    report_path = os.path.join(BASE_DIR, "assets", "images", "_enhance_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("DONE! Report saved:", report_path)


if __name__ == "__main__":
    main()

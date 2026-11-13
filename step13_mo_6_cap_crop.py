"""Mở 6 cặp crop nghi trùng (Step 13) trên máy Windows.

Chạy tại thư mục gốc project C:\\coconut_do_an:
    python .\\step13_mo_6_cap_crop.py

Đọc ảnh, không chỉnh sửa, xóa hay di chuyển dataset. Tạo ảnh ghép đối chiếu
trong reports/data_processing/13_duplicate_pair_review/.
"""
from __future__ import annotations

import csv
import html
import os
from pathlib import Path
import sys

try:
    from PIL import Image, ImageDraw, ImageFont, ImageOps
except ImportError:
    sys.exit("Thieu Pillow. Chay: python -m pip install Pillow")

PROJECT = Path.cwd()
CLS_ROOT = PROJECT / "data/classification/processed/dataset_classification_augmented_v2"
REPORT_ROOT = PROJECT / "reports/data_processing"
REPORT_FILE = REPORT_ROOT / "13_final_audit_full_20261112_201523_554862" / "cross_split_duplicates.csv"
OUT = REPORT_ROOT / "13_duplicate_pair_review"


def font(size: int, bold: bool = False):
    for candidate in [
        Path(r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf"),
        Path(r"C:\Windows\Fonts\segoeuib.ttf" if bold else r"C:\Windows\Fonts\segoeui.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ]:
        if candidate.exists():
            return ImageFont.truetype(str(candidate), size)
    return ImageFont.load_default()


def image_frame(path: Path, width: int = 690, height: int = 690) -> Image.Image:
    frame = Image.new("RGB", (width, height), "#eeeeee")
    if not path.is_file():
        ImageDraw.Draw(frame).text((15, 25), "MISSING IMAGE", fill="#bd1f36", font=font(28, True))
        return frame
    try:
        with Image.open(path) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
            small = ImageOps.contain(rgb, (width - 12, height - 12))
            frame.paste(small, ((width - small.width) // 2, (height - small.height) // 2))
    except Exception as exc:
        ImageDraw.Draw(frame).text((15, 25), f"Cannot open: {type(exc).__name__}", fill="#bd1f36", font=font(22, True))
    return frame


def main():
    if not CLS_ROOT.exists():
        sys.exit(f"Khong tim thay dataset Classification V2:\n{CLS_ROOT}\nHay chay lenh tu C:\\coconut_do_an")
    source = REPORT_FILE
    if not source.is_file():
        options = sorted(REPORT_ROOT.glob("13_final_audit_full_*/cross_split_duplicates.csv"), reverse=True)
        if not options:
            sys.exit("Khong tim thay cross_split_duplicates.csv trong reports/data_processing/13_final_audit_full_*/")
        source = options[0]
    with source.open("r", encoding="utf-8-sig", newline="") as f:
        all_rows = list(csv.DictReader(f))
    rows = [r for r in all_rows if r.get("branch", "").lower() == "classification" and r.get("type", "").upper().find("PHASH") >= 0]
    if not rows:
        sys.exit(f"Khong tim thay cap Classification PHASH trong {source}")
    OUT.mkdir(parents=True, exist_ok=True)
    pair_h, pair_w = 850, 1480
    big = Image.new("RGB", (pair_w, pair_h * len(rows)), "white")
    page = ["<!doctype html><html lang='vi'><head><meta charset='utf-8'><title>Step 13 - 6 cap crop nghi trung</title>",
            "<style>body{font-family:Arial,sans-serif;background:#f3f5f7;color:#172b4d;max-width:1530px;margin:20px auto}h1,p{margin:12px}section{padding:14px;margin:18px 0;background:white;border-radius:12px}img{max-width:100%;height:auto}small{overflow-wrap:anywhere}</style></head><body>",
            "<h1>STEP 13 - So sanh cac cap crop nghi trung</h1>",
            "<p>pHash la canh bao nghi trung; can quan sat bang mat truoc khi ra quyet dinh. Dataset nguon KHONG bi sua.</p>"]
    missing = []
    for i, r in enumerate(rows, start=1):
        a = CLS_ROOT / r["file_a"]
        b = CLS_ROOT / r["file_b"]
        for p in (a,b):
            if not p.exists():
                missing.append(str(p))
        canvas = Image.new("RGB", (pair_w, pair_h), "white")
        draw = ImageDraw.Draw(canvas)
        draw.rectangle((0, 0, pair_w, 63), fill="#163b54")
        draw.text((20, 13), f"CAP {i:02d} - pHash distance: {r.get('phash_distance', '?')}", fill="white", font=font(28, True))
        draw.text((20, 73), f"A - {r['split_a'].upper()}  |  {Path(r['file_a']).name}", fill="#1a2535", font=font(18, True))
        draw.text((770, 73), f"B - {r['split_b'].upper()}  |  {Path(r['file_b']).name}", fill="#1a2535", font=font(18, True))
        canvas.paste(image_frame(a), (20, 111))
        canvas.paste(image_frame(b), (770, 111))
        draw.text((20, 810), "Doi chieu hinh dang, nen, goc chup; KHONG ket luan chi tu pHash.", fill="#555555", font=font(20))
        dest = OUT / f"cap_{i:02d}.png"
        canvas.save(dest, optimize=True)
        big.paste(canvas, (0, (i - 1) * pair_h))
        page.extend([f"<section><h2>Cap {i:02d} - pHash distance: {html.escape(r.get('phash_distance', '?'))}</h2>",
                     f"<img src='{dest.name}' alt='Cap {i:02d}'>",
                     f"<p><small>A: {html.escape(r['file_a'])}<br>B: {html.escape(r['file_b'])}</small></p></section>"])
    sheet = OUT / "TONG_HOP_6_CAP.png"
    big.save(sheet, optimize=True)
    page.append("</body></html>")
    page_path = OUT / "MO_6_CAP.html"
    page_path.write_text("\n".join(page), encoding="utf-8")
    print(f"Da tao {len(rows)} anh doi chieu, thu muc:\n{OUT}")
    print(f"Mo trang so sanh: {page_path}")
    print(f"Tong hop 1 anh: {sheet}")
    if missing:
        print("\nCANH BAO - Khong tim thay anh, hay kiem tra cac duong dan:")
        for name in missing:
            print("  ", name)
    if os.name == "nt":
        try:
            os.startfile(str(page_path))
            print("Da gui lenh mo trang so sanh bang trinh duyet mac dinh.")
        except OSError:
            print("Khong mo tu dong duoc. Hay double-click file MO_6_CAP.html.")

if __name__ == "__main__":
    main()

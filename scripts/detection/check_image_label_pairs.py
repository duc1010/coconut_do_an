from pathlib import Path

# ====== SỬA PATH Ở ĐÂY ======
IMAGE_DIR = Path(r"C:\coconut_do_an\data\detection\processed\images\train")
LABEL_DIR = Path(r"C:\coconut_do_an\data\detection\processed\labels\train")

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main():
    image_files = [
        f for f in IMAGE_DIR.iterdir()
        if f.is_file() and f.suffix.lower() in IMAGE_EXTS
    ]

    label_files = [
        f for f in LABEL_DIR.iterdir()
        if f.is_file() and f.suffix.lower() == ".txt"
    ]

    image_stems = {f.stem for f in image_files}
    label_stems = {f.stem for f in label_files}

    images_without_label = sorted(image_stems - label_stems)
    labels_without_image = sorted(label_stems - image_stems)

    matched = image_stems & label_stems

    print("=" * 60)
    print("IMAGE - LABEL CHECK")
    print("=" * 60)

    print(f"Images : {len(image_files)}")
    print(f"Labels : {len(label_files)}")
    print(f"Matched: {len(matched)}")

    print()

    if not images_without_label and not labels_without_image:
        print("OK: Tất cả ảnh và label khớp 1-1.")
    else:
        print("WARNING: Có file không khớp.")

    if images_without_label:
        print("\nẢnh KHÔNG có label:")
        for name in images_without_label:
            print(f"  {name}")

    if labels_without_image:
        print("\nLabel KHÔNG có ảnh:")
        for name in labels_without_image:
            print(f"  {name}")

    print("\n" + "=" * 60)

    if len(image_files) == len(label_files) and not images_without_label and not labels_without_image:
        print("RESULT: PASS")
    else:
        print("RESULT: FAIL")


if __name__ == "__main__":
    main()
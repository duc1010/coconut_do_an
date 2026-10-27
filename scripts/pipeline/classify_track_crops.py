import argparse
import csv
from pathlib import Path

from PIL import Image

from src.coconut_cls.inference import CoconutClassifier


ROOT = Path(__file__).resolve().parents[2]

CLASS_NAMES = [
    "coconut_flower",
    "mature_coconut",
    "young_coconut",
]


def resolve_path(path):
    path = Path(path)

    if path.is_absolute():
        return path

    return ROOT / path


def resolve_image_path(image_path, crop_dir):
    """
    Hỗ trợ image_path:
    - Đường dẫn tuyệt đối
    - Đường dẫn tương đối từ project root
    - Đường dẫn tương đối từ thư mục crops
    """

    path = Path(image_path)

    if path.is_absolute():
        return path

    candidates = [
        ROOT / path,
        crop_dir / path,
        crop_dir / path.name,
    ]

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    return candidates[0]


def main():
    parser = argparse.ArgumentParser(
        description="Batch classify coconut tracking crops"
    )

    parser.add_argument(
        "--crops",
        default="outputs/pipeline_v1/crops_padding20",
    )

    parser.add_argument(
        "--output",
        default="outputs/pipeline_v1/classification_predictions.csv",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="0 = process all crops",
    )

    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size must be >= 1")

    if args.limit < 0:
        parser.error("--limit must be >= 0")

    crop_dir = resolve_path(args.crops)
    index_path = crop_dir / "crop_index.csv"
    output_path = resolve_path(args.output)

    if not index_path.is_file():
        raise FileNotFoundError(index_path)

    if output_path.exists():
        raise FileExistsError(
            f"Output already exists: {output_path}\n"
            "Choose another --output path."
        )

    with index_path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as f:
        reader = csv.DictReader(f)

        required_columns = {
            "frame",
            "time_seconds",
            "track_id",
            "image_path",
        }

        if not required_columns.issubset(
            set(reader.fieldnames or [])
        ):
            raise ValueError(
                "crop_index.csv is missing required columns"
            )

        rows = list(reader)

    if args.limit > 0:
        rows = rows[:args.limit]

    if not rows:
        raise ValueError("No crops found in crop_index.csv")

    # Kiểm tra đường dẫn trước khi chạy model
    for row in rows:
        image_path = resolve_image_path(
            row["image_path"],
            crop_dir,
        )

        if not image_path.is_file():
            raise FileNotFoundError(
                f"Missing crop: {image_path}"
            )

    classifier = CoconutClassifier(
        image_size=224,
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fieldnames = [
        "frame",
        "time_seconds",
        "track_id",
        "image_path",
        "predicted_class",
        "confidence",
        "prob_coconut_flower",
        "prob_mature_coconut",
        "prob_young_coconut",
    ]

    total = len(rows)

    with output_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for start in range(
            0,
            total,
            args.batch_size,
        ):

            batch_rows = rows[
                start:start + args.batch_size
            ]

            images = []

            for row in batch_rows:
                image_path = resolve_image_path(
                    row["image_path"],
                    crop_dir,
                )

                with Image.open(image_path) as image:
                    images.append(
                        image.convert("RGB")
                    )

            predictions = classifier.predict_batch(
                images
            )

            for row, pred in zip(
                batch_rows,
                predictions,
            ):

                output_row = {
                    "frame": row["frame"],
                    "time_seconds": row["time_seconds"],
                    "track_id": row["track_id"],
                    "image_path": row["image_path"],
                    "predicted_class": pred["predicted_class"],
                    "confidence": pred["confidence"],
                }

                for class_name in CLASS_NAMES:
                    output_row[
                        f"prob_{class_name}"
                    ] = pred["probabilities"][class_name]

                writer.writerow(output_row)

            processed = min(
                start + args.batch_size,
                total,
            )

            print(
                f"Processed: {processed}/{total}"
            )

    print("\nClassification completed!")
    print(f"Total crops: {total}")
    print(f"Output CSV: {output_path}")


if __name__ == "__main__":
    main()
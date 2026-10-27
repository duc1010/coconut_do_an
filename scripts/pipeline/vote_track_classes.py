import argparse
import csv
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

CLASSES = [
    "coconut_flower",
    "mature_coconut",
    "young_coconut",
]

PROB_COLUMNS = {
    class_name: f"prob_{class_name}"
    for class_name in CLASSES
}


def resolve_path(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def main():
    parser = argparse.ArgumentParser(
        description="Mean probability voting per local Track ID"
    )

    parser.add_argument(
        "--input",
        default="outputs/pipeline_v1/classification_predictions.csv",
    )

    parser.add_argument(
        "--output",
        default="outputs/pipeline_v1/track_classification.csv",
    )

    parser.add_argument(
        "--min-crops",
        type=int,
        default=3,
    )

    args = parser.parse_args()

    if args.min_crops < 1:
        parser.error("--min-crops must be >= 1")

    input_path = resolve_path(args.input)
    output_path = resolve_path(args.output)

    if not input_path.is_file():
        raise FileNotFoundError(input_path)

    if output_path.exists():
        raise FileExistsError(
            f"Output already exists: {output_path}"
        )

    tracks = defaultdict(list)

    with input_path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as f:

        reader = csv.DictReader(f)

        required = {
            "frame",
            "track_id",
            *PROB_COLUMNS.values(),
        }

        if not required.issubset(set(reader.fieldnames or [])):
            raise ValueError(
                "Input CSV is missing required columns"
            )

        for row in reader:
            track_id = int(row["track_id"])

            probs = {
                class_name: float(row[column])
                for class_name, column in PROB_COLUMNS.items()
            }

            tracks[track_id].append({
                "frame": int(row["frame"]),
                "probs": probs,
            })

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fieldnames = [
        "track_id",
        "first_frame",
        "last_frame",
        "num_crops",
        "final_class",
        "confidence",
        "status",
        "mean_prob_coconut_flower",
        "mean_prob_mature_coconut",
        "mean_prob_young_coconut",
    ]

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

        for track_id in sorted(tracks):
            samples = tracks[track_id]
            n = len(samples)

            mean_probs = {
                class_name: sum(
                    sample["probs"][class_name]
                    for sample in samples
                ) / n
                for class_name in CLASSES
            }

            winning_class = max(
                mean_probs,
                key=mean_probs.get,
            )

            status = (
                "confirmed"
                if n >= args.min_crops
                else "insufficient_crops"
            )

            # Track quá ngắn chưa nhận nhãn cuối cùng
            final_class = (
                winning_class
                if status == "confirmed"
                else "uncertain"
            )

            writer.writerow({
                "track_id": track_id,
                "first_frame": min(
                    sample["frame"] for sample in samples
                ),
                "last_frame": max(
                    sample["frame"] for sample in samples
                ),
                "num_crops": n,
                "final_class": final_class,
                "confidence": mean_probs[winning_class],
                "status": status,
                "mean_prob_coconut_flower":
                    mean_probs["coconut_flower"],
                "mean_prob_mature_coconut":
                    mean_probs["mature_coconut"],
                "mean_prob_young_coconut":
                    mean_probs["young_coconut"],
            })

    print("Voting completed!")
    print(f"Total local Track IDs: {len(tracks)}")
    print(f"Output CSV: {output_path}")


if __name__ == "__main__":
    main()
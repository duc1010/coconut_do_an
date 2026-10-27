
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import cv2


ROOT = Path(__file__).resolve().parents[2]


def resolve_path(path_string):
    path = Path(path_string)
    if path.is_absolute():
        return path
    return ROOT / path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract coconut crops using DeepSORT tracking CSV"
    )

    parser.add_argument(
        "--video",
        default="data/videos/test_uav.mp4",
    )

    parser.add_argument(
        "--tracks",
        default="outputs/tracking/tracks.csv",
    )

    parser.add_argument(
        "--output",
        default="outputs/pipeline_v1/crops_test_100",
    )

    parser.add_argument(
        "--max-frames",
        type=int,
        default=100,
        help="0 = process entire video",
    )

    return parser.parse_args()


def load_tracks(csv_path):
    rows_by_frame = defaultdict(list)
    skipped_predictions = 0

    required_columns = {
        "frame",
        "time_seconds",
        "track_id",
        "x1",
        "y1",
        "x2",
        "y2",
        "missed_frames",
        "predicted",
    }

    with csv_path.open(
        "r",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        reader = csv.DictReader(file)

        if not required_columns.issubset(set(reader.fieldnames or [])):
            missing = required_columns - set(reader.fieldnames or [])
            raise ValueError(f"Missing CSV columns: {missing}")

        for row in reader:
            missed = int(row["missed_frames"])
            predicted = row["predicted"].strip().lower()

            # Skip Kalman-only predicted bounding boxes
            if missed != 0 or predicted != "false":
                skipped_predictions += 1
                continue

            frame_index = int(row["frame"])
            rows_by_frame[frame_index].append(row)

    return rows_by_frame, skipped_predictions


def main():
    args = parse_args()

    video_path = resolve_path(args.video)
    tracks_path = resolve_path(args.tracks)
    output_dir = resolve_path(args.output)

    if not video_path.is_file():
        raise FileNotFoundError(video_path)

    if not tracks_path.is_file():
        raise FileNotFoundError(tracks_path)

    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Output directory is not empty: {output_dir}\n"
            "Use a different --output directory."
        )

    rows_by_frame, skipped_predictions = load_tracks(
        tracks_path
    )

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    output_dir.mkdir(parents=True, exist_ok=True)

    metadata_path = output_dir / "crop_index.csv"

    saved_crops = 0
    skipped_invalid_bbox = 0
    frame_index = 0
    used_keys = set()
    unique_track_ids = set()

    try:
        with metadata_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as file:

            writer = csv.writer(file)

            writer.writerow([
                "frame",
                "time_seconds",
                "track_id",
                "x1",
                "y1",
                "x2",
                "y2",
                "crop_width",
                "crop_height",
                "image_path",
            ])

            while True:

                if (
                    args.max_frames > 0
                    and frame_index >= args.max_frames
                ):
                    break

                ret, frame = cap.read()

                if not ret:
                    break

                frame_height, frame_width = frame.shape[:2]

                for row in rows_by_frame.get(frame_index, []):

                    track_id = int(row["track_id"])
                    key = (frame_index, track_id)

                    if key in used_keys:
                        continue

                    used_keys.add(key)

                    x1 = int(float(row["x1"]))
                    y1 = int(float(row["y1"]))
                    x2 = int(float(row["x2"]))
                    y2 = int(float(row["y2"]))

                    # Clip bounding box to the image
                    x1 = max(0, min(x1, frame_width))
                    x2 = max(0, min(x2, frame_width))
                    y1 = max(0, min(y1, frame_height))
                    y2 = max(0, min(y2, frame_height))

                    if x2 <= x1 or y2 <= y1:
                        skipped_invalid_bbox += 1
                        continue

                    # Mở rộng bbox để lấy thêm background
                    padding = 0.20  # 20% mỗi phía

                    bbox_w = x2 - x1
                    bbox_h = y2 - y1

                    pad_x = int(bbox_w * padding)
                    pad_y = int(bbox_h * padding)

                    # Giới hạn tọa độ trong kích thước frame
                    frame_h, frame_w = frame.shape[:2]

                    crop_x1 = max(0, x1 - pad_x)
                    crop_y1 = max(0, y1 - pad_y)
                    crop_x2 = min(frame_w, x2 + pad_x)
                    crop_y2 = min(frame_h, y2 + pad_y)

                    crop = frame[crop_y1:crop_y2, crop_x1:crop_x2]

                    if crop.size == 0:
                        skipped_invalid_bbox += 1
                        continue

                    track_dir = (
                        output_dir / f"ID_{track_id:05d}"
                    )
                    track_dir.mkdir(
                        parents=True,
                        exist_ok=True,
                    )

                    image_name = (
                        f"frame_{frame_index:06d}.jpg"
                    )
                    image_path = track_dir / image_name

                    success = cv2.imwrite(
                        str(image_path),
                        crop,
                        [cv2.IMWRITE_JPEG_QUALITY, 95],
                    )

                    if not success:
                        raise RuntimeError(
                            f"Cannot save crop: {image_path}"
                        )

                    writer.writerow([
                        frame_index,
                        row["time_seconds"],
                        track_id,
                        x1,
                        y1,
                        x2,
                        y2,
                        crop.shape[1],
                        crop.shape[0],
                        image_path.relative_to(output_dir).as_posix(),
                    ])

                    unique_track_ids.add(track_id)
                    saved_crops += 1

                frame_index += 1

    finally:
        cap.release()

    print("=" * 60)
    print("CROP EXTRACTION COMPLETED")
    print("=" * 60)
    print(f"Processed frames: {frame_index}")
    print(f"Saved crops: {saved_crops}")
    print(f"Unique local Track IDs: {len(unique_track_ids)}")
    print(f"Skipped predicted rows: {skipped_predictions}")
    print(f"Skipped invalid bounding boxes: {skipped_invalid_bbox}")
    print(f"Output directory: {output_dir}")
    print(f"Metadata CSV: {metadata_path}")


if __name__ == "__main__":
    main()

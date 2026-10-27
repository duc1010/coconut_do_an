import argparse
import csv
import sys
from pathlib import Path

import cv2
import torch
import yaml
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.coconut_tracking.deepsort_tracker import CoconutTracker


def resolve_path(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def parse_args():
    parser = argparse.ArgumentParser(
        description="YOLOv8s + DeepSORT coconut tracking"
    )

    parser.add_argument(
        "--config",
        default="configs/tracking/deepsort.yaml",
        help="Tracking configuration YAML",
    )

    parser.add_argument(
        "--video",
        default=None,
        help="Override input video from YAML",
    )

    parser.add_argument(
        "--output-video",
        default=None,
        help="Override output video path from YAML",
    )

    parser.add_argument(
        "--output-csv",
        default=None,
        help="Override output CSV path from YAML",
    )

    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="0 = process entire video",
    )

    return parser.parse_args()


def validate_paths(
    weights,
    video_path,
    output_video,
    output_csv,
):
    if not weights.is_file():
        raise FileNotFoundError(
            f"YOLO weights not found: {weights}"
        )

    if not video_path.is_file():
        raise FileNotFoundError(
            f"Input video not found: {video_path}"
        )

    if output_video == video_path:
        raise ValueError(
            "Output video must be different from input video."
        )

    if output_video == output_csv:
        raise ValueError(
            "Output video and output CSV cannot be the same file."
        )

    if output_video.suffix.lower() != ".mp4":
        raise ValueError(
            "Output video must have .mp4 extension."
        )

    if output_csv.suffix.lower() != ".csv":
        raise ValueError(
            "Output CSV must have .csv extension."
        )

    # Prevent accidental overwriting
    if output_video.exists():
        raise FileExistsError(
            f"Output video already exists: {output_video}"
        )

    if output_csv.exists():
        raise FileExistsError(
            f"Output CSV already exists: {output_csv}"
        )


def main():
    args = parse_args()

    if args.max_frames < 0:
        raise ValueError(
            "--max-frames must be >= 0"
        )

    # ==================================================
    # 1. LOAD CONFIG
    # ==================================================

    config_path = resolve_path(args.config)

    if not config_path.is_file():
        raise FileNotFoundError(
            f"Config not found: {config_path}"
        )

    with open(
        config_path,
        "r",
        encoding="utf-8",
    ) as f:
        config = yaml.safe_load(f)

    detector_cfg = config["detector"]
    video_cfg = config["video"]
    result_cfg = config["results"]

    weights = resolve_path(
        detector_cfg["weights"]
    )

    video_path = resolve_path(
        args.video or video_cfg["input"]
    )

    output_video = resolve_path(
        args.output_video or video_cfg["output"]
    )

    output_csv = resolve_path(
        args.output_csv or result_cfg["csv"]
    )

    validate_paths(
        weights,
        video_path,
        output_video,
        output_csv,
    )

    output_video.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_csv.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ==================================================
    # 2. LOAD YOLO + DEEPSORT
    # ==================================================

    use_gpu = torch.cuda.is_available()
    device = 0 if use_gpu else "cpu"

    print(f"Device: {device}")
    print(f"YOLO weights: {weights}")
    print(f"Input video: {video_path}")
    print(f"Output video: {output_video}")
    print(f"Output CSV: {output_csv}")

    detector = YOLO(
        str(weights)
    )

    class_id = int(
        detector_cfg["class_id"]
    )

    print(
        f"Model classes: {detector.names}"
    )

    if class_id not in detector.names:
        raise ValueError(
            f"class_id={class_id} not found in model classes"
        )

    tracker = CoconutTracker(
        config=config["deepsort"],
        use_gpu=use_gpu,
    )

    # ==================================================
    # 3. OPEN VIDEO
    # ==================================================

    cap = cv2.VideoCapture(
        str(video_path)
    )

    if not cap.isOpened():
        raise RuntimeError(
            f"Cannot open video: {video_path}"
        )

    fps = cap.get(
        cv2.CAP_PROP_FPS
    )

    if fps <= 0:
        fps = 30.0

    width = int(
        cap.get(
            cv2.CAP_PROP_FRAME_WIDTH
        )
    )

    height = int(
        cap.get(
            cv2.CAP_PROP_FRAME_HEIGHT
        )
    )

    if width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError(
            "Invalid video dimensions"
        )

    fourcc = cv2.VideoWriter_fourcc(
        *"mp4v"
    )

    writer = cv2.VideoWriter(
        str(output_video),
        fourcc,
        fps,
        (width, height),
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError(
            f"Cannot create video: {output_video}"
        )

    # ==================================================
    # 4. PREPARE TRACKING OUTPUT
    # ==================================================

    unique_ids = set()
    frame_index = 0

    columns = [
        "frame",
        "time_seconds",
        "track_id",
        "x1",
        "y1",
        "x2",
        "y2",
        "missed_frames",
        "predicted",
    ]

    # ==================================================
    # 5. PROCESS FRAMES
    # ==================================================

    try:
        with open(
            output_csv,
            "x",
            newline="",
            encoding="utf-8",
        ) as csv_file:

            csv_writer = csv.DictWriter(
                csv_file,
                fieldnames=columns,
            )

            csv_writer.writeheader()

            while True:

                if (
                    args.max_frames > 0
                    and frame_index >= args.max_frames
                ):
                    break

                ret, frame = cap.read()

                if not ret:
                    break

                frame_index += 1

                # ------------------------------
                # YOLO DETECTION
                # ------------------------------

                prediction = detector.predict(
                    source=frame,
                    imgsz=int(
                        detector_cfg["imgsz"]
                    ),
                    conf=float(
                        detector_cfg["conf"]
                    ),
                    iou=float(
                        detector_cfg["iou"]
                    ),
                    device=device,
                    verbose=False,
                )[0]

                detections = []

                for box in prediction.boxes:

                    detected_class = int(
                        box.cls.item()
                    )

                    if detected_class != class_id:
                        continue

                    confidence = float(
                        box.conf.item()
                    )

                    x1, y1, x2, y2 = (
                        box.xyxy[0]
                        .cpu()
                        .numpy()
                        .tolist()
                    )

                    left = max(
                        0.0,
                        float(x1),
                    )

                    top = max(
                        0.0,
                        float(y1),
                    )

                    right = min(
                        float(width),
                        float(x2),
                    )

                    bottom = min(
                        float(height),
                        float(y2),
                    )

                    box_width = right - left
                    box_height = bottom - top

                    if (
                        box_width <= 0
                        or box_height <= 0
                    ):
                        continue

                    detections.append(
                        (
                            [
                                left,
                                top,
                                box_width,
                                box_height,
                            ],
                            confidence,
                            "coconut",
                        )
                    )

                # ------------------------------
                # DEEPSORT TRACKING
                # ------------------------------

                tracks = tracker.update(
                    detections,
                    frame,
                )

                for track in tracks:

                    track_id = track["track_id"]

                    x1, y1, x2, y2 = (
                        track["bbox"]
                    )

                    missed = track[
                        "missed_frames"
                    ]

                    predicted = track[
                        "predicted"
                    ]

                    unique_ids.add(
                        track_id
                    )

                    # Orange = predicted
                    # Green = detected

                    color = (
                        (0, 165, 255)
                        if predicted
                        else (0, 255, 0)
                    )

                    cv2.rectangle(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        color,
                        2,
                    )

                    label = (
                        f"ID {track_id}"
                    )

                    if predicted:
                        label += (
                            f" predicted({missed})"
                        )

                    cv2.putText(
                        frame,
                        label,
                        (
                            x1,
                            max(20, y1 - 8),
                        ),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        color,
                        2,
                    )

                    csv_writer.writerow(
                        {
                            "frame": frame_index,
                            "time_seconds": round(
                                (frame_index - 1)
                                / fps,
                                3,
                            ),
                            "track_id": track_id,
                            "x1": x1,
                            "y1": y1,
                            "x2": x2,
                            "y2": y2,
                            "missed_frames": missed,
                            "predicted": predicted,
                        }
                    )

                # ------------------------------
                # DRAW FRAME INFO
                # ------------------------------

                cv2.putText(
                    frame,
                    f"Frame: {frame_index}",
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2,
                )

                cv2.putText(
                    frame,
                    (
                        "Local track IDs: "
                        f"{len(unique_ids)}"
                    ),
                    (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2,
                )

                writer.write(
                    frame
                )

                if frame_index % 50 == 0:
                    print(
                        f"Processed {frame_index} frames | "
                        f"Local IDs: {len(unique_ids)}"
                    )

    finally:
        cap.release()
        writer.release()

    # ==================================================
    # 6. SUMMARY
    # ==================================================

    print("\nTracking completed.")
    print(
        f"Processed frames: {frame_index}"
    )
    print(
        f"Local track IDs: {len(unique_ids)}"
    )
    print(
        f"Output video: {output_video}"
    )
    print(
        f"Output CSV: {output_csv}"
    )


if __name__ == "__main__":
    main()
import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def run_module(module, *args):
    command = [
        sys.executable,
        "-m",
        module,
        *map(str, args),
    ]

    print(
        f"\nRunning: {' '.join(command)}",
        flush=True,
    )

    subprocess.run(
        command,
        cwd=ROOT,
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Coconut Pipeline V1 - Detection to Voting"
    )

    parser.add_argument(
        "--video",
        required=True,
        help="Input UAV video",
    )

    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="0 = process entire video",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
    )

    parser.add_argument(
        "--run-name",
        default=None,
        help="Unique name for this processing run",
    )

    args = parser.parse_args()

    if args.max_frames < 0:
        parser.error("--max-frames must be >= 0")

    if args.batch_size < 1:
        parser.error("--batch-size must be >= 1")

    video_path = Path(args.video)

    if not video_path.is_absolute():
        video_path = ROOT / video_path

    video_path = video_path.resolve()

    if not video_path.is_file():
        raise FileNotFoundError(
            f"Input video not found: {video_path}"
        )

    # Mặc định sử dụng tên video
    run_name = args.run_name or video_path.stem

    # Chặn tên gây tạo output ngoài thư mục dự kiến
    if (
        run_name in {".", ".."}
        or Path(run_name).name != run_name
        or "/" in run_name
        or "\\" in run_name
        or ":" in run_name
    ):
        raise ValueError(
            "Invalid run name. Use a simple folder name."
        )

    output_dir = (
        ROOT / "outputs" / "pipeline_v1" / run_name
    )

    # Mỗi lần chạy phải có thư mục riêng.
    if output_dir.exists():
        raise FileExistsError(
            f"Output directory already exists: {output_dir}\n"
            "Use another --run-name to avoid overwriting."
        )

    tracking_dir = output_dir / "tracking"

    tracking_video = tracking_dir / "result.mp4"
    tracking_csv = tracking_dir / "tracks.csv"

    crop_dir = output_dir / "crops"

    classification_csv = (
        output_dir / "classification_predictions.csv"
    )

    voting_csv = (
        output_dir / "track_classification.csv"
    )

    print("\n========== COCONUT PIPELINE V1 ==========")
    print(f"Input video: {video_path}")
    print(f"Run name: {run_name}")
    print(f"Output directory: {output_dir}")

    # ======================================
    # STEP 1: YOLO + DEEPSORT
    # ======================================

    print("\n[1/4] Detection + Tracking")

    run_module(
        "scripts.tracking.run_deepsort",
        "--video", video_path,
        "--output-video", tracking_video,
        "--output-csv", tracking_csv,
        "--max-frames", args.max_frames,
    )

    if not tracking_csv.is_file():
        raise FileNotFoundError(
            f"Missing tracking CSV: {tracking_csv}"
        )

    if not tracking_video.is_file():
        raise FileNotFoundError(
            f"Missing tracking video: {tracking_video}"
        )

    # ======================================
    # STEP 2: CROP COLLECTOR
    # ======================================

    print("\n[2/4] Crop Collector")

    run_module(
        "scripts.pipeline.extract_track_crops",
        "--video", video_path,
        "--tracks", tracking_csv,
        "--output", crop_dir,
        "--max-frames", args.max_frames,
    )

    crop_index = crop_dir / "crop_index.csv"

    if not crop_index.is_file():
        raise FileNotFoundError(
            f"Missing crop index: {crop_index}"
        )

    # ======================================
    # STEP 3: RESNET101 CLASSIFICATION
    # ======================================

    print("\n[3/4] ResNet101 Classification")

    run_module(
        "scripts.pipeline.classify_track_crops",
        "--crops", crop_dir,
        "--output", classification_csv,
        "--batch-size", args.batch_size,
    )

    if not classification_csv.is_file():
        raise FileNotFoundError(
            f"Missing classification CSV: {classification_csv}"
        )

    # ======================================
    # STEP 4: VOTING
    # ======================================

    print("\n[4/4] Track-level Voting")

    run_module(
        "scripts.pipeline.vote_track_classes",
        "--input", classification_csv,
        "--output", voting_csv,
    )

    if not voting_csv.is_file():
        raise FileNotFoundError(
            f"Missing voting CSV: {voting_csv}"
        )

    # ======================================
    # SUMMARY
    # ======================================

    print("\n========================================")
    print("PIPELINE V1 STEPS 1-5 COMPLETED!")
    print("========================================")

    print(f"Tracking video: {tracking_video}")
    print(f"Tracking CSV: {tracking_csv}")
    print(f"Crop index: {crop_index}")
    print(f"Classification CSV: {classification_csv}")
    print(f"Voting CSV: {voting_csv}")

    print("\nNext: Long-term Re-ID")


if __name__ == "__main__":
    main()
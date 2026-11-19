import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchmetrics.detection.mean_ap import MeanAveragePrecision
from torchvision.ops import box_iou
from torchvision.transforms import functional as TF

from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_Weights,
    fasterrcnn_resnet50_fpn,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from ultralytics import YOLO
from src.coconut_core.experiment_audit import (
    detection_dirs, validate_detection, detector_data_yaml,
    environment_metadata, write_json, describe_model,
)
from src.coconut_det.models.attention import FPNAttention
from src.coconut_det.training.yolo_attention import (
    train_yolov5_proposed, train_yolov8_proposed,
)
from src.coconut_det.training.letterbox_1080 import (
    letterbox_settings, inspect_full_scene, prepare_letterbox_cache,
)


# ============================================================
# PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent


def resolve_path(path):
    path = Path(path)

    if path.is_absolute():
        return path

    return (PROJECT_ROOT / path).resolve()


# ============================================================
# CONFIG
# ============================================================

def load_yaml(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ============================================================
# SEED
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False


# ============================================================
# COMMAND
# ============================================================

def run_command(command, cwd=None):

    print("\n" + "=" * 100)
    print("COMMAND")
    print("=" * 100)

    print(" ".join(map(str, command)))

    subprocess.run(
        command,
        check=True,
        cwd=cwd
    )


# ============================================================
# DATASET
# ============================================================

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}


def get_image_files(image_dir):

    files = []

    for path in Path(image_dir).iterdir():

        if (
            path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        ):
            files.append(path)

    return sorted(files)


def read_yolo_target(
    image_path,
    label_dir,
    torchvision_labels=False
):

    image = Image.open(
        image_path
    ).convert("RGB")

    width, height = image.size

    label_path = (
        Path(label_dir)
        / f"{image_path.stem}.txt"
    )

    boxes = []
    labels = []

    if label_path.exists():

        with open(
            label_path,
            "r",
            encoding="utf-8"
        ) as f:

            for line in f:

                parts = line.strip().split()

                if len(parts) != 5:
                    continue

                class_id, xc, yc, bw, bh = map(
                    float,
                    parts
                )

                x1 = (xc - bw / 2) * width
                y1 = (yc - bh / 2) * height

                x2 = (xc + bw / 2) * width
                y2 = (yc + bh / 2) * height

                x1 = max(0, min(x1, width))
                y1 = max(0, min(y1, height))

                x2 = max(0, min(x2, width))
                y2 = max(0, min(y2, height))

                if x2 <= x1 or y2 <= y1:
                    continue

                boxes.append([
                    x1,
                    y1,
                    x2,
                    y2
                ])

                if torchvision_labels:
                    # Faster R-CNN:
                    # 0 background
                    # 1 coconut
                    labels.append(1)
                else:
                    # Common evaluator:
                    # coconut = 0
                    labels.append(0)

    if boxes:

        boxes = torch.tensor(
            boxes,
            dtype=torch.float32
        )

        labels = torch.tensor(
            labels,
            dtype=torch.int64
        )

    else:

        boxes = torch.zeros(
            (0, 4),
            dtype=torch.float32
        )

        labels = torch.zeros(
            (0,),
            dtype=torch.int64
        )

    return image, boxes, labels


# ============================================================
# FASTER R-CNN DATASET
# ============================================================

class FasterRCNNDataset(Dataset):

    def __init__(
        self,
        root,
        split
    ):
        self.root = Path(root)

        # Detection V4: train/images + train/labels, etc.
        # Also accept legacy images/train layout for historical runs.
        self.image_dir, self.label_dir = detection_dirs(self.root, split)

        self.images = get_image_files(
            self.image_dir
        )

        if not self.images:
            raise RuntimeError(
                f"No images found: {self.image_dir}"
            )

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):

        image_path = self.images[index]

        image, boxes, labels = (
            read_yolo_target(
                image_path,
                self.label_dir,
                torchvision_labels=True
            )
        )

        image = TF.to_tensor(image)

        area = (
            (boxes[:, 2] - boxes[:, 0])
            *
            (boxes[:, 3] - boxes[:, 1])
        )

        iscrowd = torch.zeros(
            (len(boxes),),
            dtype=torch.int64
        )

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor(
                index,
                dtype=torch.int64
            ),
            "area": area,
            "iscrowd": iscrowd
        }

        return image, target


def collate_fn(batch):
    return tuple(zip(*batch))


# ============================================================
# PRECISION / RECALL / F1
# ============================================================

def match_predictions(
    pred_boxes,
    pred_scores,
    gt_boxes,
    confidence_threshold,
    iou_threshold
):

    if len(pred_boxes) > 0:

        keep = (
            pred_scores
            >= confidence_threshold
        )

        pred_boxes = pred_boxes[keep]
        pred_scores = pred_scores[keep]

    if len(pred_boxes) > 0:

        order = torch.argsort(
            pred_scores,
            descending=True
        )

        pred_boxes = pred_boxes[order]

    num_predictions = len(pred_boxes)
    num_ground_truth = len(gt_boxes)

    if (
        num_predictions == 0
        and num_ground_truth == 0
    ):
        return 0, 0, 0

    if num_predictions == 0:
        return 0, 0, num_ground_truth

    if num_ground_truth == 0:
        return 0, num_predictions, 0

    ious = box_iou(
        pred_boxes.cpu(),
        gt_boxes.cpu()
    )

    matched_gt = set()

    tp = 0
    fp = 0

    for pred_index in range(
        num_predictions
    ):

        values = ious[pred_index]

        best_iou, best_gt = torch.max(
            values,
            dim=0
        )

        best_gt = int(best_gt.item())
        best_iou = float(best_iou.item())

        if (
            best_iou >= iou_threshold
            and best_gt not in matched_gt
        ):
            tp += 1
            matched_gt.add(best_gt)

        else:
            fp += 1

    fn = (
        num_ground_truth
        - len(matched_gt)
    )

    return tp, fp, fn


def calculate_prf(tp, fp, fn):

    precision = (
        tp / (tp + fp)
        if (tp + fp) > 0
        else 0.0
    )

    recall = (
        tp / (tp + fn)
        if (tp + fn) > 0
        else 0.0
    )

    f1 = (
        2
        * precision
        * recall
        / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    return precision, recall, f1


# ============================================================
# FASTER R-CNN MODEL
# ============================================================

def build_faster_rcnn(
    image_size,
    attention="none"
):

    weights = (
        FasterRCNN_ResNet50_FPN_Weights.DEFAULT
    )

    model = fasterrcnn_resnet50_fpn(
        weights=weights,
        min_size=image_size,
        max_size=image_size
    )

    in_features = (
        model
        .roi_heads
        .box_predictor
        .cls_score
        .in_features
    )

    # background + coconut
    model.roi_heads.box_predictor = (
        FastRCNNPredictor(
            in_features,
            2
        )
    )

    if attention == "proposed":
        # Existing ResNet50 + FPN retained; CBAM is applied to FPN P2-P5.
        model.backbone.fpn = FPNAttention(model.backbone.fpn, channels=256)
    elif attention != "none":
        raise ValueError(f"Unknown Faster R-CNN attention: {attention}")

    return model


# ============================================================
# FASTER R-CNN VALIDATION
# ============================================================

@torch.no_grad()
def evaluate_faster_rcnn(
    model,
    loader,
    device,
    confidence_threshold,
    iou_threshold
):

    model.eval()

    metric = MeanAveragePrecision(
        box_format="xyxy",
        iou_type="bbox"
    )

    total_tp = 0
    total_fp = 0
    total_fn = 0

    for images, targets in loader:

        images = [
            image.to(device)
            for image in images
        ]

        outputs = model(images)

        predictions_for_map = []
        targets_for_map = []

        for output, target in zip(
            outputs,
            targets
        ):

            pred_boxes = (
                output["boxes"]
                .detach()
                .cpu()
            )

            pred_scores = (
                output["scores"]
                .detach()
                .cpu()
            )

            pred_labels = (
                output["labels"]
                .detach()
                .cpu()
            )

            # Keep coconut only
            keep = pred_labels == 1

            pred_boxes = pred_boxes[keep]
            pred_scores = pred_scores[keep]

            # Common label = 0
            pred_labels_common = torch.zeros(
                len(pred_boxes),
                dtype=torch.int64
            )

            gt_boxes = (
                target["boxes"]
                .detach()
                .cpu()
            )

            gt_labels_common = torch.zeros(
                len(gt_boxes),
                dtype=torch.int64
            )

            predictions_for_map.append({
                "boxes": pred_boxes,
                "scores": pred_scores,
                "labels": pred_labels_common
            })

            targets_for_map.append({
                "boxes": gt_boxes,
                "labels": gt_labels_common
            })

            tp, fp, fn = match_predictions(
                pred_boxes,
                pred_scores,
                gt_boxes,
                confidence_threshold,
                iou_threshold
            )

            total_tp += tp
            total_fp += fp
            total_fn += fn

        metric.update(
            predictions_for_map,
            targets_for_map
        )

    result = metric.compute()

    precision, recall, f1 = (
        calculate_prf(
            total_tp,
            total_fp,
            total_fn
        )
    )

    return {
        "map50_95": float(
            result["map"].item()
        ),
        "map50": float(
            result["map_50"].item()
        ),
        "precision": precision,
        "recall": recall,
        "f1": f1
    }


# ============================================================
# TRAIN FASTER R-CNN
# ============================================================

def train_faster_rcnn(
    config,
    output_root,
    device
):

    print(
        "\n"
        + "=" * 100
    )

    print(
        "TRAINING: Faster R-CNN ResNet50-FPN"
    )

    print(
        "=" * 100
    )

    data_root = resolve_path(
        config["data"]["root"]
    )

    image_size = int(
        config["data"]["image_size"]
    )

    train_dataset = FasterRCNNDataset(
        data_root,
        "train"
    )

    val_dataset = FasterRCNNDataset(
        data_root,
        "val"
    )

    batch_size = int(
        config["faster_rcnn"][
            "batch_size"
        ]
    )

    num_workers = int(
        config["faster_rcnn"][
            "num_workers"
        ]
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_fn
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_fn
    )

    model = build_faster_rcnn(
        image_size,
        attention=("proposed" if config.get("architecture", {}).get("variant") == "proposed" else "none")
    )

    describe_model(model, output_root / "fasterrcnn_resnet50_fpn",
                   {"model": "Faster R-CNN ResNet50-FPN",
                    "attention": ("CBAM on P2-P5 FPN" if config.get("architecture", {}).get("variant") == "proposed" else "none"),
                    "tensor_input_size": image_size})

    model.to(device)

    lr = float(
        config["faster_rcnn"][
            "learning_rate"
        ]
    )

    weight_decay = float(
        config["faster_rcnn"].get(
            "weight_decay",
            0.0001
        )
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay
    )

    scheduler = (
        torch.optim.lr_scheduler
        .ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=0.5,
            patience=2
        )
    )

    epochs = int(
        config["training"][
            "epochs"
        ]
    )

    patience = int(
        config["early_stopping"][
            "patience"
        ]
    )

    min_delta = float(
        config["early_stopping"].get(
            "min_delta",
            0.0
        )
    )

    save_every = int(
        config["checkpoint"][
            "save_every"
        ]
    )

    conf_threshold = float(
        config["evaluation"][
            "confidence_threshold"
        ]
    )

    iou_threshold = float(
        config["evaluation"][
            "iou_threshold"
        ]
    )

    use_amp = bool(
        config["faster_rcnn"].get(
            "amp",
            True
        )
        and device.type == "cuda"
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=use_amp
    )

    output_dir = (
        output_root
        / "fasterrcnn_resnet50_fpn"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    best_path = (
        output_dir
        / "best_model.pth"
    )

    last_path = (
        output_dir
        / "last_model.pth"
    )

    metrics_path = (
        output_dir
        / "val_metrics.csv"
    )

    start_epoch = 1
    best_map = -1.0
    no_improvement = 0

    history = []

    resume = bool(
        config["training"].get(
            "resume",
            False
        )
    )

    if (
        resume
        and last_path.exists()
    ):

        print(
            f"Resuming from: {last_path}"
        )

        checkpoint = torch.load(
            last_path,
            map_location=device
        )

        model.load_state_dict(
            checkpoint["model_state"]
        )

        optimizer.load_state_dict(
            checkpoint[
                "optimizer_state"
            ]
        )

        scheduler.load_state_dict(
            checkpoint[
                "scheduler_state"
            ]
        )

        start_epoch = (
            checkpoint["epoch"]
            + 1
        )

        best_map = checkpoint[
            "best_map50_95"
        ]

        no_improvement = checkpoint[
            "no_improvement"
        ]

        if metrics_path.exists():
            history = (
                pd.read_csv(
                    metrics_path
                )
                .to_dict("records")
            )

    for epoch in range(
        start_epoch,
        epochs + 1
    ):

        model.train()

        running_loss = 0.0

        for batch_index, (
            images,
            targets
        ) in enumerate(
            train_loader,
            start=1
        ):

            images = [
                image.to(
                    device,
                    non_blocking=True
                )
                for image in images
            ]

            targets = [
                {
                    key: value.to(
                        device,
                        non_blocking=True
                    )
                    for key, value
                    in target.items()
                }
                for target
                in targets
            ]

            optimizer.zero_grad(
                set_to_none=True
            )

            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=use_amp
            ):

                loss_dict = model(
                    images,
                    targets
                )

                loss = sum(
                    loss_value
                    for loss_value
                    in loss_dict.values()
                )

            scaler.scale(
                loss
            ).backward()

            scaler.step(
                optimizer
            )

            scaler.update()

            running_loss += float(
                loss.item()
            )

            if (
                batch_index % 20 == 0
                or batch_index
                == len(train_loader)
            ):

                print(
                    f"Epoch "
                    f"{epoch}/{epochs} "
                    f"| Batch "
                    f"{batch_index}/"
                    f"{len(train_loader)} "
                    f"| Loss "
                    f"{loss.item():.4f}"
                )

        train_loss = (
            running_loss
            / len(train_loader)
        )

        # ====================================================
        # VALIDATION EVERY EPOCH
        # ====================================================

        val_metrics = (
            evaluate_faster_rcnn(
                model,
                val_loader,
                device,
                conf_threshold,
                iou_threshold
            )
        )

        scheduler.step(
            val_metrics[
                "map50_95"
            ]
        )

        current_lr = (
            optimizer
            .param_groups[0]["lr"]
        )

        print(
            "\n"
            f"Epoch {epoch}/{epochs}\n"
            f"Train loss : "
            f"{train_loss:.6f}\n"
            f"Val mAP50  : "
            f"{val_metrics['map50']:.4f}\n"
            f"Val mAP50-95: "
            f"{val_metrics['map50_95']:.4f}\n"
            f"Val Precision: "
            f"{val_metrics['precision']:.4f}\n"
            f"Val Recall   : "
            f"{val_metrics['recall']:.4f}\n"
            f"Val F1       : "
            f"{val_metrics['f1']:.4f}\n"
            f"LR           : "
            f"{current_lr:.8f}"
        )

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_map50": (
                val_metrics["map50"]
            ),
            "val_map50_95": (
                val_metrics[
                    "map50_95"
                ]
            ),
            "val_precision": (
                val_metrics[
                    "precision"
                ]
            ),
            "val_recall": (
                val_metrics[
                    "recall"
                ]
            ),
            "val_f1": (
                val_metrics[
                    "f1"
                ]
            ),
            "lr": current_lr
        }

        history.append(row)

        pd.DataFrame(
            history
        ).to_csv(
            metrics_path,
            index=False
        )

        improved = (
            val_metrics[
                "map50_95"
            ]
            >
            best_map
            + min_delta
        )

        if improved:

            best_map = (
                val_metrics[
                    "map50_95"
                ]
            )

            no_improvement = 0

            print(
                "New best "
                "Val mAP50-95: "
                f"{best_map:.4f}"
            )

        else:

            no_improvement += 1

            print(
                "No improvement: "
                f"{no_improvement}/"
                f"{patience}"
            )

        checkpoint = {
            "epoch": epoch,
            "model_state":
                model.state_dict(),
            "optimizer_state":
                optimizer.state_dict(),
            "scheduler_state":
                scheduler.state_dict(),
            "best_map50_95":
                best_map,
            "no_improvement":
                no_improvement,
            "image_size":
                image_size
        }

        torch.save(
            checkpoint,
            last_path
        )

        if improved:

            torch.save(
                checkpoint,
                best_path
            )

        if epoch % save_every == 0:

            torch.save(
                checkpoint,
                output_dir
                / f"epoch_{epoch}.pth"
            )

        if config.get("early_stopping", {}).get("enabled", True) and no_improvement >= patience:

            print(
                "\nEARLY STOPPING "
                f"at epoch {epoch}"
            )

            break

    print(
        f"\nBest Faster R-CNN: "
        f"{best_path}"
    )

    return best_path


# ============================================================
# YOLOv5
# ============================================================

def train_yolov5(
    config,
    output_root,
    device
):

    repo = (
        PROJECT_ROOT
        / "third_party"
        / "yolov5"
    )

    train_script = (
        repo
        / "train.py"
    )

    if not train_script.exists():

        raise FileNotFoundError(
            "YOLOv5 repository "
            f"not found: {repo}"
        )

    data_yaml = resolve_path(
        config["data"]["yaml"]
    )

    image_size = int(
        config["data"][
            "image_size"
        ]
    )

    epochs = int(
        config["training"][
            "epochs"
        ]
    )

    batch = int(
        config["yolov5"][
            "batch_size"
        ]
    )

    patience = int(
        config["early_stopping"][
            "patience"
        ]
    )

    save_every = int(
        config["checkpoint"][
            "save_every"
        ]
    )

    seed = int(
        config["training"][
            "seed"
        ]
    )

    run_dir = (
        output_root
        / "yolov5s"
    )

    last_pt = (
        run_dir
        / "weights"
        / "last.pt"
    )

    resume = bool(
        config["training"].get(
            "resume",
            False
        )
    )

    if (
        resume
        and last_pt.exists()
    ):

        command = [
            sys.executable,
            str(train_script),
            "--resume",
            str(last_pt)
        ]

    else:

        command = [
            sys.executable,
            str(train_script),

            "--weights",
            "yolov5s.pt",

            "--data",
            str(data_yaml),

            "--imgsz",
            str(image_size),

            "--epochs",
            str(epochs),

            "--batch-size",
            str(batch),

            "--project",
            str(output_root),

            "--name",
            "yolov5s",

            "--exist-ok",

            "--patience",
            str(patience),

            "--save-period",
            str(save_every),

            "--seed",
            str(seed),

            "--device",
            (
                "0"
                if device.type == "cuda"
                else "cpu"
            )
        ]

    run_command(
        command,
        cwd=repo
    )

    best_pt = (
        run_dir
        / "weights"
        / "best.pt"
    )

    return best_pt


# ============================================================
# YOLOv8
# ============================================================

def train_yolov8(
    config,
    output_root,
    device
):

    data_yaml = resolve_path(
        config["data"]["yaml"]
    )

    image_size = int(
        config["data"][
            "image_size"
        ]
    )

    epochs = int(
        config["training"][
            "epochs"
        ]
    )

    batch = int(
        config["yolov8"][
            "batch_size"
        ]
    )

    patience = int(
        config["early_stopping"][
            "patience"
        ]
    )

    save_every = int(
        config["checkpoint"][
            "save_every"
        ]
    )

    seed = int(
        config["training"][
            "seed"
        ]
    )

    run_dir = (
        output_root
        / "yolov8s"
    )

    last_pt = (
        run_dir
        / "weights"
        / "last.pt"
    )

    resume = bool(
        config["training"].get(
            "resume",
            False
        )
    )

    if (
        resume
        and last_pt.exists()
    ):

        model = YOLO(
            str(last_pt)
        )

        model.train(
            resume=True,
            data=str(data_yaml),
            device=(
                0
                if device.type == "cuda"
                else "cpu"
            )
        )

    else:

        model = YOLO(
            "yolov8s.pt"
        )

        model.train(
            data=str(data_yaml),

            imgsz=image_size,

            epochs=epochs,

            batch=batch,

            patience=patience,

            save=True,

            save_period=save_every,

            project=str(
                output_root
            ),

            name="yolov8s",

            exist_ok=True,

            seed=seed,

            device=(
                0
                if device.type == "cuda"
                else "cpu"
            ),

            val=True,

            plots=True
        )

    best_pt = (
        run_dir
        / "weights"
        / "best.pt"
    )

    return best_pt


# ============================================================
# NORMALIZE YOLO VALIDATION RESULTS
# ============================================================

def find_column(
    dataframe,
    include_tokens,
    exclude_tokens=None
):

    exclude_tokens = (
        exclude_tokens or []
    )

    for column in dataframe.columns:

        name = (
            column
            .strip()
            .lower()
            .replace(" ", "")
        )

        if all(
            token in name
            for token in include_tokens
        ) and not any(
            token in name
            for token in exclude_tokens
        ):
            return column

    return None


def normalize_yolo_results(
    native_csv,
    output_csv
):

    native_csv = Path(
        native_csv
    )

    if not native_csv.exists():
        return None

    df = pd.read_csv(
        native_csv
    )

    epoch_col = find_column(
        df,
        ["epoch"]
    )

    precision_col = find_column(
        df,
        ["precision"]
    )

    recall_col = find_column(
        df,
        ["recall"]
    )

    map95_col = None

    for column in df.columns:

        name = (
            column
            .lower()
            .replace(" ", "")
        )

        if (
            "map50-95" in name
            or "map_0.5:0.95"
            in name
        ):
            map95_col = column
            break

    map50_col = None

    for column in df.columns:

        name = (
            column
            .lower()
            .replace(" ", "")
        )

        if (
            (
                "map50" in name
                or "map_0.5" in name
            )
            and "95" not in name
        ):
            map50_col = column
            break

    normalized = pd.DataFrame()

    if epoch_col:
        normalized["epoch"] = (
            df[epoch_col]
            .astype(int)
            + 1
        )
    else:
        normalized["epoch"] = (
            np.arange(
                len(df)
            )
            + 1
        )

    if map50_col:
        normalized["val_map50"] = (
            df[map50_col]
        )

    if map95_col:
        normalized[
            "val_map50_95"
        ] = df[map95_col]

    if precision_col:
        normalized[
            "val_precision"
        ] = df[precision_col]

    if recall_col:
        normalized[
            "val_recall"
        ] = df[recall_col]

    if (
        precision_col
        and recall_col
    ):

        p = df[precision_col]
        r = df[recall_col]

        normalized[
            "val_f1"
        ] = (
            2 * p * r
            /
            (
                p + r
            ).replace(
                0,
                np.nan
            )
        ).fillna(0)

    normalized.to_csv(
        output_csv,
        index=False
    )

    return output_csv


# ============================================================
# COMMON TEST DATA
# ============================================================

def load_test_items(
    data_root
):

    image_dir, label_dir = detection_dirs(data_root, "test")

    items = []

    for image_path in get_image_files(
        image_dir
    ):

        _, boxes, labels = (
            read_yolo_target(
                image_path,
                label_dir,
                torchvision_labels=False
            )
        )

        items.append(
            {
                "image_path":
                    image_path,
                "boxes":
                    boxes,
                "labels":
                    labels
            }
        )

    return items


# ============================================================
# COMMON MAP UPDATE
# ============================================================

def evaluate_predictions(
    predictions,
    targets,
    conf_threshold,
    iou_threshold
):

    metric = MeanAveragePrecision(
        box_format="xyxy",
        iou_type="bbox"
    )

    total_tp = 0
    total_fp = 0
    total_fn = 0

    for prediction, target in zip(
        predictions,
        targets
    ):

        metric.update(
            [prediction],
            [target]
        )

        tp, fp, fn = match_predictions(
            prediction["boxes"],
            prediction["scores"],
            target["boxes"],
            conf_threshold,
            iou_threshold
        )

        total_tp += tp
        total_fp += fp
        total_fn += fn

    result = metric.compute()

    precision, recall, f1 = (
        calculate_prf(
            total_tp,
            total_fp,
            total_fn
        )
    )

    return {
        "map50_95":
            float(
                result["map"].item()
            ),

        "map50":
            float(
                result["map_50"].item()
            ),

        "precision":
            precision,

        "recall":
            recall,

        "f1":
            f1,

        "tp":
            total_tp,

        "fp":
            total_fp,

        "fn":
            total_fn
    }


# ============================================================
# TEST: ORIGINAL FULL SCENE, UNIFORM-ASPECT 1080 LETTERBOX CANVAS
# ============================================================
# TEST labels and images are loaded from the same lossless 1080 working cache.
# Each original V4 frame maps to exactly one canvas; no tiling or cropping.
# All three detectors use the same canvas and bbox coordinate system.


# ============================================================
# TEST YOLOv8
# ============================================================

def test_yolov8(
    weight_path,
    test_items,
    config,
    device
):

    print(
        "\nTESTING YOLOv8s"
    )

    model = YOLO(
        str(weight_path)
    )

    imgsz = int(
        config["data"][
            "image_size"
        ]
    )

    inference_conf = float(
        config["evaluation"][
            "inference_confidence"
        ]
    )

    max_det = int(
        config["evaluation"][
            "max_detections"
        ]
    )

    predictions = []
    targets = []

    for item in test_items:

        results = model.predict(
            source=str(
                item["image_path"]
            ),
            imgsz=imgsz,
            conf=inference_conf,
            iou=0.7,
            max_det=max_det,
            verbose=False,
            device=(
                0
                if device.type
                == "cuda"
                else "cpu"
            )
        )

        result = results[0]

        if (
            result.boxes
            is not None
            and len(result.boxes) > 0
        ):

            boxes = (
                result.boxes.xyxy
                .detach()
                .cpu()
            )

            scores = (
                result.boxes.conf
                .detach()
                .cpu()
            )

            labels = (
                result.boxes.cls
                .detach()
                .cpu()
                .long()
            )

        else:

            boxes = torch.zeros(
                (0, 4)
            )

            scores = torch.zeros(
                (0,)
            )

            labels = torch.zeros(
                (0,),
                dtype=torch.int64
            )

        predictions.append({
            "boxes": boxes,
            "scores": scores,
            "labels": labels
        })

        targets.append({
            "boxes": item["boxes"],
            "labels": item["labels"]
        })

    return evaluate_predictions(
        predictions,
        targets,
        config["evaluation"][
            "confidence_threshold"
        ],
        config["evaluation"][
            "iou_threshold"
        ]
    )


# ============================================================
# TEST YOLOv5
# ============================================================

def test_yolov5(
    weight_path,
    test_items,
    config,
    device
):

    print(
        "\nTESTING YOLOv5s"
    )

    repo = (
        PROJECT_ROOT
        / "third_party"
        / "yolov5"
    )

    model = torch.hub.load(
        str(repo),
        "custom",
        path=str(weight_path),
        source="local"
    )

    model.to(device)

    model.conf = float(
        config["evaluation"][
            "inference_confidence"
        ]
    )

    model.iou = 0.7

    model.max_det = int(
        config["evaluation"][
            "max_detections"
        ]
    )

    imgsz = int(
        config["data"][
            "image_size"
        ]
    )

    predictions = []
    targets = []

    for item in test_items:

        results = model(
            str(
                item["image_path"]
            ),
            size=imgsz
        )

        prediction = (
            results.xyxy[0]
            .detach()
            .cpu()
        )

        if len(prediction) > 0:

            boxes = prediction[
                :, :4
            ]

            scores = prediction[
                :, 4
            ]

            labels = prediction[
                :, 5
            ].long()

        else:

            boxes = torch.zeros(
                (0, 4)
            )

            scores = torch.zeros(
                (0,)
            )

            labels = torch.zeros(
                (0,),
                dtype=torch.int64
            )

        predictions.append({
            "boxes": boxes,
            "scores": scores,
            "labels": labels
        })

        targets.append({
            "boxes": item["boxes"],
            "labels": item["labels"]
        })

    return evaluate_predictions(
        predictions,
        targets,
        config["evaluation"][
            "confidence_threshold"
        ],
        config["evaluation"][
            "iou_threshold"
        ]
    )


# ============================================================
# TEST FASTER R-CNN
# ============================================================

def test_faster_rcnn(
    checkpoint_path,
    test_items,
    config,
    device
):

    print(
        "\nTESTING Faster R-CNN"
    )

    image_size = int(
        config["data"][
            "image_size"
        ]
    )

    model = build_faster_rcnn(
        image_size,
        attention=("proposed" if config.get("architecture", {}).get("variant") == "proposed" else "none")
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device
    )

    model.load_state_dict(
        checkpoint[
            "model_state"
        ]
    )

    model.to(device)

    model.eval()

    # For mAP we need low threshold predictions
    model.roi_heads.score_thresh = float(
        config["evaluation"][
            "inference_confidence"
        ]
    )

    predictions = []
    targets = []

    with torch.no_grad():

        for item in test_items:

            image = Image.open(
                item["image_path"]
            ).convert("RGB")

            tensor = (
                TF.to_tensor(image)
                .to(device)
            )

            output = model(
                [tensor]
            )[0]

            pred_boxes = (
                output["boxes"]
                .detach()
                .cpu()
            )

            pred_scores = (
                output["scores"]
                .detach()
                .cpu()
            )

            pred_labels = (
                output["labels"]
                .detach()
                .cpu()
            )

            keep = pred_labels == 1

            pred_boxes = (
                pred_boxes[keep]
            )

            pred_scores = (
                pred_scores[keep]
            )

            # Common class = 0
            pred_labels = torch.zeros(
                len(pred_boxes),
                dtype=torch.int64
            )

            predictions.append({
                "boxes":
                    pred_boxes,

                "scores":
                    pred_scores,

                "labels":
                    pred_labels
            })

            targets.append({
                "boxes":
                    item["boxes"],

                "labels":
                    item["labels"]
            })

    return evaluate_predictions(
        predictions,
        targets,
        config["evaluation"][
            "confidence_threshold"
        ],
        config["evaluation"][
            "iou_threshold"
        ]
    )


# ============================================================
# VAL COMPARISON PLOT
# ============================================================

def create_val_comparison_plot(
    output_root
):

    paths = {
        "YOLOv5s":
            output_root
            / "yolov5s"
            / "val_metrics.csv",

        "YOLOv8s":
            output_root
            / "yolov8s"
            / "val_metrics.csv",

        "Faster R-CNN":
            output_root
            / "fasterrcnn_resnet50_fpn"
            / "val_metrics.csv"
    }

    plt.figure(
        figsize=(10, 6)
    )

    found = False

    for model_name, path in (
        paths.items()
    ):

        if not path.exists():
            continue

        df = pd.read_csv(
            path
        )

        if (
            "epoch" not in df
            or
            "val_map50_95"
            not in df
        ):
            continue

        plt.plot(
            df["epoch"],
            df["val_map50_95"],
            label=model_name
        )

        found = True

    if not found:
        plt.close()
        return

    plt.xlabel(
        "Epoch"
    )

    plt.ylabel(
        "Validation mAP50-95"
    )

    plt.title(
        "Detection Baseline "
        "Validation Comparison"
    )

    plt.legend()

    plt.grid(
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        output_root
        / "val_map50_95_comparison.png",
        dpi=200
    )

    plt.close()


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        required=True
    )
    parser.add_argument("--preflight", action="store_true",
                        help="Validate V4 data and print experiment settings without training")

    args = parser.parse_args()

    config = load_yaml(
        args.config
    )

    variant = config.get("architecture", {}).get("variant", "baseline")
    if variant not in ("baseline", "proposed"):
        raise ValueError("architecture.variant must be baseline or proposed")
    data_root_check = resolve_path(config["data"]["root"])
    report = validate_detection(data_root_check)
    print("DATASET V4 VERIFIED (READ-ONLY):", report)

    target_size = letterbox_settings(config)
    if variant != "proposed":
        raise ValueError(
            "The 1080 full-scene experiment must train proposed Attention architectures. "
            "Use a dedicated controlled config for baseline ablation."
        )
    inspection = inspect_full_scene(data_root_check, target_size)
    print("FULL-SCENE 1080 LETTERBOX (PRESERVE ASPECT RATIO):", inspection)
    print("Every original frame becomes ONE 1080x1080 canvas; no crop, no stretch.")
    print("YOLO may pad/round the internal tensor to 1088 due to stride 32.")
    # Check both third-party attention graphs BEFORE writing a potentially huge tile cache.
    if "yolov5s" in config["models"]:
        from src.coconut_det.models.yolov5_eca import patch_repo
        repo_state = patch_repo(PROJECT_ROOT / "third_party" / "yolov5", apply=False)
        if not repo_state.get("already_patched", False):
            raise RuntimeError(
                "YOLOv5 ECA is not installed in third_party/yolov5. "
                "Run the explicit --check/--apply steps in docs before GPU training."
            )
        print("YOLOv5 ECA: repository patch present.")
    if "yolov8s" in config["models"]:
        from src.coconut_det.training.yolo_attention import smoke_yolov8_graph
        smoke_yolov8_graph()
        print("YOLOv8 ECA: CPU graph forward passed.")
    if args.preflight:
        print("PRE-FLIGHT PASS. No letterbox cache generated; no training started.")
        return
    if int(config["training"]["epochs"]) != 100:
        raise ValueError("New six-model experiment must have exactly 100 epochs")

    seed = int(
        config["training"][
            "seed"
        ]
    )

    set_seed(seed)

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        f"Device: {device}"
    )

    if device.type == "cuda":

        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

    project_cfg = config[
        "project"
    ]

    output_root = (
        resolve_path(
            project_cfg[
                "output_dir"
            ]
        )
        /
        project_cfg[
            "name"
        ]
    )

    if output_root.exists() and any(output_root.iterdir()) and not config["training"].get("resume", False):
        raise FileExistsError(f"Nonempty experiment output {output_root}; choose new project.name")
    output_root.mkdir(parents=True, exist_ok=True)
    # Full images, not tiles. Both images and labels receive identical aspect-ratio
    # preserving transforms. Cache lives under runs; original V4 is read-only.
    cache_root = output_root / "_letterbox_1080_cache"
    prepare_letterbox_cache(data_root_check, cache_root, target_size)
    config["data"]["source_root"] = str(data_root_check)
    config["data"]["root"] = str(cache_root)
    config["data"]["image_size"] = target_size
    config["data"]["yaml"] = str(detector_data_yaml(cache_root, output_root))
    write_json(output_root / "run_metadata.json", environment_metadata(config, report))

    print(f"Original Detection V4 (read-only): {data_root_check}")
    print(f"TRAIN/VAL/TEST full-scene letterbox 1080 working cache: {cache_root}")
    print("One 1080x1080 canvas per original image, NO STRETCH, NO TILE CROP")

    print(
        "Models:",
        config["models"]
    )

    models = config[
        "models"
    ]

    trained_models = {}

    # ========================================================
    # TRAIN YOLOv5
    # ========================================================

    if "yolov5s" in models:

        set_seed(seed)

        trained_models["yolov5s"] = (
            train_yolov5_proposed(config, output_root, device)
            if variant == "proposed"
            else train_yolov5(config, output_root, device)
        )

        normalize_yolo_results(
            output_root
            / "yolov5s"
            / "results.csv",

            output_root
            / "yolov5s"
            / "val_metrics.csv"
        )

    # ========================================================
    # TRAIN YOLOv8
    # ========================================================

    if "yolov8s" in models:

        set_seed(seed)

        trained_models["yolov8s"] = (
            train_yolov8_proposed(config, output_root, device)
            if variant == "proposed"
            else train_yolov8(config, output_root, device)
        )

        normalize_yolo_results(
            output_root
            / "yolov8s"
            / "results.csv",

            output_root
            / "yolov8s"
            / "val_metrics.csv"
        )

    # ========================================================
    # TRAIN FASTER R-CNN
    # ========================================================

    if (
        "fasterrcnn_resnet50_fpn"
        in models
    ):

        set_seed(seed)

        trained_models[
            "fasterrcnn_resnet50_fpn"
        ] = train_faster_rcnn(
            config,
            output_root,
            device
        )

    # ========================================================
    # LOAD COMMON TEST SET
    # ========================================================

    test_items = load_test_items(
        cache_root  # TEST full scene letterboxed with transformed original labels
    )

    print(
        "\nTest images:",
        len(test_items)
    )

    results = []

    # ========================================================
    # TEST YOLOv5
    # ========================================================

    if "yolov5s" in trained_models:

        metrics = test_yolov5(
            trained_models[
                "yolov5s"
            ],
            test_items,
            config,
            device
        )

        results.append({
            "model":
                "yolov5s",
            **metrics
        })

    # ========================================================
    # TEST YOLOv8
    # ========================================================

    if "yolov8s" in trained_models:

        metrics = test_yolov8(
            trained_models[
                "yolov8s"
            ],
            test_items,
            config,
            device
        )

        results.append({
            "model":
                "yolov8s",
            **metrics
        })

    # ========================================================
    # TEST FASTER R-CNN
    # ========================================================

    if (
        "fasterrcnn_resnet50_fpn"
        in trained_models
    ):

        metrics = test_faster_rcnn(
            trained_models[
                "fasterrcnn_resnet50_fpn"
            ],
            test_items,
            config,
            device
        )

        results.append({
            "model":
                "fasterrcnn_resnet50_fpn",
            **metrics
        })

    # ========================================================
    # FINAL COMPARISON
    # ========================================================

    comparison = pd.DataFrame(
        results
    )

    comparison = comparison.sort_values(
        "map50_95",
        ascending=False
    ).reset_index(
        drop=True
    )

    comparison.to_csv(
        output_root
        / "baseline_comparison.csv",
        index=False
    )

    print(
        "\n"
        + "=" * 100
    )

    print(
        "FINAL DETECTION COMPARISON"
    )

    print(
        "=" * 100
    )

    display_df = (
        comparison.copy()
    )

    for column in [
        "map50",
        "map50_95",
        "precision",
        "recall",
        "f1"
    ]:

        if column in display_df:

            display_df[column] = (
                display_df[column]
                * 100
            ).round(2)

    print(
        display_df.to_string(
            index=False
        )
    )

    # ========================================================
    # BEST MODEL
    # ========================================================

    if len(comparison) > 0:

        best_row = (
            comparison.iloc[0]
        )

        best_model = (
            best_row["model"]
        )

        summary = (
            f"BEST MODEL: "
            f"{best_model}\n"
            f"mAP50-95: "
            f"{best_row['map50_95'] * 100:.2f}%\n"
            f"mAP50: "
            f"{best_row['map50'] * 100:.2f}%\n"
            f"Precision: "
            f"{best_row['precision'] * 100:.2f}%\n"
            f"Recall: "
            f"{best_row['recall'] * 100:.2f}%\n"
            f"F1: "
            f"{best_row['f1'] * 100:.2f}%\n"
        )

        print(
            "\n" + summary
        )

        with open(
            output_root
            / "best_model_summary.txt",
            "w",
            encoding="utf-8"
        ) as f:

            f.write(
                summary
            )

    create_val_comparison_plot(
        output_root
    )

    with open(
        output_root
        / "experiment_config.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            config,
            f,
            indent=2,
            ensure_ascii=False
        )

    print(
        "\nTraining completed."
    )

    print(
        "Results saved to:"
    )

    print(
        output_root
    )


if __name__ == "__main__":
    main()
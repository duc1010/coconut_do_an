import argparse
import csv
import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support
)

from torch.optim import Adam, AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau

from src.coconut_core.config import (
    Config,
    resolve_path
)

from src.coconut_cls.data.datamodule import (
    CoconutDataModule
)

from src.coconut_cls.models.factory import (
    build_model
)

from src.coconut_cls.training.engine import (
    TrainingEngine
)
from src.coconut_core.experiment_audit import (
    validate_classification, describe_model, environment_metadata, write_json,
)


# ============================================================
# RANDOM SEED
# ============================================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# SAVE CHECKPOINT
# ============================================================

def save_checkpoint(
    path,
    epoch,
    model,
    optimizer,
    scheduler,
    best_val_acc,
    best_epoch,
    no_improve_count,
    scaler_state=None,
    architecture="baseline",
):

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "best_val_acc": best_val_acc,
        "best_epoch": best_epoch,
        "no_improve_count": no_improve_count,
        "scaler_state_dict": scaler_state,
        "architecture": architecture,
    }

    torch.save(
        checkpoint,
        path
    )


# ============================================================
# SAVE METRICS CSV
# ============================================================

def append_metrics_csv(
    csv_path,
    row
):

    file_exists = csv_path.exists()

    with open(
        csv_path,
        "a",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.writer(f)

        if not file_exists:

            writer.writerow([
                "epoch",
                "train_loss",
                "train_accuracy",
                "train_macro_f1",
                "val_loss",
                "val_accuracy",
                "val_macro_f1",
                "learning_rate"
            ])

        writer.writerow(row)


# ============================================================
# TEST MODEL
# ============================================================

def test_model(
    model,
    loader,
    device,
    class_names
):

    model.eval()

    y_true = []
    y_pred = []

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(
                device
            )

            labels = labels.to(
                device
            )

            outputs = model(
                images
            )

            predictions = outputs.argmax(
                dim=1
            )

            y_true.extend(
                labels.cpu().numpy()
            )

            y_pred.extend(
                predictions.cpu().numpy()
            )

    y_true_np = np.array(
        y_true
    )

    y_pred_np = np.array(
        y_pred
    )

    accuracy = float(
        (
            y_true_np
            == y_pred_np
        ).mean()
    )

    labels_index = list(
        range(
            len(class_names)
        )
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=labels_index,
        target_names=class_names,
        digits=4,
        zero_division=0
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=labels_index
    )

    (
        macro_precision,
        macro_recall,
        macro_f1,
        _
    ) = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels_index,
        average="macro",
        zero_division=0
    )

    (
        _,
        _,
        weighted_f1,
        _
    ) = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels_index,
        average="weighted",
        zero_division=0
    )

    return {
        "accuracy": accuracy,
        "macro_precision": float(
            macro_precision
        ),
        "macro_recall": float(
            macro_recall
        ),
        "macro_f1": float(
            macro_f1
        ),
        "weighted_f1": float(
            weighted_f1
        ),
        "report": report,
        "confusion_matrix": cm
    }


# ============================================================
# SAVE CONFUSION MATRIX
# ============================================================

def save_confusion_matrix(
    cm,
    class_names,
    output_path
):

    fig, ax = plt.subplots(
        figsize=(7, 6)
    )

    image = ax.imshow(
        cm
    )

    fig.colorbar(
        image,
        ax=ax
    )

    ax.set_xticks(
        range(len(class_names))
    )

    ax.set_yticks(
        range(len(class_names))
    )

    ax.set_xticklabels(
        class_names,
        rotation=30,
        ha="right"
    )

    ax.set_yticklabels(
        class_names
    )

    ax.set_xlabel(
        "Predicted"
    )

    ax.set_ylabel(
        "True"
    )

    ax.set_title(
        "Confusion Matrix"
    )

    for i in range(
        cm.shape[0]
    ):

        for j in range(
            cm.shape[1]
        ):

            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center"
            )

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# SAVE FINAL BASELINE COMPARISON
# ============================================================

def save_comparison(
    benchmark_results,
    project_dir
):

    if not benchmark_results:
        return

    comparison_df = pd.DataFrame(
        benchmark_results
    )

    metric_columns = [
        "best_val_accuracy",
        "test_accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_f1"
    ]

    for column in metric_columns:

        comparison_df[column] = (
            comparison_df[column]
            * 100
        )

    # --------------------------------------------------------
    # CSV
    # --------------------------------------------------------

    comparison_df.to_csv(
        project_dir
        / "baseline_comparison.csv",
        index=False
    )

    print(
        "\n"
        + "=" * 100
    )

    print(
        "FINAL CLASSIFICATION COMPARISON"
    )

    print(
        "=" * 100
    )

    print(
        comparison_df
        .round(2)
        .to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # TABLE PNG
    # --------------------------------------------------------

    display_df = (
        comparison_df
        .copy()
        .round(2)
    )

    fig = plt.figure(
        figsize=(16, 4)
    )

    ax = fig.add_subplot(
        111
    )

    ax.axis(
        "off"
    )

    table = ax.table(
        cellText=display_df.values,
        colLabels=display_df.columns,
        cellLoc="center",
        loc="center"
    )

    table.auto_set_font_size(
        False
    )

    table.set_fontsize(
        9
    )

    table.scale(
        1,
        2
    )

    plt.title(
        "Coconut Classification Model Comparison",
        fontsize=16,
        pad=20
    )

    plt.tight_layout()

    plt.savefig(
        project_dir
        / "baseline_comparison_table.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # --------------------------------------------------------
    # TEST ACCURACY CHART
    # --------------------------------------------------------

    plt.figure(
        figsize=(8, 6)
    )

    bars = plt.bar(
        comparison_df["model"],
        comparison_df[
            "test_accuracy"
        ]
    )

    plt.title(
        "Test Accuracy Comparison"
    )

    plt.ylabel(
        "Accuracy (%)"
    )

    lower_limit = max(
        0,
        comparison_df[
            "test_accuracy"
        ].min() - 5
    )

    plt.ylim(
        lower_limit,
        100
    )

    for bar, value in zip(
        bars,
        comparison_df[
            "test_accuracy"
        ]
    ):

        plt.text(
            bar.get_x()
            + bar.get_width() / 2,
            value + 0.2,
            f"{value:.2f}%",
            ha="center"
        )

    plt.tight_layout()

    plt.savefig(
        project_dir
        / "test_accuracy_comparison.png",
        dpi=300
    )

    plt.close()

    # --------------------------------------------------------
    # MACRO F1 CHART
    # --------------------------------------------------------

    plt.figure(
        figsize=(8, 6)
    )

    bars = plt.bar(
        comparison_df["model"],
        comparison_df[
            "macro_f1"
        ]
    )

    plt.title(
        "Macro F1 Comparison"
    )

    plt.ylabel(
        "Macro F1 (%)"
    )

    lower_limit = max(
        0,
        comparison_df[
            "macro_f1"
        ].min() - 5
    )

    plt.ylim(
        lower_limit,
        100
    )

    for bar, value in zip(
        bars,
        comparison_df[
            "macro_f1"
        ]
    ):

        plt.text(
            bar.get_x()
            + bar.get_width() / 2,
            value + 0.2,
            f"{value:.2f}%",
            ha="center"
        )

    plt.tight_layout()

    plt.savefig(
        project_dir
        / "macro_f1_comparison.png",
        dpi=300
    )

    plt.close()

    # --------------------------------------------------------
    # BEST MODEL: choose by VALIDATION ONLY; test is held-out evidence.
    # --------------------------------------------------------

    best_index = (
        comparison_df[
            "best_val_accuracy"
        ].idxmax()
    )

    best_row = comparison_df.loc[
        best_index
    ]

    summary_path = (
        project_dir
        / "best_model_summary.txt"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(
            f"Best Model: "
            f"{best_row['model']}\n"
        )

        f.write(
            f"Best Epoch: "
            f"{int(best_row['best_epoch'])}\n"
        )

        f.write(
            f"Best Val Accuracy: "
            f"{best_row['best_val_accuracy']:.2f}%\n"
        )

        f.write(
            f"Test Accuracy: "
            f"{best_row['test_accuracy']:.2f}%\n"
        )

        f.write(
            f"Macro Precision: "
            f"{best_row['macro_precision']:.2f}%\n"
        )

        f.write(
            f"Macro Recall: "
            f"{best_row['macro_recall']:.2f}%\n"
        )

        f.write(
            f"Macro F1: "
            f"{best_row['macro_f1']:.2f}%\n"
        )

        f.write(
            f"Weighted F1: "
            f"{best_row['weighted_f1']:.2f}%\n"
        )

    print(
        "\nBEST MODEL:"
    )

    print(
        best_row["model"]
    )

    print(
        f"Test Accuracy: "
        f"{best_row['test_accuracy']:.2f}%"
    )

    print(
        f"Macro F1: "
        f"{best_row['macro_f1']:.2f}%"
    )


# ============================================================
# MAIN
# ============================================================

def verify_native_classification_sizes(data_root, expected_size=(1080, 1080)):
    """Read image headers only; never resize or write dataset files.

    Native-size batching requires all classification crops to share one shape.
    """
    from collections import Counter
    from PIL import Image

    data_root = Path(data_root)
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    sizes = Counter()
    examples = {}
    for split in ("train", "val", "test"):
        for class_dir in sorted((data_root / split).iterdir()):
            if not class_dir.is_dir():
                continue
            for image_path in class_dir.iterdir():
                if not image_path.is_file() or image_path.suffix.lower() not in extensions:
                    continue
                with Image.open(image_path) as im:
                    size = im.size
                sizes[size] += 1
                examples.setdefault(size, str(image_path))
    if not sizes:
        raise ValueError(f"Classification dataset contains no images: {data_root}")
    if len(sizes) != 1:
        breakdown = "; ".join(
            f"{size}: {count} (e.g. {examples[size]})"
            for size, count in sizes.most_common(8)
        )
        raise ValueError(
            "Classification native-size batches require uniform crop shapes; "
            f"found {len(sizes)} shapes. {breakdown}. Source data unchanged."
        )
    only_size, count = next(iter(sizes.items()))
    if tuple(only_size) != tuple(expected_size):
        raise ValueError(
            f"Expected Classification V2 native images {tuple(expected_size)}, "
            f"found {only_size}. No files have been changed."
        )
    print(f"NATIVE INPUT: {count} images, size={only_size}; no Resize transform")
    return only_size


def main():

    parser = argparse.ArgumentParser(
        description=
        "Coconut classification training"
    )

    parser.add_argument(
        "--config",
        type=str,
        required=True
    )
    parser.add_argument("--preflight", action="store_true",
                        help="Read-only dataset and architecture config check")

    args = parser.parse_args()

    # ========================================================
    # LOAD CONFIG
    # ========================================================

    config = Config(
        args.config
    )
    architecture_cfg = config.get("architecture", {})
    architecture = architecture_cfg.get("variant", "baseline")
    if architecture not in ("baseline", "proposed"):
        raise ValueError("architecture.variant must be baseline or proposed")
    data_report = validate_classification(resolve_path(config.get("data", {})["root"]))
    print("CLASSIFICATION DATASET VERIFIED (READ-ONLY):", data_report)
    if config.get("data", {}).get("image_size") is None:
        verify_native_classification_sizes(
            resolve_path(config.get("data", {})["root"]),
            expected_size=tuple(config.get("data", {})["expected_native_size"]),
        )
    if args.preflight:
        print("PRE-FLIGHT PASS. No model downloaded or trained.")
        return
    if int(config.get("training", {}).get("epochs", 0)) != 100:
        raise ValueError("New six-model experiment must train exactly 100 epochs")

    seed = config.get(
        "seed",
        42
    )

    set_seed(
        seed
    )

    project_cfg = config.get(
        "project",
        {}
    )

    data_cfg = config.get(
        "data",
        {}
    )

    training_cfg = config.get(
        "training",
        {}
    )

    scheduler_cfg = config.get(
        "scheduler",
        {}
    )

    early_cfg = config.get(
        "early_stopping",
        {}
    )

    checkpoint_cfg = config.get(
        "checkpoint",
        {}
    )

    model_names = config.get(
        "models",
        []
    )

    if not model_names:

        raise ValueError(
            "No models found in config."
        )

    # ========================================================
    # PROJECT OUTPUT
    # ========================================================

    project_name = project_cfg.get(
        "name",
        "classification_experiment"
    )

    output_root = resolve_path(
        project_cfg.get(
            "output_dir",
            "runs/classification"
        )
    )

    project_dir = (
        output_root
        / project_name
    )

    if project_dir.exists() and any(project_dir.iterdir()) and not checkpoint_cfg.get("resume", False):
        raise FileExistsError(f"Experiment directory already contains results: {project_dir}. Change project.name")
    project_dir.mkdir(parents=True, exist_ok=True)
    if not checkpoint_cfg.get("resume", False):
        write_json(project_dir / "run_metadata.json", environment_metadata(config.data, data_report))

    # ========================================================
    # DEVICE
    # ========================================================

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        "Device:",
        device
    )

    if torch.cuda.is_available():

        print(
            "GPU:",
            torch.cuda.get_device_name(
                0
            )
        )

    # ========================================================
    # DATA
    # ========================================================

    data_root = resolve_path(
        data_cfg["root"]
    )

    image_size = data_cfg.get("image_size")  # null = no resize in DataModule

    batch_size = data_cfg.get(
        "batch_size",
        8
    )

    num_workers = data_cfg.get(
        "num_workers",
        0
    )

    print(
        "\nDataset:",
        data_root
    )

    print(
        "Tensor input policy:",
        "native / no resize" if image_size is None else f"resize to {image_size}"
    )

    print(
        "Batch size:",
        batch_size
    )

    data_module = CoconutDataModule(
        data_dir=data_root,
        image_size=image_size,
        batch_size=batch_size,
        num_workers=num_workers
    )

    train_loader = (
        data_module.train_loader()
    )

    val_loader = (
        data_module.val_loader()
    )

    test_loader = (
        data_module.test_loader()
    )

    class_names = (
        data_module.class_names
    )

    num_classes = len(
        class_names
    )

    class_weights = (
        data_module.get_class_weights()
    )

    class_weights_tensor = torch.tensor(
        class_weights,
        dtype=torch.float32,
        device=device
    )

    print(
        "\nClasses:",
        class_names
    )

    print(
        "Class weights:",
        class_weights
    )

    # ========================================================
    # TRAINING CONFIG
    # ========================================================

    epochs = training_cfg.get(
        "epochs",
        30
    )

    learning_rate = training_cfg.get(
        "learning_rate",
        1e-4
    )

    weight_decay = training_cfg.get(
        "weight_decay",
        0.0
    )

    optimizer_name = training_cfg.get(
        "optimizer",
        "adamw"
    ).lower()

    label_smoothing = training_cfg.get(
        "label_smoothing",
        0.0
    )

    dropout = training_cfg.get(
        "dropout",
        0.0
    )

    gradient_accumulation = (
        training_cfg.get(
            "gradient_accumulation",
            1
        )
    )

    early_patience = early_cfg.get(
        "patience",
        10
    )

    min_delta = early_cfg.get(
        "min_delta",
        0.0
    )

    save_every = checkpoint_cfg.get(
        "save_every",
        5
    )

    # ========================================================
    # FINAL RESULTS
    # ========================================================

    benchmark_results = []

    # ========================================================
    # LOOP THROUGH MODELS
    # ========================================================

    for model_name in model_names:

        print(
            "\n"
            + "=" * 70
        )

        print(
            f"TRAINING MODEL: "
            f"{model_name}"
        )

        print(
            "=" * 70
        )

        # ----------------------------------------------------
        # OUTPUT DIR
        # ----------------------------------------------------

        model_dir = (
            project_dir
            / model_name
        )

        checkpoint_dir = (
            model_dir
            / "checkpoints"
        )

        checkpoint_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        csv_path = (
            model_dir
            / "metrics.csv"
        )

        best_model_path = (
            model_dir
            / "best_model.pth"
        )

        last_checkpoint_path = (
            checkpoint_dir
            / "last_checkpoint.pth"
        )

        # Fresh experiment must never overwrite a previous completed run.
        # Resume retains metrics.csv and optimizer/scheduler states.
        resume_requested = bool(checkpoint_cfg.get("resume", False))
        resume = resume_requested and last_checkpoint_path.exists()
        if csv_path.exists() and not resume:
            raise FileExistsError(
                f"Metrics exist but no matching resumable checkpoint: {csv_path}; "
                "inspect output or choose a NEW project.name")
        # If this model was never started, a multi-model resume can start it fresh.
        if resume_requested and not resume:
            print(f"No checkpoint yet for {model_name}: start a fresh 100-epoch run")

        # ----------------------------------------------------
        # SAVE CLASS ORDER
        # ----------------------------------------------------

        with open(
            model_dir
            / "classes.json",
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                class_names,
                f,
                ensure_ascii=False,
                indent=2
            )

        # ----------------------------------------------------
        # CREATE MODEL
        # ----------------------------------------------------

        model = build_model(
            model_name=model_name,
            num_classes=num_classes,
            pretrained=(not resume),
            dropout=dropout,
            attention=architecture,
        )

        # Exact layer tree and trainable parameter counts for methodology report.
        describe_model(model, model_dir, {
            "model": model_name,
            "architecture_variant": architecture,
            "attention": ("ECA after features[18]" if model_name == "mobilenet_v2" else
                          "CBAM after layer3" if model_name == "resnet50" else
                          "ECA after layer3") if architecture == "proposed" else "none",
            "class_names": class_names,
            "existing_train_transform": str(data_module.train_dataset.transform),
            "existing_val_transform": str(data_module.val_dataset.transform),
            "model_input_size": "native/no_resize" if image_size is None else image_size,
            "note": "No source images are rewritten or resized on disk.",
        })
        model = model.to(device)

        # ----------------------------------------------------
        # LOSS
        # ----------------------------------------------------

        criterion = nn.CrossEntropyLoss(
            weight=class_weights_tensor,
            label_smoothing=label_smoothing
        )

        # ----------------------------------------------------
        # OPTIMIZER
        # ----------------------------------------------------

        if optimizer_name == "adam":

            optimizer = Adam(
                model.parameters(),
                lr=learning_rate,
                weight_decay=weight_decay
            )

        elif optimizer_name == "adamw":

            optimizer = AdamW(
                model.parameters(),
                lr=learning_rate,
                weight_decay=weight_decay
            )

        else:

            raise ValueError(
                f"Unsupported optimizer: "
                f"{optimizer_name}"
            )

        # ----------------------------------------------------
        # LR SCHEDULER
        # ----------------------------------------------------

        scheduler = ReduceLROnPlateau(
            optimizer,
            mode=scheduler_cfg.get(
                "mode",
                "max"
            ),
            factor=scheduler_cfg.get(
                "factor",
                0.5
            ),
            patience=scheduler_cfg.get(
                "patience",
                2
            ),
            min_lr=scheduler_cfg.get(
                "min_lr",
                1e-6
            )
        )

        # ----------------------------------------------------
        # TRAINING ENGINE
        # ----------------------------------------------------

        engine = TrainingEngine(
            model=model,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            gradient_accumulation=
                gradient_accumulation
        )

        # ----------------------------------------------------
        # EARLY STOPPING STATE
        # ----------------------------------------------------

        best_val_acc = -1.0
        best_epoch = 0
        no_improve_count = 0
        start_epoch = 1
        if resume:
            ck = torch.load(last_checkpoint_path, map_location=device, weights_only=False)
            if ck.get("architecture") != architecture:
                raise ValueError("Checkpoint architecture does not match configuration")
            model.load_state_dict(ck["model_state_dict"])
            optimizer.load_state_dict(ck["optimizer_state_dict"])
            scheduler.load_state_dict(ck["scheduler_state_dict"])
            if ck.get("scaler_state_dict"):
                engine.scaler.load_state_dict(ck["scaler_state_dict"])
            best_val_acc = float(ck["best_val_acc"])
            best_epoch = int(ck["best_epoch"])
            no_improve_count = int(ck["no_improve_count"])
            start_epoch = int(ck["epoch"]) + 1
            print(f"RESUME: {model_name} from epoch {start_epoch}")

        # ====================================================
        # TRAIN EPOCHS
        # ====================================================

        for epoch in range(
            start_epoch,
            epochs + 1
        ):

            print(
                f"\nEpoch "
                f"{epoch}/{epochs}"
            )

            # ---------------- TRAIN ----------------

            train_metrics = (
                engine.train_epoch(
                    train_loader
                )
            )

            # ---------------- VALIDATION ----------------

            val_metrics = (
                engine.evaluate_epoch(
                    val_loader
                )
            )

            current_lr = (
                optimizer
                .param_groups[0]["lr"]
            )

            scheduler.step(
                val_metrics[
                    "accuracy"
                ]
            )

            print(
                "Train:",
                train_metrics
            )

            print(
                "Val  :",
                val_metrics
            )

            print(
                f"LR   : "
                f"{current_lr:.8f}"
            )

            # ---------------- CSV ----------------

            append_metrics_csv(
                csv_path,
                [
                    epoch,

                    train_metrics[
                        "loss"
                    ],

                    train_metrics[
                        "accuracy"
                    ],

                    train_metrics[
                        "macro_f1"
                    ],

                    val_metrics[
                        "loss"
                    ],

                    val_metrics[
                        "accuracy"
                    ],

                    val_metrics[
                        "macro_f1"
                    ],

                    current_lr
                ]
            )

            # ---------------- BEST MODEL ----------------

            if (
                val_metrics[
                    "accuracy"
                ]
                >
                best_val_acc
                + min_delta
            ):

                best_val_acc = (
                    val_metrics[
                        "accuracy"
                    ]
                )

                best_epoch = epoch

                no_improve_count = 0

                torch.save(
                    model.state_dict(),
                    best_model_path
                )

                print(
                    "BEST MODEL SAVED "
                    f"(Val Acc = "
                    f"{best_val_acc:.4f})"
                )

            else:

                no_improve_count += 1

                print(
                    "No improvement: "
                    f"{no_improve_count}"
                    f"/{early_patience}"
                )

            # ---------------- LAST CHECKPOINT ----------------

            save_checkpoint(
                last_checkpoint_path,
                epoch,
                model,
                optimizer,
                scheduler,
                best_val_acc,
                best_epoch,
                no_improve_count,
                scaler_state=engine.scaler.state_dict(),
                architecture=architecture,
            )

            # ---------------- PERIODIC CHECKPOINT ----------------

            if (
                epoch
                % save_every
                == 0
            ):

                checkpoint_path = (
                    checkpoint_dir
                    / f"epoch_{epoch:02d}.pth"
                )

                save_checkpoint(
                    checkpoint_path,
                    epoch,
                    model,
                    optimizer,
                    scheduler,
                    best_val_acc,
                    best_epoch,
                    no_improve_count,
                    scaler_state=engine.scaler.state_dict(),
                    architecture=architecture,
                )

                print(
                    "Checkpoint saved: "
                    f"{checkpoint_path.name}"
                )

            # ---------------- EARLY STOPPING ----------------

            if (
                early_cfg.get("enabled", True)
                and no_improve_count >= early_patience
            ):

                print(
                    "\nEarly stopping triggered."
                )

                break

        # ====================================================
        # LOAD BEST MODEL
        # ====================================================

        print(
            "\nBest epoch:",
            best_epoch
        )

        print(
            "Best Val Accuracy:",
            best_val_acc
        )

        model.load_state_dict(
            torch.load(
                best_model_path,
                map_location=device,
                weights_only=True
            )
        )

        # ====================================================
        # TEST
        # ====================================================

        results = test_model(
            model=model,
            loader=test_loader,
            device=device,
            class_names=class_names
        )

        print(
            "\n"
            + "=" * 70
        )

        print(
            "TEST RESULT"
        )

        print(
            "=" * 70
        )

        print(
            f"Test Accuracy: "
            f"{results['accuracy']:.4f}"
        )

        print(
            f"Macro F1: "
            f"{results['macro_f1']:.4f}"
        )

        print(
            "\nClassification Report:"
        )

        print(
            results[
                "report"
            ]
        )

        print(
            "\nConfusion Matrix:"
        )

        print(
            results[
                "confusion_matrix"
            ]
        )

        # ====================================================
        # SAVE TEST REPORT
        # ====================================================

        report_path = (
            model_dir
            / "test_report.txt"
        )

        with open(
            report_path,
            "w",
            encoding="utf-8"
        ) as f:

            f.write(
                f"Model: "
                f"{model_name}\n"
            )

            f.write(
                f"Image Size: "
                f"{image_size if image_size is not None else 'native/no_resize'}\n"
            )

            f.write(
                f"Best Epoch: "
                f"{best_epoch}\n"
            )

            f.write(
                f"Best Val Accuracy: "
                f"{best_val_acc:.4f}\n"
            )

            f.write(
                f"Test Accuracy: "
                f"{results['accuracy']:.4f}\n"
            )

            f.write(
                f"Macro Precision: "
                f"{results['macro_precision']:.4f}\n"
            )

            f.write(
                f"Macro Recall: "
                f"{results['macro_recall']:.4f}\n"
            )

            f.write(
                f"Macro F1: "
                f"{results['macro_f1']:.4f}\n"
            )

            f.write(
                f"Weighted F1: "
                f"{results['weighted_f1']:.4f}\n\n"
            )

            f.write(
                "Classification Report:\n"
            )

            f.write(
                results["report"]
            )

            f.write(
                "\n\nConfusion Matrix:\n"
            )

            f.write(
                str(
                    results[
                        "confusion_matrix"
                    ]
                )
            )

        # ====================================================
        # SAVE CONFUSION MATRIX PNG
        # ====================================================

        save_confusion_matrix(
            results[
                "confusion_matrix"
            ],
            class_names,
            model_dir
            / "confusion_matrix.png"
        )

        # ====================================================
        # BENCHMARK RESULT
        # ====================================================

        benchmark_results.append({
            "model":
                model_name,

            "image_size":
                image_size,

            "best_epoch":
                best_epoch,

            "best_val_accuracy":
                best_val_acc,

            "test_accuracy":
                results[
                    "accuracy"
                ],

            "macro_precision":
                results[
                    "macro_precision"
                ],

            "macro_recall":
                results[
                    "macro_recall"
                ],

            "macro_f1":
                results[
                    "macro_f1"
                ],

            "weighted_f1":
                results[
                    "weighted_f1"
                ]
        })

        # ----------------------------------------------------
        # RELEASE GPU MEMORY
        # ----------------------------------------------------

        del model

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ========================================================
    # MODEL COMPARISON
    # ========================================================

    save_comparison(
        benchmark_results,
        project_dir
    )

    print(
        "\nTraining completed."
    )

    print(
        "Results saved to:"
    )

    print(
        project_dir
    )


if __name__ == "__main__":
    main()
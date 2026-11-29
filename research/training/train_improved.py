"""30-epoch warm-start pilot. Run from repo root: python train_improved.py.
Only the original V2/V4 train and val splits are used for model selection.
No original dataset, baseline weights or baseline source files are overwritten.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

import torch
from torch import nn
from src.coconut_core.baseline_config import ROOT, CLASSES, load_config
from src.coconut_core.baseline_runtime import seed_all, save_checkpoint
from src.coconut_core.baseline_experiment import preflight
from src.coconut_core.experiment_audit import (
    describe_model, detector_data_yaml, environment_metadata, write_json,
)
from src.coconut_core.training_state import EpochState, train_epoch
from src.coconut_core.reporting import plot_history
from src.coconut_core.benchmark import benchmark_batches

OUT = ROOT / "runs/improved_v2_v4_30"
BASE_WEIGHTS = {
    "yolov8s": "runs/baseline_v1_768/yolov8s/fit/weights/best.pt",
    "resnet101": "runs/baseline_v1_768_cls_v2_fresh/resnet101/best.pth",
}


def config(name):
    path = ("v1_768.yaml" if name == "yolov8s"
            else "v1_768_cls_v2_resnet101_b8.yaml")
    c = load_config(ROOT / "configs/baseline" / path)
    c.update(epochs=30, output_root="runs/improved_v2_v4_30",
             evaluate_test=False, workers=4)
    c["amp"] = True
    c["warm_start"] = BASE_WEIGHTS[name]
    if name == "yolov8s":
        c["yolov8_options"].update(
            lr0=0.0002, lrf=0.1, warmup_epochs=1.0,
            mosaic=0.5, close_mosaic=5, scale=0.25,
        )
    else:
        c["lr"][name] = 1e-5
        c["batch"][name] = 8
        c["classification_online_augmentation"] = True
        c["class_weights"] = [1.0, 1.0, 1.5]
        c["label_smoothing"] = 0.05
        c["dropout"] = 0.2
        c["freeze_through"] = "layer2"
    return c


def file_sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def prepare(name, c, out):
    source = ROOT / c["warm_start"]
    if not source.is_file():
        raise FileNotFoundError(source)
    c["warm_start_sha256"] = file_sha(source)
    audit = preflight(c, name)
    expected = (
        [1326, 235, 224] if name == "yolov8s"
        else [[513, 5387, 3132], [56, 1294, 337], [49, 1320, 333]]
    )
    if name == "yolov8s":
        actual = [audit["det"]["splits"][s]["images"] for s in ("train","val","test")]
        boxes = [audit["det"]["splits"][s]["boxes"] for s in ("train","val","test")]
        if boxes != [11655, 1816, 1748]:
            raise ValueError("Detection box counts differ from baseline V4")
    else:
        actual = [[audit["cls"]["splits"][s][k] for k in CLASSES]
                  for s in ("train","val","test")]
    if actual != expected:
        raise ValueError("Dataset counts differ from the original baseline")
    if out.exists():
        saved = json.loads((out / "resume_config.json").read_text(encoding="utf-8"))
        if saved != c:
            raise ValueError("Pilot configuration or source checkpoint changed")
        saved_audit = json.loads((out / "dataset_preflight.json").read_text(encoding="utf-8"))
        if saved_audit != audit:
            raise ValueError("Dataset preflight changed")
    else:
        out.mkdir(parents=True)
        write_json(out / "resume_config.json", c)
        write_json(out / "dataset_preflight.json", audit)
        write_json(out / "run_metadata.json", environment_metadata(c, audit))
    return source


class DropoutLinear(nn.Linear):
    """Same fc.weight/fc.bias keys as baseline; dropout only during training."""
    def __init__(self, original, p):
        super().__init__(original.in_features, original.out_features,
                         bias=original.bias is not None)
        self.p = p
        self.load_state_dict(original.state_dict())

    def forward(self, x):
        return super().forward(nn.functional.dropout(x, self.p, self.training))


def run_cls(c, out, source, device):
    from src.coconut_cls.models.factory import classifier
    from src.coconut_cls.data.datamodule import build_loaders
    from src.coconut_cls.evaluation.metrics import report_cls
    from src.coconut_cls.evaluation.plots import plot_confusion

    resume = (out / "last.pth").is_file()
    model = classifier("resnet101", pretrained=False)
    if not resume:
        init = torch.load(source, map_location="cpu", weights_only=True)
        if init["model_name"] != "resnet101":
            raise ValueError("Wrong initial checkpoint")
        model.load_state_dict(init["model_state"], strict=True)
        print("Warm-start from baseline epoch", init["epoch"], flush=True)
        del init
    model.fc = DropoutLinear(model.fc, c["dropout"])
    frozen = (model.conv1, model.bn1, model.layer1, model.layer2)
    for module in frozen:
        module.requires_grad_(False)
        module.eval()

    def frozen_eval(_model, _args):
        # train_epoch calls model.train(); keep frozen BN statistics fixed.
        for module in frozen:
            module.eval()

    model.register_forward_pre_hook(frozen_eval)
    model = model.to(device)
    describe_model(model, out, {"input_size": c["size"], "classes": CLASSES,
                                "frozen_through": c["freeze_through"]})
    loaders = build_loaders("resnet101", c, device)
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=c["lr"]["resnet101"])
    scaler = torch.amp.GradScaler("cuda", enabled=True, init_scale=128.0)
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(c["class_weights"], device=device),
        label_smoothing=c["label_smoothing"])
    state = EpochState(model, optimizer, scaler, c, out, "resnet101", resume, device)

    def loss_fn(m, batch, d):
        x, y = batch
        x, y = x.to(d, non_blocking=True), y.to(d, non_blocking=True)
        return criterion(m(x), y), len(y)

    checkpoints = out / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    # Recover a missing milestone if interrupted after the full last checkpoint.
    def milestone(ep):
        save_checkpoint(checkpoints / f"epoch_{ep:03d}.pth", {
            "model_name": "resnet101", "epoch": ep,
            "model_state": model.state_dict(), "classes": list(CLASSES),
            "config": c, "weights_only_snapshot": True,
        })
    if resume and (state.start - 1) % 5 == 0:
        ep = state.start - 1
        if ep > 0 and not (checkpoints / f"epoch_{ep:03d}.pth").exists():
            milestone(ep)
    for ep in range(state.start, c["epochs"] + 1):
        start = time.perf_counter()
        loss = train_epoch(model, loaders["train"], optimizer, scaler, device,
                           c["amp"], c["accumulate"], loss_fn)
        v = report_cls(model, loaders["val"], device)
        row = {"epoch": ep, "train_loss": loss, "val_loss": v["loss"],
               "val_accuracy": v["accuracy"], "val_macro_f1": v["macro_f1"]}
        state.finish(ep, row, v["macro_f1"], time.perf_counter() - start)
        if ep % 5 == 0:
            milestone(ep)
        print(row, flush=True)

    best = torch.load(out / "best.pth", map_location="cpu", weights_only=True)
    model.load_state_dict(best["model_state"], strict=True)
    val = report_cls(model, loaders["val"], device)
    write_json(out / "val_metrics.json", val)
    plot_confusion(val, out / "plots/val_confusion.png")
    model.eval()
    write_json(out / "benchmark.json", benchmark_batches(
        lambda x: model(x), torch.zeros(1, 3, c["size"], c["size"], device=device), device))
    write_json(out / "timing.json", {"train_val_epoch_seconds": state.elapsed,
                                    "best_epoch": best["epoch"]})
    plot_history(out / "history.csv", out / "plots")


def run_det(c, out, source, device):
    from ultralytics import YOLO
    from src.coconut_det.data.cache import prepare_cache
    from src.coconut_det.evaluation.metrics import evaluate_det
    from src.coconut_det.evaluation.predictions import yolo_pairs

    cache = prepare_cache(ROOT / c["detection_root"], OUT / "_letterbox768", c["size"])
    data = detector_data_yaml(cache, out)
    last = out / "fit/weights/last.pt"
    best = out / "fit/weights/best.pt"
    results = out / "fit/results.csv"
    finished = False
    if results.is_file():
        with results.open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        finished = len(rows) >= c["epochs"] and best.is_file()
    start = time.perf_counter()
    if not finished:
        if last.is_file():
            YOLO(str(last)).train(resume=True)
        else:
            if results.exists():
                raise RuntimeError("Incomplete YOLO run without last.pt; inspect before retry")
            YOLO(str(source)).train(
                data=str(data), imgsz=c["size"], epochs=c["epochs"],
                batch=c["batch"]["yolov8s"], device=0, workers=c["workers"],
                seed=c["seed"], patience=c["epochs"] + 1,
                project=str(out), name="fit", exist_ok=True, save_period=5,
                rect=False, multi_scale=False, amp=c["amp"],
                max_det=c["max_detections"], **c["yolov8_options"])
    train_seconds = time.perf_counter() - start
    model = YOLO(str(best))
    describe_model(model.model, out, {"input_size": c["size"]})
    raw = model.model.to(device).float().eval()
    write_json(out / "benchmark.json", benchmark_batches(
        raw, torch.zeros(1, 3, c["size"], c["size"], device=device), device))
    write_json(out / "val_metrics.json", evaluate_det(
        yolo_pairs(model, cache, c, device, 8, "val"), c))
    shutil.copy2(results, out / "history.csv")
    plot_history(out / "history.csv", out / "plots")
    if not finished:
        write_json(out / "timing.json", {"last_training_invocation_wall_seconds": train_seconds})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["both", "yolov8s", "resnet101"], default="both")
    parser.add_argument("--preflight", action="store_true", help="Check paths and counts only")
    args = parser.parse_args()
    os.environ.setdefault("COCONUT_TRAIN_WORKERS", "4")
    os.environ.setdefault("COCONUT_EVAL_WORKERS", "2")
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda")
    names = list(BASE_WEIGHTS) if args.model == "both" else [args.model]
    # Verify all inputs before spending GPU time.
    for name in names:
        if not (ROOT / BASE_WEIGHTS[name]).is_file():
            raise FileNotFoundError(ROOT / BASE_WEIGHTS[name])
        if args.preflight:
            preflight(config(name), name)
    if args.preflight:
        print("PILOT PREFLIGHT PASSED")
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for training")
    for name in names:
        out = OUT / name
        if (out / "completed.json").exists():
            print("SKIP completed:", name, flush=True)
            continue
        seed_all(42)
        c = config(name)
        source = prepare(name, c, out)
        print("START PILOT:", name, flush=True)
        if name == "yolov8s":
            run_det(c, out, source, device)
        else:
            run_cls(c, out, source, device)
        write_json(out / "completed.json", {"model": name, "epochs": 30,
                                          "warm_start": c["warm_start"]})
        torch.cuda.empty_cache()
    from src.coconut_core.comparison import summarize
    summarize(OUT)


if __name__ == "__main__":
    main()

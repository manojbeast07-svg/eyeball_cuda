"""Train the final DR-grading model with a recipe chosen by cross-validation.

The recipe (architecture, input size, schedule, augmentation, ...) is read from a cross-validation
result written by ``scripts.crossval``. The model is then trained on the whole official IDRiD
training set (train + val, 413 images) and the final-epoch weights are saved — no epoch is picked
by looking at held-out data, so the cross-validation estimate stays honest. The test split is not
touched here; ``scripts.evaluate`` measures it afterwards.

Run from ``backend/``:  python -m scripts.train --recipe ddr-s1024-ema
A recipe with ``init`` (e.g. DDR-pretrained weights) records that dataset, its licence and citation in the checkpoint.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import config  # noqa: E402  (sets cache directories before torchvision loads)
from app.model import count_parameters  # noqa: E402
from scripts.training import Recipe, fit, load_cached, test_duplicates  # noqa: E402

MODEL_VERSION = "3.0.0"
ARCH_NAMES = {
    "efficientnet_b0": "EfficientNet-B0",
    "efficientnet_b1": "EfficientNet-B1",
    "efficientnet_b2": "EfficientNet-B2",
    "efficientnet_b3": "EfficientNet-B3",
}


def cv_curve(histories: list[list[dict]]) -> list[dict]:
    """Mean held-out-fold metrics per monitored epoch, across folds."""
    epochs = sorted({row["epoch"] for h in histories for row in h if "val_accuracy" in row})
    curve = []
    for epoch in epochs:
        rows = [row for h in histories for row in h if row["epoch"] == epoch and "val_accuracy" in row]
        curve.append(
            {
                "epoch": epoch,
                "val_loss": round(float(np.mean([r["val_loss"] for r in rows])), 4),
                "val_accuracy": round(float(np.mean([r["val_accuracy"] for r in rows])), 4),
                "val_qwk": round(float(np.mean([r["val_qwk"] for r in rows])), 4),
                "val_macro_f1": round(float(np.mean([r["val_macro_f1"] for r in rows])), 4),
            }
        )
    return curve


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--recipe", required=True, help="name of a cross-validation result in data/results/crossval/")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=config.CHECKPOINT_PATH)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("Training requires a CUDA GPU.")
    torch.backends.cudnn.benchmark = True

    cv = json.loads((config.CROSSVAL_DIR / f"{args.recipe}.json").read_text())
    fields = {k: v for k, v in cv["recipe"].items() if k in Recipe.__dataclass_fields__}
    recipe = Recipe(**fields)
    if recipe.tta:
        raise SystemExit("The app serves single-pass predictions; choose a recipe with tta=false.")
    index = json.loads(config.DATASET_INDEX.read_text())
    data = load_cached("pool", recipe.size)
    # Leave out training images that are byte-identical copies of test images, so the test split stays unseen.
    excluded = test_duplicates()
    keep = torch.tensor([f not in {e["file"] for e in excluded} for f in data["files"]])
    images, labels = data["images"][keep].cuda(), data["labels"][keep].cuda()
    counts = torch.bincount(labels, minlength=len(config.CLASS_NAMES)).tolist()
    print(f"recipe {args.recipe}: {recipe.describe()}")
    print(f"excluded (copies of test images): {excluded}")
    print(f"training on {len(labels)} images (official training set), class counts {counts}")

    start = time.time()
    model, history = fit(recipe, images, labels, seed=args.seed)
    elapsed = time.time() - start

    arch_name = ARCH_NAMES.get(recipe.arch, recipe.arch)
    pretraining = None
    if recipe.init:  # e.g. DDR-pretrained weights: its licence travels with the model
        init_meta = torch.load(recipe.init, map_location="cpu", weights_only=False).get("meta", {})
        pretraining = {
            "checkpoint": Path(recipe.init).name,
            "dataset": init_meta.get("dataset"),
            "license": init_meta.get("dataset_license"),
            "citation": init_meta.get("dataset_citation"),
            "images": init_meta.get("train_images"),
            "input_size": (init_meta.get("recipe") or {}).get("size"),
        }
    o = cv["oof"]
    meta = {
        "name": f"RetinaVision {arch_name}",
        "version": MODEL_VERSION,
        "arch": recipe.arch,
        "num_parameters": count_parameters(model),
        "class_names": config.CLASS_NAMES,
        "input_size": recipe.size,
        "mean": list(config.IMAGENET_MEAN),
        "std": list(config.IMAGENET_STD),
        "fov_threshold": config.FOV_THRESHOLD,
        "fov_min_fraction": config.FOV_MIN_FRACTION,
        "dropout": recipe.dropout,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "training_seconds": round(elapsed, 1),
        "gpu": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "dataset": index["dataset"],
        "dataset_license": index["license"],
        "split_method": (
            f"Official IDRiD train/test split. The recipe was chosen by {cv['folds']}-fold stratified cross-validation "
            f"on the {cv['n']} training images; the final model is trained on all of them"
            + (f" except {len(excluded)} byte-identical cop{'y' if len(excluded) == 1 else 'ies'} of test images." if excluded else ".")
        ),
        "split_counts": {"train": len(labels), "test": index["splits"]["test"]["count"]},
        "train_images": len(labels),
        "excluded_from_training": excluded,
        "best_epoch": None,
        "selection_metric": f"{cv['folds']}-fold cross-validation of the training recipe (final-epoch weights)",
        "val_metrics": None,
        "pretraining": pretraining,
        "crossval": {
            "name": cv["name"],
            "folds": cv["folds"],
            "n": cv["n"],
            "accuracy": o["accuracy"],
            "balanced_accuracy": o["balanced_accuracy"],
            "macro_f1": o["macro_f1"],
            "quadratic_weighted_kappa": o["quadratic_weighted_kappa"],
            "referable_dr": o["referable_dr"],
            "per_class_recall": o["per_class_recall"],
            "fold_accuracy_mean": cv["fold_accuracy_mean"],
            "fold_accuracy_std": cv["fold_accuracy_std"],
            "curve": cv_curve(cv["histories"]),
        },
        "history": history,
        "train_config": {
            "pretrained": "ImageNet-1k (torchvision IMAGENET1K_V1)"
            + (f", then {pretraining['dataset']} ({pretraining['images']} images, {pretraining['license']})" if pretraining else ""),
            "input_size": recipe.size,
            "epochs": recipe.epochs,
            "batch_size": recipe.batch_size,
            "optimizer": "AdamW",
            "lr": recipe.lr,
            "weight_decay": recipe.weight_decay,
            "schedule": f"linear warmup ({recipe.warmup_epochs} epochs) + cosine decay",
            "loss": f"cross-entropy, {recipe.class_weights} class weights, label smoothing {recipe.label_smoothing}"
            + (f", mixup α={recipe.mixup}" if recipe.mixup else ""),
            "weight_averaging": f"exponential moving average, decay {recipe.ema} per step" if recipe.ema else "none",
            "mixed_precision": "bfloat16 autocast",
            "augmentation": (
                "random rotation 0-360°, horizontal flip, zoom 0.88-1.15, shift ±5%, brightness/contrast ±25%, "
                "saturation ±25%, gamma 0.8-1.25"
                if recipe.aug == "strong"
                else "random rotation 0-360°, horizontal flip, zoom ±8%, shift ±4%, brightness/contrast ±15%"
            ),
            "selection": f"recipe chosen by {cv['folds']}-fold cross-validation ({cv['name']}); final-epoch weights",
            "seed": args.seed,
        },
    }
    state = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": state, "meta": meta}, args.out)
    print(f"saved {args.out}  ({elapsed:.0f}s)  cross-validated accuracy {o['accuracy']:.4f}  QWK {o['quadratic_weighted_kappa']:.4f}")


if __name__ == "__main__":
    main()

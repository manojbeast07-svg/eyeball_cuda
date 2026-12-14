"""Train one model on all graded photos together at full resolution: DDR + APTOS 2019 + IDRiD training set.

Unlike ``scripts.train`` (pretrained weights fine-tuned on the 412 IDRiD training photos only), this trains on
DDR train + test (10,019), APTOS 2019 (3,662) and IDRiD's training photos (412) in one run at 1024 px, starting from
the 512 px DDR + APTOS pretraining (``scripts.pretrain_ddr --aptos``). The ~44 GB of images stay in host memory and
are copied to the GPU one batch at a time. DDR valid (2,503) is only monitored. IDRiD training photos that are
byte-identical copies of test photos are left out, and the IDRiD test split is never loaded.

The weights carry the most restrictive terms of their data: DDR CC BY-NC-SA 4.0 and the APTOS competition rules
(non-commercial).

Run from ``backend/``:  python -m scripts.train_joint [--epochs 12] [--out data/checkpoints/candidate_joint.pt]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F
from torchvision.io import ImageReadMode, decode_jpeg

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import config  # noqa: E402  (sets cache directories before torchvision loads)
from app.metrics import summarize  # noqa: E402
from app.model import count_parameters  # noqa: E402
from scripts.prepare_aptos import APTOS_DIR  # noqa: E402
from scripts.prepare_ddr import DDR_DIR  # noqa: E402
from scripts.train import ARCH_NAMES  # noqa: E402
from scripts.training import NUM_CLASSES, Recipe, fit, load_cached, predict, test_duplicates  # noqa: E402

MODEL_VERSION = "4.0.0"
PRETRAIN = config.DATA_DIR / "checkpoints" / "ddr_aptos_pretrain_efficientnet_b0_512.pt"


def decode_items(items: list[tuple[Path, dict]], size: int, device: str, out: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Prepared JPEGs → N x 3 x size x size uint8 on ``device`` (decoded on the GPU with nvJPEG, 64 at a time).

    ``out``: an existing tensor (e.g. a slice of a larger one) to fill instead of allocating.
    """
    images = out if out is not None else torch.empty((len(items), 3, size, size), dtype=torch.uint8, device=device)
    for i in range(0, len(items), 64):
        chunk = items[i : i + 64]
        raws = [torch.frombuffer(bytearray((root / it["file"]).read_bytes()), dtype=torch.uint8) for root, it in chunk]
        batch = torch.stack(decode_jpeg(raws, mode=ImageReadMode.RGB, device="cuda"))
        if batch.shape[-1] != size:
            batch = F.interpolate(batch.float(), size=(size, size), mode="bilinear", antialias=True, align_corners=False)
            batch = batch.round().clamp(0, 255).to(torch.uint8)
        images[i : i + len(chunk)] = batch.to(device)
    labels = torch.tensor([it["label"] for _, it in items], dtype=torch.long, device=device)
    return images, labels


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--ema", type=float, default=0.999)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--init", type=Path, default=PRETRAIN)
    parser.add_argument("--out", type=Path, default=config.DATA_DIR / "checkpoints" / "candidate_joint.pt")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("Training requires a CUDA GPU.")
    torch.backends.cudnn.benchmark = True

    t0 = time.time()
    ddr = json.loads((DDR_DIR / "index.json").read_text())
    aptos = json.loads((APTOS_DIR / "index.json").read_text())
    idrid_index = json.loads(config.DATASET_INDEX.read_text())
    ddr_items = [(DDR_DIR, it) for s in ("train", "test") for it in ddr["splits"][s]["items"]]
    aptos_items = [(APTOS_DIR, it) for it in aptos["splits"]["train"]["items"]]
    # IDRiD training photos (train + val splits), minus byte-identical copies of test photos.
    pool = load_cached("pool", args.size)
    excluded = test_duplicates()
    keep = torch.tensor([f not in {e["file"] for e in excluded} for f in pool["files"]])
    n_ext, n_idrid = len(ddr_items) + len(aptos_items), int(keep.sum())
    # One host tensor for all ~14k photos (~44 GB), filled in place: no second copy.
    train_x = torch.empty((n_ext + n_idrid, 3, args.size, args.size), dtype=torch.uint8)
    _, ext_y = decode_items(ddr_items + aptos_items, args.size, "cpu", out=train_x[:n_ext])
    train_x[n_ext:] = pool["images"][keep]
    train_y = torch.cat([ext_y, pool["labels"][keep]])
    del pool
    val_x, val_y = decode_items([(DDR_DIR, it) for it in ddr["splits"]["valid"]["items"]], args.size, "cuda")
    counts = torch.bincount(train_y, minlength=NUM_CLASSES).tolist()
    print(f"loaded {len(train_y)} training photos (DDR {len(ddr_items)}, APTOS {len(aptos_items)}, IDRiD {n_idrid}) + "
          f"{len(val_y)} DDR monitoring photos at {args.size}px in {time.time() - t0:.0f}s; class counts {counts}")
    print(f"excluded (copies of IDRiD test photos): {excluded}")

    recipe = Recipe(arch="efficientnet_b0", size=args.size, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                    weight_decay=1e-4, warmup_epochs=1, label_smoothing=0.05, class_weights="sqrt", dropout=0.3,
                    ema=args.ema, aug="strong", init=str(args.init))
    start = time.time()
    model, history = fit(recipe, train_x, train_y, seed=args.seed, monitor=(val_x, val_y), monitor_every=1)
    elapsed = time.time() - start
    probs = predict(model, val_x)
    ddr_valid = summarize(val_y.cpu().numpy(), probs.argmax(1).numpy(), NUM_CLASSES, config.CLASS_NAMES)

    init_meta = torch.load(args.init, map_location="cpu", weights_only=False).get("meta", {})
    license_ = "DDR: CC BY-NC-SA 4.0; APTOS 2019: " + aptos["license"] + "; IDRiD: " + idrid_index["license"]
    sources = [
        {"name": idrid_index["dataset"], "images": n_idrid, "license": idrid_index["license"]},
        {"name": ddr["dataset"], "images": len(ddr_items), "license": ddr["license"]},
        {"name": aptos["dataset"], "images": len(aptos_items), "license": aptos["license"],
         "leakage_check": aptos["leakage_check"]},
    ]
    meta = {
        "name": f"RetinaVision {ARCH_NAMES.get(recipe.arch, recipe.arch)}",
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
        "dataset": idrid_index["dataset"],
        "dataset_license": license_,
        "split_method": (
            "Official IDRiD train/test split. One joint training run at full resolution on the IDRiD training photos "
            f"together with DDR train + test and APTOS 2019; IDRiD test photos never used"
            + (f"; {len(excluded)} byte-identical cop{'y' if len(excluded) == 1 else 'ies'} of test photos left out." if excluded else ".")
        ),
        "split_counts": {"train": len(train_y), "test": idrid_index["splits"]["test"]["count"]},
        "train_images": n_idrid,  # IDRiD photos trained on (the photo folder tags these); all sources below
        "train_images_total": len(train_y),
        "training_sources": sources,
        "excluded_from_training": excluded,
        "best_epoch": None,
        "selection_metric": "final-epoch weights (EMA); DDR valid monitored only",
        "val_metrics": None,
        "ddr_valid_metrics": {k: ddr_valid[k] for k in ("accuracy", "balanced_accuracy", "macro_f1", "quadratic_weighted_kappa")},
        "pretraining": {
            "checkpoint": args.init.name,
            "dataset": init_meta.get("dataset"),
            "license": init_meta.get("dataset_license"),
            "citation": init_meta.get("dataset_citation"),
            "images": init_meta.get("train_images"),
            "input_size": (init_meta.get("recipe") or {}).get("size"),
        },
        "crossval": None,
        "history": history,
        "train_config": {
            "pretrained": f"ImageNet-1k, then {init_meta.get('dataset')} at {(init_meta.get('recipe') or {}).get('size')} px",
            "training_data": f"{len(train_y)} photos together: " + ", ".join(f"{s['name']} {s['images']}" for s in sources),
            "input_size": recipe.size,
            "epochs": recipe.epochs,
            "batch_size": recipe.batch_size,
            "optimizer": "AdamW",
            "lr": recipe.lr,
            "weight_decay": recipe.weight_decay,
            "schedule": f"linear warmup ({recipe.warmup_epochs} epoch) + cosine decay",
            "loss": f"cross-entropy, {recipe.class_weights} class weights, label smoothing {recipe.label_smoothing}",
            "weight_averaging": f"exponential moving average, decay {recipe.ema} per step",
            "mixed_precision": "bfloat16 autocast",
            "augmentation": "random rotation 0-360°, horizontal flip, zoom 0.88-1.15, shift ±5%, brightness/contrast ±25%, "
            "saturation ±25%, gamma 0.8-1.25",
            "selection": "final-epoch weights",
            "seed": args.seed,
        },
    }
    state = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": state, "meta": meta}, args.out)
    print(f"saved {args.out}  ({elapsed:.0f}s)  DDR valid: {meta['ddr_valid_metrics']}")


if __name__ == "__main__":
    main()

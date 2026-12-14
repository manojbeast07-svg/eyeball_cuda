"""Pretrain EfficientNet-B0 on DDR (optionally + APTOS 2019), as a starting point for IDRiD fine-tuning.

DDR is licensed CC BY-NC-SA 4.0 (see scripts/prepare_ddr.py); weights produced here should be treated as
non-commercial and share-alike. APTOS 2019 (``--aptos``, see scripts/prepare_aptos.py) adds its 3,662 graded images
under the Kaggle competition rules (non-commercial). Training uses DDR train + test (+ APTOS); DDR valid is only
monitored. The IDRiD test split is never touched.

Run from ``backend/``:  python -m scripts.pretrain_ddr [--size 512] [--epochs 15] [--aptos]
Writes data/checkpoints/ddr_pretrain_<arch>_<size>.pt (ddr_aptos_pretrain_... with --aptos)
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
from scripts.prepare_aptos import APTOS_DIR  # noqa: E402
from scripts.prepare_ddr import CITATION, DDR_DIR, LICENSE  # noqa: E402
from scripts.training import NUM_CLASSES, Recipe, fit, predict  # noqa: E402


def load_split(index: dict, splits: tuple[str, ...], size: int, extra: list[tuple[Path, dict]] = ()) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode the prepared JPEGs on the GPU (nvJPEG, batched) and keep them there as N x 3 x size x size uint8.

    ``extra``: (dataset directory, item) pairs from another prepared dataset, appended after the DDR splits.
    """
    items = [(DDR_DIR, it) for s in splits for it in index["splits"][s]["items"]] + list(extra)
    images = torch.empty((len(items), 3, size, size), dtype=torch.uint8, device="cuda")
    for i in range(0, len(items), 64):
        chunk = items[i : i + 64]
        raws = [torch.frombuffer(bytearray((root / it["file"]).read_bytes()), dtype=torch.uint8) for root, it in chunk]
        decoded = decode_jpeg(raws, mode=ImageReadMode.RGB, device="cuda")
        batch = torch.stack(decoded)
        if batch.shape[-1] != size:
            batch = F.interpolate(batch.float(), size=(size, size), mode="bilinear", antialias=True, align_corners=False)
            batch = batch.round().clamp(0, 255).to(torch.uint8)
        images[i : i + len(chunk)] = batch
    labels = torch.tensor([it["label"] for _, it in items], dtype=torch.long, device="cuda")
    return images, labels


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--ema", type=float, default=0.999)
    parser.add_argument("--arch", default="efficientnet_b0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--aptos", action="store_true", help="also train on the prepared APTOS 2019 images")
    args = parser.parse_args()
    torch.backends.cudnn.benchmark = True

    index = json.loads((DDR_DIR / "index.json").read_text())
    t0 = time.time()
    aptos = json.loads((APTOS_DIR / "index.json").read_text()) if args.aptos else None
    extra = [(APTOS_DIR, it) for it in aptos["splits"]["train"]["items"]] if aptos else []
    train_x, train_y = load_split(index, ("train", "test"), args.size, extra)
    val_x, val_y = load_split(index, ("valid",), args.size)
    print(f"loaded {len(train_y)} training ({len(extra)} from APTOS) + {len(val_y)} monitoring images at {args.size}px in {time.time() - t0:.0f}s; "
          f"class counts {torch.bincount(train_y, minlength=NUM_CLASSES).tolist()}")

    recipe = Recipe(arch=args.arch, size=args.size, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                    aug="strong", ema=args.ema, class_weights="sqrt", warmup_epochs=1)
    start = time.time()
    model, history = fit(recipe, train_x, train_y, seed=args.seed, monitor=(val_x, val_y), monitor_every=1)
    elapsed = time.time() - start
    probs = predict(model, val_x)
    metrics = summarize(val_y.cpu().numpy(), probs.argmax(1).numpy(), NUM_CLASSES, config.CLASS_NAMES)
    out = config.DATA_DIR / "checkpoints" / f"ddr{'_aptos' if aptos else ''}_pretrain_{args.arch}_{args.size}.pt"
    meta = {
        "purpose": "pretraining for IDRiD fine-tuning (experimental)",
        "dataset": index["dataset"] + (f" + {aptos['dataset']}" if aptos else ""),
        "dataset_license": f"DDR: {LICENSE}" + (f"; APTOS 2019: {aptos['license']}" if aptos else "") if aptos else LICENSE,
        "dataset_citation": CITATION + (f" {aptos['citation']}" if aptos else ""),
        "datasets": [{"name": index["dataset"], "images": len(train_y) - len(extra), "license": LICENSE}]
        + ([{"name": aptos["dataset"], "images": len(extra), "license": aptos["license"], "leakage_check": aptos["leakage_check"]}] if aptos else []),
        "train_images": len(train_y),
        "monitor_images": len(val_y),
        "recipe": recipe.describe(),
        "ddr_valid_metrics": {k: metrics[k] for k in ("accuracy", "balanced_accuracy", "macro_f1", "quadratic_weighted_kappa")},
        "history": history,
        "training_seconds": round(elapsed, 1),
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    state = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}
    torch.save({"state_dict": state, "meta": meta}, out)
    print(f"saved {out} ({elapsed:.0f}s)  DDR valid: {meta['ddr_valid_metrics']}")


if __name__ == "__main__":
    main()

"""Select a training recipe by stratified k-fold cross-validation on the official IDRiD training set.

The test set is never loaded here. Every recipe is trained on the same folds and judged by its
out-of-fold predictions on all 413 training images: each image is predicted by the one model that
did not see it, using the final-epoch weights (no per-fold epoch picking, which would inflate the
estimate).

Run from ``backend/``, e.g.:
    python -m scripts.crossval --name b0-512 size=512
    python -m scripts.crossval --name b0-768-ema size=768 ema=0.998 epochs=60
Results: data/results/crossval/<name>.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import fields
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import config  # noqa: E402  (sets cache directories before torchvision loads)
from app.metrics import summarize  # noqa: E402
from scripts.training import (  # noqa: E402
    NUM_CLASSES,
    Recipe,
    average_weights,
    fit,
    load_cached,
    predict,
    recalibrate_batchnorm,
    stratified_folds,
)

FOLD_SEED = 0  # identical folds for every recipe, so comparisons are paired


def parse_overrides(pairs: list[str]) -> Recipe:
    recipe = Recipe()
    types = {f.name: f.type for f in fields(Recipe)}
    for pair in pairs:
        key, _, value = pair.partition("=")
        if key not in types or key == "notes":
            raise SystemExit(f"unknown recipe field {key!r}")
        current = getattr(recipe, key)
        if isinstance(current, bool):
            parsed = value.lower() in ("1", "true", "yes")
        elif isinstance(current, int):
            parsed = int(value)
        elif isinstance(current, float):
            parsed = float(value)
        else:
            parsed = value
        setattr(recipe, key, parsed)
    return recipe


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0, help="training seed (folds stay fixed)")
    parser.add_argument("--soup", type=int, default=1, help="models per fold (seeds seed..seed+N-1); >1 also scores "
                        "their ensemble and their weight average")
    parser.add_argument("overrides", nargs="*", help="recipe fields, e.g. size=768 ema=0.998")
    args = parser.parse_args()
    recipe = parse_overrides(args.overrides)
    if not torch.cuda.is_available():
        raise SystemExit("Cross-validation requires a CUDA GPU.")
    torch.backends.cudnn.benchmark = True

    data = load_cached("pool", recipe.size)
    images = data["images"].cuda()
    labels = data["labels"].cuda()
    y = data["labels"].numpy()
    folds = stratified_folds(y, args.folds, FOLD_SEED)
    oof = torch.zeros(len(y), NUM_CLASSES)
    oof_tta = torch.zeros(len(y), NUM_CLASSES)  # same models, predictions averaged over flips
    # With --soup N: every member model, their probability ensemble and their weight average ("soup").
    extra = {f"member{j}": torch.zeros(len(y), NUM_CLASSES) for j in range(args.soup)} if args.soup > 1 else {}
    if args.soup > 1:
        extra.update({key: torch.zeros(len(y), NUM_CLASSES) for key in ("ensemble", "soup", "soup_bn")})
    fold_rows = []
    histories = []
    start = time.time()
    print(f"[{args.name}] {recipe.describe()}  n={len(y)}  folds={[len(f) for f in folds]}")
    for k, val_idx in enumerate(folds):
        train_idx = np.setdiff1d(np.arange(len(y)), val_idx)
        ti, vi = torch.from_numpy(train_idx).cuda(), torch.from_numpy(val_idx).cuda()
        t0 = time.time()
        members = []
        for j in range(args.soup):
            member, history = fit(
                recipe, images[ti], labels[ti], seed=(args.seed + j) * 1000 + k, monitor=(images[vi], labels[vi]),
                monitor_every=10,
            )
            members.append(member)
            if args.soup > 1:
                extra[f"member{j}"][val_idx] = predict(member, images[vi])
        model = members[0]
        probs = predict(model, images[vi], tta=False)
        oof[val_idx] = probs
        oof_tta[val_idx] = predict(model, images[vi], tta=True)
        if args.soup > 1:
            extra["ensemble"][val_idx] = torch.stack([extra[f"member{j}"][val_idx] for j in range(args.soup)]).mean(0)
            soup = average_weights(members)
            extra["soup"][val_idx] = predict(soup, images[vi])
            extra["soup_bn"][val_idx] = predict(recalibrate_batchnorm(soup, images[ti]), images[vi])
            for key in ("ensemble", "soup", "soup_bn"):
                acc = float((extra[key][val_idx].argmax(1).numpy() == y[val_idx]).mean())
                print(f"    {key}: acc {acc:.3f}")
            del soup
        m = summarize(y[val_idx], probs.argmax(1).numpy(), NUM_CLASSES, config.CLASS_NAMES)
        fold_rows.append({"fold": k, "n": len(val_idx), "accuracy": m["accuracy"], "qwk": m["quadratic_weighted_kappa"],
                          "macro_f1": m["macro_f1"], "seconds": round(time.time() - t0, 1)})
        histories.append(history)
        print(f"  fold {k}: acc {m['accuracy']:.3f}  qwk {m['quadratic_weighted_kappa']:.3f}  f1 {m['macro_f1']:.3f}  ({time.time() - t0:.0f}s)")
        del model, members
        torch.cuda.empty_cache()

    def oof_summary(p: torch.Tensor) -> dict:
        m = summarize(y, p.argmax(1).numpy(), NUM_CLASSES, config.CLASS_NAMES)
        return {
            "accuracy": m["accuracy"],
            "balanced_accuracy": m["balanced_accuracy"],
            "macro_f1": m["macro_f1"],
            "quadratic_weighted_kappa": m["quadratic_weighted_kappa"],
            "confusion_matrix": m["confusion_matrix"],
            "referable_dr": m["referable_dr"],
            "per_class_recall": [c["recall"] for c in m["per_class"]],
        }

    accs = [r["accuracy"] for r in fold_rows]
    result = {
        "name": args.name,
        "recipe": recipe.describe(),
        "folds": args.folds,
        "fold_seed": FOLD_SEED,
        "train_seed": args.seed,
        "n": len(y),
        "oof": oof_summary(oof),
        "oof_tta": oof_summary(oof_tta),
        "soup": {key: oof_summary(v) for key, v in extra.items()} if extra else None,
        "soup_probabilities": {key: np.round(v.numpy(), 5).tolist() for key, v in extra.items()} if extra else None,
        "fold_accuracy_mean": round(float(np.mean(accs)), 4),
        "fold_accuracy_std": round(float(np.std(accs)), 4),
        "per_fold": fold_rows,
        "histories": histories,
        "oof_probabilities": np.round(oof.numpy(), 5).tolist(),
        "oof_probabilities_tta": np.round(oof_tta.numpy(), 5).tolist(),
        "labels": y.tolist(),
        "files": data["files"],
        "seconds": round(time.time() - start, 1),
        "gpu": torch.cuda.get_device_name(0),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    config.CROSSVAL_DIR.mkdir(parents=True, exist_ok=True)
    (config.CROSSVAL_DIR / f"{args.name}.json").write_text(json.dumps(result))
    rows = [("oof", result["oof"]), ("oof_tta", result["oof_tta"])] + list((result["soup"] or {}).items())
    for key, o in rows:
        print(
            f"[{args.name}] {key:7s} acc {o['accuracy']:.4f}  bal {o['balanced_accuracy']:.4f}  f1 {o['macro_f1']:.4f}  "
            f"qwk {o['quadratic_weighted_kappa']:.4f}  recall {o['per_class_recall']}  ({result['seconds']:.0f}s)"
        )


if __name__ == "__main__":
    main()

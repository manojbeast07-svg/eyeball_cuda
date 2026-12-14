"""Classification metrics implemented with numpy (no scikit-learn dependency)."""
from __future__ import annotations

import numpy as np


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (np.asarray(y_true), np.asarray(y_pred)), 1)
    return cm


def quadratic_weighted_kappa(cm: np.ndarray) -> float:
    k = cm.shape[0]
    n = cm.sum()
    if n == 0:
        return float("nan")
    i, j = np.meshgrid(np.arange(k), np.arange(k), indexing="ij")
    weights = (i - j) ** 2 / max(1, (k - 1) ** 2)
    expected = np.outer(cm.sum(axis=1), cm.sum(axis=0)) / n
    denom = (weights * expected).sum()
    if denom == 0:
        return 1.0
    return float(1.0 - (weights * cm).sum() / denom)


def summarize(y_true, y_pred, num_classes: int, class_names: list[str]) -> dict:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    cm = confusion_matrix(y_true, y_pred, num_classes)
    tp = np.diag(cm).astype(float)
    support = cm.sum(axis=1).astype(float)
    predicted = cm.sum(axis=0).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(predicted > 0, tp / predicted, 0.0)
        recall = np.where(support > 0, tp / support, 0.0)
        f1 = np.where(precision + recall > 0, 2 * precision * recall / (precision + recall), 0.0)
    present = support > 0
    per_class = [
        {
            "class_index": c,
            "class_name": class_names[c],
            "precision": round(float(precision[c]), 4),
            "recall": round(float(recall[c]), 4),
            "f1": round(float(f1[c]), 4),
            "support": int(support[c]),
            "predicted": int(predicted[c]),
        }
        for c in range(num_classes)
    ]
    # Referable DR = moderate NPDR or worse (grade >= 2), a common screening threshold.
    ref_true = y_true >= 2
    ref_pred = y_pred >= 2
    sens = float((ref_true & ref_pred).sum() / max(1, ref_true.sum()))
    spec = float((~ref_true & ~ref_pred).sum() / max(1, (~ref_true).sum()))
    return {
        "n": int(len(y_true)),
        "accuracy": round(float((y_true == y_pred).mean()) if len(y_true) else 0.0, 4),
        "balanced_accuracy": round(float(recall[present].mean()) if present.any() else 0.0, 4),
        "macro_f1": round(float(f1[present].mean()) if present.any() else 0.0, 4),
        "quadratic_weighted_kappa": round(quadratic_weighted_kappa(cm), 4),
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
        "referable_dr": {
            "definition": "grade >= 2 (moderate NPDR or worse)",
            "sensitivity": round(sens, 4),
            "specificity": round(spec, 4),
            "positives": int(ref_true.sum()),
            "negatives": int((~ref_true).sum()),
        },
    }


def bootstrap_ci(y_true, y_pred, num_classes: int, n: int = 2000, seed: int = 0, level: float = 0.95) -> dict:
    """Percentile bootstrap confidence intervals for the headline metrics.

    The test set is resampled with replacement ``n`` times; each metric's
    interval is the central ``level`` range of its resampled values.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    rng = np.random.default_rng(seed)
    names = ["accuracy", "balanced_accuracy", "macro_f1", "quadratic_weighted_kappa", "referable_sensitivity", "referable_specificity"]
    samples: dict[str, list[float]] = {k: [] for k in names}
    labels = [str(i) for i in range(num_classes)]
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        s = summarize(y_true[idx], y_pred[idx], num_classes, labels)
        samples["accuracy"].append(s["accuracy"])
        samples["balanced_accuracy"].append(s["balanced_accuracy"])
        samples["macro_f1"].append(s["macro_f1"])
        samples["quadratic_weighted_kappa"].append(s["quadratic_weighted_kappa"])
        samples["referable_sensitivity"].append(s["referable_dr"]["sensitivity"])
        samples["referable_specificity"].append(s["referable_dr"]["specificity"])
    lo, hi = (1 - level) / 2 * 100, (1 + level) / 2 * 100
    return {
        "level": level,
        "resamples": n,
        "seed": seed,
        "method": "percentile bootstrap over test images",
        "intervals": {k: [round(float(np.percentile(v, lo)), 4), round(float(np.percentile(v, hi)), 4)] for k, v in samples.items()},
    }

"""Shared training code for ``train.py`` (final model) and ``crossval.py`` (recipe selection).

Images are prepared with the app's own reference preprocessing (field-of-view crop, square pad,
antialiased resize) at any input size, cached as uint8 tensors on the data disk, held on the GPU
and augmented there.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from app import config
from app.metrics import summarize
from app.model import build_model
from app.preprocessing import preprocess_reference, to_display, validate_and_decode

NUM_CLASSES = len(config.CLASS_NAMES)


# ------------------------------------------------------------------------------- data
def load_cached(split: str, size: int) -> dict:
    """{"files", "labels" (N), "images" (N x 3 x S x S uint8, CPU)} for ``pool`` (train + val) or ``test``.

    Built once per input size from the original JPEGs with the app's reference preprocessing.
    """
    path = config.DATASET_CACHE_DIR / f"{split}_{size}.pt"
    if path.exists():
        return torch.load(path, weights_only=True)
    index = json.loads(config.DATASET_INDEX.read_text())
    groups = ("train", "val") if split == "pool" else (split,)
    items = sorted((it for g in groups for it in index["splits"][g]["items"]), key=lambda it: it["file"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    images = []
    for item in items:
        result = validate_and_decode((config.DATASET_DIR / item["raw"]).read_bytes(), item["file"])
        resized = preprocess_reference(torch.from_numpy(result.array).to(device), size=size).resized
        images.append(torch.from_numpy(to_display(resized)).permute(2, 0, 1).contiguous())
    data = {
        "files": [it["file"] for it in items],
        "labels": torch.tensor([it["label"] for it in items], dtype=torch.long),
        "images": torch.stack(images),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, path)
    return data


def test_duplicates() -> list[dict]:
    """Training images whose JPEG bytes are identical to a test image (train/test leakage in the source data)."""
    import hashlib

    index = json.loads(config.DATASET_INDEX.read_text())
    digest = lambda item: hashlib.sha256((config.DATASET_DIR / item["raw"]).read_bytes()).hexdigest()
    test = {digest(it): it for it in index["splits"]["test"]["items"]}
    found = []
    for split in ("train", "val"):
        for it in index["splits"][split]["items"]:
            twin = test.get(digest(it))
            if twin:
                found.append({"file": it["file"], "label": it["label"], "duplicate_of": twin["file"], "test_label": twin["label"]})
    return found


def stratified_folds(labels: np.ndarray, k: int, seed: int) -> list[np.ndarray]:
    """Fold index arrays; every class is spread evenly over the folds."""
    rng = np.random.default_rng(seed)
    folds: list[list[int]] = [[] for _ in range(k)]
    offset = 0
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        rng.shuffle(idx)
        for j, i in enumerate(idx):
            folds[(j + offset) % k].append(int(i))
        offset += len(idx)
    return [np.array(sorted(f)) for f in folds]


# ----------------------------------------------------------------------------- recipe
@dataclass
class Recipe:
    arch: str = "efficientnet_b0"
    size: int = 512
    epochs: int = 40
    batch_size: int = 16
    lr: float = 4e-4
    weight_decay: float = 1e-4
    warmup_epochs: int = 2
    label_smoothing: float = 0.05
    class_weights: str = "sqrt"  # none | sqrt | inverse
    dropout: float = 0.3
    ema: float = 0.0  # weight EMA decay per step (0 = off)
    mixup: float = 0.0  # Beta(alpha, alpha) mixup / 0 = off
    aug: str = "base"  # base | strong
    tta: bool = False  # average predictions over horizontal + vertical flips
    ordinal: float = 0.0  # weight of the expected squared grade distance added to the loss (0 = off)
    init: str = ""  # start from this checkpoint (e.g. DDR-pretrained weights) instead of ImageNet weights
    notes: dict = field(default_factory=dict)

    def describe(self) -> dict:
        return asdict(self)


def normalize(x: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(config.IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(config.IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


def augment(batch: torch.Tensor, generator: torch.Generator, strength: str = "base") -> torch.Tensor:
    """Random rotation, flip, zoom, shift and photometric jitter, on the GPU (uint8 in, normalized float out)."""
    x = batch.float() / 255.0
    b = x.shape[0]
    dev = x.device
    strong = strength == "strong"

    def u(lo: float, hi: float, *shape: int) -> torch.Tensor:
        return torch.rand(*(shape or (b,)), generator=generator, device=dev) * (hi - lo) + lo

    angle = u(0, 2 * math.pi)
    scale = u(0.88, 1.15) if strong else u(0.92, 1.08)
    flip = torch.where(torch.rand(b, generator=generator, device=dev) < 0.5, -1.0, 1.0)
    shift = u(-0.05, 0.05, b, 2) if strong else u(-0.04, 0.04, b, 2)
    cos, sin = torch.cos(angle) / scale, torch.sin(angle) / scale
    theta = torch.stack(
        [torch.stack([cos * flip, -sin, shift[:, 0]], dim=1), torch.stack([sin * flip, cos, shift[:, 1]], dim=1)], dim=1
    )
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    lim = 0.25 if strong else 0.15
    brightness = u(1 - lim, 1 + lim).view(b, 1, 1, 1)
    contrast = u(1 - lim, 1 + lim).view(b, 1, 1, 1)
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    x = ((x - mean) * contrast + mean) * brightness
    if strong:
        # Saturation and gamma: fundus cameras differ mostly in colour balance and exposure.
        gray = x.mean(dim=1, keepdim=True)
        x = gray + (x - gray) * u(0.75, 1.25).view(b, 1, 1, 1)
        x = x.clamp(0, 1) ** u(0.8, 1.25).view(b, 1, 1, 1)
    return normalize(x.clamp(0, 1))


def _class_weights(labels: torch.Tensor, mode: str) -> torch.Tensor | None:
    if mode == "none":
        return None
    counts = torch.bincount(labels, minlength=NUM_CLASSES).float().clamp_min(1)
    w = counts.sum() / (NUM_CLASSES * counts)
    if mode == "sqrt":
        w = w.sqrt()
    return w / w.mean()


@torch.no_grad()
def predict(model: nn.Module, images: torch.Tensor, tta: bool = False, batch_size: int = 32) -> torch.Tensor:
    """Softmax probabilities (N x C, float32 on CPU) for uint8 images on the GPU.

    The last chunk is zero-padded to ``batch_size`` so cuDNN sees one input shape (no re-autotuning);
    in eval mode BatchNorm uses running statistics, so padding cannot change the real rows.
    """
    model.eval()
    out = []
    for i in range(0, len(images), batch_size):
        chunk = images[i : i + batch_size]
        n = len(chunk)
        if n < batch_size:
            chunk = torch.cat([chunk, chunk.new_zeros((batch_size - n, *chunk.shape[1:]))])
        x = normalize(chunk.float() / 255.0)
        views = [x, x.flip(3), x.flip(2), x.flip(2).flip(3)] if tta else [x]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            probs = torch.stack([F.softmax(model(v.contiguous(memory_format=torch.channels_last)).float(), 1) for v in views])
        out.append(probs.mean(0)[:n].cpu())
    return torch.cat(out)


def average_weights(models: list[nn.Module]) -> nn.Module:
    """Uniform "model soup": average the parameters and BatchNorm statistics of models fine-tuned from the same
    pretrained weights. Returns a new model (a copy of the first one with averaged state)."""
    import copy

    soup = copy.deepcopy(models[0])
    states = [m.state_dict() for m in models]
    averaged = {}
    for key, value in states[0].items():
        if value.is_floating_point():
            averaged[key] = torch.stack([s[key].float() for s in states]).mean(0).to(value.dtype)
        else:  # e.g. BatchNorm num_batches_tracked
            averaged[key] = value
    soup.load_state_dict(averaged)
    return soup


@torch.no_grad()
def recalibrate_batchnorm(model: nn.Module, images: torch.Tensor, batch_size: int = 16) -> nn.Module:
    """Re-estimate BatchNorm running statistics on un-augmented training images (cumulative average)."""
    norms = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    for m in norms:
        m.reset_running_stats()
        m.momentum = None
    model.eval()
    for m in norms:
        m.train()
    for i in range(0, len(images) - batch_size + 1, batch_size):
        x = normalize(images[i : i + batch_size].float() / 255.0).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            model(x)
    for m in norms:
        m.momentum = 0.1
    model.eval()
    return model


def fit(
    recipe: Recipe,
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    seed: int,
    monitor: tuple[torch.Tensor, torch.Tensor] | None = None,
    monitor_every: int = 5,
    log=print,
) -> tuple[nn.Module, list[dict]]:
    """Train one model with ``recipe`` on uint8 images. Returns the final-epoch model
    (the weight EMA when enabled) and a per-epoch history (monitor metrics are for reporting only).

    Images normally live on the GPU. Images (and labels) in host memory are for sets too large for the GPU (e.g. 14k
    photos at 1024 px, ~44 GB): each batch is then gathered on the CPU and copied over; augmentation stays on the GPU.
    """
    host = train_x.device.type == "cpu"
    device = torch.device("cuda") if host else train_x.device
    torch.manual_seed(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    host_gen = torch.Generator().manual_seed(seed) if host else None
    model = build_model(NUM_CLASSES, pretrained=not recipe.init, dropout=recipe.dropout, arch=recipe.arch)
    if recipe.init:
        state = torch.load(recipe.init, map_location="cpu", weights_only=False)
        model.load_state_dict(state["state_dict"] if "state_dict" in state else state)
    model = model.to(device).to(memory_format=torch.channels_last)
    weights = _class_weights(train_y, recipe.class_weights)
    weights = weights.to(device) if weights is not None else None
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=recipe.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=recipe.lr, weight_decay=recipe.weight_decay)
    steps_per_epoch = len(train_x) // recipe.batch_size  # the ragged last batch is dropped: one input shape
    total = recipe.epochs * steps_per_epoch
    warm = recipe.warmup_epochs * steps_per_epoch

    def lr_at(step: int) -> float:
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_at)
    ema = None
    if recipe.ema:
        ema = torch.optim.swa_utils.AveragedModel(
            model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(recipe.ema), use_buffers=True
        )
    beta = torch.distributions.Beta(recipe.mixup, recipe.mixup) if recipe.mixup else None
    history = []
    start = time.time()
    for epoch in range(1, recipe.epochs + 1):
        model.train()
        perm = torch.randperm(len(train_x), generator=host_gen, device="cpu") if host else torch.randperm(len(train_x), generator=gen, device=device)
        running, seen = 0.0, 0
        for i in range(0, steps_per_epoch * recipe.batch_size, recipe.batch_size):
            idx = perm[i : i + recipe.batch_size]
            xb, y = train_x[idx], train_y[idx]
            if host:
                xb, y = xb.pin_memory().to(device, non_blocking=True), y.to(device, non_blocking=True)
            x = augment(xb, gen, recipe.aug).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if beta is not None:
                    lam = float(beta.sample())
                    order = torch.randperm(len(idx), generator=gen, device=device)
                    logits = model(lam * x + (1 - lam) * x[order]).float()
                    loss = lam * criterion(logits, y) + (1 - lam) * criterion(logits, y[order])
                else:
                    logits = model(x).float()
                    loss = criterion(logits, y)
                if recipe.ordinal:
                    # Expected squared distance between predicted and true grade (normalized to [0, 1]): a four-grade
                    # miss costs 16× a one-grade miss, like quadratic weighted kappa.
                    grades = torch.arange(NUM_CLASSES, device=device, dtype=torch.float32)
                    dist = ((grades[None, :] - y[:, None].float()) / (NUM_CLASSES - 1)) ** 2
                    loss = loss + recipe.ordinal * (F.softmax(logits, dim=1) * dist).sum(1).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            if ema is not None:
                ema.update_parameters(model)
            running += loss.item() * len(idx)
            seen += len(idx)
        row = {"epoch": epoch, "train_loss": round(running / max(seen, 1), 4), "lr": round(scheduler.get_last_lr()[0], 7)}
        if monitor is not None and (epoch % monitor_every == 0 or epoch == recipe.epochs):
            mx, my = monitor
            probs = predict(ema.module if ema is not None else model, mx, tta=False)
            m = summarize(my.cpu().numpy(), probs.argmax(1).numpy(), NUM_CLASSES, config.CLASS_NAMES)
            row.update(
                val_loss=round(F.nll_loss(probs.clamp_min(1e-8).log(), my.cpu()).item(), 4),
                val_accuracy=m["accuracy"],
                val_qwk=m["quadratic_weighted_kappa"],
                val_macro_f1=m["macro_f1"],
            )
            log(f"    epoch {epoch:3d}  loss {row['train_loss']:.4f}  acc {m['accuracy']:.3f}  qwk {m['quadratic_weighted_kappa']:.3f}  ({time.time() - start:.0f}s)")
        history.append(row)
    final = ema.module if ema is not None else model
    return final, history

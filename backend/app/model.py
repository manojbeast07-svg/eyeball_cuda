"""Model definition and checkpoint loading."""
from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from . import config

# Last Conv-BN-SiLU block of every torchvision EfficientNet (1280 x 16 x 16 for B0 at 512 px).
GRADCAM_LAYER = "features.8"
ARCHITECTURES = ("efficientnet_b0", "efficientnet_b1", "efficientnet_b2", "efficientnet_b3")


def build_model(
    num_classes: int = len(config.CLASS_NAMES),
    pretrained: bool = False,
    dropout: float = 0.3,
    arch: str = config.MODEL_ARCH,
) -> nn.Module:
    import torchvision.models as tvm

    if arch not in ARCHITECTURES:
        raise ValueError(f"Unsupported architecture {arch!r}; expected one of {ARCHITECTURES}")
    weights = tvm.get_model_weights(arch).IMAGENET1K_V1 if pretrained else None
    model = getattr(tvm, arch)(weights=weights)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(nn.Dropout(p=dropout, inplace=True), nn.Linear(in_features, num_classes))
    return model


def gradcam_layer(model: nn.Module) -> nn.Module:
    return model.get_submodule(GRADCAM_LAYER)


@dataclass
class Checkpoint:
    state_dict: dict
    meta: dict
    path: Path


def load_checkpoint(path: Path = config.CHECKPOINT_PATH) -> Checkpoint:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    return Checkpoint(payload["state_dict"], payload.get("meta", {}), path)


def instantiate(checkpoint: Checkpoint) -> nn.Module:
    meta = checkpoint.meta
    model = build_model(
        num_classes=len(meta.get("class_names", config.CLASS_NAMES)),
        dropout=meta.get("dropout", 0.3),
        arch=meta.get("arch", config.MODEL_ARCH),
    )
    model.load_state_dict(checkpoint.state_dict)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def fold_batchnorm(model: nn.Module) -> nn.Module:
    """A copy of an eval-mode model with every BatchNorm folded into the convolution just before it.

    Inference only: y = γ·(conv(x) − μ)/σ + β is rewritten as one convolution with scaled weights and a new bias, and
    the BatchNorm becomes an identity. EfficientNet's Conv2dNormActivation blocks hold each pair side by side in one
    Sequential."""
    from torch.nn.utils.fusion import fuse_conv_bn_eval

    folded = copy.deepcopy(model).eval()
    for module in folded.modules():
        if not isinstance(module, nn.Sequential):
            continue
        names = list(module._modules)
        for first, second in zip(names, names[1:]):
            conv, norm = module._modules[first], module._modules[second]
            if isinstance(conv, nn.Conv2d) and isinstance(norm, nn.BatchNorm2d):
                module._modules[first] = fuse_conv_bn_eval(conv, norm)
                module._modules[second] = nn.Identity()
    return folded


def count_batchnorm(model: nn.Module) -> int:
    return sum(isinstance(m, nn.BatchNorm2d) for m in model.modules())


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())

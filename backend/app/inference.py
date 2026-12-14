"""Model registry, preprocessing dispatch, classification and Grad-CAM.

All model and GPU work runs on one dedicated compute thread (``Engine.submit``).
cuDNN/cuBLAS keep per-thread handles and caches, so a fresh thread pays a large
one-off cost on its first forward pass; a single warmed-up thread keeps every
measured latency representative. It also serializes work, so request latencies
and benchmark runs never distort each other.
"""
from __future__ import annotations

import base64
import copy
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Callable, TypeVar

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from . import config
from . import cuda_kernels as kernels
from .model import GRADCAM_LAYER, Checkpoint, count_parameters, fold_batchnorm, gradcam_layer, instantiate, load_checkpoint
from .preprocessing import (
    FovBox,
    StepTimer,
    channel_stats,
    decode_rgb,
    denormalize,
    encode_jpeg,
    encode_png,
    normalized_preview,
    preprocess_reference,
    square_region,
    to_display,
)
from .store import StoredImage

VIRIDIS_STOPS = ["#440154", "#472d7b", "#3b528b", "#2c728e", "#21918c", "#28ae80", "#5ec962", "#addc30", "#fde725"]

IMPLEMENTATIONS = {
    "cpu_reference": "CPU reference (PyTorch tensor ops, float32)",
    "pytorch_cuda": "PyTorch GPU tensor ops",
    "custom_cuda": "Custom CUDA C++ kernel (fused)",
}

STEP_LABELS = {
    "fov_detection": ("Detect field of view", "Find rows and columns that contain the illuminated retina."),
    "crop_pad": ("Square crop + padding", "Cut a square around the retina; areas outside the image become black."),
    "resize": ("Resize to {size}×{size}", "Antialiased bilinear resampling to the model's input resolution."),
    "normalize": ("Normalize", "Scale to 0–1 and standardize each colour channel with ImageNet mean/std."),
    "fused_crop_resize_normalize": (
        "Fused crop + resize + normalize",
        "One CUDA kernel performs the square crop, antialiased resize and normalization in a single pass.",
    ),
}


T = TypeVar("T")


class ModelUnavailable(RuntimeError):
    pass


class DeviceUnavailable(RuntimeError):
    pass


def _viridis_lut() -> np.ndarray:
    stops = np.array([[int(h[i : i + 2], 16) for i in (1, 3, 5)] for h in VIRIDIS_STOPS], dtype=np.float32)
    xs = np.linspace(0, 1, len(stops))
    t = np.linspace(0, 1, 256)
    return np.stack([np.interp(t, xs, stops[:, c]) for c in range(3)], axis=1).round().astype(np.uint8)


VIRIDIS_LUT = _viridis_lut()


def data_url(payload: bytes, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode(payload).decode('ascii')}"


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class Engine:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.state = "not_loaded"  # not_loaded | loading | warming_up | ready | unavailable | failed
        self.detail = "The model has not been loaded yet."
        self.checkpoint: Checkpoint | None = None
        self._models: dict[tuple[str, str], nn.Module] = {}
        self._channels_last: dict[tuple[str, str], nn.Module] = {}  # GPU Lab "channels-last" option only
        self._folded: dict[tuple[str, str], nn.Module] = {}  # GPU Lab "folded layers": BatchNorm folded into the convs
        self._showcase: dict | None = None
        self.loaded_at: str | None = None
        self._graph1: tuple | None = None  # (CUDAGraph, static input, static output) for FP16 batch-1
        self._compiled: nn.Module | None = None  # torch.compile(mode="reduce-overhead") FP16 model
        self.compiled_shapes: set[int] = set()
        self._compiled_plain: nn.Module | None = None  # torch.compile(mode="default"): fusion without CUDA graphs
        self.compiled_plain_shapes: set[int] = set()
        # GPU Lab FP32 / TF32 combinations: (math, graphs) -> (compiled model, batch sizes compiled)
        self._compiled_fp32: dict[tuple[str, bool], tuple[nn.Module, set[int]]] = {}
        # Folded copies compiled for the GPU Lab: (precision, graphs) -> (compiled model, batch sizes compiled)
        self._compiled_folded: dict[tuple[str, bool], tuple[nn.Module, set[int]]] = {}
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="compute")

    def submit(self, fn: Callable[..., T], *args, **kwargs) -> T:
        """Run ``fn`` on the compute thread and wait for its result (exceptions propagate)."""
        return self._executor.submit(fn, *args, **kwargs).result()

    # ------------------------------------------------------------------ loading
    def load(self) -> None:
        path = config.CHECKPOINT_PATH
        if not path.exists():
            self.state = "unavailable"
            self.detail = (
                f"No trained checkpoint found at {path}. Train one with `python -m scripts.train` (see README)."
            )
            return
        self.state, self.detail = "loading", "Loading checkpoint…"
        try:
            ckpt = load_checkpoint(path)
            model = instantiate(ckpt)
            with self.lock:
                self.checkpoint = ckpt
                self._models = {("cpu", "fp32"): model}
                self._channels_last = {}
                self._folded = {}
                self._showcase = None
                self._graph1 = None
                self._compiled = self._compiled_plain = None
                self.compiled_shapes, self.compiled_plain_shapes = set(), set()
                self._compiled_fp32 = {}
                self._compiled_folded = {}
                if torch.cuda.is_available():
                    self._models[("cuda", "fp32")] = copy.deepcopy(model).to("cuda")
            self.state, self.detail = "warming_up", "Running warm-up passes (cuDNN autotuning)…"
            self.submit(self._warmup)
            self.state, self.detail = "ready", "Model loaded and warmed up."
            self.loaded_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        except Exception as exc:  # pragma: no cover - reported to the UI
            self.state, self.detail = "failed", f"Failed to load checkpoint: {exc}"

    def _warmup(self) -> None:
        """Forward passes for every model variant plus one Grad-CAM backward per device."""
        size = self.input_size
        with self.lock:
            if torch.cuda.is_available():
                self.model("cuda", "fp16")
            for (device, precision), model in list(self._models.items()):
                dtype = torch.float16 if precision == "fp16" else torch.float32
                x = torch.zeros(1, 3, size, size, device=device, dtype=dtype)
                with torch.inference_mode():
                    for _ in range(3 if device == "cuda" else 1):
                        model(x)
                if precision == "fp32":
                    xg = torch.zeros(1, 3, size, size, device=device, requires_grad=True)
                    with torch.enable_grad():
                        for _ in range(2 if device == "cuda" else 1):
                            torch.autograd.grad(model(xg)[0, 0], xg)
                _sync(torch.device(device))

    @property
    def ready(self) -> bool:
        return self.state in ("ready", "warming_up") and self.checkpoint is not None

    @property
    def meta(self) -> dict:
        return self.checkpoint.meta if self.checkpoint else {}

    @property
    def input_size(self) -> int:
        return int(self.meta.get("input_size", config.INPUT_SIZE))

    @property
    def class_names(self) -> list[str]:
        return list(self.meta.get("class_names", config.CLASS_NAMES))

    def model_info(self) -> dict:
        meta = self.meta
        val = meta.get("val_metrics") or {}
        info = {
            "state": self.state,
            "detail": self.detail,
            "name": meta.get("name", config.MODEL_NAME),
            "version": meta.get("version"),
            "arch": meta.get("arch", config.MODEL_ARCH),
            "input_size": self.input_size,
            "class_names": self.class_names,
            "checkpoint": config.CHECKPOINT_PATH.name if config.CHECKPOINT_PATH.exists() else None,
            "trained_at": meta.get("trained_at"),
            "loaded_at": self.loaded_at,
            "num_parameters": count_parameters(self._models[("cpu", "fp32")]) if self.ready else None,
            "best_epoch": meta.get("best_epoch"),
            # Data the network saw before IDRiD fine-tuning (e.g. DDR); its licence applies to the model.
            "pretraining": meta.get("pretraining"),
            "train_images": meta.get("train_images"),
            "excluded_from_training": meta.get("excluded_from_training"),
            # Models trained on several collections at once (scripts/train_joint.py): every source and the total.
            "training_sources": meta.get("training_sources"),
            "train_images_total": meta.get("train_images_total"),
            "crossval": {
                key: meta["crossval"].get(key)
                for key in ("folds", "n", "accuracy", "quadratic_weighted_kappa", "macro_f1", "balanced_accuracy")
            }
            if meta.get("crossval")
            else None,
            "validation": {
                "accuracy": val.get("accuracy"),
                "quadratic_weighted_kappa": val.get("quadratic_weighted_kappa"),
                "macro_f1": val.get("macro_f1"),
                "n": val.get("n"),
            }
            if val
            else None,
        }
        return info

    def model(self, device: str, precision: str = "fp32", channels_last: bool = False, folded: bool = False) -> nn.Module:
        if not self.ready:
            raise ModelUnavailable(self.detail)
        if device == "cuda" and not torch.cuda.is_available():
            raise DeviceUnavailable("CUDA is not available on this machine.")
        key = (device, precision)
        if folded:
            with self.lock:
                if key not in self._folded:
                    self.model(device, precision)  # same checks (FP16 is GPU-only)
                    # Folded in FP32 from the master copy, then converted: the FP16 copy rounds the folded weights once.
                    model = fold_batchnorm(self._models[("cpu", "fp32")]).to(device)
                    self._folded[key] = model.half() if precision == "fp16" else model
                return self._folded[key]
        if channels_last:
            with self.lock:
                if key not in self._channels_last:
                    base = self.model(device, precision)
                    self._channels_last[key] = copy.deepcopy(base).to(memory_format=torch.channels_last)
                return self._channels_last[key]
        with self.lock:
            if key not in self._models:
                model = copy.deepcopy(self._models[("cpu", "fp32")]).to(device)
                if precision == "fp16":
                    if device != "cuda":
                        raise DeviceUnavailable("FP16 inference is only offered on the GPU.")
                    model = model.half()
                self._models[key] = model
            return self._models[key]

    # ------------------------------------------------------------ preprocessing
    @staticmethod
    def resolve_device(requested: str | None) -> torch.device:
        requested = (requested or "auto").lower()
        if requested == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if requested == "cuda":
            if not torch.cuda.is_available():
                raise DeviceUnavailable("CUDA was requested but no CUDA device is available.")
            return torch.device("cuda")
        if requested == "cpu":
            return torch.device("cpu")
        raise ValueError(f"Unknown device '{requested}'. Use cpu, cuda or auto.")

    @staticmethod
    def implementation_for(device: torch.device) -> str:
        if device.type == "cpu":
            return "cpu_reference"
        return "custom_cuda" if kernels.status().state == "ready" else "pytorch_cuda"

    def _preprocess_tensor(self, item: StoredImage, device: torch.device, implementation: str):
        """Returns (1x3xSxS tensor, FovBox, step timings, transfer_ms)."""
        timer = StepTimer(device)
        src = torch.from_numpy(item.array)
        transfer_ms = 0.0
        if device.type == "cuda":
            with timer.step("transfer"):
                image = src.to(device)
            transfer_ms = timer.ms.pop("transfer")
        else:
            image = src
        if implementation == "custom_cuda":
            with timer.step("fov_detection"):
                bbox = kernels.fov_bbox(image)
            with timer.step("fused_crop_resize_normalize"):
                tensor = kernels.resize_normalize(image, bbox, size=self.input_size)
            values = bbox.tolist()
            box = FovBox(values[0], values[1], values[2], values[3], bool(values[4]))
        else:
            out = preprocess_reference(image, size=self.input_size, timer=timer)
            tensor, box = out.tensor, out.box
        return tensor.unsqueeze(0).contiguous(), box, dict(timer.ms), transfer_ms

    def preprocess(self, item: StoredImage, device: torch.device) -> dict:
        implementation = self.implementation_for(device)
        with self.lock:
            tensor, box, step_ms, transfer_ms = self._preprocess_tensor(item, device, implementation)
        region = square_region(box)
        size = self.input_size
        steps = []
        for key, ms in step_ms.items():
            label, description = STEP_LABELS[key]
            steps.append({"id": key, "label": label.format(size=size), "description": description, "ms": round(ms, 3)})
        display_src = denormalize(tensor[0])
        summary = {
            "image_id": item.id,
            "device": device.type,
            "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
            "implementation": implementation,
            "implementation_label": IMPLEMENTATIONS[implementation],
            "steps": steps,
            "transfer_ms": round(transfer_ms, 3),
            "compute_ms": round(sum(step_ms.values()), 3),
            "original_size": [item.width, item.height],
            "fov_box": box.as_list(),
            "fov_found": box.found,
            "square_region": {"x": region.x, "y": region.y, "side": region.side},
            "scale_factor": round(region.side / size, 4),
            "tensor": {
                "shape": list(tensor.shape),
                "dtype": str(tensor.dtype).replace("torch.", ""),
                "device": str(tensor.device),
                "stats": channel_stats(tensor[0]),
            },
            "resized_stats": channel_stats(display_src.clamp(0, 1)),
            "normalization": {"mean": list(config.IMAGENET_MEAN), "std": list(config.IMAGENET_STD)},
            "images": {
                "model_input": data_url(encode_jpeg(to_display(display_src), quality=92), "image/jpeg"),
                "normalized_preview": data_url(encode_jpeg(normalized_preview(tensor[0]), quality=92), "image/jpeg"),
            },
        }
        item.preprocessed[device.type] = {"tensor": tensor, "summary": summary}
        return summary

    def _ensure_preprocessed(self, item: StoredImage, device: torch.device) -> tuple[torch.Tensor, dict, bool]:
        cached = item.preprocessed.get(device.type)
        if cached is not None:
            return cached["tensor"], cached["summary"], False
        summary = self.preprocess(item, device)
        return item.preprocessed[device.type]["tensor"], summary, True

    # ----------------------------------------------------------- classification
    def _probabilities(self, probs: torch.Tensor) -> list[dict]:
        return [
            {
                "class_index": i,
                "class_name": name,
                "description": config.CLASS_DESCRIPTIONS[i] if i < len(config.CLASS_DESCRIPTIONS) else "",
                "probability": round(float(p), 6),
            }
            for i, (name, p) in enumerate(zip(self.class_names, probs.tolist()))
        ]

    def classify(self, item: StoredImage, device: torch.device, precision: str = "fp32") -> dict:
        with self.lock:
            tensor, pre_summary, performed = self._ensure_preprocessed(item, device)
            model = self.model(device.type, precision)
            x = tensor.half() if precision == "fp16" else tensor
            _sync(device)
            start = time.perf_counter()
            with torch.inference_mode():
                logits = model(x)
            _sync(device)
            inference_ms = (time.perf_counter() - start) * 1000.0
            probs = torch.softmax(logits.float(), dim=1)[0].cpu()
        pred = int(probs.argmax())
        result = {
            "image_id": item.id,
            "predicted_class": pred,
            "predicted_name": self.class_names[pred],
            "confidence": round(float(probs[pred]), 6),
            "probabilities": self._probabilities(probs),
            "model": {
                "name": self.meta.get("name", config.MODEL_NAME),
                "version": self.meta.get("version"),
                "arch": self.meta.get("arch"),
                "trained_at": self.meta.get("trained_at"),
            },
            "device": device.type,
            "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
            "precision": precision,
            "timing": {
                "inference_ms": round(inference_ms, 3),
                "preprocess_ms": pre_summary["compute_ms"],
                "transfer_ms": pre_summary["transfer_ms"],
                "preprocess_performed_in_request": performed,
                "preprocessing_implementation": pre_summary["implementation"],
            },
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        item.prediction = result
        return result

    # ------------------------------------------------------------------ Grad-CAM
    def gradcam(self, item: StoredImage, device: torch.device, target_class: int | None = None, alpha: float = 0.55) -> dict:
        num_classes = len(self.class_names)
        if target_class is not None and not 0 <= target_class < num_classes:
            raise ValueError(f"target_class must be between 0 and {num_classes - 1}")
        with self.lock:
            tensor, _, _ = self._ensure_preprocessed(item, device)
            model = self.model(device.type, "fp32")
            layer = gradcam_layer(model)
            captured: dict[str, torch.Tensor] = {}
            handle = layer.register_forward_hook(lambda _m, _i, out: captured.__setitem__("a", out))
            try:
                x = tensor.detach().clone().requires_grad_(True)
                _sync(device)
                start = time.perf_counter()
                with torch.enable_grad():
                    logits = model(x)
                    probs = torch.softmax(logits.detach().float(), dim=1)[0]
                    target = int(probs.argmax()) if target_class is None else int(target_class)
                    activations = captured["a"]
                    grads = torch.autograd.grad(logits[0, target], activations)[0]
                weights = grads.mean(dim=(2, 3), keepdim=True)
                cam = F.relu((weights * activations.detach()).sum(dim=1))[0]
                peak = float(cam.max())
                flat = peak <= 1e-12
                cam_norm = cam / peak if not flat else torch.zeros_like(cam)
                size = self.input_size
                up = F.interpolate(cam_norm[None, None], size=(size, size), mode="bilinear", align_corners=False)[0, 0]
                up = up.clamp(0, 1)
                _sync(device)
                elapsed = (time.perf_counter() - start) * 1000.0
            finally:
                handle.remove()
            up_np = up.cpu().numpy()
            grid = cam_norm.cpu().numpy()
            base = to_display(denormalize(tensor[0]).clamp(0, 1))
            probs_cpu = probs.cpu()

        heat_rgb = VIRIDIS_LUT[(up_np * 255).round().astype(np.uint8)]
        ramp = np.clip((up_np - 0.1) / 0.5, 0, 1)
        heat_rgba = np.dstack([heat_rgb, (ramp * 255).round().astype(np.uint8)])
        a = (alpha * ramp)[..., None]
        overlay = (base.astype(np.float32) * (1 - a) + heat_rgb.astype(np.float32) * a).round().astype(np.uint8)
        py, px = np.unravel_index(int(up_np.argmax()), up_np.shape)
        pred = int(probs_cpu.argmax())
        return {
            "image_id": item.id,
            "method": "Grad-CAM",
            "target_class": target,
            "target_name": self.class_names[target],
            "target_probability": round(float(probs_cpu[target]), 6),
            "predicted_class": pred,
            "predicted_name": self.class_names[pred],
            "layer": f"{GRADCAM_LAYER} (final convolutional block)",
            "cam_resolution": list(grid.shape),
            "cam_grid": np.round(grid, 3).tolist(),
            "flat": flat,
            "peak": {"x": int(px), "y": int(py)},
            "area_above_half": round(float((up_np >= 0.5).mean()), 4),
            "input_size": self.input_size,
            "device": device.type,
            "timing_ms": round(elapsed, 3),
            "colormap": {"name": "viridis", "stops": VIRIDIS_STOPS},
            "images": {
                "model_input": data_url(encode_jpeg(base, quality=92), "image/jpeg"),
                "heatmap": data_url(encode_png(heat_rgb), "image/png"),
                "heatmap_rgba": data_url(encode_png(heat_rgba), "image/png"),
                "overlay": data_url(encode_jpeg(overlay, quality=92), "image/jpeg"),
            },
        }

    # ------------------------------------------------------- device comparison
    # ------------------------------------------------- optimized GPU building blocks
    @staticmethod
    def can_gpu_decode(item: StoredImage) -> bool:
        """nvJPEG handles baseline JPEG and ignores EXIF orientation, so rotated images use the CPU path."""
        return torch.cuda.is_available() and item.format == "JPEG" and bool(item.data) and not item.exif_rotated

    @staticmethod
    def gpu_decode(item: StoredImage) -> torch.Tensor:
        """Decode the original JPEG on the GPU with nvJPEG; returns an HxWx3 strided CUDA view (no copy)."""
        from torchvision.io import ImageReadMode, decode_jpeg

        raw = torch.frombuffer(bytearray(item.data), dtype=torch.uint8)
        return decode_jpeg(raw, mode=ImageReadMode.RGB, device="cuda").permute(1, 2, 0)

    def graph_fp16_b1(self) -> tuple:
        """The FP16 forward pass at batch size 1 captured once as a CUDA graph (cached)."""
        if self._graph1 is None:
            model = self.model("cuda", "fp16")
            size = self.input_size
            with torch.inference_mode():
                static_in = torch.zeros(1, 3, size, size, device="cuda", dtype=torch.float16)
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        model(static_in)
                torch.cuda.current_stream().wait_stream(stream)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    static_out = model(static_in)
            torch.cuda.synchronize()
            self._graph1 = (graph, static_in, static_out)
        return self._graph1

    def compiled_fp16(self, graphs: bool = True) -> nn.Module:
        """FP16 model compiled by Inductor, with CUDA graphs (mode "reduce-overhead") or without (mode "default")."""
        if not graphs:
            if self._compiled_plain is None:
                self.compiled_fp16()  # same Dynamo/Inductor settings
                self._compiled_plain = torch.compile(self.model("cuda", "fp16"), mode="default", dynamic=False)
                self.compiled_plain_shapes = set()
            return self._compiled_plain
        if self._compiled is None:
            # One graph per input shape: batch sizes in the GPU Lab plus image sizes in the speed test. Past Dynamo's
            # default limit of 8 it would silently fall back to the uncompiled model.
            torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 32)
            # Inductor's channels-last layout sends the depthwise convolutions to an ATen kernel limited to 32-bit
            # indexing, which fails at batch 128 × 1024 px; keeping NCHW leaves them on cuDNN (and was faster at batch 16).
            torch._inductor.config.layout_optimization = False
            self._compiled = torch.compile(self.model("cuda", "fp16"), mode="reduce-overhead", dynamic=False)
            self.compiled_shapes = set()
        return self._compiled

    def compiled_fp32(self, math: str = "fp32", graphs: bool = True) -> tuple[nn.Module, set[int]]:
        """The FP32 model compiled by Inductor for the GPU Lab's FP32 / TF32 combinations, with the batch sizes compiled.

        FP32 and TF32 each compile their own copy of the model, so CUDA graphs recorded under one math mode are never
        replayed under the other (a recorded graph keeps the kernels chosen when it was recorded)."""
        key = (math, graphs)
        if key not in self._compiled_fp32:
            self.compiled_fp16()  # applies the shared Dynamo / Inductor settings
            base = copy.deepcopy(self.model("cuda", "fp32"))
            compiled = torch.compile(base, mode="reduce-overhead" if graphs else "default", dynamic=False)
            self._compiled_fp32[key] = (compiled, set())
        return self._compiled_fp32[key]

    def compiled_mode(self, precision: str, graphs: bool, folded: bool = False) -> tuple[nn.Module, set[int]]:
        """The compiled model for a GPU Lab mode with kernel fusion, and the input batch sizes it has compiled.

        Folded copies compile separately from the plain ones; FP32 and TF32 keep their own copies (compiled_fp32)."""
        if not folded:
            if precision == "fp16":
                return self.compiled_fp16(graphs=graphs), (self.compiled_shapes if graphs else self.compiled_plain_shapes)
            return self.compiled_fp32(precision, graphs=graphs)
        key = (precision, graphs)
        if key not in self._compiled_folded:
            self.compiled_fp16()  # applies the shared Dynamo / Inductor settings
            base = self.model("cuda", precision, folded=True)
            compiled = torch.compile(base, mode="reduce-overhead" if graphs else "default", dynamic=False)
            self._compiled_folded[key] = (compiled, set())
        return self._compiled_folded[key]

    def release_compiled(self) -> None:
        """Drop the compiled model and its CUDA-graph memory; it is rebuilt (from Inductor's disk cache) on next use."""
        with self.lock:
            self._compiled = self._compiled_plain = None
            self.compiled_shapes, self.compiled_plain_shapes = set(), set()
            self._compiled_fp32 = {}
            self._compiled_folded = {}
            torch._dynamo.reset()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # ------------------------------------------------------- device comparison
    def _cpu_decode_ms(self, item: StoredImage, repeats: int = 3) -> float | None:
        if not item.data:
            return None
        times = []
        for _ in range(repeats):
            start = time.perf_counter()
            decode_rgb(item.data)
            times.append((time.perf_counter() - start) * 1000.0)
        return statistics.median(times)

    def _time_pipeline(self, item: StoredImage, device: torch.device, precision: str, repeats: int, warmup: int) -> dict:
        """Eager pipeline from the decoded array: (upload) → preprocessing → forward pass."""
        model = self.model(device.type, precision)
        implementation = self.implementation_for(device)
        rows = []
        probs = None
        for i in range(warmup + repeats):
            tensor, _, step_ms, transfer_ms = self._preprocess_tensor(item, device, implementation)
            x = tensor.half() if precision == "fp16" else tensor
            _sync(device)
            start = time.perf_counter()
            with torch.inference_mode():
                logits = model(x)
            _sync(device)
            inference_ms = (time.perf_counter() - start) * 1000.0
            if i >= warmup:
                rows.append((0.0, transfer_ms, sum(step_ms.values()), inference_ms))
            probs = torch.softmax(logits.float(), dim=1)[0].cpu()
        return self._summarize_timing(rows, warmup, implementation, probs)

    def _time_optimized(self, item: StoredImage, repeats: int, warmup: int) -> dict:
        """Fully optimized GPU path from the file bytes: nvJPEG decode → fused kernel (FP16 output,
        reading the planar decode in place) → FP16 forward pass replayed from a CUDA graph."""
        device = torch.device("cuda")
        implementation = "custom_cuda" if kernels.status().state == "ready" else "pytorch_cuda"
        graph, static_in, static_out = self.graph_fp16_b1()
        gpu_decode = self.can_gpu_decode(item)
        rows = []
        probs = None
        with torch.inference_mode():
            for i in range(warmup + repeats):
                _sync(device)
                t0 = time.perf_counter()
                transfer_ms = 0.0
                if gpu_decode:
                    image = self.gpu_decode(item)
                    _sync(device)
                    t1 = time.perf_counter()
                else:
                    array = decode_rgb(item.data) if item.data else item.array
                    t_mid = time.perf_counter()
                    image = torch.from_numpy(array).to(device)
                    _sync(device)
                    t1 = time.perf_counter()
                    transfer_ms = (t1 - t_mid) * 1000.0
                    t1 = t_mid  # decode ends where the upload starts
                if implementation == "custom_cuda":
                    tensor, _ = kernels.preprocess(image, size=self.input_size, half=True)
                else:
                    tensor = preprocess_reference(image, size=self.input_size).tensor.half()
                _sync(device)
                t2 = time.perf_counter()
                static_in.copy_(tensor.unsqueeze(0))
                graph.replay()
                _sync(device)
                t3 = time.perf_counter()
                if i >= warmup:
                    decode_ms = (t1 - t0) * 1000.0
                    pre_ms = (t2 - t1) * 1000.0 - transfer_ms
                    rows.append((decode_ms, transfer_ms, pre_ms, (t3 - t2) * 1000.0))
                probs = torch.softmax(static_out.float(), dim=1)[0].cpu()
        timing = self._summarize_timing(rows, warmup, implementation, probs)
        timing["decoder"] = "nvJPEG (GPU)" if gpu_decode else "Pillow (CPU) — nvJPEG needs an unrotated JPEG"
        return timing

    @staticmethod
    def _summarize_timing(rows: list[tuple[float, float, float, float]], warmup: int, implementation: str, probs) -> dict:
        def med(idx: int) -> float:
            return round(statistics.median(r[idx] for r in rows), 3)

        totals = [sum(r) for r in rows]
        return {
            "decode_ms": med(0),
            "transfer_ms": med(1),
            "preprocess_ms": med(2),
            "inference_ms": med(3),
            "total_ms": round(statistics.median(totals), 3),
            "total_ms_min": round(min(totals), 3),
            "total_ms_max": round(max(totals), 3),
            "runs": len(rows),
            "warmup_runs": warmup,
            "preprocessing_implementation": implementation,
            "probs": probs,
        }

    def compare_devices(self, item: StoredImage, cpu_repeats: int = 5, gpu_repeats: int = 20) -> dict:
        configs = [("cpu_fp32", "cpu", "fp32", "CPU · FP32")]
        if torch.cuda.is_available():
            configs += [
                ("cuda_fp32", "cuda", "fp32", "CUDA · FP32"),
                ("cuda_fp16", "cuda", "fp16", "CUDA · FP16"),
                ("cuda_optimized", "cuda", "fp16", "CUDA · optimized"),
            ]
        results = []
        reference = None
        with self.lock:
            cpu_decode = self._cpu_decode_ms(item)
            for cid, dev, precision, label in configs:
                device = torch.device(dev)
                repeats = cpu_repeats if dev == "cpu" else gpu_repeats
                if cid == "cuda_optimized":
                    timing = self._time_optimized(item, repeats, warmup=3)
                else:
                    timing = self._time_pipeline(item, device, precision, repeats, warmup=1 if dev == "cpu" else 3)
                    # These paths start from the array decoded on the CPU at upload; add that measured cost.
                    timing["decode_ms"] = round(cpu_decode or 0.0, 3)
                    for key in ("total_ms", "total_ms_min", "total_ms_max"):
                        timing[key] = round(timing[key] + (cpu_decode or 0.0), 3)
                    timing["decoder"] = "Pillow (CPU)" if cpu_decode is not None else "not measured"
                probs = timing.pop("probs")
                if reference is None:
                    reference = probs
                pred = int(probs.argmax())
                results.append(
                    {
                        "id": cid,
                        "label": label,
                        "device": dev,
                        "device_name": torch.cuda.get_device_name(0) if dev == "cuda" else kernels_cpu_name(),
                        "precision": precision,
                        "batch_size": 1,
                        **timing,
                        "predicted_class": pred,
                        "predicted_name": self.class_names[pred],
                        "max_abs_prob_diff_vs_cpu": round(float((probs - reference).abs().max()), 6),
                    }
                )
        cpu = results[0]
        for row in results:
            row["speedup_vs_cpu_total"] = round(cpu["total_ms"] / row["total_ms"], 2) if row["total_ms"] else None
            row["speedup_vs_cpu_inference"] = (
                round(cpu["inference_ms"] / row["inference_ms"], 2) if row["inference_ms"] else None
            )
        return {
            "image_id": item.id,
            "cuda_available": torch.cuda.is_available(),
            "results": results,
            "notes": [
                "Each row times the per-image path from the uploaded file: JPEG/PNG decoding, host-to-device transfer "
                "(GPU only), preprocessing and the model forward pass, with device synchronization. Values are medians "
                "over the listed runs.",
                "CPU and eager GPU rows decode with Pillow on the CPU (measured once and shared). The optimized row decodes "
                "the JPEG on the GPU with nvJPEG, preprocesses with the custom kernel straight to FP16 and replays the "
                "FP16 network from a CUDA graph.",
                "Speedup = CPU median latency ÷ configuration median latency, same image and batch size 1.",
            ],
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }

    # ------------------------------------------------------------------ showcase
    def showcase(self, sample: dict, array: np.ndarray, data: bytes) -> dict:
        if self._showcase is not None and self._showcase.get("sample", {}).get("id") == sample["id"]:
            return self._showcase
        item = StoredImage(
            id=f"sample-{sample['id']}",
            filename=sample["file"],
            array=array,
            width=int(array.shape[1]),
            height=int(array.shape[0]),
            format="JPEG",
            size_bytes=len(data),
            sha256="",
            decode_ms=0.0,
        )
        device = self.resolve_device("auto")
        prediction = self.classify(item, device)
        cam = self.gradcam(item, device)
        self._showcase = {
            "available": True,
            "sample": sample,
            "prediction": {
                "predicted_class": prediction["predicted_class"],
                "predicted_name": prediction["predicted_name"],
                "confidence": prediction["confidence"],
            },
            "model": prediction["model"],
            "device": device.type,
            "images": {"model_input": cam["images"]["model_input"], "heatmap_rgba": cam["images"]["heatmap_rgba"]},
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        return self._showcase


def kernels_cpu_name() -> str:
    from .hardware import cpu_name

    return cpu_name()

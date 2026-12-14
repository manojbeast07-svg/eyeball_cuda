"""Hardware detection and numeric-precision policy."""
from __future__ import annotations

import functools
import os
import platform
import subprocess
import sys
from contextlib import contextmanager

import torch


def configure_precision() -> str:
    """Use strict IEEE FP32 on the GPU so "FP32" results really are FP32.

    By default cuDNN runs FP32 convolutions on TF32 tensor cores (10-bit
    mantissa) on Ampere and newer GPUs, which would blur the FP32 vs FP16
    comparison. Returns a human-readable description of the policy.
    """
    try:
        torch.backends.cudnn.conv.fp32_precision = "ieee"
        torch.backends.cuda.matmul.fp32_precision = "ieee"
    except (AttributeError, RuntimeError):
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = True
    return "Strict IEEE FP32 (TF32 disabled for convolutions and matmuls); cuDNN autotuning enabled."


def _fp32_math() -> tuple:
    try:
        return ("new", torch.backends.cudnn.conv.fp32_precision, torch.backends.cuda.matmul.fp32_precision)
    except AttributeError:
        return ("legacy", torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)


def _set_fp32_math(state: tuple) -> None:
    api, conv, matmul = state
    if api == "new":
        torch.backends.cudnn.conv.fp32_precision = conv
        torch.backends.cuda.matmul.fp32_precision = matmul
    else:
        torch.backends.cudnn.allow_tf32 = conv
        torch.backends.cuda.matmul.allow_tf32 = matmul


@contextmanager
def gpu_math(tf32: bool = False, cudnn_benchmark: bool = True):
    """GPU math settings for one benchmark step, restored afterwards (strict FP32 stays the server default).

    Safe to switch here because every inference runs on the Engine's single compute thread."""
    previous_math = _fp32_math()
    previous_benchmark = torch.backends.cudnn.benchmark
    try:
        torch.backends.cudnn.benchmark = cudnn_benchmark
        if tf32:
            _set_fp32_math(("new", "tf32", "tf32") if previous_math[0] == "new" else ("legacy", True, True))
        yield
    finally:
        torch.backends.cudnn.benchmark = previous_benchmark
        _set_fp32_math(previous_math)


@contextmanager
def cpu_threads(threads: int | None):
    """Intra-op CPU threads (PyTorch and OpenCV) for one benchmark step, restored afterwards. ``None`` keeps the default.

    Inter-op threads are not touched: PyTorch only accepts that setting once, before any inter-op work has started."""
    if not threads:
        yield
        return
    try:
        import cv2
    except ImportError:
        cv2 = None
    previous = torch.get_num_threads()
    previous_cv = cv2.getNumThreads() if cv2 is not None else None
    try:
        torch.set_num_threads(threads)
        if cv2 is not None:
            cv2.setNumThreads(threads)
        yield
    finally:
        torch.set_num_threads(previous)
        if cv2 is not None:
            cv2.setNumThreads(previous_cv)


@functools.lru_cache(maxsize=1)
def cpu_name() -> str:
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            for line in fh:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine() or "Unknown CPU"


@functools.lru_cache(maxsize=1)
def driver_version() -> str | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        return out.stdout.strip().splitlines()[0] or None
    except (OSError, subprocess.SubprocessError, IndexError):
        return None


def cpu_info() -> dict:
    return {
        "available": True,
        "name": cpu_name(),
        "architecture": platform.machine(),
        "logical_cores": os.cpu_count(),
        "torch_threads": torch.get_num_threads(),
    }


def cuda_info() -> dict:
    if not torch.cuda.is_available():
        reason = "PyTorch was built without CUDA support." if torch.version.cuda is None else "No CUDA device detected."
        return {"available": False, "reason": reason}
    props = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info(0)
    cap = (props.major, props.minor)
    return {
        "available": True,
        "name": props.name,
        "compute_capability": f"{props.major}.{props.minor}",
        "multiprocessors": props.multi_processor_count,
        "total_memory_mb": round(total / 2**20),
        "used_memory_mb": round((total - free) / 2**20),
        "driver_version": driver_version(),
        "cuda_runtime": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "fp16_supported": cap >= (5, 3),
        "tensor_cores": cap >= (7, 0),
        "bf16_supported": cap >= (8, 0),
        "cuda_graphs_supported": hasattr(torch.cuda, "CUDAGraph"),
        "device_count": torch.cuda.device_count(),
    }


def software_info() -> dict:
    import torchvision

    return {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "cuda_runtime": torch.version.cuda,
        "platform": platform.platform(terse=True),
    }

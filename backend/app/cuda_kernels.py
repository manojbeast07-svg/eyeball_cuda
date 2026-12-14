"""Builds and exposes the custom CUDA preprocessing extension.

The extension is JIT-compiled with ``torch.utils.cpp_extension.load`` (nvcc +
ninja) the first time it is needed and cached in ``TORCH_EXTENSIONS_DIR``.
Compilation runs in a background thread so the API stays responsive; the
status is reported to the UI exactly as it is (not built / building / ready /
failed / unavailable).
"""
from __future__ import annotations

import os
import shutil
import threading
import time
from dataclasses import dataclass
from types import ModuleType

import torch

from . import config

EXTENSION_NAME = "retinavision_cuda_preprocess"
SOURCES = [
    config.CUDA_EXT_DIR / "retina_preprocess.cpp",
    config.CUDA_EXT_DIR / "retina_preprocess_kernel.cu",
]


@dataclass
class KernelStatus:
    state: str  # unavailable | not_built | building | ready | failed
    detail: str
    build_seconds: float | None = None
    arch: str | None = None


_lock = threading.Lock()
_module: ModuleType | None = None
_status = KernelStatus("not_built", "The extension has not been compiled yet.")
_thread: threading.Thread | None = None


def _nvcc_path() -> str | None:
    cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if cuda_home and os.path.exists(os.path.join(cuda_home, "bin", "nvcc")):
        return os.path.join(cuda_home, "bin", "nvcc")
    try:
        from torch.utils.cpp_extension import CUDA_HOME

        if CUDA_HOME and os.path.exists(os.path.join(CUDA_HOME, "bin", "nvcc")):
            return os.path.join(CUDA_HOME, "bin", "nvcc")
    except Exception:  # pragma: no cover - defensive
        pass
    return shutil.which("nvcc")


def status() -> KernelStatus:
    with _lock:
        return KernelStatus(**_status.__dict__)


def module() -> ModuleType | None:
    return _module


def _build() -> None:
    global _module, _status
    if not torch.cuda.is_available():
        with _lock:
            _status = KernelStatus("unavailable", "CUDA is not available on this machine.")
        return
    if _nvcc_path() is None:
        with _lock:
            _status = KernelStatus("unavailable", "nvcc (CUDA toolkit) was not found, so the kernel cannot be compiled.")
        return
    major, minor = torch.cuda.get_device_capability(0)
    arch = f"{major}.{minor}"
    with _lock:
        _status = KernelStatus("building", "Compiling CUDA C++ sources with nvcc…", arch=arch)
    start = time.perf_counter()
    try:
        from torch.utils.cpp_extension import load

        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", arch)
        build_dir = config.TORCH_EXTENSIONS_DIR / EXTENSION_NAME
        build_dir.mkdir(parents=True, exist_ok=True)
        mod = load(
            name=EXTENSION_NAME,
            sources=[str(s) for s in SOURCES],
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3", "-lineinfo"],
            build_directory=str(build_dir),
            verbose=False,
        )
        elapsed = time.perf_counter() - start
        _module = mod
        detail = (
            f"Loaded from the build cache (sm_{major}{minor})."
            if elapsed < 5
            else f"Compiled with nvcc for sm_{major}{minor} and loaded."
        )
        with _lock:
            _status = KernelStatus("ready", detail, build_seconds=round(elapsed, 1), arch=arch)
    except Exception as exc:  # compilation or import failure
        message = str(exc).strip().splitlines()
        tail = "\n".join(message[-12:]) if message else repr(exc)
        with _lock:
            _status = KernelStatus("failed", f"Compilation failed: {tail}", arch=arch)


def ensure_built(background: bool = True) -> None:
    """Start compiling (once). With ``background=False`` blocks until done."""
    global _thread
    with _lock:
        if _status.state in ("ready", "unavailable") or (_thread is not None and _thread.is_alive()):
            thread = _thread
        else:
            thread = threading.Thread(target=_build, name="cuda-ext-build", daemon=True)
            _thread = thread
            thread.start()
    if not background and thread is not None:
        thread.join()


def fov_min_counts(height: int, width: int) -> tuple[int, int]:
    from .preprocessing import fov_min_counts as _counts

    return _counts(height, width, config.FOV_MIN_FRACTION)


def preprocess(
    image: torch.Tensor, *, size: int = config.INPUT_SIZE, half: bool = False, block_threads: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the fused kernel. Returns (3xSxS tensor, int32 bbox [x0, y0, x1, y1, found]) on device.

    ``block_threads`` sets the resize/normalize kernel's block size (0 = the default 16 x 16 launch)."""
    mod = _module
    if mod is None:
        raise RuntimeError("Custom CUDA kernel is not available: " + status().detail)
    height, width = int(image.shape[0]), int(image.shape[1])
    row_min, col_min = fov_min_counts(height, width)
    out, bbox = mod.preprocess(
        image,
        config.FOV_THRESHOLD,
        row_min,
        col_min,
        size,
        list(config.IMAGENET_MEAN),
        list(config.IMAGENET_STD),
        half,
        block_threads,
    )
    return out, bbox


def fov_bbox(image: torch.Tensor) -> torch.Tensor:
    mod = _module
    if mod is None:
        raise RuntimeError("Custom CUDA kernel is not available")
    height, width = int(image.shape[0]), int(image.shape[1])
    row_min, col_min = fov_min_counts(height, width)
    return mod.fov_bbox(image, config.FOV_THRESHOLD, row_min, col_min)


def resize_normalize(
    image: torch.Tensor, bbox: torch.Tensor, *, size: int = config.INPUT_SIZE, half: bool = False, block_threads: int = 0
) -> torch.Tensor:
    mod = _module
    if mod is None:
        raise RuntimeError("Custom CUDA kernel is not available")
    return mod.resize_normalize(
        image, bbox, size, list(config.IMAGENET_MEAN), list(config.IMAGENET_STD), half, block_threads
    )


def max_block_threads(half: bool = False) -> int | None:
    """Largest block size resize_normalize_kernel can launch with on this GPU (None when the kernel is not loaded)."""
    mod = _module
    if mod is None:
        return None
    return int(mod.resize_normalize_max_threads(half))

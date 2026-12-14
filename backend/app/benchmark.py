"""Background benchmark runner for the GPU Lab.

A run is a list of (configuration, batch size) model measurements plus optional extras: a preprocessing comparison, an
end-to-end throughput test and a threads-per-block sweep of the custom CUDA kernel. Runs execute sequentially on the
Engine's single compute thread and are persisted as JSON after every step, so the UI only ever shows results that were
actually measured. Timing, noise and validation rules are documented in CLAUDE.md and in `options()`.
"""
from __future__ import annotations

import gc
import importlib.util
import io
import json
import math
import os
import random
import secrets
import statistics
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import config
from . import cuda_kernels as kernels
from . import telemetry
from .hardware import cpu_info, cuda_info, gpu_math, software_info
from .hardware import cpu_threads as cpu_threads_ctx
from .inference import Engine
from .model import count_batchnorm
from .preprocessing import (
    decode_rgb,
    encode_jpeg,
    fov_bbox,
    fov_min_counts,
    preprocess_reference,
    square_region,
    to_display,
    validate_and_decode,
)

# Execution modes. `reference` is the mode a speedup is measured against (each optimization against the step below it).
MODEL_CONFIGS = {
    "cpu_fp32": {
        "label": "CPU FP32",
        "device": "cpu",
        "precision": "fp32",
        "graphs": False,
        "reference": None,
        "description": "PyTorch eager inference on the CPU in 32-bit floating point — the baseline.",
    },
    "cuda_fp32": {
        "label": "GPU FP32",
        "device": "cuda",
        "precision": "fp32",
        "graphs": False,
        "reference": "cpu_fp32",
        "description": "PyTorch eager inference on the GPU in strict IEEE FP32 (TF32 disabled) — the unoptimized GPU path.",
    },
    "cuda_tf32": {
        "label": "GPU TF32",
        "device": "cuda",
        "precision": "tf32",
        "graphs": False,
        "reference": "cuda_fp32",
        "description": "FP32 tensors, but convolutions and matrix products use TF32 tensor cores (10-bit mantissa). "
        "Switched on for this step only.",
    },
    "cuda_fp16": {
        "label": "GPU FP16",
        "device": "cuda",
        "precision": "fp16",
        "graphs": False,
        "reference": "cuda_fp32",
        "description": "Weights and activations in 16-bit floating point (model.half()); uses tensor cores.",
    },
    "cuda_graphs_fp16": {
        "label": "GPU FP16 + CUDA Graphs",
        "device": "cuda",
        "precision": "fp16",
        "graphs": True,
        "reference": "cuda_fp16",
        "description": "The FP16 forward pass is captured once per batch size as a CUDA graph and replayed with a single "
        "launch. Capture time is reported separately.",
    },
    "cuda_fusion_fp16": {
        "label": "GPU FP16 + kernel fusion",
        "device": "cuda",
        "precision": "fp16",
        "graphs": False,
        "compile": "default",
        "reference": "cuda_fp16",
        "description": "torch.compile (mode \"default\"): Inductor fuses element-wise operations into fewer Triton kernels, "
        "without CUDA graphs. Fusion is the compiler's choice, not guaranteed for every operation. Each new batch size "
        "compiles once (about 10–25 s), reported separately.",
    },
    "cuda_compile_fp16": {
        "label": "Stacked: FP16 + fusion + CUDA Graphs",
        "device": "cuda",
        "precision": "fp16",
        "graphs": False,
        "compile": "reduce-overhead",
        "reference": "cuda_fp16",
        "description": "torch.compile (mode \"reduce-overhead\"): the fused FP16 model replayed as CUDA graphs at every batch "
        "size. Graph recording needs extra memory, so large batches can run out of it — reported, never replaced by "
        "another mode.",
    },
}
for _cfg in MODEL_CONFIGS.values():
    _cfg["preset"] = True

# Combinations the optimization switches can build besides the presets: FP32 or TF32 maths with CUDA Graphs, kernel
# fusion, or both. Each is compared with its own eager precision.
for _math, _name in (("fp32", "FP32"), ("tf32", "TF32")):
    _eager = f"cuda_{_math}"
    MODEL_CONFIGS[f"cuda_graphs_{_math}"] = {
        "label": f"GPU {_name} + CUDA Graphs",
        "device": "cuda",
        "precision": _math,
        "graphs": True,
        "reference": _eager,
        "preset": False,
        "description": f"The {_name} forward pass captured once per batch size as a CUDA graph and replayed.",
    }
    MODEL_CONFIGS[f"cuda_fusion_{_math}"] = {
        "label": f"GPU {_name} + kernel fusion",
        "device": "cuda",
        "precision": _math,
        "graphs": False,
        "compile": "default",
        "reference": _eager,
        "preset": False,
        "description": f"torch.compile (mode \"default\") of the {_name} model: Inductor kernel fusion, no CUDA graphs.",
    }
    MODEL_CONFIGS[f"cuda_stacked_{_math}"] = {
        "label": f"GPU {_name} + fusion + CUDA Graphs",
        "device": "cuda",
        "precision": _math,
        "graphs": False,
        "compile": "reduce-overhead",
        "reference": _eager,
        "preset": False,
        "description": f"torch.compile (mode \"reduce-overhead\") of the {_name} model: fusion replayed as CUDA graphs.",
    }
# Two more switches for every FP32 / FP16 mode (the showcase's "folded layers" and "cache-sized groups"); each variant
# is compared with the same mode without them.
FOLD_SUFFIX, GROUPS_SUFFIX = "_fold", "_groups"
for _base in [c for c in list(MODEL_CONFIGS) if c != "cpu_fp32" and MODEL_CONFIGS[c]["precision"] in ("fp32", "fp16")]:
    _cfg = MODEL_CONFIGS[_base]
    for _fold, _groups in ((True, False), (False, True), (True, True)):
        _extra = []
        if _fold:
            _extra.append("every BatchNorm folded into the convolution before it")
        if _groups:
            _extra.append("the batch run in cache-sized groups of images")
        MODEL_CONFIGS[_base + (FOLD_SUFFIX if _fold else "") + (GROUPS_SUFFIX if _groups else "")] = {
            **_cfg,
            "label": _cfg["label"] + (" + folded BN" if _fold else "") + (" + cache-sized groups" if _groups else ""),
            "fold": _fold,
            "groups": _groups,
            "reference": _base,
            "preset": False,
            "description": f"{_cfg['label']}, with {' and '.join(_extra)}.",
        }
PREPROCESS_CONFIG = "preprocessing"
PIPELINE_CONFIG = "pipeline"

CPU_TIME_BUDGET_S = 12.0
GPU_LAB_ITERATIONS = 10  # the GPU Lab's default: GPU modes are timed 10 times (milliseconds each), the CPU once
CPU_MIN_ITERATIONS = 3
CPU_MAX_ITERATIONS = 10
# Threads-per-block sweep of the custom resize/normalize kernel (the only kernel here whose launch shape is ours).
KERNEL_SWEEP_CONFIG = "kernel_sweep"
KERNEL_BLOCK_CONFIG = "kernel_block"  # the same kernel at the one block size chosen with the slider
KERNEL_CONFIGS = (KERNEL_SWEEP_CONFIG, KERNEL_BLOCK_CONFIG)
TPB_PRESETS = [32, 64, 128, 256]  # 256 is this kernel's launch limit on the L40S; larger blocks cannot launch
SWEEP_DISTINCT_IMAGES = 16  # decoded on the GPU once per run and cycled through
# Every run draws its own random images (seed in run["inputs"]) from all IDRiD retina images, so no run is tied to one
# fixed set; every step of a run uses the same draw, so the modes in it are compared on identical images.
IMAGE_SPLITS = ("train", "val", "test")

# Noise rule (also in CLAUDE.md and exposed by options()["noise_rule"] for the UI).
NOISE_MIN_RUNS = 5  # fewer timed runs: the spread cannot be estimated, assume NOISE_ASSUMED_REL of the median
NOISE_ASSUMED_REL = 0.10
NOISE_REL_FLOOR = 0.01
TIMER_RESOLUTION_MS = 0.001  # CUDA events resolve about 0.5 µs; also the smallest denominator a speedup may use
NOISE_GAP_FACTOR = 2.0
NOISE_MIN_REL_GAP = 0.03

# Reduced-precision / optimized outputs are compared with strict GPU FP32 on the same batch.
PROB_TOLERANCE = 0.02
# CPU steps: skip a batch whose estimated peak RAM exceeds this share of the memory available (a host out-of-memory
# kill would take the whole server down, unlike a CUDA OOM, which is catchable).
HOST_MEMORY_FRACTION = 0.8
HOST_MEMORY_SAFETY = 1.25
H2D_COPIES = 3
CPU_LONG_STEP_S = 36.0  # large batches: stop after this long even before CPU_MIN_ITERATIONS
PRE_CPU_ITERATIONS = 10
PRE_GPU_ITERATIONS = 50
# End-to-end throughput: JPEG bytes in memory -> predicted grades, in batches.
PIPELINE_BATCH = 16
PIPELINE_IMAGES = 96
PIPELINE_CPU_IMAGES = 16
PIPELINE_PASSES = {"cuda_fp32": 2, "cuda_fp32_threads": 3, "cuda_optimized": 5}

# The simple speed test: one speed-up at a time (the ladder), then CPU / basic GPU / enhanced GPU across photo sizes.
LADDER_CONFIG = "ladder"
SIZES_CONFIG = "sizes"
SPEED_CONFIGS = (LADDER_CONFIG, SIZES_CONFIG)
SPEED_BATCH = 16
SPEED_GPU_PHOTOS = 48  # three batches per GPU measurement
SPEED_CPU_PHOTOS = 16  # one batch: the CPU is about 100x slower
SPEED_PASSES = 3
SPEED_SIZES = [256, 512, 768, 1024, 1536, 2048]
# Cumulative: each rung keeps everything above it and adds one speed-up.
LADDER_RUNGS = [
    ("cpu", "CPU", "Pillow decode, CPU reference preprocessing, FP32 PyTorch on the CPU"),
    ("basic", "Basic GPU", "Pillow decode on one CPU thread → copy to the GPU → PyTorch GPU preprocessing → FP32"),
    ("gpu_decode", "+ GPU image decoding", "Batched nvJPEG decoding on the GPU instead of Pillow on the CPU"),
    ("kernel", "+ Custom CUDA kernel", "The fused crop + resize + normalize kernel instead of PyTorch GPU ops"),
    ("fp16", "+ 16-bit maths", "FP16 weights and activations on tensor cores instead of strict FP32"),
    ("compile", "+ Compiled, recorded work", "torch.compile (Inductor kernel fusion) with CUDA graphs, mode reduce-overhead"),
]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class BenchmarkCancelled(Exception):
    """Raised between timed runs when the run was cancelled; the step's partial timings are discarded."""


class HostMemoryLimit(RuntimeError):
    """A CPU step would need more RAM than is safely available."""


class UnsupportedSetting(RuntimeError):
    """The requested setting cannot run on this hardware (e.g. a block size above the kernel's limit)."""


def latency_stats(times_ms: list[float]) -> tuple[dict, dict]:
    """Summary statistics of timed runs (ms) and their noise floor (see the noise rule in CLAUDE.md)."""
    median = statistics.median(times_ms)
    mad = statistics.median(abs(t - median) for t in times_ms)
    robust_sd = 1.4826 * mad
    enough = len(times_ms) >= NOISE_MIN_RUNS
    floor = max(robust_sd, NOISE_REL_FLOOR * median, TIMER_RESOLUTION_MS) if enough else NOISE_ASSUMED_REL * median
    stats = {
        "median": round(median, 4),
        "mean": round(statistics.fmean(times_ms), 4),
        "min": round(min(times_ms), 4),
        "max": round(max(times_ms), 4),
        "p95": round(float(np.percentile(times_ms, 95)), 4),
        "std": round(statistics.pstdev(times_ms), 4),
        "mad": round(mad, 4),
    }
    noise = {
        "samples": len(times_ms),
        "enough_samples": enough,
        "robust_sd_ms": round(robust_sd, 4) if enough else None,
        "floor_ms": round(floor, 4),
        "basis": "measured" if enough else "assumed",
    }
    return stats, noise


def compare(base: dict | None, result: dict) -> dict | None:
    """Speedup of `result` over `base` with the noise rule applied; None when there is nothing to compare with."""
    if base is None or base is result:
        return None
    b, m = base["latency_ms"]["median"], result["latency_ms"]["median"]
    out = {"baseline": base["config"], "baseline_ms": b}
    if b is None or m is None or b < TIMER_RESOLUTION_MS or m < TIMER_RESOLUTION_MS:
        return {**out, "speedup": None, "meaningful": False, "verdict": "invalid",
                "reason": "A median is missing or below the timer resolution."}
    floor_b = (base.get("noise") or {}).get("floor_ms") or NOISE_ASSUMED_REL * b
    floor_m = (result.get("noise") or {}).get("floor_ms") or NOISE_ASSUMED_REL * m
    gap = abs(b - m)
    threshold = max(NOISE_GAP_FACTOR * max(floor_b, floor_m), NOISE_MIN_REL_GAP * min(b, m))
    meaningful = gap > threshold
    return {
        **out,
        "speedup": round(b / m, 3),
        "meaningful": meaningful,
        "verdict": ("faster" if m < b else "slower") if meaningful else "within_noise",
        "gap_ms": round(gap, 4),
        "threshold_ms": round(threshold, 4),
    }


def _proc_status_kb(field: str) -> int | None:
    try:
        with open("/proc/self/status", encoding="ascii") as fh:
            for line in fh:
                if line.startswith(field + ":"):
                    return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        pass
    return None


def _mem_available_bytes() -> int | None:
    try:
        with open("/proc/meminfo", encoding="ascii") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def _reset_peak_rss() -> bool:
    try:
        with open("/proc/self/clear_refs", "w", encoding="ascii") as fh:  # "5" resets VmHWM (Linux ≥ 4.0)
            fh.write("5")
        return True
    except OSError:
        return False


class _StageClock:
    """Wall time per pipeline stage. When enabled, the GPU is synchronized at every stage boundary so each stage's
    work is attributed to it; disabled clocks cost nothing, which is how throughput passes are timed."""

    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled
        self.sync = enabled and torch.cuda.is_available()
        self.totals: dict[str, float] = {}
        self._t = 0.0

    def start(self) -> None:
        if self.enabled:
            if self.sync:
                torch.cuda.synchronize()
            self._t = time.perf_counter()

    def mark(self, stage: str) -> None:
        if self.enabled:
            if self.sync:
                torch.cuda.synchronize()
            now = time.perf_counter()
            self.totals[stage] = self.totals.get(stage, 0.0) + now - self._t
            self._t = now


def _timing_policy() -> list[str]:
    return [
        "GPU: CUDA events around the forward pass on a batch already on the GPU, synchronized before each timed run. "
        "CPU: wall-clock time (perf_counter) around the forward pass on a batch already in RAM.",
        "Excluded from both: JPEG decoding, preprocessing and the host-to-device copy. The copy of the batch is timed "
        "separately (CUDA events, pageable host memory) and shown next to the CPU comparison.",
        "CUDA Graphs: the copy of the batch into the graph's static input buffer is inside the timing; capture is not. "
        "torch.compile: compilation (once per batch size, or per group size) and graph recording happen before timing "
        "and are reported separately. Cache-sized groups run the batch as several forward passes inside one timed run.",
        f"Each GPU mode is timed {GPU_LAB_ITERATIONS} times (enough for a measured noise floor) and the CPU once, after "
        "untimed warm-up runs on the GPU (at least 3 for torch.compile) that keep one-time start-up work, such as cuDNN "
        "choosing its algorithms or recording a CUDA graph, out of the timing. "
        f"The CPU warms up on one image. With more timed runs (API only), CPU runs stop after {CPU_TIME_BUDGET_S:.0f} s "
        f"once {CPU_MIN_ITERATIONS} are done, after {CPU_LONG_STEP_S:.0f} s in any case, and at {CPU_MAX_ITERATIONS} at "
        "most — the number actually completed is recorded.",
        "Median is the primary latency; min, max, standard deviation and MAD are kept. Throughput = batch size ÷ median.",
    ]


def options(engine: Engine) -> dict:
    cuda = cuda_info()
    kernel = kernels.status()
    model_ok = engine.ready
    model_reason = None if model_ok else f"Model unavailable: {engine.detail}"
    has_triton = importlib.util.find_spec("triton") is not None
    configs = []
    for cid, cfg in MODEL_CONFIGS.items():
        reason = model_reason
        if reason is None and cfg["device"] == "cuda" and not cuda.get("available"):
            reason = f"Requires an NVIDIA GPU: {cuda.get('reason', 'CUDA unavailable')}"
        if reason is None and cfg["precision"] == "fp16" and not cuda.get("fp16_supported", False):
            reason = "This GPU does not support FP16 arithmetic."
        if reason is None and cfg["precision"] == "tf32" and not cuda.get("bf16_supported", False):
            reason = "TF32 tensor cores need an Ampere or newer GPU (compute capability 8.0+)."
        if reason is None and cfg["graphs"] and not cuda.get("cuda_graphs_supported", False):
            reason = "CUDA Graphs are not supported by this PyTorch build."
        if reason is None and cfg.get("compile") and not has_triton:
            reason = "torch.compile needs Triton to generate GPU kernels (pip install triton)."
        configs.append(
            {
                "id": cid,
                "label": cfg["label"],
                "kind": "model",
                "device": cfg["device"],
                "precision": cfg["precision"],
                "reference": cfg["reference"],
                "preset": cfg["preset"],
                "graphs": bool(cfg["graphs"] or cfg.get("compile") == "reduce-overhead"),
                "compile": cfg.get("compile"),
                "fold": bool(cfg.get("fold")),
                "groups": bool(cfg.get("groups")),
                "description": cfg["description"],
                "available": reason is None,
                "reason": reason,
            }
        )
    pre_reason = None
    if kernel.state != "ready":
        pre_reason = {
            "building": "The custom CUDA kernel is compiling. This option unlocks when the build finishes.",
            "not_built": "The custom CUDA kernel has not been compiled yet.",
        }.get(kernel.state, kernel.detail)
    configs.append(
        {
            "id": PREPROCESS_CONFIG,
            "label": "Custom CUDA preprocessing",
            "kind": "preprocessing",
            "device": "cuda",
            "precision": "fp32",
            "reference": None,
            "description": (
                "Compares the CPU reference, an optimized OpenCV CPU path, PyTorch GPU ops and the custom fused "
                "CUDA kernel on a full-resolution fundus image."
            ),
            "available": pre_reason is None,
            "reason": pre_reason,
        }
    )
    pipe_reason = model_reason
    if pipe_reason is None and not cuda.get("available"):
        pipe_reason = f"Requires an NVIDIA GPU: {cuda.get('reason', 'CUDA unavailable')}"
    configs.append(
        {
            "id": PIPELINE_CONFIG,
            "label": "End-to-end throughput",
            "kind": "pipeline",
            "device": "cuda",
            "precision": "fp16",
            "reference": None,
            "description": (
                f"Grades {PIPELINE_IMAGES} full-resolution JPEG images from file bytes to predicted grades in batches of "
                f"{PIPELINE_BATCH}: CPU, the standard GPU path, GPU with parallel CPU decoding, and the fully optimized GPU "
                "path (about 30 s)."
            ),
            "available": pipe_reason is None,
            "reason": pipe_reason,
        }
    )
    max_tpb = kernels.max_block_threads() if kernel.state == "ready" else None
    configs.append(
        {
            "id": KERNEL_SWEEP_CONFIG,
            "label": "Threads-per-block sweep",
            "kind": "kernel_sweep",
            "device": "cuda",
            "precision": "fp32",
            "reference": None,
            "description": (
                "Times the custom resize/normalize CUDA kernel at every block-size preset for the selected batch of "
                "images and checks that its output is identical to the default 16 × 16 launch. Applies to that "
                "preprocessing kernel only: the network's PyTorch/cuDNN kernels choose their own launch shapes."
            ),
            "available": pre_reason is None,
            "reason": pre_reason,
        }
    )
    configs.append(
        {
            "id": KERNEL_BLOCK_CONFIG,
            "label": "Custom kernel at the chosen block size",
            "kind": "kernel_block",
            "device": "cuda",
            "precision": "fp32",
            "reference": None,
            "description": "Times the custom resize/normalize CUDA kernel at the threads-per-block value set with the slider, for "
            "the selected batch of images, and checks its output against the default 16 × 16 launch.",
            "available": pre_reason is None,
            "reason": pre_reason,
        }
    )
    model_defaults = [
        c["id"] for c in configs if c["kind"] == "model" and c["available"] and c["preset"] and c["id"] != "cuda_tf32"
    ]
    logical = os.cpu_count() or 1
    tele = telemetry.status()
    return {
        "configs": configs,
        "batch_sizes": config.BENCHMARK_BATCH_SIZES,
        "experiment_batch_sizes": config.EXPERIMENT_BATCH_CHOICES,
        "defaults": {
            "configs": model_defaults,
            "batch_sizes": [config.EXPERIMENT_BATCH_SIZE],
            "iterations": GPU_LAB_ITERATIONS,  # GPU modes: enough timed runs for a measured noise floor; the API accepts up to 200
            "cpu_iterations": 1,  # the CPU baseline is timed once (it is far slower; its gap to the GPU is never close)
            "warmup": 5,
            "cpu_threads": torch.get_num_threads(),
            "threads_per_block": 256,
            "channels_last": False,
            "cudnn_benchmark": True,
        },
        "limits": {
            "iterations": [1, 200],
            "warmup": [1, 50],
            "cpu_threads": [1, logical],
            "threads_per_block": {"presets": TPB_PRESETS, "min": 32, "max": max_tpb or 1024, "multiple_of": 32},
        },
        "cpu": {
            "name": cpu_info()["name"],
            "logical_cores": logical,
            "default_threads": torch.get_num_threads(),
            "interop_threads": torch.get_num_interop_threads(),
            "interop_note": "Inter-op threads are fixed when the server starts: PyTorch only allows setting them once, "
            "before any parallel work.",
        },
        "kernel": {
            "state": kernel.state,
            "name": "resize_normalize_kernel",
            "default_block": [16, 16],
            "block_rule": "32 × (threads ÷ 32): one warp wide, threads ÷ 32 rows tall",
            "max_threads_per_block": max_tpb,
        },
        "telemetry": tele,
        "noise_rule": {
            "min_runs": NOISE_MIN_RUNS,
            "assumed_rel": NOISE_ASSUMED_REL,
            "rel_floor": NOISE_REL_FLOOR,
            "timer_resolution_ms": TIMER_RESOLUTION_MS,
            "gap_factor": NOISE_GAP_FACTOR,
            "min_rel_gap": NOISE_MIN_REL_GAP,
            "text": f"Noise floor = max(1.4826 × MAD, {NOISE_REL_FLOOR:.0%} of the median, {TIMER_RESOLUTION_MS * 1000:.0f} µs) "
            f"with at least {NOISE_MIN_RUNS} timed runs, otherwise an assumed {NOISE_ASSUMED_REL:.0%} of the median. Two "
            f"medians differ meaningfully only if the gap exceeds {NOISE_GAP_FACTOR:g} × the larger floor and "
            f"{NOISE_MIN_REL_GAP:.0%} of the faster median.",
        },
        "validation": {
            "reference": "GPU FP32 (strict IEEE) on the same batch",
            "metric": "max |Δ probability|",
            "tolerance": PROB_TOLERANCE,
            "note": "Numerical difference from FP32, not classification accuracy.",
        },
        "timing_policy": _timing_policy(),
        "cpu_policy": _timing_policy()[3],
    }


class RunConflict(RuntimeError):
    pass


class BenchmarkManager:
    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        self.dir: Path = config.BENCHMARK_DIR
        self.dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._runs: dict[str, dict] = {}
        self._active: str | None = None
        self._cancel: set[str] = set()
        self._image_pool: list[dict] | None = None  # every retina image available to the benchmarks (original JPEGs)
        self._image_u8: dict[str, torch.Tensor] = {}  # preprocessed at the model's input size (uint8), by image id
        self._image_u8_size: int | None = None
        self._run_seed: int | None = None  # the active run's image draw
        self._run_need = 0  # distinct images the active run's model steps need (its largest batch)
        self._inputs: tuple[torch.Tensor, str] | None = None  # the active run's model-step images
        self._jpegs: dict | None = None
        self._size_blobs: dict[int, list[bytes]] = {}
        self._ladder_probs: dict[str, dict[str, torch.Tensor]] = {}
        self._sweep: dict | None = None  # GPU-decoded photographs for the threads-per-block sweep (one run)
        self._cpu_bytes_per_image: float | None = None  # peak RSS per image of a CPU forward pass (measured once)
        self._group_plans: dict[tuple, dict] = {}  # cache-sized groups per (precision, folded, input size)
        self._load_history()

    # ---------------------------------------------------------------- storage
    def _load_history(self) -> None:
        for path in sorted(self.dir.glob("*.json")):
            try:
                run = json.loads(path.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            if run.get("status") in ("queued", "running"):
                run["status"] = "interrupted"
                run["error"] = "The server stopped before this run finished."
                for step in run.get("steps", []):
                    if step["status"] in ("waiting", "running"):
                        step["status"] = "skipped"
            self._runs[run["id"]] = run

    def _persist(self, run: dict) -> None:
        path = self.dir / f"{run['id']}.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(run, indent=1))
        tmp.replace(path)

    def list_runs(self) -> list[dict]:
        with self._lock:
            runs = sorted(self._runs.values(), key=lambda r: r["created_at"], reverse=True)
            return [
                {
                    "id": r["id"],
                    "status": r["status"],
                    "created_at": r["created_at"],
                    "finished_at": r.get("finished_at"),
                    "configs": r["request"]["configs"],
                    "batch_sizes": r["request"]["batch_sizes"],
                    "result_count": len(r.get("results", [])),
                    "has_preprocessing": r.get("preprocessing") is not None,
                    "has_pipeline": r.get("pipeline") is not None,
                    "has_speed": bool((r.get("ladder") or {}).get("steps") or (r.get("sizes") or {}).get("points")),
                    "has_kernel_sweep": bool((r.get("kernel_sweep") or {}).get("cells")),
                }
                for r in runs
            ]

    def get(self, run_id: str) -> dict | None:
        with self._lock:
            run = self._runs.get(run_id)
            return json.loads(json.dumps(run)) if run else None

    def latest(self, completed_only: bool = True) -> dict | None:
        with self._lock:
            runs = [
                r
                for r in self._runs.values()
                if not completed_only
                or (
                    r["status"] == "completed"
                    and (r.get("results") or r.get("preprocessing") or r.get("pipeline") or (r.get("kernel_sweep") or {}).get("cells"))
                )
            ]
            if not runs:
                return None
            run = max(runs, key=lambda r: r["created_at"])
            return json.loads(json.dumps(run))

    def latest_pipeline(self) -> dict | None:
        """Newest completed run with an end-to-end measurement: the speed-test ladder or the throughput test."""
        with self._lock:
            runs = [
                r
                for r in self._runs.values()
                if r["status"] == "completed" and (r.get("pipeline") or len((r.get("ladder") or {}).get("steps", [])) >= 2)
            ]
            if not runs:
                return None
            return json.loads(json.dumps(max(runs, key=lambda r: r["created_at"])))

    # ------------------------------------------------------------------- runs
    def start(
        self,
        configs: list[str],
        batch_sizes: list[int],
        iterations: int,
        warmup: int,
        cpu_threads: int | None = None,
        threads_per_block: int | None = None,
        channels_last: bool = False,
        cudnn_benchmark: bool = True,
        cpu_iterations: int | None = None,
        image_seed: int | None = None,
    ) -> dict:
        opts = options(self.engine)
        available = {c["id"]: c for c in opts["configs"]}
        pipe = available[PIPELINE_CONFIG]
        for cid in SPEED_CONFIGS:  # the speed test needs what the throughput test needs
            available[cid] = {"id": cid, "available": pipe["available"], "reason": pipe["reason"]}
        unknown = [c for c in configs if c not in available]
        if unknown:
            raise ValueError(f"Unknown configuration(s): {', '.join(unknown)}")
        unavailable = [f"{c} ({available[c]['reason']})" for c in configs if not available[c]["available"]]
        if unavailable:
            raise ValueError("Unavailable configuration(s): " + "; ".join(unavailable))
        bad_sizes = [b for b in batch_sizes if b not in config.BENCHMARK_BATCH_SIZES]
        if bad_sizes:
            raise ValueError(f"Unsupported batch size(s): {bad_sizes}. Choose from {config.BENCHMARK_BATCH_SIZES}.")
        model_configs = [c for c in configs if c in MODEL_CONFIGS]
        if (model_configs or any(c in KERNEL_CONFIGS for c in configs)) and not batch_sizes:
            raise ValueError("Select at least one batch size for model benchmarks and the threads-per-block sweep.")
        if not configs:
            raise ValueError("Select at least one configuration.")
        logical = os.cpu_count() or 1
        if cpu_threads is not None and not 1 <= cpu_threads <= logical:
            raise ValueError(f"cpu_threads must be between 1 and {logical} (this machine's logical CPUs), got {cpu_threads}.")
        if threads_per_block is not None:
            if threads_per_block % 32 or not 32 <= threads_per_block <= 1024:
                raise ValueError(
                    f"threads_per_block must be a multiple of 32 (one warp) from 32 to 1024, got {threads_per_block}."
                )
            limit = opts["kernel"]["max_threads_per_block"]
            if limit is not None and threads_per_block > limit and (PREPROCESS_CONFIG in configs or KERNEL_BLOCK_CONFIG in configs):
                raise ValueError(
                    f"The custom resize/normalize kernel supports at most {limit} threads per block on this GPU "
                    f"(its register use sets the limit), got {threads_per_block}."
                )

        steps = []
        for cid in [c for c in MODEL_CONFIGS if c in model_configs]:
            for bs in sorted(set(batch_sizes)):
                steps.append(
                    {
                        "id": f"{cid}@{bs}",
                        "config": cid,
                        "label": f"{MODEL_CONFIGS[cid]['label']} · batch {bs}",
                        "batch_size": bs,
                        "status": "waiting",
                    }
                )
        if KERNEL_BLOCK_CONFIG in configs:
            if threads_per_block is None:
                raise ValueError("Set threads_per_block for the custom-kernel measurement.")
            for bs in sorted(set(batch_sizes)):
                steps.append(
                    {
                        "id": f"{KERNEL_BLOCK_CONFIG}@{bs}:{threads_per_block}",
                        "config": KERNEL_BLOCK_CONFIG,
                        "label": f"Custom kernel · {threads_per_block} threads per block · batch {bs}",
                        "batch_size": bs,
                        "threads_per_block": threads_per_block,
                        "status": "waiting",
                    }
                )
        if KERNEL_SWEEP_CONFIG in configs:
            for bs in sorted(set(batch_sizes)):
                for tpb in TPB_PRESETS:
                    steps.append(
                        {
                            "id": f"{KERNEL_SWEEP_CONFIG}@{bs}:{tpb}",
                            "config": KERNEL_SWEEP_CONFIG,
                            "label": f"Threads per block {tpb} · batch {bs}",
                            "batch_size": bs,
                            "threads_per_block": tpb,
                            "status": "waiting",
                        }
                    )
        if PREPROCESS_CONFIG in configs:
            steps.append(
                {
                    "id": PREPROCESS_CONFIG,
                    "config": PREPROCESS_CONFIG,
                    "label": "Preprocessing implementations",
                    "batch_size": None,
                    "status": "waiting",
                }
            )
        if PIPELINE_CONFIG in configs:
            steps.append(
                {
                    "id": PIPELINE_CONFIG,
                    "config": PIPELINE_CONFIG,
                    "label": "End-to-end throughput (JPEG → grade)",
                    "batch_size": None,
                    "status": "waiting",
                }
            )
        if LADDER_CONFIG in configs:
            for rid, label, _ in LADDER_RUNGS:
                steps.append({"id": f"ladder:{rid}", "config": LADDER_CONFIG, "rung": rid, "label": label, "batch_size": SPEED_BATCH, "status": "waiting"})
        if SIZES_CONFIG in configs:
            for n in SPEED_SIZES:
                steps.append({"id": f"sizes:{n}", "config": SIZES_CONFIG, "size": n, "label": f"{n} × {n} px images", "batch_size": SPEED_BATCH, "status": "waiting"})
        cpu = cpu_info()
        cpu["interop_threads"] = torch.get_num_interop_threads()
        run = {
            "id": datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6],
            "status": "queued",
            "created_at": _now(),
            "started_at": None,
            "finished_at": None,
            "request": {
                "configs": configs,
                "batch_sizes": sorted(set(batch_sizes)),
                "iterations": iterations,
                "cpu_iterations": cpu_iterations,
                "warmup": warmup,
                "cpu_threads": cpu_threads,
                "threads_per_block": threads_per_block,
                "channels_last": channels_last,
                "cudnn_benchmark": cudnn_benchmark,
            },
            "steps": steps,
            "inputs": {
                "seed": secrets.randbelow(2**31) if image_seed is None else image_seed,
                "pool": None,
                "pool_size": None,
                "model_images": None,
                "model_image_ids": None,
                "jpeg_images": None,
                "jpeg_image_ids": None,
                "preprocessing_image": None,
            },
            "progress": {"completed": 0, "total": len(steps)},
            "current_step": None,
            "results": [],
            "preprocessing": None,
            "pipeline": None,
            "ladder": None,
            "sizes": None,
            "kernel_sweep": None,
            "telemetry_live": None,
            "graph_kernel_count": None,
            "fusion_kernel_count": None,
            "environment": {
                "cpu": cpu,
                "cuda": cuda_info(),
                "software": software_info(),
                "precision_policy": "Strict IEEE FP32 on the GPU (TF32 only in the GPU TF32 mode, for that step); "
                "FP16 via model.half().",
                "timing_policy": _timing_policy(),
                "noise_rule": opts["noise_rule"]["text"],
                "validation": opts["validation"],
                "telemetry": opts["telemetry"],
                "model": {
                    "name": self.engine.meta.get("name"),
                    "version": self.engine.meta.get("version"),
                    "input_size": self.engine.input_size,
                },
            },
            "error": None,
        }
        with self._lock:
            if self._active is not None:
                raise RunConflict(f"Benchmark run {self._active} is still in progress.")
            self._active = run["id"]
            self._runs[run["id"]] = run
        self._persist(run)
        threading.Thread(target=self._execute, args=(run["id"],), name=f"bench-{run['id']}", daemon=True).start()
        return self.get(run["id"])

    def cancel(self, run_id: str) -> dict | None:
        with self._lock:
            run = self._runs.get(run_id)
            if run is None:
                return None
            if run["status"] in ("queued", "running"):
                self._cancel.add(run_id)
        return self.get(run_id)

    def _update(self, run_id: str, **fields) -> None:
        with self._lock:
            self._runs[run_id].update(fields)
            run = self._runs[run_id]
        self._persist(run)

    def _publish_telemetry(self, run_id: str, step_id: str, sample: dict | None) -> None:
        with self._lock:
            run = self._runs.get(run_id)
            if run is not None:
                run["telemetry_live"] = {**sample, "step": step_id} if sample else None

    def _update_comparisons(self, run_id: str, batch_size: int) -> None:
        """Speedups at one batch size against the CPU, the naive GPU and each mode's own reference (noise rule applied).

        Caller holds self._lock. Every result in a run shares the run's settings, so these comparisons are like for like."""
        results = [r for r in self._runs[run_id]["results"] if r["batch_size"] == batch_size]
        by = {r["config"]: r for r in results}
        for r in results:
            ref_id = MODEL_CONFIGS.get(r["config"], {}).get("reference")
            vs_cpu = compare(by.get("cpu_fp32"), r)
            if vs_cpu and vs_cpu.get("speedup") and r.get("h2d_ms"):
                cpu_ms = by["cpu_fp32"]["latency_ms"]["median"]
                vs_cpu["speedup_including_transfer"] = round(cpu_ms / (r["latency_ms"]["median"] + r["h2d_ms"]), 3)
            r["comparisons"] = {
                "vs_cpu": vs_cpu,
                "vs_gpu_fp32": compare(by.get("cuda_fp32"), r),
                "vs_reference": compare(by.get(ref_id), r) if ref_id else None,
            }

    def _execute(self, run_id: str) -> None:
        self._update(run_id, status="running", started_at=_now())
        try:
            run = self.get(run_id)
            req = run["request"]
            # A fresh random draw of images for this run (made lazily by the steps that need images).
            self._run_seed = run["inputs"]["seed"]
            self._run_need = max([s["batch_size"] for s in run["steps"] if s["config"] in MODEL_CONFIGS] or [0])
            self._inputs, self._jpegs, self._size_blobs = None, None, {}
            pool = self._pool()
            with self._lock:
                self._runs[run_id]["inputs"].update(pool=self._pool_name(pool), pool_size=len(pool))
            settings = {
                "cpu_threads": req.get("cpu_threads"),
                "threads_per_block": req.get("threads_per_block"),
                "channels_last": bool(req.get("channels_last")),
                "cudnn_benchmark": req.get("cudnn_benchmark", True),
                "cpu_iterations": req.get("cpu_iterations"),
            }

            def cancelled() -> bool:
                return run_id in self._cancel

            for index, step in enumerate(run["steps"]):
                if cancelled():
                    with self._lock:
                        for s in self._runs[run_id]["steps"][index:]:
                            s["status"] = "skipped"
                            s["skip_reason"] = "cancelled"
                    self._update(run_id, status="cancelled", finished_at=_now(), current_step=None, telemetry_live=None)
                    return
                with self._lock:
                    self._runs[run_id]["steps"][index]["status"] = "running"
                    self._runs[run_id]["current_step"] = step["id"]
                    self._runs[run_id]["telemetry_live"] = None
                self._persist(self._runs[run_id])
                lab_step = step["config"] in MODEL_CONFIGS or step["config"] in KERNEL_CONFIGS

                def live(sample: dict, _step_id: str = step["id"]) -> None:
                    self._publish_telemetry(run_id, _step_id, sample)

                skip_reason = None
                try:
                    if step["config"] == PREPROCESS_CONFIG:
                        result = self.engine.submit(self._bench_preprocessing, settings)
                        with self._lock:
                            self._runs[run_id]["preprocessing"] = result
                    elif step["config"] == PIPELINE_CONFIG:
                        result = self.engine.submit(self._bench_pipeline)
                        with self._lock:
                            self._runs[run_id]["pipeline"] = result
                    elif step["config"] == LADDER_CONFIG:
                        row = self.engine.submit(self._bench_ladder_rung, run_id, step["rung"])
                        with self._lock:
                            ladder = self._runs[run_id]["ladder"] or self._speed_meta()
                            ladder["steps"].append(row)
                            self._update_agreement(run_id, ladder["steps"])
                            self._runs[run_id]["ladder"] = ladder
                    elif step["config"] == SIZES_CONFIG:
                        point = self.engine.submit(self._bench_size, step["size"])
                        with self._lock:
                            sizes = self._runs[run_id]["sizes"] or {**self._speed_meta(), "points": []}
                            sizes.pop("steps", None)
                            sizes["points"].append(point)
                            self._runs[run_id]["sizes"] = sizes
                    elif step["config"] in KERNEL_CONFIGS:
                        cell = self.engine.submit(
                            self._bench_kernel, step["batch_size"], step["threads_per_block"], req["iterations"],
                            req["warmup"], cancelled, live,
                        )
                        with self._lock:
                            self._sweep_container(run_id)["cells"].append(cell)
                    else:
                        result = self.engine.submit(
                            self._bench_model, step["config"], step["batch_size"], req["iterations"], req["warmup"],
                            settings, cancelled, live,
                        )
                        kernel_count = result.pop("_kernel_count", None)
                        fusion = result.pop("_fusion", None)
                        with self._lock:
                            self._runs[run_id]["results"].append(result)
                            self._update_comparisons(run_id, step["batch_size"])
                            if kernel_count is not None:
                                self._runs[run_id]["graph_kernel_count"] = kernel_count
                            if fusion is not None:
                                self._runs[run_id]["fusion_kernel_count"] = fusion
                    status, error, oom = "completed", None, False
                except BenchmarkCancelled:
                    status, error, oom = "skipped", "Cancelled during this step; its partial timings were discarded.", False
                    skip_reason = "cancelled"
                except torch.cuda.OutOfMemoryError:
                    # Expected for large batches (e.g. FP32 at batch 256): report it plainly and free the memory.
                    total_gb = torch.cuda.get_device_properties(0).total_memory / 2**30
                    error, oom = f"Does not fit in the GPU's {total_gb:.0f} GB of memory at this batch size.", True
                    # GPU Lab steps report it as a skipped measurement; the speed test keeps its original contract.
                    status, skip_reason = ("skipped", "oom") if lab_step else ("failed", None)
                except HostMemoryLimit as exc:
                    status, error, oom, skip_reason = "skipped", str(exc), False, "host_memory"
                except UnsupportedSetting as exc:
                    status, error, oom, skip_reason = "skipped", str(exc), False, "unsupported"
                except Exception as exc:  # a failing step does not abort the run
                    status, error, oom = "failed", f"{type(exc).__name__}: {exc}", False
                    traceback.print_exc()
                if oom:
                    # The failed step's tensors sit in a traceback reference cycle until collected, and a compiled
                    # model keeps its CUDA-graph memory: release both so the next steps have the whole card.
                    self.engine.submit(lambda: (gc.collect(), self.engine.release_compiled()))
                with self._lock:
                    if step["config"] in KERNEL_CONFIGS and status != "completed":
                        self._sweep_container(run_id)["cells"].append(
                            {
                                "batch_size": step["batch_size"],
                                "threads_per_block": step["threads_per_block"],
                                "status": status,
                                "skip_reason": skip_reason,
                                "error": error,
                            }
                        )
                    self._runs[run_id]["steps"][index]["status"] = status
                    if error:
                        self._runs[run_id]["steps"][index]["error"] = error
                    if skip_reason:
                        self._runs[run_id]["steps"][index]["skip_reason"] = skip_reason
                    if oom:
                        self._runs[run_id]["steps"][index]["out_of_memory"] = True
                    self._runs[run_id]["progress"]["completed"] = index + 1
                    self._runs[run_id]["telemetry_live"] = None
                self._persist(self._runs[run_id])
                if skip_reason == "cancelled":
                    continue  # the check at the top of the loop marks the rest and ends the run
            if any(s["config"] in (SIZES_CONFIG, LADDER_CONFIG, PIPELINE_CONFIG) or MODEL_CONFIGS.get(s["config"], {}).get("compile") for s in run["steps"]):
                # Compiled CUDA graphs keep their working memory (several GB at large batches or photo sizes); give it
                # back. The next run recompiles from Inductor's disk cache in seconds.
                self.engine.submit(self.engine.release_compiled)
            with self._lock:
                steps = self._runs[run_id]["steps"]
                failed = [s for s in steps if s["status"] == "failed"]
                skipped = [s for s in steps if s["status"] == "skipped"]
                ok = [s for s in steps if s["status"] == "completed"]
            notes = [f"{len(failed)} step(s) failed." if failed else "", f"{len(skipped)} step(s) skipped." if skipped else ""]
            note = " ".join(n for n in notes if n) or None
            if ok or (skipped and not failed):
                # Skipped steps carry their reason (out of memory, host memory, unsupported): the run itself completed.
                self._update(run_id, status="completed", finished_at=_now(), current_step=None, error=note)
            else:
                self._update(run_id, status="failed", finished_at=_now(), current_step=None,
                             error="Every benchmark step failed.")
        except Exception as exc:  # pragma: no cover - unexpected crash
            traceback.print_exc()
            self._update(run_id, status="failed", finished_at=_now(), current_step=None, error=str(exc))
        finally:
            # This run's images are not reused: the next run draws its own.
            self._inputs, self._jpegs, self._size_blobs, self._run_seed = None, None, {}, None
            if self._sweep is not None:
                self._sweep = None
                if torch.cuda.is_available():
                    self.engine.submit(torch.cuda.empty_cache)
            with self._lock:
                self._active = None
                self._cancel.discard(run_id)
                self._ladder_probs.pop(run_id, None)
                if run_id in self._runs:
                    self._runs[run_id]["telemetry_live"] = None

    # --------------------------------------------------------------- inputs
    def _pool(self) -> list[dict]:
        """Every retina image with its original JPEG on disk: all IDRiD splits, else the bundled samples."""
        if self._image_pool is None:
            items: list[dict] = []
            if config.DATASET_INDEX.exists():
                index = json.loads(config.DATASET_INDEX.read_text())
                for split in IMAGE_SPLITS:
                    for it in index["splits"].get(split, {}).get("items", []):
                        path = config.DATASET_DIR / it["raw"]
                        if path.exists():  # IDRiD reuses file names across its folders: the raw path is the id
                            stem = Path(it["file"]).stem.lower()  # the image library's id (/api/library/{id}/thumbnail)
                            library = stem if split == "test" else f"train_{stem}"
                            items.append({"id": it["raw"], "file": it["file"], "split": split, "path": path, "library_id": library})
            if not items and config.SAMPLES_INDEX.exists():
                for sample in json.loads(config.SAMPLES_INDEX.read_text())["samples"]:
                    path = config.SAMPLES_DIR / sample["file"]
                    if path.exists():
                        items.append(
                            {"id": f"samples/{sample['file']}", "file": sample["file"], "split": "sample", "path": path, "library_id": None}
                        )
            self._image_pool = items
        return self._image_pool

    @staticmethod
    def _pool_name(pool: list[dict]) -> str:
        if not pool:
            return "no images available"
        if pool[0]["split"] == "sample":
            return f"{len(pool)} bundled sample images"
        return f"{len(pool)} IDRiD retina images (training, validation and test sets)"

    @staticmethod
    def _image_label(item: dict) -> str:
        return item["file"] if item["split"] == "sample" else f"{Path(item['file']).stem} ({item['split']})"

    def _rng(self, purpose: str) -> random.Random:
        """The active run's random generator for one kind of input (a fresh seed outside a run)."""
        seed = self._run_seed if self._run_seed is not None else secrets.randbelow(2**31)
        return random.Random(f"{seed}:{purpose}")

    def _record_inputs(self, **fields) -> None:
        with self._lock:
            if self._active in self._runs:
                self._runs[self._active]["inputs"].update(fields)

    def _image_tensor(self, item: dict, size: int) -> torch.Tensor:
        """One image preprocessed at ``size`` (uint8, 3 × S × S): from the training caches when they hold it (memory-
        mapped), else decoded and preprocessed once with the app's reference pipeline and kept."""
        if self._image_u8_size != size:
            self._image_u8, self._image_u8_size = {}, size
            by_file = {(it["split"] in ("train", "val"), it["file"]): it["id"] for it in self._pool()}
            for name, train in (("pool", True), ("test", False)):
                path = config.DATASET_CACHE_DIR / f"{name}_{size}.pt"
                if not path.exists():
                    continue
                try:
                    cached = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
                except Exception:  # pragma: no cover - a damaged cache only costs decoding time
                    continue
                for i, file in enumerate(cached["files"]):
                    key = by_file.get((train, file))
                    if key is not None:
                        self._image_u8[key] = cached["images"][i]
        if item["id"] not in self._image_u8:
            decoded = validate_and_decode(item["path"].read_bytes(), item["file"])
            device = "cuda" if torch.cuda.is_available() else "cpu"
            resized = preprocess_reference(torch.from_numpy(decoded.array).to(device), size=size).resized
            self._image_u8[item["id"]] = torch.from_numpy(to_display(resized)).permute(2, 0, 1).contiguous()
        return self._image_u8[item["id"]]

    def _benchmark_inputs(self) -> tuple[torch.Tensor, str]:
        """The active run's random images for the model steps (uint8, preprocessed at the model's input size): as many
        distinct images as its largest batch needs, drawn without repeats from the pool (repeated only beyond it)."""
        if self._inputs is not None:
            return self._inputs
        size = self.engine.input_size
        pool = self._pool()
        if pool:
            items = self._rng("model").sample(pool, min(max(self._run_need, 1), len(pool)))
            batch = torch.stack([self._image_tensor(it, size) for it in items])
            source = f"{len(items)} random images from {self._pool_name(pool)}"
            self._record_inputs(
                model_images=[self._image_label(it) for it in items], model_image_ids=[it["library_id"] for it in items]
            )
        else:
            batch = torch.randint(0, 256, (1, 3, size, size), dtype=torch.uint8)
            source = "random pixels (no images available)"
        self._inputs = (batch, source)
        return self._inputs

    @staticmethod
    def _batch(inputs: torch.Tensor, batch_size: int) -> torch.Tensor:
        """``batch_size`` images (repeating the draw only when it has fewer), normalized float32 on the CPU."""
        index = torch.arange(batch_size) % len(inputs)
        x = inputs[index]
        if x.dtype == torch.uint8:
            mean = torch.tensor(config.IMAGENET_MEAN).view(1, 3, 1, 1)
            std = torch.tensor(config.IMAGENET_STD).view(1, 3, 1, 1)
            x = x.float().div_(255.0).sub_(mean).div_(std)
        return x.contiguous()

    # ----------------------------------------------------------- model bench
    def _check_host_memory(self, model, inputs: torch.Tensor, batch_size: int) -> dict | None:
        """Refuse CPU batches whose estimated peak RAM would not fit safely (Linux; elsewhere no estimate is possible)."""
        if self._cpu_bytes_per_image is None:
            x2 = self._batch(inputs, 2)
            base_kb = _proc_status_kb("VmRSS")
            if base_kb is not None and _reset_peak_rss():
                with torch.inference_mode():
                    model(x2)
                peak_kb = _proc_status_kb("VmHWM")
                if peak_kb is not None:
                    self._cpu_bytes_per_image = max(peak_kb - base_kb, 0) * 1024 / 2
        available = _mem_available_bytes()
        if self._cpu_bytes_per_image is None or available is None:
            return None
        need = self._cpu_bytes_per_image * batch_size * HOST_MEMORY_SAFETY
        if need > HOST_MEMORY_FRACTION * available:
            raise HostMemoryLimit(
                f"Needs about {need / 2**30:.0f} GB of RAM at batch {batch_size} "
                f"(measured {self._cpu_bytes_per_image / 2**20:.0f} MB per image, plus {HOST_MEMORY_SAFETY - 1:.0%} margin); "
                f"more than the {HOST_MEMORY_FRACTION:.0%} safety share ({HOST_MEMORY_FRACTION * available / 2**30:.0f} GB) of the "
                f"{available / 2**30:.0f} GB available. Running out of RAM would stop the server, so this step is not attempted."
            )
        return {"estimated_gb": round(need / 2**30, 1), "available_gb": round(available / 2**30, 1)}

    def _measure_h2d(self, inputs: torch.Tensor, batch_size: int, dtype: torch.dtype) -> dict:
        """Median time to copy the batch from ordinary (pageable) host memory to the GPU, with CUDA events."""
        host = self._batch(inputs, batch_size).to(dtype)
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        times = []
        for i in range(H2D_COPIES + 1):
            torch.cuda.synchronize()
            start.record()
            dev = host.to("cuda")
            end.record()
            end.synchronize()
            if i:
                times.append(start.elapsed_time(end))
            del dev
        torch.cuda.empty_cache()
        return {"ms": round(statistics.median(times), 4), "bytes": host.nbytes, "source": "pageable host memory"}

    def _group_plan(self, model: nn.Module, precision: str, folded: bool) -> dict:
        """How many images go through the network together in cache-sized groups. Measured once with forward hooks at
        batch 1 and the GPU's L2 cache size.

        Smaller groups keep more of each layer's data in the L2 cache but cost one full set of kernel launches each.
        Without CUDA graphs a group is the largest power of two whose biggest layer output fits in L2; with CUDA graphs
        (one launch per group) it is the largest whose biggest layer working set (input + output) fits. At least 1."""
        size = self.engine.input_size
        key = (precision, folded, size)
        if key not in self._group_plans:
            largest_out = largest_set = 0

            def hook(_module, inputs, output):
                nonlocal largest_out, largest_set
                if not isinstance(output, torch.Tensor):
                    return
                largest_out = max(largest_out, output.nbytes)
                tensors = {t.data_ptr(): t.nbytes for t in (*inputs, output) if isinstance(t, torch.Tensor)}
                largest_set = max(largest_set, sum(tensors.values()))  # in-place layers share storage: counted once

            leaves = [m for m in model.modules() if not list(m.children())]
            handles = [m.register_forward_hook(hook) for m in leaves]
            try:
                dtype = torch.float16 if precision == "fp16" else torch.float32
                with torch.inference_mode():
                    model(torch.zeros(1, 3, size, size, device="cuda", dtype=dtype))
                torch.cuda.synchronize()
            finally:
                for h in handles:
                    h.remove()
            l2 = int(getattr(torch.cuda.get_device_properties(0), "L2_cache_size", 0) or 0)

            def fit(per_image: int) -> int:
                n = 1
                while per_image and l2 and (n * 2) * per_image <= l2:
                    n *= 2
                return n

            self._group_plans[key] = {
                "size": fit(largest_out),
                "size_with_graphs": fit(largest_set),
                "l2_cache_mb": round(l2 / 2**20, 1) if l2 else None,
                "largest_output_mb": round(largest_out / 2**20, 1),
                "largest_working_set_mb": round(largest_set / 2**20, 1),
                "rule": "Without CUDA graphs: the largest power of two of images whose biggest layer output fits in the "
                "L2 cache. With CUDA graphs (one launch per group): the largest whose biggest layer input + output fits. "
                "At least 1.",
            }
        return self._group_plans[key]

    def _bench_model(
        self,
        cid: str,
        batch_size: int,
        iterations: int,
        warmup: int,
        settings: dict | None = None,
        should_cancel=None,
        on_telemetry=None,
    ) -> dict:
        settings = settings or {}
        cfg = MODEL_CONFIGS[cid]
        device = torch.device(cfg["device"])
        is_cpu = device.type == "cpu"
        fp16 = cfg["precision"] == "fp16"
        dtype = torch.float16 if fp16 else torch.float32
        compile_mode = cfg.get("compile")
        fold = bool(cfg.get("fold"))
        use_groups = bool(cfg.get("groups"))
        cudnn_benchmark = bool(settings.get("cudnn_benchmark", True))
        # Inductor's own layout optimization is off in this app (see Engine.compiled_fp16), so channels-last only
        # applies to the eager and CUDA-graph modes (of the plain, unfolded model).
        channels_last = bool(settings.get("channels_last")) and not is_cpu and not compile_mode and not fold
        if is_cpu and settings.get("cpu_iterations"):
            iterations = int(settings["cpu_iterations"])
        threads = settings.get("cpu_threads") if is_cpu else None
        inputs, source = self._benchmark_inputs()
        engine = self.engine
        kernel_count = None
        host_memory = None
        cancelled = should_cancel or (lambda: False)
        with engine.lock:
            model = engine.model(cfg["device"], "fp16" if fp16 else "fp32", channels_last=channels_last, folded=fold)
            groups = self._group_plan(model, cfg["precision"], fold) if use_groups else None
            # Images per forward pass: the whole batch, or cache-sized groups (powers of two, so they divide the batch).
            with_graphs = bool(cfg["graphs"] or compile_mode == "reduce-overhead")
            group = batch_size
            if groups:
                group = math.gcd(min(groups["size_with_graphs" if with_graphs else "size"], batch_size), batch_size)
            with ExitStack() as stack:
                if is_cpu:
                    stack.enter_context(cpu_threads_ctx(threads))
                    host_memory = self._check_host_memory(model, inputs, batch_size)
                x = self._batch(inputs, batch_size).to(device=device, dtype=dtype)
                if channels_last:
                    x = x.contiguous(memory_format=torch.channels_last)
                if not is_cpu:
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                    base_mem = torch.cuda.memory_allocated()
                    stack.enter_context(gpu_math(tf32=cfg["precision"] == "tf32", cudnn_benchmark=cudnn_benchmark))
                sampler = stack.enter_context(telemetry.Sampler(on_sample=on_telemetry)) if not is_cpu else None
                used_threads = torch.get_num_threads() if is_cpu else None
                graph = static_in = static_out = None
                compile_seconds = capture_ms = None
                stopped_by_budget = False
                times: list[float] = []
                out_buf = None

                def grouped(call):
                    """One call on the whole batch, or one call per cache-sized group into a preallocated output."""
                    nonlocal out_buf
                    if group >= batch_size:
                        return lambda: call(x)
                    out_buf = torch.empty(batch_size, len(engine.class_names), device=device, dtype=dtype)

                    def run():
                        for i in range(0, batch_size, group):
                            out_buf[i : i + group].copy_(call(x[i : i + group]))
                        return out_buf

                    return run

                with torch.inference_mode():
                    if compile_mode:
                        graphs = compile_mode == "reduce-overhead"
                        # FP32 / TF32 compile (and record graphs) inside this step's math settings; folded copies apart.
                        compiled, shapes = engine.compiled_mode(cfg["precision"], graphs=graphs, folded=fold)

                        def call_once(xb):
                            if graphs:
                                torch.compiler.cudagraph_mark_step_begin()
                            return compiled(xb)

                        forward = grouped(call_once)
                        if group not in shapes:
                            t_compile = time.perf_counter()
                            call_once(x[:group])
                            torch.cuda.synchronize()
                            compile_seconds = round(time.perf_counter() - t_compile, 1)
                            shapes.add(group)
                            # The compiler's scratch memory is not the mode's: peak memory counts from here.
                            torch.cuda.reset_peak_memory_stats()
                    elif cfg["graphs"]:
                        t_capture = time.perf_counter()
                        static_in = x[:group].clone()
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
                        capture_ms = round((time.perf_counter() - t_capture) * 1000, 1)

                        def call_once(xb):
                            static_in.copy_(xb)
                            graph.replay()
                            return static_out

                        forward = grouped(call_once)
                    else:
                        call_once = model
                        forward = grouped(model)

                    # Compiled CUDA-graph trees record during their first calls; keep that out of the timing.
                    n_warm = 0 if is_cpu else max(warmup, 3) if compile_mode else warmup
                    if is_cpu:
                        model(x[:1])  # one image is warm-up enough on the CPU (no autotuning); a full large batch takes minutes
                    for _ in range(n_warm):
                        if cancelled():
                            raise BenchmarkCancelled()
                        forward()
                    if not is_cpu:
                        torch.cuda.synchronize()
                        start_ev = torch.cuda.Event(enable_timing=True)
                        end_ev = torch.cuda.Event(enable_timing=True)
                        sampler.window_start()
                    budget_start = time.perf_counter()
                    max_iter = min(iterations, CPU_MAX_ITERATIONS) if is_cpu else iterations
                    out = None
                    for _ in range(max_iter):
                        if cancelled():
                            raise BenchmarkCancelled()
                        if is_cpu:
                            t0 = time.perf_counter()
                            out = forward()
                            times.append((time.perf_counter() - t0) * 1000.0)
                            elapsed = time.perf_counter() - budget_start
                            if len(times) < max_iter and (
                                (len(times) >= CPU_MIN_ITERATIONS and elapsed > CPU_TIME_BUDGET_S) or elapsed > CPU_LONG_STEP_S
                            ):
                                stopped_by_budget = True
                                break
                        else:
                            torch.cuda.synchronize()
                            start_ev.record()
                            out = forward()
                            end_ev.record()
                            end_ev.synchronize()
                            times.append(start_ev.elapsed_time(end_ev))
                    if not is_cpu:
                        sampler.window_end()
                    logits = out.float().cpu()
                tele = sampler.summary() if sampler else None
            # A recorded graph keeps its whole working memory; free it before the measurements below.
            graph = static_out = static_in = out = out_buf = None
            peak_mb = activation_mb = None
            h2d = None
            if not is_cpu:
                torch.cuda.synchronize()
                peak = torch.cuda.max_memory_allocated()
                peak_mb = round(peak / 2**20, 1)
                activation_mb = round((peak - base_mem) / 2**20, 1)
                torch.cuda.empty_cache()
                h2d = self._measure_h2d(inputs, batch_size, dtype)
            probs = torch.softmax(logits, dim=1)
            # Numerical check against strict GPU FP32 on the same batch (outside the step's math settings).
            output_check = None
            if not is_cpu and cid != "cuda_fp32":
                ref_model = engine.model("cuda", "fp32")
                with torch.inference_mode():
                    # In chunks: a second full FP32 batch would not fit next to the first at large batch sizes.
                    ref_logits = torch.cat([ref_model(c.float().contiguous()).float().cpu() for c in x.split(32)])
                ref_probs = torch.softmax(ref_logits, dim=1)
                max_dp = float((probs - ref_probs).abs().max())
                max_dz = float((logits - ref_logits).abs().max())
                scale = float(ref_logits.abs().max())
                output_check = {
                    "reference": "GPU FP32 (strict IEEE)",
                    "max_abs_prob_diff": round(max_dp, 6),
                    "max_abs_logit_diff": round(max_dz, 6),
                    "max_rel_logit_diff": round(max_dz / scale, 6) if scale > 0 else None,
                    "argmax_agreement": round(float((probs.argmax(1) == ref_probs.argmax(1)).float().mean()), 4),
                    "tolerance": PROB_TOLERANCE,
                    "tolerance_metric": "max |Δ probability|",
                    "within_tolerance": max_dp <= PROB_TOLERANCE,
                }
            # Kernel launches per forward pass do not depend on the batch size, so count at whichever batch was run.
            # With cache-sized groups, counted for one group (one forward pass).
            if cfg["graphs"]:
                kernel_count = self._count_kernels(model, x[:group])
            fusion = None
            if compile_mode:
                eager = self._count_kernels(engine.model("cuda", "fp16" if fp16 else "fp32", folded=fold), x[:group])
                fused = self._count_kernels_fn(lambda: call_once(x[:group]))
                if eager and fused:
                    fusion = {
                        "eager": eager["kernels_per_forward"],
                        "compiled": fused,
                        "batch_size": batch_size,
                        "precision": cfg["precision"],
                        "mode": compile_mode,
                        "source": f"torch.profiler: one {cfg['precision'].upper()} forward pass, eager vs torch.compile ({compile_mode})",
                    }
            x = None
            if not is_cpu:
                torch.cuda.empty_cache()

        stats, noise = latency_stats(times)
        median = stats["median"]
        result = {
            "config": cid,
            "label": cfg["label"],
            "status": "completed",
            "device": cfg["device"],
            "device_name": torch.cuda.get_device_name(0) if not is_cpu else cpu_info()["name"],
            "precision": cfg["precision"],
            "cuda_graphs": bool(cfg["graphs"] or compile_mode == "reduce-overhead"),
            "batch_size": batch_size,
            "input_shape": [batch_size, *list(inputs.shape[1:])],
            "input_source": source,
            "iterations": len(times),
            "warmup": 1 if is_cpu else n_warm,
            "latency_ms": stats,
            "noise": noise,
            "timing": {
                "method": "perf_counter" if is_cpu else "cuda_events",
                "scope": "Model forward pass only; the input batch is already on the execution device.",
                "timed_runs_requested": iterations,
                "timed_runs": len(times),
                "warmup_runs": 1 if is_cpu else n_warm,
                "warmup_note": "one image" if is_cpu else None,
                "stopped_by_cpu_budget": stopped_by_budget,
            },
            "optimizations": {
                "precision": cfg["precision"],
                "tf32": cfg["precision"] == "tf32",
                "channels_last": None if is_cpu or compile_mode else channels_last,
                "cudnn_benchmark": None if is_cpu else cudnn_benchmark,
                "cuda_graphs": bool(cfg["graphs"] or compile_mode == "reduce-overhead"),
                "torch_compile": compile_mode,
                "folded_bn": None if is_cpu else fold,
                "cache_groups": None if is_cpu else use_groups,
            },
            "folded_bn": {"batchnorm_layers": count_batchnorm(engine.model("cpu", "fp32"))} if fold else None,
            "groups": {**groups, "images_per_pass": group, "passes": batch_size // group} if groups else None,
            "setup_ms": {
                "graph_capture": capture_ms,
                "compile": round(compile_seconds * 1000) if compile_seconds is not None else None,
            },
            "cpu_threads": used_threads,
            "host_memory": host_memory,
            "per_image_ms": round(median / batch_size, 4),
            "throughput_ips": round(batch_size / (median / 1000.0), 2) if median > 0 else None,
            "peak_memory_mb": peak_mb,
            "activation_memory_mb": activation_mb,
            "h2d_ms": h2d["ms"] if h2d else None,
            "h2d_bytes": h2d["bytes"] if h2d else None,
            "output_check": output_check,
            "telemetry": tele,
            "comparisons": None,
            "measured_at": _now(),
            "timing_scope": "Model forward pass only; the input tensor is already on the execution device.",
            "torch_compile": bool(compile_mode),
            "compile_seconds": compile_seconds,
            "compile_mode": compile_mode,
        }
        if kernel_count is not None:
            result["_kernel_count"] = kernel_count
        if fusion is not None:
            result["_fusion"] = fusion
        return result

    # ------------------------------------------------- threads-per-block sweep
    def _sweep_container(self, run_id: str) -> dict:
        """The run's sweep result (created on first use). Caller holds self._lock."""
        run = self._runs[run_id]
        if run["kernel_sweep"] is None:
            status = kernels.status()
            run["kernel_sweep"] = {
                "kernel": "resize_normalize_kernel",
                "applies_to": "The custom crop + resize + normalize preprocessing kernel only. The network's PyTorch and "
                "cuDNN kernels choose their own launch shapes.",
                "presets": TPB_PRESETS,
                "default_block": [16, 16],
                "block_rule": "32 × (threads ÷ 32)",
                "max_threads_per_block": kernels.max_block_threads() if status.state == "ready" else None,
                "output_size": self.engine.input_size,
                "output_dtype": "float32",
                "timing": "CUDA events around N back-to-back kernel launches (N = batch size) on images already "
                "decoded on the GPU; their field-of-view boxes are computed beforehand and not timed.",
                "cells": [],
            }
        return run["kernel_sweep"]

    def _sweep_images(self) -> dict:
        """Distinct test images decoded on the GPU (nvJPEG) with their boxes and default-launch outputs."""
        if self._sweep is None:
            from torchvision.io import ImageReadMode, decode_jpeg

            inputs = self._pipeline_inputs()
            blobs = inputs["blobs"][: min(SWEEP_DISTINCT_IMAGES, inputs["distinct"])]
            size = self.engine.input_size
            with torch.inference_mode():
                raws = [torch.frombuffer(bytearray(b), dtype=torch.uint8) for b in blobs]
                images = [im.permute(1, 2, 0) for im in decode_jpeg(raws, mode=ImageReadMode.RGB, device="cuda")]
                boxes = [kernels.fov_bbox(im) for im in images]
                refs = [kernels.resize_normalize(im, box, size=size) for im, box in zip(images, boxes)]
            torch.cuda.synchronize()
            self._sweep = {
                "images": images,
                "boxes": boxes,
                "refs": refs,
                "source": inputs["source"],
                "megapixels": round(statistics.median(im.shape[0] * im.shape[1] for im in images) / 1e6, 1),
            }
        return self._sweep

    def _bench_kernel(self, batch_size: int, tpb: int, iterations: int, warmup: int, should_cancel=None, on_telemetry=None) -> dict:
        if kernels.status().state != "ready":
            raise RuntimeError("The custom CUDA kernel is not available: " + kernels.status().detail)
        limit = kernels.max_block_threads()
        if limit is not None and tpb > limit:
            raise UnsupportedSetting(
                f"resize_normalize_kernel supports at most {limit} threads per block on this GPU (its register use sets "
                f"the limit, reported by cudaFuncGetAttributes), so {tpb} cannot launch."
            )
        cancelled = should_cancel or (lambda: False)
        size = self.engine.input_size
        with self.engine.lock, torch.inference_mode():
            sweep = self._sweep_images()
            images, boxes, refs = sweep["images"], sweep["boxes"], sweep["refs"]
            k = len(images)
            # Same arithmetic per output pixel whatever the block shape: the output must match the default launch.
            max_diff = max(
                float((kernels.resize_normalize(im, box, size=size, block_threads=tpb) - ref).abs().max())
                for im, box, ref in zip(images, boxes, refs)
            )

            def launch_batch() -> None:
                for i in range(batch_size):
                    kernels.resize_normalize(images[i % k], boxes[i % k], size=size, block_threads=tpb)

            with telemetry.Sampler(on_sample=on_telemetry) as sampler:
                for _ in range(warmup):
                    if cancelled():
                        raise BenchmarkCancelled()
                    launch_batch()
                torch.cuda.synchronize()
                start_ev, end_ev = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                times = []
                sampler.window_start()
                for _ in range(iterations):
                    if cancelled():
                        raise BenchmarkCancelled()
                    torch.cuda.synchronize()
                    start_ev.record()
                    launch_batch()
                    end_ev.record()
                    end_ev.synchronize()
                    times.append(start_ev.elapsed_time(end_ev))
                sampler.window_end()
            torch.cuda.empty_cache()
        stats, noise = latency_stats(times)
        return {
            "batch_size": batch_size,
            "threads_per_block": tpb,
            "block": [32, tpb // 32],
            "status": "completed",
            "latency_ms": stats,
            "noise": noise,
            "per_image_us": round(stats["median"] * 1000 / batch_size, 2),
            "images_per_second": round(batch_size / (stats["median"] / 1000), 1) if stats["median"] > 0 else None,
            "iterations": len(times),
            "warmup": warmup,
            "identical_to_default": max_diff == 0.0,
            "max_abs_diff_vs_default": max_diff,
            "distinct_images": k,
            "image_source": sweep["source"],
            "median_megapixels": sweep["megapixels"],
            "telemetry": sampler.summary(),
            "measured_at": _now(),
        }

    @staticmethod
    def _count_kernels_fn(fn) -> int | None:
        """CUDA kernels executed by one call of ``fn`` (torch.profiler)."""
        try:
            from torch.profiler import ProfilerActivity, profile

            with torch.inference_mode(), profile(activities=[ProfilerActivity.CUDA]) as prof:
                fn()
                torch.cuda.synchronize()
            return len([e for e in prof.events() if e.device_type.name == "CUDA"])
        except Exception:
            return None

    @staticmethod
    def _count_kernels(model, x: torch.Tensor) -> dict | None:
        """Counts CUDA kernels launched by one eager forward pass (torch.profiler)."""
        try:
            from torch.profiler import ProfilerActivity, profile

            with torch.inference_mode(), profile(activities=[ProfilerActivity.CUDA]) as prof:
                model(x)
                torch.cuda.synchronize()
            kernels_seen = [e for e in prof.events() if e.device_type.name == "CUDA"]
            return {
                "kernels_per_forward": len(kernels_seen),
                "batch_size": int(x.shape[0]),
                "precision": "fp16" if x.dtype == torch.float16 else "fp32",
                "source": "torch.profiler trace of one eager forward pass",
            }
        except Exception:  # profiler unavailable (e.g. CUPTI missing)
            return None

    # ---------------------------------------------------- preprocessing bench
    def _bench_preprocessing(self, settings: dict | None = None) -> dict:
        settings = settings or {}
        threads = settings.get("cpu_threads")
        tpb = settings.get("threads_per_block") or 0  # 0 = the kernel's default 16 x 16 launch
        try:
            import cv2  # optional: only used for the "optimized CPU" baseline
        except ImportError:
            cv2 = None

        # A random original image from the pool for this run (the bundled benchmark image when there is none).
        pool = [it for it in self._pool() if it["split"] != "sample"]
        if pool:
            item = self._rng("preprocessing").choice(pool)
            index = json.loads(config.DATASET_INDEX.read_text())
            meta = {"file": item["file"], "split": item["split"], "license": index.get("license")}
            data = item["path"].read_bytes()
            self._record_inputs(preprocessing_image=self._image_label(item))
        else:
            meta = json.loads((config.BENCHMARK_IMAGE_DIR / "benchmark.json").read_text())
            data = (config.BENCHMARK_IMAGE_DIR / meta["file"]).read_bytes()
        validation = validate_and_decode(data, meta["file"])
        array = validation.array
        size = self.engine.input_size
        cpu_img = torch.from_numpy(array)
        has_cuda = torch.cuda.is_available()
        mean = np.array(config.IMAGENET_MEAN, dtype=np.float32)
        std = np.array(config.IMAGENET_STD, dtype=np.float32)

        def opencv_path(arr: np.ndarray) -> np.ndarray:
            t = torch.from_numpy(arr)
            box = fov_bbox(t)
            region = square_region(box)
            h, w = arr.shape[:2]
            x0, y0 = max(region.x, 0), max(region.y, 0)
            x1, y1 = min(region.x + region.side, w), min(region.y + region.side, h)
            crop = arr[y0:y1, x0:x1]
            crop = cv2.copyMakeBorder(
                crop, y0 - region.y, region.y + region.side - y1, x0 - region.x, region.x + region.side - x1,
                cv2.BORDER_CONSTANT, value=(0, 0, 0),
            )
            small = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)
            out = (small.astype(np.float32) / 255.0 - mean) / std
            return np.ascontiguousarray(out.transpose(2, 0, 1))

        def median_ms(values: list[float]) -> float:
            return round(statistics.median(values), 4)

        def timed_median(fn, n: int) -> float:
            fn()
            samples = []
            for _ in range(n):
                t0 = time.perf_counter()
                fn()
                samples.append((time.perf_counter() - t0) * 1000)
            return median_ms(samples)

        methods = []
        with self.engine.lock, cpu_threads_ctx(threads):
            used_threads = torch.get_num_threads()
            # JPEG decoding on the CPU: Pillow (what the app uses at upload) and OpenCV (a faster decoder).
            pil_decode_ms = timed_median(lambda: decode_rgb(data), PRE_CPU_ITERATIONS)
            cv_array, cv_decode_ms = None, None
            if cv2 is not None:
                encoded = np.frombuffer(data, np.uint8)

                def cv_decode() -> np.ndarray:
                    return cv2.cvtColor(cv2.imdecode(encoded, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

                cv_decode_ms = timed_median(cv_decode, PRE_CPU_ITERATIONS)
                cv_array = cv_decode()
            # --- CPU reference
            ref = preprocess_reference(cpu_img, size=size).tensor
            times, transfers = [], []
            for i in range(PRE_CPU_ITERATIONS + 1):
                t0 = time.perf_counter()
                out = preprocess_reference(cpu_img, size=size).tensor
                t1 = time.perf_counter()
                if has_cuda:
                    out.to("cuda")
                    torch.cuda.synchronize()
                t2 = time.perf_counter()
                if i:
                    times.append((t1 - t0) * 1000)
                    transfers.append((t2 - t1) * 1000)
            methods.append(
                {
                    "id": "cpu_reference",
                    "label": "CPU reference",
                    "device": "cpu",
                    "description": "PyTorch tensor operations on the CPU in float32 (the numerical reference).",
                    "decode_ms": pil_decode_ms,
                    "decoder": "Pillow (CPU)",
                    "compute_ms": median_ms(times),
                    "transfer_ms": median_ms(transfers) if has_cuda else 0.0,
                    "transfer_note": f"float32 3×{size}×{size} tensor copied to the GPU after preprocessing" if has_cuda else "no GPU",
                    "iterations": len(times),
                    "output": ref,
                    "steps": ["FOV detection (mask + row/column counts)", "Square crop with zero padding",
                              "Antialiased bilinear resize", "Normalize"],
                }
            )
            # --- Optimized CPU (OpenCV), when installed
            times, transfers = [], []
            for i in range(PRE_CPU_ITERATIONS + 1 if cv2 is not None else 0):
                t0 = time.perf_counter()
                out_np = opencv_path(cv_array)
                t1 = time.perf_counter()
                if has_cuda:
                    torch.from_numpy(out_np).to("cuda")
                    torch.cuda.synchronize()
                t2 = time.perf_counter()
                if i:
                    times.append((t1 - t0) * 1000)
                    transfers.append((t2 - t1) * 1000)
            if cv2 is not None:
                methods.append(
                    {
                        "id": "cpu_opencv",
                        "label": "Optimized CPU (OpenCV)",
                        "device": "cpu",
                        "description": "cv2.imdecode, uint8 crop + cv2.resize(INTER_AREA) + NumPy normalize. A strong CPU "
                        "baseline; its decoder and area filter differ slightly from the reference.",
                        "decode_ms": cv_decode_ms,
                        "decoder": "OpenCV imdecode (CPU)",
                        "compute_ms": median_ms(times),
                        "transfer_ms": median_ms(transfers) if has_cuda else 0.0,
                        "transfer_note": f"float32 3×{size}×{size} tensor copied to the GPU after preprocessing" if has_cuda else "no GPU",
                        "iterations": len(times),
                        "output": torch.from_numpy(out_np),
                        "steps": ["cv2.imdecode", "FOV detection (NumPy)", "cv2.copyMakeBorder", "cv2.resize INTER_AREA",
                                  "NumPy normalize"],
                    }
                )
            if has_cuda:
                for method_id in ("pytorch_cuda", "custom_cuda"):
                    if method_id == "custom_cuda" and kernels.status().state != "ready":
                        continue
                    times, transfers = [], []
                    gpu_out = None
                    for i in range(PRE_GPU_ITERATIONS + 5):
                        torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        gpu_img = cpu_img.to("cuda")
                        torch.cuda.synchronize()
                        t1 = time.perf_counter()
                        if method_id == "custom_cuda":
                            gpu_out, _ = kernels.preprocess(gpu_img, size=size, block_threads=tpb)
                        else:
                            gpu_out = preprocess_reference(gpu_img, size=size).tensor
                        torch.cuda.synchronize()
                        t2 = time.perf_counter()
                        if i >= 5:
                            transfers.append((t1 - t0) * 1000)
                            times.append((t2 - t1) * 1000)
                    methods.append(
                        {
                            "id": method_id,
                            "label": "PyTorch GPU" if method_id == "pytorch_cuda" else "Custom CUDA kernel",
                            "device": "cuda",
                            "description": (
                                "The same tensor operations as the reference, executed by PyTorch on the GPU "
                                "(several kernels plus one host synchronization to read the crop box)."
                                if method_id == "pytorch_cuda"
                                else "Three CUDA kernels: tiled FOV counting, a bounding-box reduction and one fused "
                                "crop/resize/normalize pass. No host synchronization in between."
                            ),
                            "decode_ms": pil_decode_ms,
                            "decoder": "Pillow (CPU)",
                            "compute_ms": median_ms(times),
                            "transfer_ms": median_ms(transfers),
                            "transfer_note": f"raw uint8 {array.shape[1]}×{array.shape[0]}×3 image "
                            f"({array.nbytes / 1e6:.1f} MB) copied to the GPU before preprocessing",
                            "iterations": len(times),
                            "output": gpu_out.float().cpu(),
                            "steps": (
                                ["amax + comparisons + sums", "nonzero + host sync for the box", "zeros + slice copy",
                                 "F.interpolate(antialias=True)", "subtract/divide"]
                                if method_id == "pytorch_cuda"
                                else ["fov_count_kernel (shared-memory tiles)", "fov_bbox_kernel (block reduction)",
                                      "resize_normalize_kernel (fused)"]
                            ),
                        }
                    )
                if kernels.status().state == "ready":
                    from torchvision.io import ImageReadMode, decode_jpeg

                    raw = torch.frombuffer(bytearray(data), dtype=torch.uint8)
                    times, decodes = [], []
                    nv_out = None
                    for i in range(PRE_GPU_ITERATIONS + 5):
                        torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        view = decode_jpeg(raw, mode=ImageReadMode.RGB, device="cuda").permute(1, 2, 0)
                        torch.cuda.synchronize()
                        t1 = time.perf_counter()
                        nv_out, _ = kernels.preprocess(view, size=size, block_threads=tpb)
                        torch.cuda.synchronize()
                        t2 = time.perf_counter()
                        if i >= 5:
                            decodes.append((t1 - t0) * 1000)
                            times.append((t2 - t1) * 1000)
                    methods.append(
                        {
                            "id": "nvjpeg_custom",
                            "label": "nvJPEG + custom kernel",
                            "device": "cuda",
                            "description": "Only the compressed JPEG travels to the GPU. nvJPEG decodes it there and the custom "
                            "kernel reads the planar decode in place through strides — no layout copy, no CPU decoding.",
                            "decode_ms": median_ms(decodes),
                            "decoder": "nvJPEG (GPU)",
                            "compute_ms": median_ms(times),
                            "transfer_ms": 0.0,
                            "transfer_note": f"compressed JPEG ({len(data) / 2**20:.2f} MB) uploaded inside the nvJPEG call, "
                            "counted in decode",
                            "iterations": len(times),
                            "output": nv_out.float().cpu(),
                            "steps": ["nvJPEG decode on the GPU (planar RGB)", "fov_count_kernel (strided read)",
                                      "fov_bbox_kernel (block reduction)", "resize_normalize_kernel (fused, strided)"],
                        }
                    )

        results = []
        for m in methods:
            out = m.pop("output")
            diff = (out - ref).abs()
            m.update(
                {
                    "total_ms": round(m["compute_ms"] + m["transfer_ms"] + (m.get("decode_ms") or 0.0), 4),
                    "output_shape": [1, *list(out.shape)],
                    "output_dtype": "float32",
                    "max_abs_error": round(float(diff.max()), 8),
                    "mean_abs_error": round(float(diff.mean()), 9),
                }
            )
            results.append(m)
        ref_compute = results[0]["compute_ms"]
        ref_total = results[0]["total_ms"]
        for m in results:
            m["speedup_vs_reference_compute"] = round(ref_compute / m["compute_ms"], 2) if m["compute_ms"] else None
            m["speedup_vs_reference_total"] = round(ref_total / m["total_ms"], 2) if m["total_ms"] else None
        h, w = array.shape[:2]
        row_min, col_min = fov_min_counts(h, w)
        return {
            "image": {
                "file": meta["file"],
                "split": meta.get("split"),
                "random": "split" in meta,
                "width": w,
                "height": h,
                "megapixels": round(w * h / 1e6, 2),
                "license": meta.get("license"),
            },
            "output_size": size,
            "fov": {"threshold": config.FOV_THRESHOLD, "row_min": row_min, "col_min": col_min},
            "kernel": {
                "state": kernels.status().state,
                "arch": kernels.status().arch,
                "build_seconds": kernels.status().build_seconds,
            },
            "methods": results,
            "reference": "cpu_reference",
            "cpu_threads": used_threads,
            "block_threads": tpb or None,
            "block": [32, tpb // 32] if tpb else [16, 16],
            "measured_at": _now(),
            "notes": [
                "total_ms = JPEG decoding + host-to-device transfer + preprocessing compute, i.e. from file bytes to a "
                "tensor on the GPU. Methods without their own decoder start from Pillow's CPU decode.",
                "Errors are measured against the CPU reference output (same normalized units the model sees); "
                "a different JPEG decoder changes some pixels slightly, which shows up as a small error.",
            ],
        }

    # ------------------------------------------------- end-to-end throughput
    def _pipeline_inputs(self) -> dict:
        """The active run's random original JPEGs as bytes in memory, drawn without repeats from the pool (EXIF-rotated
        files excluded: nvJPEG ignores orientation). Repeated only when fewer than PIPELINE_IMAGES are available."""
        if self._jpegs is not None and len(self._jpegs["blobs"]) == PIPELINE_IMAGES:
            return self._jpegs
        from PIL import Image

        pool = self._pool()
        order = list(pool)
        self._rng("jpeg").shuffle(order)
        blobs: list[bytes] = []
        pixels: list[int] = []
        chosen: list[dict] = []
        for item in order:
            if len(blobs) >= PIPELINE_IMAGES:
                break
            data = item["path"].read_bytes()
            with Image.open(io.BytesIO(data)) as im:
                if im.format != "JPEG" or im.getexif().get(0x0112, 1) != 1:
                    continue
                pixels.append(im.width * im.height)
            blobs.append(data)
            chosen.append(item)
        if not blobs:
            raise RuntimeError("No JPEG images available for the throughput test (dataset and samples missing).")
        distinct = len(blobs)
        while len(blobs) < PIPELINE_IMAGES:  # repeat when only a few photographs are available
            blobs.append(blobs[len(blobs) % distinct])
        self._record_inputs(jpeg_images=[self._image_label(it) for it in chosen], jpeg_image_ids=[it["library_id"] for it in chosen])
        self._jpegs = {
            "blobs": blobs,
            "source": f"{distinct} random images from {self._pool_name(pool)}",
            "distinct": distinct,
            "median_megapixels": round(statistics.median(pixels) / 1e6, 1),
            "median_file_mb": round(statistics.median(len(b) for b in blobs[:distinct]) / 2**20, 2),
        }
        return self._jpegs

    def _bench_pipeline(self) -> dict:
        """Images per second from JPEG bytes to predicted grades, for four execution paths."""
        try:
            import cv2
        except ImportError:
            cv2 = None
        from torchvision.io import ImageReadMode, decode_jpeg

        inputs = self._pipeline_inputs()
        blobs: list[bytes] = inputs["blobs"]
        size = self.engine.input_size
        bs = PIPELINE_BATCH
        engine = self.engine
        threads = max(2, min(os.cpu_count() or 2, 16))
        kernel_ready = kernels.status().state == "ready"
        use_compile = importlib.util.find_spec("triton") is not None

        def batches_of(n: int) -> list[list[bytes]]:
            return [blobs[i : i + bs] for i in range(0, n, bs)]

        def cpu_decode(data: bytes) -> np.ndarray:
            if cv2 is None:
                return decode_rgb(data)
            return cv2.cvtColor(cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

        def cpu_path(batches, clock):
            model = engine.model("cpu", "fp32")
            outs = []
            clock.start()
            for batch in batches:
                arrays = [decode_rgb(b) for b in batch]
                clock.mark("decode")
                x = torch.stack([preprocess_reference(torch.from_numpy(a), size=size).tensor for a in arrays])
                clock.mark("preprocess")
                outs.append(torch.softmax(model(x), dim=1))
                clock.mark("inference")
            return torch.cat(outs)

        def gpu_from_arrays(model, arrays, outs, clock):
            images = [torch.from_numpy(a).to("cuda") for a in arrays]
            clock.mark("transfer")
            x = torch.stack([preprocess_reference(im, size=size).tensor for im in images])
            clock.mark("preprocess")
            outs.append(torch.softmax(model(x), dim=1))
            clock.mark("inference")

        def gpu_standard(batches, clock):
            model = engine.model("cuda", "fp32")
            outs: list[torch.Tensor] = []
            clock.start()
            for batch in batches:
                arrays = [decode_rgb(b) for b in batch]
                clock.mark("decode")
                gpu_from_arrays(model, arrays, outs, clock)
            return torch.cat(outs).float().cpu()

        def gpu_threads(batches, clock):
            # The next batch decodes on the thread pool while the GPU works on the current one.
            model = engine.model("cuda", "fp32")
            outs: list[torch.Tensor] = []
            clock.start()
            pending = [pool.submit(cpu_decode, b) for b in batches[0]]
            for i in range(len(batches)):
                arrays = [f.result() for f in pending]
                if i + 1 < len(batches):
                    pending = [pool.submit(cpu_decode, b) for b in batches[i + 1]]
                clock.mark("decode")
                gpu_from_arrays(model, arrays, outs, clock)
            return torch.cat(outs).float().cpu()

        if use_compile:
            compiled = engine.compiled_fp16()

            def forward(x):
                torch.compiler.cudagraph_mark_step_begin()
                return compiled(x)
        else:
            forward = engine.model("cuda", "fp16")

        def preprocess_gpu(image: torch.Tensor) -> torch.Tensor:
            if kernel_ready:
                return kernels.preprocess(image, size=size, half=True)[0]
            return preprocess_reference(image, size=size).tensor.half()

        def gpu_optimized(batches, clock):
            outs: list[torch.Tensor] = []
            clock.start()
            for batch in batches:
                raws = [torch.frombuffer(bytearray(b), dtype=torch.uint8) for b in batch]
                images = decode_jpeg(raws, mode=ImageReadMode.RGB, device="cuda")
                clock.mark("decode")
                x = torch.stack([preprocess_gpu(im.permute(1, 2, 0)) for im in images])
                clock.mark("preprocess")
                outs.append(torch.softmax(forward(x).float(), dim=1))
                clock.mark("inference")
            return torch.cat(outs).cpu()

        def measure(fn, batches, passes: int, warm: int) -> tuple[list[float], torch.Tensor, dict[str, float]]:
            for _ in range(warm):
                fn(batches[:1], _StageClock(False))
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            seconds, probs = [], None
            for _ in range(passes):
                t0 = time.perf_counter()
                probs = fn(batches, _StageClock(False))
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                seconds.append(time.perf_counter() - t0)
            clock = _StageClock(True)
            t0 = time.perf_counter()
            staged = fn(batches, clock)
            if not passes:  # CPU: one instrumented pass is also the timed pass (no asynchronous work to disturb)
                seconds, probs = [time.perf_counter() - t0], staged
            return seconds, probs, clock.totals

        decoder_threads = f"{'OpenCV' if cv2 is not None else 'Pillow'}, {threads} threads"
        specs = [
            {
                "id": "cpu_fp32",
                "label": "CPU FP32",
                "description": "Everything on the CPU: Pillow decode, reference preprocessing and FP32 inference.",
                "decoder": "Pillow, 1 thread",
                "preprocessing": "CPU reference",
                "inference": "CPU FP32 eager",
                "fn": cpu_path,
                "images": min(PIPELINE_CPU_IMAGES, len(blobs)),
                "passes": 0,
                "warm": 0,
            },
            {
                "id": "cuda_fp32",
                "label": "GPU FP32, standard",
                "description": "The usual GPU recipe: decode with Pillow on the CPU, copy the pixels over, preprocess with "
                "PyTorch GPU ops and run FP32 inference.",
                "decoder": "Pillow, 1 thread",
                "preprocessing": "PyTorch GPU ops",
                "inference": "GPU FP32 eager",
                "fn": gpu_standard,
                "images": len(blobs),
                "passes": PIPELINE_PASSES["cuda_fp32"],
                "warm": 1,
            },
            {
                "id": "cuda_fp32_threads",
                "label": "GPU FP32 + parallel CPU decode",
                "description": f"The standard GPU path with decoding spread over {threads} CPU threads ({'OpenCV releases the GIL' if cv2 is not None else 'Pillow'}), "
                "decoding the next batch while the GPU processes the current one — the usual data-loader fix.",
                "decoder": decoder_threads,
                "preprocessing": "PyTorch GPU ops",
                "inference": "GPU FP32 eager",
                "fn": gpu_threads,
                "images": len(blobs),
                "passes": PIPELINE_PASSES["cuda_fp32_threads"],
                "warm": 1,
            },
            {
                "id": "cuda_optimized",
                "label": "GPU fully optimized",
                "description": "Only compressed bytes leave the CPU: batched nvJPEG decode on the GPU, "
                + ("the custom CUDA kernel" if kernel_ready else "PyTorch GPU preprocessing")
                + " writing FP16, and "
                + ("the torch.compile FP16 model." if use_compile else "the FP16 model."),
                "decoder": "nvJPEG (GPU), batched",
                "preprocessing": "Custom CUDA kernel → FP16" if kernel_ready else "PyTorch GPU ops → FP16",
                "inference": "GPU FP16 + torch.compile" if use_compile else "GPU FP16 eager",
                "fn": gpu_optimized,
                "images": len(blobs),
                "passes": PIPELINE_PASSES["cuda_optimized"],
                "warm": 3,  # compiled CUDA-graph trees record during their first calls
            },
        ]

        compile_seconds = None
        rows = []
        with engine.lock, torch.inference_mode(), ThreadPoolExecutor(threads, thread_name_prefix="decode") as pool:
            if use_compile and bs not in engine.compiled_shapes:
                first = batches_of(bs)[0]
                images = decode_jpeg([torch.frombuffer(bytearray(b), dtype=torch.uint8) for b in first],
                                     mode=ImageReadMode.RGB, device="cuda")
                x = torch.stack([preprocess_gpu(im.permute(1, 2, 0)) for im in images])
                t_compile = time.perf_counter()
                forward(x)
                torch.cuda.synchronize()
                compile_seconds = round(time.perf_counter() - t_compile, 1)
                engine.compiled_shapes.add(bs)
                del images, x
            for spec in specs:
                batches = batches_of(spec["images"])
                seconds, probs, stages = measure(spec["fn"], batches, spec["passes"], spec["warm"])
                n = sum(len(b) for b in batches)
                median_s = statistics.median(seconds)
                rows.append(
                    {
                        **{k: v for k, v in spec.items() if k not in ("fn", "passes", "warm")},
                        "images": n,
                        "passes": len(seconds),
                        "seconds_median": round(median_s, 4),
                        "images_per_second": round(n / median_s, 1),
                        "ms_per_image": round(median_s * 1000 / n, 3),
                        "stage_ms_per_image": {
                            stage: round(stages.get(stage, 0.0) * 1000 / n, 3)
                            for stage in ("decode", "transfer", "preprocess", "inference")
                        },
                        "_probs": probs,
                    }
                )
            torch.cuda.empty_cache()

        reference = next(r for r in rows if r["id"] == "cuda_fp32")
        ref_probs = reference["_probs"]
        cpu_ips = rows[0]["images_per_second"]
        for r in rows:
            probs = r.pop("_probs")
            m = min(len(probs), len(ref_probs))
            r["compared_images"] = m
            r["agreement_vs_reference"] = round(float((probs[:m].argmax(1) == ref_probs[:m].argmax(1)).float().mean()), 4)
            r["max_abs_prob_diff_vs_reference"] = round(float((probs[:m] - ref_probs[:m]).abs().max()), 6)
            r["stage_total_ms_per_image"] = round(sum(r["stage_ms_per_image"].values()), 3)
            r["speedup_vs_cpu"] = round(r["images_per_second"] / cpu_ips, 1) if cpu_ips else None

        cpu_row = rows[0]
        notes = [
            f"Every path grades the same JPEG images ({inputs['median_megapixels']} MP median), held in memory so disk "
            f"reads are excluded, in batches of {bs}. Images per second = images ÷ wall time, the median of the timed passes "
            "after a warm-up batch.",
            f"The CPU path grades the first {cpu_row['images']} images only, in one timed pass "
            f"({cpu_row['seconds_median']:.1f} s), to keep the run short.",
            "The stage breakdown comes from one extra pass with a GPU synchronization after every stage, so its stages add up "
            "to a little more than the throughput time.",
            f"With parallel decoding, “decode” is the time the GPU waited for images the {threads} decode threads had not "
            "finished yet.",
            "Agreement compares each path's predicted grade with the standard GPU FP32 path on the images both graded.",
        ]
        if compile_seconds is not None:
            notes.append(f"torch.compile compiled batch size {bs} in {compile_seconds} s before timing; that time is not counted.")
        if inputs["distinct"] < PIPELINE_IMAGES:
            notes.append(f"Only {inputs['distinct']} distinct images were available, so they are repeated.")
        return {
            "batch_size": bs,
            "input": {
                "source": inputs["source"],
                "images": len(blobs),
                "distinct_images": inputs["distinct"],
                "median_megapixels": inputs["median_megapixels"],
                "median_file_mb": inputs["median_file_mb"],
            },
            "decode_threads": threads,
            "cpu_threads": torch.get_num_threads(),
            "reference": "cuda_fp32",
            "compile_seconds": compile_seconds,
            "paths": rows,
            "measured_at": _now(),
            "notes": notes,
        }

    # ------------------------------------------------------------- speed test
    def _speed_meta(self) -> dict:
        inputs = self._pipeline_inputs()
        return {
            "batch_size": SPEED_BATCH,
            "image_size": self.engine.input_size,
            "source": inputs["source"],
            "median_megapixels": inputs["median_megapixels"],
            "gpu_photos": min(SPEED_GPU_PHOTOS, len(inputs["blobs"])),
            "cpu_photos": SPEED_CPU_PHOTOS,
            "passes": SPEED_PASSES,
            "steps": [],
        }

    def _speed_fn(self, rung: str, size: int):
        """Batch of JPEG bytes → softmax probabilities, for one cumulative rung of the ladder."""
        from torchvision.io import ImageReadMode, decode_jpeg

        engine = self.engine
        if rung in ("kernel", "fp16", "compile") and kernels.status().state != "ready":
            raise RuntimeError("The custom CUDA kernel is not compiled on this server.")
        if rung == "compile" and importlib.util.find_spec("triton") is None:
            raise RuntimeError("torch.compile needs Triton to generate GPU kernels.")

        def gpu_decode(batch: list[bytes]) -> list[torch.Tensor]:
            raws = [torch.frombuffer(bytearray(b), dtype=torch.uint8) for b in batch]
            return [im.permute(1, 2, 0) for im in decode_jpeg(raws, mode=ImageReadMode.RGB, device="cuda")]

        if rung == "cpu":
            model = engine.model("cpu", "fp32")
            return lambda batch: torch.softmax(
                model(torch.stack([preprocess_reference(torch.from_numpy(decode_rgb(b)), size=size).tensor for b in batch])), 1
            )
        if rung == "basic":
            model = engine.model("cuda", "fp32")
            return lambda batch: torch.softmax(
                model(torch.stack([preprocess_reference(torch.from_numpy(decode_rgb(b)).to("cuda"), size=size).tensor for b in batch])), 1
            )
        if rung == "gpu_decode":
            model = engine.model("cuda", "fp32")
            return lambda batch: torch.softmax(model(torch.stack([preprocess_reference(im, size=size).tensor for im in gpu_decode(batch)])), 1)
        if rung == "kernel":
            model = engine.model("cuda", "fp32")
            return lambda batch: torch.softmax(model(torch.stack([kernels.preprocess(im, size=size)[0] for im in gpu_decode(batch)])), 1)
        if rung == "fp16":
            model = engine.model("cuda", "fp16")
            return lambda batch: torch.softmax(
                model(torch.stack([kernels.preprocess(im, size=size, half=True)[0] for im in gpu_decode(batch)])).float(), 1
            )
        compiled = engine.compiled_fp16()

        def run(batch: list[bytes]) -> torch.Tensor:
            x = torch.stack([kernels.preprocess(im, size=size, half=True)[0] for im in gpu_decode(batch)])
            torch.compiler.cudagraph_mark_step_begin()
            return torch.softmax(compiled(x).float(), 1)

        return run

    def _time_speed(self, rung: str, size: int, photos: list[bytes]) -> dict:
        """Median seconds per pass over `images` in batches of SPEED_BATCH (CPU: one pass), plus the grades."""
        fn = self._speed_fn(rung, size)
        batches = [photos[i : i + SPEED_BATCH] for i in range(0, len(photos), SPEED_BATCH)]
        gpu = rung != "cpu"
        compile_seconds = None
        with self.engine.lock, torch.inference_mode():
            if gpu:
                if rung == "compile":
                    t0 = time.perf_counter()
                    fn(batches[0])
                    torch.cuda.synchronize()
                    compile_seconds = round(time.perf_counter() - t0, 1)
                for _ in range(3 if rung == "compile" else 1):  # cuDNN autotuning / CUDA-graph recording stay untimed
                    fn(batches[0])
                torch.cuda.synchronize()
            seconds, probs = [], None
            for _ in range(SPEED_PASSES if gpu else 1):
                t0 = time.perf_counter()
                probs = torch.cat([fn(b).float().cpu() for b in batches])
                seconds.append(time.perf_counter() - t0)
        median_s = statistics.median(seconds)
        n = len(photos)
        return {
            "photos": n,
            "passes": len(seconds),
            "seconds_median": round(median_s, 4),
            "ms_per_image": round(median_s * 1000 / n, 3),
            "images_per_second": round(n / median_s, 1),
            "compile_seconds": compile_seconds,
            "_probs": probs,
        }

    def _bench_ladder_rung(self, run_id: str, rung: str) -> dict:
        label, detail = next((lbl, d) for rid, lbl, d in LADDER_RUNGS if rid == rung)
        blobs = self._pipeline_inputs()["blobs"]
        photos = blobs[: SPEED_CPU_PHOTOS if rung == "cpu" else SPEED_GPU_PHOTOS]
        row = self._time_speed(rung, self.engine.input_size, photos)
        self._ladder_probs.setdefault(run_id, {})[rung] = row.pop("_probs")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return {"id": rung, "label": label, "detail": detail, **row}

    def _update_agreement(self, run_id: str, rows: list[dict]) -> None:
        """Speed-ups and agreement with the basic GPU's grades (the strict FP32 reference) for every finished rung."""
        probs = self._ladder_probs.get(run_id, {})
        ref = probs.get("basic")
        cpu_ms = next((r["ms_per_image"] for r in rows if r["id"] == "cpu"), None)
        previous = None
        for r in rows:
            r["speedup_vs_cpu"] = round(cpu_ms / r["ms_per_image"], 1) if cpu_ms else None
            r["speedup_vs_previous"] = round(previous / r["ms_per_image"], 2) if previous else None
            previous = r["ms_per_image"]
            p = probs.get(r["id"])
            if ref is not None and p is not None:
                m = min(len(p), len(ref))
                r["compared_images"] = m
                r["agreement_vs_reference"] = round(float((p[:m].argmax(1) == ref[:m].argmax(1)).float().mean()), 4)

    def _size_photos(self, n: int) -> list[bytes]:
        """N × N JPEG images: the test images' field of view, resized with the app's reference pipeline."""
        if n not in self._size_blobs:
            from torchvision.io import ImageReadMode, decode_jpeg

            blobs = self._pipeline_inputs()["blobs"][: SPEED_GPU_PHOTOS]
            out = []
            with torch.inference_mode():
                for i in range(0, len(blobs), SPEED_BATCH):
                    raws = [torch.frombuffer(bytearray(b), dtype=torch.uint8) for b in blobs[i : i + SPEED_BATCH]]
                    for im in decode_jpeg(raws, mode=ImageReadMode.RGB, device="cuda"):
                        resized = preprocess_reference(im.permute(1, 2, 0), size=n).resized
                        out.append(encode_jpeg(to_display(resized), quality=92))
            self._size_blobs[n] = out
        return self._size_blobs[n]

    def _bench_size(self, n: int) -> dict:
        """CPU, basic GPU and enhanced GPU on N × N images; the AI works at the image's own size."""
        photos = self._size_photos(n)
        tiers = {}
        for tier, rung in (("cpu", "cpu"), ("basic", "basic"), ("enhanced", "compile")):
            row = self._time_speed(rung, n, photos[: SPEED_CPU_PHOTOS if rung == "cpu" else SPEED_GPU_PHOTOS])
            row.pop("_probs")
            tiers[tier] = row
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        cpu_ms = tiers["cpu"]["ms_per_image"]
        for row in tiers.values():
            row["speedup_vs_cpu"] = round(cpu_ms / row["ms_per_image"], 1)
        return {"size": n, "megapixels": round(n * n / 1e6, 2), "tiers": tiers}

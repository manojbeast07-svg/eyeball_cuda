"""GPU telemetry from NVML, sampled while GPU benchmark steps run.

Optional: needs the ``nvidia-ml-py`` package (imported as ``pynvml``). Without it, or without a GPU, telemetry is
reported as unavailable with the reason — never as zeros. Every value comes from an NVML query; a metric the driver
does not report stays ``None``.

NVML utilization is device-wide: it counts kernels from every process on the GPU, not only this server's.
"""
from __future__ import annotations

import os
import statistics
import threading
import time
from typing import Callable

import torch

_lock = threading.Lock()
_nvml = None
_handle = None
_reason: str | None = "not initialised"


def _init() -> None:
    global _nvml, _handle, _reason
    with _lock:
        if _reason != "not initialised":
            return
        if not torch.cuda.is_available():
            _reason = "No CUDA device."
            return
        try:
            import pynvml
        except ImportError:
            _reason = "The nvidia-ml-py package (pynvml) is not installed."
            return
        try:
            pynvml.nvmlInit()
            uuid = str(torch.cuda.get_device_properties(0).uuid)
            handle = None
            for candidate in (f"GPU-{uuid}", uuid):  # NVML expects the "GPU-" prefix; older PyTorch included it
                try:
                    handle = pynvml.nvmlDeviceGetHandleByUUID(candidate)
                    break
                except pynvml.NVMLError:
                    continue
            if handle is None:
                raise RuntimeError("could not match the CUDA device to an NVML device")
            _nvml, _handle, _reason = pynvml, handle, None
        except Exception as exc:  # driver without NVML, permission problems, …
            _reason = f"NVML unavailable: {exc}"


def status() -> dict:
    _init()
    return {
        "available": _reason is None,
        "reason": _reason,
        "source": "NVML (nvidia-ml-py)",
        "note": "Utilization is device-wide and includes other processes on the GPU.",
    }


def _query(fn, *args):
    try:
        return fn(*args)
    except Exception:  # metric not supported by this driver / GPU
        return None


def sample() -> dict | None:
    """One snapshot of the GPU's counters, or None when telemetry is unavailable."""
    _init()
    if _reason is not None:
        return None
    nv, h = _nvml, _handle
    util = _query(nv.nvmlDeviceGetUtilizationRates, h)
    mem = _query(nv.nvmlDeviceGetMemoryInfo, h)
    power = _query(nv.nvmlDeviceGetPowerUsage, h)
    return {
        "t": time.time(),
        "gpu_util_pct": util.gpu if util is not None else None,
        "mem_util_pct": util.memory if util is not None else None,
        "mem_used_mb": round(mem.used / 2**20) if mem is not None else None,
        "mem_total_mb": round(mem.total / 2**20) if mem is not None else None,
        "temperature_c": _query(nv.nvmlDeviceGetTemperature, h, nv.NVML_TEMPERATURE_GPU),
        "power_w": round(power / 1000, 1) if power is not None else None,
        "sm_clock_mhz": _query(nv.nvmlDeviceGetClockInfo, h, nv.NVML_CLOCK_SM),
        "mem_clock_mhz": _query(nv.nvmlDeviceGetClockInfo, h, nv.NVML_CLOCK_MEM),
    }


def other_processes() -> list[dict] | None:
    """Other processes holding this GPU (compute and graphics), or None when NVML cannot tell."""
    _init()
    if _reason is not None:
        return None
    nv, h = _nvml, _handle
    seen: dict[int, int | None] = {}
    for fn in ("nvmlDeviceGetComputeRunningProcesses", "nvmlDeviceGetGraphicsRunningProcesses"):
        procs = _query(getattr(nv, fn), h)
        if procs is None:
            continue
        for p in procs:
            if p.pid != os.getpid():
                used = getattr(p, "usedGpuMemory", None)
                seen[p.pid] = round(used / 2**20) if isinstance(used, int) and used > 0 else None
    return [{"pid": pid, "used_mb": mb} for pid, mb in sorted(seen.items())]


def _summarize(samples: list[dict]) -> dict:
    def series(key: str) -> list[float]:
        return [s[key] for s in samples if s.get(key) is not None]

    def mean(key: str) -> float | None:
        v = series(key)
        return round(statistics.fmean(v), 1) if v else None

    def peak(key: str) -> float | None:
        v = series(key)
        return max(v) if v else None

    return {
        "gpu_util_pct": {"mean": mean("gpu_util_pct"), "max": peak("gpu_util_pct")},
        "mem_util_pct": {"mean": mean("mem_util_pct"), "max": peak("mem_util_pct")},
        "mem_used_mb": {"max": peak("mem_used_mb")},
        "mem_total_mb": peak("mem_total_mb"),
        "temperature_c": {"max": peak("temperature_c")},
        "power_w": {"mean": mean("power_w"), "max": peak("power_w")},
        "sm_clock_mhz": {"mean": mean("sm_clock_mhz"), "min": min(series("sm_clock_mhz"), default=None)},
        "mem_clock_mhz": {"mean": mean("mem_clock_mhz")},
    }


class Sampler:
    """Samples NVML on a background thread for the length of a GPU step.

    ``window_start()`` / ``window_end()`` bracket the timed runs: both take a sample immediately, so even a timed loop
    shorter than the sampling interval is covered, and the summary only uses samples from inside that window.
    ``on_sample`` receives the newest sample at most once a second (the run's live readout).
    NVML queries take microseconds and never touch CUDA streams, so sampling does not disturb GPU timing.
    """

    def __init__(self, interval_s: float = 0.2, on_sample: Callable[[dict], None] | None = None) -> None:
        self.interval_s = interval_s
        self.on_sample = on_sample
        self.available = status()["available"]
        self._samples: list[dict] = []
        self._window: list[float | None] = [None, None]
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._published = 0.0
        self._others: dict[int, dict] = {}

    def _take(self, force_publish: bool = False) -> None:
        s = sample()
        if s is None:
            return
        self._samples.append(s)
        if self.on_sample and (force_publish or s["t"] - self._published >= 1.0):
            self._published = s["t"]
            self.on_sample(s)

    def _note_processes(self) -> None:
        for p in other_processes() or []:
            self._others[p["pid"]] = p

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            self._take()

    def __enter__(self) -> "Sampler":
        if self.available:
            self._note_processes()
            self._take(force_publish=True)
            self._thread = threading.Thread(target=self._loop, name="gpu-telemetry", daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)

    def window_start(self) -> None:
        if self.available:
            self._take()
            self._window[0] = self._samples[-1]["t"] if self._samples else time.time()

    def window_end(self) -> None:
        if self.available:
            self._take(force_publish=True)
            self._window[1] = self._samples[-1]["t"] if self._samples else time.time()
            self._note_processes()

    def summary(self) -> dict:
        if not self.available:
            return {"available": False, "reason": status()["reason"]}
        start, end = self._window
        inside = [s for s in self._samples if start is not None and end is not None and start <= s["t"] <= end]
        return {
            "available": True,
            "samples": len(inside),
            "window_ms": round((end - start) * 1000, 1) if start is not None and end is not None else None,
            **_summarize(inside),
            "other_processes": sorted(self._others.values(), key=lambda p: p["pid"]),
            "note": "Sampled with NVML during the timed runs. Utilization is the share of the last sampling period in "
            "which any kernel ran on the GPU, from any process.",
        }

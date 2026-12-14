"""Request models for the HTTP API (responses are documented in frontend/src/api/types.ts)."""
from __future__ import annotations

from typing import Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field

Device = Literal["auto", "cpu", "cuda"]


class DeviceRequest(BaseModel):
    device: Device = "auto"


class ClassifyRequest(BaseModel):
    device: Device = "auto"
    precision: Literal["fp32", "fp16"] = "fp32"


class GradCamRequest(BaseModel):
    device: Device = "auto"
    target_class: int | None = Field(default=None, ge=0, description="Defaults to the predicted class")


class DeviceComparisonRequest(BaseModel):
    cpu_repeats: int = Field(default=5, ge=1, le=20)
    gpu_repeats: int = Field(default=20, ge=3, le=100)


class BenchmarkRequest(BaseModel):
    """`modes`, `timed_runs` and `warmup_runs` are accepted as names for `configs`, `iterations` and `warmup`."""

    model_config = ConfigDict(populate_by_name=True)

    configs: list[str] = Field(min_length=1, validation_alias=AliasChoices("configs", "modes"))
    batch_sizes: list[int] = Field(default_factory=list)
    iterations: int = Field(default=1, ge=1, le=200, validation_alias=AliasChoices("iterations", "timed_runs"))
    cpu_iterations: int | None = Field(
        default=None, ge=1, le=200, description="Timed runs for CPU steps (default: the same as iterations)"
    )
    image_seed: int | None = Field(
        default=None, ge=0, lt=2**31, description="Seed of the run's random image draw (default: a fresh random seed)"
    )
    warmup: int = Field(default=5, ge=1, le=50, validation_alias=AliasChoices("warmup", "warmup_runs"))
    cpu_threads: int | None = Field(default=None, ge=1, description="Intra-op CPU threads for CPU steps (default: server setting)")
    threads_per_block: int | None = Field(
        default=None, ge=32, le=1024, description="Block size of the custom resize/normalize kernel (multiple of 32)"
    )
    channels_last: bool = False
    cudnn_benchmark: bool = True

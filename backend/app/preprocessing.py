"""Image validation and the canonical preprocessing pipeline.

The pipeline is written with plain PyTorch tensor operations so the *same*
function runs as the CPU reference implementation (CPU tensor) and as the
PyTorch GPU implementation (CUDA tensor). The custom CUDA kernel in
``backend/cuda_ext`` implements the identical arithmetic in a fused kernel and
is checked numerically against this reference.

Pipeline (uint8 HxWx3 RGB in, float32 3xSxS normalized tensor out):
  1. Field-of-view detection: rows/columns containing enough pixels whose
     brightest channel exceeds ``FOV_THRESHOLD`` define a bounding box.
  2. Square crop: the box is expanded symmetrically to a square; pixels that
     fall outside the image are zero (black) padding.
  3. Resize to ``INPUT_SIZE`` with antialiased bilinear filtering.
  4. Scale to [0, 1] and normalize with the ImageNet channel mean/std.
"""
from __future__ import annotations

import io
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Iterator

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps, UnidentifiedImageError

from . import config

Image.MAX_IMAGE_PIXELS = config.MAX_IMAGE_PIXELS * 2  # hard stop for decompression bombs


# --------------------------------------------------------------------------------------
# Timing helpers
# --------------------------------------------------------------------------------------
class StepTimer:
    """Measures wall-clock time per step, synchronizing CUDA so GPU work is included."""

    def __init__(self, device: torch.device | str) -> None:
        self.device = torch.device(device)
        self.ms: dict[str, float] = {}

    def _sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @contextmanager
    def step(self, name: str) -> Iterator[None]:
        self._sync()
        start = time.perf_counter()
        yield
        self._sync()
        self.ms[name] = self.ms.get(name, 0.0) + (time.perf_counter() - start) * 1000.0


class _NullTimer:
    @contextmanager
    def step(self, name: str) -> Iterator[None]:  # noqa: ARG002 - interface parity
        yield


# --------------------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------------------
@dataclass
class Check:
    id: str
    label: str
    status: str  # "passed" | "warning" | "failed"
    detail: str


@dataclass
class ValidationResult:
    ok: bool
    checks: list[Check]
    width: int | None = None
    height: int | None = None
    format: str | None = None
    mode: str | None = None
    size_bytes: int = 0
    array: np.ndarray | None = field(default=None, repr=False)  # HxWx3 uint8 RGB
    decode_ms: float = 0.0
    exif_rotated: bool = False  # EXIF orientation was applied (GPU decoders ignore EXIF)


_MAGIC = {
    "JPEG": [b"\xff\xd8\xff"],
    "PNG": [b"\x89PNG\r\n\x1a\n"],
}


def validate_and_decode(data: bytes, filename: str | None = None) -> ValidationResult:
    """Run every upload check and decode the image to RGB when they pass."""
    checks: list[Check] = []
    size = len(data)

    if size == 0:
        checks.append(Check("file_size", "File size", "failed", "The file is empty."))
        return ValidationResult(False, checks, size_bytes=size)
    if size > config.MAX_UPLOAD_BYTES:
        checks.append(
            Check(
                "file_size",
                "File size",
                "failed",
                f"{size / 2**20:.1f} MB exceeds the {config.MAX_UPLOAD_BYTES / 2**20:.0f} MB limit.",
            )
        )
        return ValidationResult(False, checks, size_bytes=size)
    checks.append(Check("file_size", "File size", "passed", f"{size / 2**20:.2f} MB"))

    detected = next(
        (fmt for fmt, sigs in _MAGIC.items() if any(data.startswith(s) for s in sigs)), None
    )
    if detected is None:
        checks.append(
            Check(
                "format",
                "File type",
                "failed",
                "Only JPEG and PNG images are supported (file signature not recognised).",
            )
        )
        return ValidationResult(False, checks, size_bytes=size)

    try:
        img = Image.open(io.BytesIO(data))
        width, height = img.size
        fmt = img.format
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        checks.append(Check("format", "File type", "failed", f"Could not read the image header: {exc}"))
        return ValidationResult(False, checks, size_bytes=size)

    if fmt not in config.ALLOWED_FORMATS:
        checks.append(Check("format", "File type", "failed", f"Unsupported format {fmt}."))
        return ValidationResult(False, checks, size_bytes=size)
    ext_note = ""
    if filename and "." in filename:
        ext = filename.rsplit(".", 1)[1].lower()
        expected = {"JPEG": {"jpg", "jpeg"}, "PNG": {"png"}}[fmt]
        if ext not in expected:
            ext_note = f" (file extension .{ext} does not match; content was used)"
    checks.append(Check("format", "File type", "passed", f"{fmt}{ext_note}"))

    side_problem = None
    if min(width, height) < config.MIN_IMAGE_SIDE:
        side_problem = f"{width}×{height} px is too small; each side must be at least {config.MIN_IMAGE_SIDE} px."
    elif max(width, height) > config.MAX_IMAGE_SIDE or width * height > config.MAX_IMAGE_PIXELS:
        side_problem = (
            f"{width}×{height} px is too large; the limit is {config.MAX_IMAGE_SIDE} px per side "
            f"and {config.MAX_IMAGE_PIXELS / 1e6:.0f} megapixels."
        )
    if side_problem:
        checks.append(Check("dimensions", "Dimensions", "failed", side_problem))
        return ValidationResult(False, checks, width=width, height=height, format=fmt, size_bytes=size)
    checks.append(Check("dimensions", "Dimensions", "passed", f"{width}×{height} px"))

    start = time.perf_counter()
    try:
        img.load()
        mode = img.mode
        array, exif_rotated = rgb_array(img)
    except Exception as exc:  # truncated / corrupted payloads surface here
        checks.append(
            Check("decode", "Decodable", "failed", f"The image data is corrupted or truncated: {exc}")
        )
        return ValidationResult(False, checks, width=width, height=height, format=fmt, size_bytes=size)
    decode_ms = (time.perf_counter() - start) * 1000.0
    height, width = array.shape[:2]
    checks.append(Check("decode", "Decodable", "passed", f"Decoded in {decode_ms:.0f} ms"))

    if mode in ("RGB", "RGBA", "P", "CMYK", "YCbCr"):
        note = "RGB" if mode == "RGB" else f"{mode} converted to RGB"
        checks.append(Check("color", "Colour channels", "passed", note))
    else:
        checks.append(
            Check(
                "color",
                "Colour channels",
                "warning",
                f"{mode} image converted to RGB. The model was trained on colour fundus images.",
            )
        )

    checks.append(fundus_heuristic(array))
    return ValidationResult(
        True,
        checks,
        width=width,
        height=height,
        format=fmt,
        mode=mode,
        size_bytes=size,
        array=array,
        decode_ms=decode_ms,
        exif_rotated=exif_rotated,
    )


def rgb_array(img: Image.Image) -> tuple[np.ndarray, bool]:
    """A decoded Pillow image as a writable H×W×3 uint8 RGB array with EXIF orientation applied.

    exif_transpose() and convert("RGB") each return a full-size copy even when there is nothing to do; for a
    12-megapixel image those two copies took longer than decoding the JPEG, so they only run when needed.
    Returns the array and whether an EXIF rotation was applied.
    """
    rotated = img.getexif().get(0x0112, 1) not in (1, None)
    if rotated:
        img = ImageOps.exif_transpose(img)
    if img.mode != "RGB":
        img = img.convert("RGB")
    array = np.asarray(img, dtype=np.uint8)
    return (array if array.flags.writeable else array.copy()), rotated


def decode_rgb(data: bytes) -> np.ndarray:
    """The CPU decode path used at upload (Pillow / libjpeg-turbo), for timing comparisons."""
    return rgb_array(Image.open(io.BytesIO(data)))[0]


def fundus_heuristic(array: np.ndarray) -> Check:
    """Cheap plausibility check: dark corners + reddish field of view.

    This is a heuristic, not a classifier. It only produces a warning so users
    know when a prediction is likely meaningless (e.g. an image of a cat).
    """
    h, w = array.shape[:2]
    scale = 256 / max(h, w)
    small = np.asarray(
        Image.fromarray(array).resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.BILINEAR)
    ).astype(np.int32)
    sh, sw = small.shape[:2]
    bright = small.max(axis=2) > config.FOV_THRESHOLD
    k = max(2, int(0.08 * min(sh, sw)))
    corners = np.concatenate(
        [
            bright[:k, :k].ravel(),
            bright[:k, -k:].ravel(),
            bright[-k:, :k].ravel(),
            bright[-k:, -k:].ravel(),
        ]
    )
    dark_corners = 1.0 - corners.mean()
    coverage = bright.mean()
    inside = small[bright] if bright.any() else small.reshape(-1, 3)
    r, g, b = inside[:, 0].mean(), inside[:, 1].mean(), inside[:, 2].mean()
    red_dominant = r > g and r > b
    plausible = dark_corners >= 0.6 and 0.2 <= coverage <= 0.98 and red_dominant
    detail = (
        f"dark corners {dark_corners:.0%}, field-of-view coverage {coverage:.0%}, "
        f"mean RGB inside ({r:.0f}, {g:.0f}, {b:.0f})"
    )
    if plausible:
        return Check("fundus", "Looks like a fundus image (heuristic)", "passed", detail)
    return Check(
        "fundus",
        "Looks like a fundus image (heuristic)",
        "warning",
        "This does not resemble a typical colour fundus image (circular field of view on a "
        f"dark background). Predictions may be meaningless. {detail}",
    )


# --------------------------------------------------------------------------------------
# Canonical preprocessing (device agnostic)
# --------------------------------------------------------------------------------------
@dataclass
class FovBox:
    x0: int
    y0: int
    x1: int  # exclusive
    y1: int  # exclusive
    found: bool

    def as_list(self) -> list[int]:
        return [self.x0, self.y0, self.x1, self.y1]


@dataclass
class SquareRegion:
    x: int
    y: int
    side: int


@dataclass
class PreprocessOutput:
    tensor: torch.Tensor  # 3xSxS float32, normalized
    resized: torch.Tensor  # 3xSxS float32 in [0, 1] (before normalization)
    box: FovBox
    region: SquareRegion
    timings_ms: dict[str, float]


def fov_min_counts(height: int, width: int, min_fraction: float = config.FOV_MIN_FRACTION) -> tuple[int, int]:
    """Minimum in-FOV pixel counts for a row (spans width) and a column (spans height)."""
    return max(1, int(min_fraction * width)), max(1, int(min_fraction * height))


def fov_bbox(
    image: torch.Tensor,
    threshold: int = config.FOV_THRESHOLD,
    min_fraction: float = config.FOV_MIN_FRACTION,
) -> FovBox:
    """Bounding box of the camera field of view in a HxWx3 uint8 tensor."""
    height, width = int(image.shape[0]), int(image.shape[1])
    mask = image.amax(dim=2) > threshold
    row_min, col_min = fov_min_counts(height, width, min_fraction)
    rows = torch.nonzero(mask.sum(dim=1) >= row_min).flatten()
    cols = torch.nonzero(mask.sum(dim=0) >= col_min).flatten()
    if rows.numel() == 0 or cols.numel() == 0:
        return FovBox(0, 0, width, height, found=False)
    bounds = torch.stack([cols[0], rows[0], cols[-1], rows[-1]]).tolist()  # one host sync
    return FovBox(bounds[0], bounds[1], bounds[2] + 1, bounds[3] + 1, found=True)


def square_region(box: FovBox) -> SquareRegion:
    w, h = box.x1 - box.x0, box.y1 - box.y0
    side = max(w, h)
    return SquareRegion(box.x0 - (side - w) // 2, box.y0 - (side - h) // 2, side)


def crop_square(image: torch.Tensor, region: SquareRegion) -> torch.Tensor:
    """Square crop of a HxWx3 uint8 image as 3xSxS float in [0, 1], zero-padded outside."""
    height, width = int(image.shape[0]), int(image.shape[1])
    out = torch.zeros((3, region.side, region.side), dtype=torch.float32, device=image.device)
    ix0, iy0 = max(region.x, 0), max(region.y, 0)
    ix1, iy1 = min(region.x + region.side, width), min(region.y + region.side, height)
    if ix1 > ix0 and iy1 > iy0:
        patch = image[iy0:iy1, ix0:ix1].permute(2, 0, 1).to(torch.float32) / 255.0
        out[:, iy0 - region.y : iy1 - region.y, ix0 - region.x : ix1 - region.x] = patch
    return out


def preprocess_reference(
    image: torch.Tensor,
    *,
    size: int = config.INPUT_SIZE,
    mean: tuple[float, float, float] = config.IMAGENET_MEAN,
    std: tuple[float, float, float] = config.IMAGENET_STD,
    threshold: int = config.FOV_THRESHOLD,
    min_fraction: float = config.FOV_MIN_FRACTION,
    timer: StepTimer | None = None,
) -> PreprocessOutput:
    """Run the canonical pipeline on a HxWx3 uint8 tensor (CPU or CUDA)."""
    t = timer or _NullTimer()
    with t.step("fov_detection"):
        box = fov_bbox(image, threshold, min_fraction)
    region = square_region(box)
    with t.step("crop_pad"):
        square = crop_square(image, region)
    with t.step("resize"):
        resized = F.interpolate(
            square[None], size=(size, size), mode="bilinear", align_corners=False, antialias=True
        )[0]
    with t.step("normalize"):
        m = torch.tensor(mean, dtype=torch.float32, device=image.device).view(3, 1, 1)
        s = torch.tensor(std, dtype=torch.float32, device=image.device).view(3, 1, 1)
        tensor = (resized - m) / s
    timings = dict(timer.ms) if timer else {}
    return PreprocessOutput(tensor, resized, box, region, timings)


# --------------------------------------------------------------------------------------
# Display helpers
# --------------------------------------------------------------------------------------
def to_display(resized: torch.Tensor) -> np.ndarray:
    """3xSxS float [0,1] -> SxSx3 uint8."""
    return (resized.detach().float().clamp(0, 1) * 255.0).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()


def denormalize(tensor: torch.Tensor, mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD) -> torch.Tensor:
    m = torch.tensor(mean, dtype=tensor.dtype, device=tensor.device).view(3, 1, 1)
    s = torch.tensor(std, dtype=tensor.dtype, device=tensor.device).view(3, 1, 1)
    return tensor * s + m


def normalized_preview(tensor: torch.Tensor) -> np.ndarray:
    """Visualize a normalized tensor by rescaling each channel's min..max to 0..255.

    This is a display aid only: normalized values are not pixel intensities.
    """
    t = tensor.detach().float().cpu()
    lo = t.amin(dim=(1, 2), keepdim=True)
    hi = t.amax(dim=(1, 2), keepdim=True)
    scaled = (t - lo) / (hi - lo).clamp_min(1e-6)
    return (scaled * 255).round().to(torch.uint8).permute(1, 2, 0).numpy()


def channel_stats(t: torch.Tensor) -> dict[str, list[float]]:
    t = t.detach().float()
    return {
        "mean": [round(v, 4) for v in t.mean(dim=(1, 2)).tolist()],
        "std": [round(v, 4) for v in t.std(dim=(1, 2)).tolist()],
        "min": [round(v, 4) for v in t.amin(dim=(1, 2)).tolist()],
        "max": [round(v, 4) for v in t.amax(dim=(1, 2)).tolist()],
    }


def encode_png(array: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(array).save(buf, format="PNG", optimize=False, compress_level=3)
    return buf.getvalue()


def encode_jpeg(array: np.ndarray, quality: int = 88) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(array).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def thumbnail(array: np.ndarray, max_side: int) -> np.ndarray:
    h, w = array.shape[:2]
    scale = max_side / max(h, w)
    if scale >= 1:
        return array
    return np.asarray(
        Image.fromarray(array).resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)
    )

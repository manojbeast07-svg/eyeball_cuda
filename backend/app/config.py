"""Central configuration for the RetinaVisionAI backend.

Paths can be overridden with environment variables so the heavy artifacts
(dataset, checkpoint, results) can live on a different disk than the code.
"""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = REPO_ROOT / "backend"

DATA_DIR = Path(os.environ.get("RETINA_DATA_DIR", REPO_ROOT / "data"))
ASSETS_DIR = BACKEND_ROOT / "assets"
DATASET_DIR = DATA_DIR / "datasets" / "idrid"
DATASET_RAW_DIR = DATASET_DIR / "raw"
DATASET_PROCESSED_DIR = DATASET_DIR / "processed"
DATASET_INDEX = DATASET_DIR / "index.json"
DATASET_CACHE_DIR = DATASET_DIR / "cache"  # preprocessed uint8 tensors per input size (training only)
CROSSVAL_DIR = DATA_DIR / "results" / "crossval"
PYLIBS_DIR = DATA_DIR / "pylibs"  # optional extra site-packages (pyarrow for data prep)

_local_checkpoint = DATA_DIR / "checkpoints" / "retinavision_effnet_b0.pt"
_bundled_checkpoint = ASSETS_DIR / "models" / "retinavision_effnet_b0.pt"
CHECKPOINT_PATH = Path(os.environ["RETINA_CHECKPOINT"]) if "RETINA_CHECKPOINT" in os.environ else (
    _local_checkpoint if _local_checkpoint.exists() else _bundled_checkpoint
)
RESULTS_DIR = DATA_DIR / "results"
EVALUATION_PATH = RESULTS_DIR / "evaluation.json"
BENCHMARK_DIR = RESULTS_DIR / "benchmarks"
TORCH_EXTENSIONS_DIR = Path(os.environ.get("TORCH_EXTENSIONS_DIR", DATA_DIR / "torch_extensions"))

# torch.compile (Inductor) and Triton write large caches; keep them with the other artifacts
# instead of /tmp, which lives on the (small) root disk on this machine.
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(DATA_DIR / "inductor_cache"))
os.environ.setdefault("TRITON_CACHE_DIR", str(DATA_DIR / "triton_cache"))
# Pretrained-weight downloads (torchvision) go to the data disk as well.
os.environ.setdefault("TORCH_HOME", str(DATA_DIR / "torch_home"))

SAMPLES_DIR = ASSETS_DIR / "samples"
SAMPLES_INDEX = SAMPLES_DIR / "samples.json"
BENCHMARK_IMAGE_DIR = ASSETS_DIR / "benchmark"
CUDA_EXT_DIR = BACKEND_ROOT / "cuda_ext"
FRONTEND_DIST = REPO_ROOT / "frontend" / "dist"

# --- Model / preprocessing contract -------------------------------------------------
# These values are written into the checkpoint at training time; the copies here
# are the defaults used when preparing data and building a fresh model.
MODEL_NAME = "RetinaVision EfficientNet-B0"
MODEL_ARCH = "efficientnet_b0"
INPUT_SIZE = 512
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
# A pixel belongs to the camera's field of view when its brightest channel exceeds
# this value (0-255). Rows/columns need at least FOV_MIN_FRACTION of their pixels inside.
FOV_THRESHOLD = 20
FOV_MIN_FRACTION = 0.01

CLASS_NAMES = [
    "No DR",
    "Mild NPDR",
    "Moderate NPDR",
    "Severe NPDR",
    "Proliferative DR",
]
CLASS_DESCRIPTIONS = [
    "No visible signs of diabetic retinopathy.",
    "Microaneurysms only (mild non-proliferative diabetic retinopathy).",
    "More than microaneurysms but less than severe (moderate non-proliferative DR).",
    "Extensive haemorrhages, venous beading or IRMA (severe non-proliferative DR).",
    "Neovascularisation or vitreous/pre-retinal haemorrhage (proliferative DR).",
]

# --- Upload validation --------------------------------------------------------------
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MIN_IMAGE_SIDE = 224
MAX_IMAGE_SIDE = 8192
MAX_IMAGE_PIXELS = 50_000_000
ALLOWED_FORMATS = {"JPEG": "image/jpeg", "PNG": "image/png"}

# --- Runtime --------------------------------------------------------------------------
IMAGE_STORE_CAPACITY = 16
IMAGE_STORE_TTL_SECONDS = 60 * 60
BENCHMARK_BATCH_SIZES = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
EXPERIMENT_BATCH_CHOICES = [b for b in BENCHMARK_BATCH_SIZES if b <= 128]  # the GPU Lab offers 1 … 128, one per run; the API accepts every size
EXPERIMENT_BATCH_SIZE = 128  # ... with this one selected
API_VERSION = "1.0.0"

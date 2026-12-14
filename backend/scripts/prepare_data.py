"""Prepare the IDRiD disease-grading dataset for training and evaluation.

Source: https://huggingface.co/datasets/amin-nejad/idrid-disease-grading (parquet
mirror of the official IDRiD grading set, CC BY 4.0). Download the two parquet
files into ``data/datasets/idrid/raw/`` first (see README).

Outputs
  data/datasets/idrid/raw_images/{train,test}/IDRiD_xxx.jpg   original JPEG bytes
  data/datasets/idrid/processed/{train,val,test}/IDRiD_xxx.png model-input images
      (field-of-view crop + antialiased resize, *before* normalization)
  data/datasets/idrid/index.json                              splits + labels
  backend/assets/samples/*.jpg + samples.json                  one test image per grade
  backend/assets/benchmark/*.jpg + benchmark.json              full-resolution test image

Run from ``backend/``:  python -m scripts.prepare_data
"""
from __future__ import annotations

import json
import random
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import config  # noqa: E402
from app.preprocessing import encode_jpeg, preprocess_reference, thumbnail, to_display, validate_and_decode  # noqa: E402

VAL_FRACTION = 0.15
SEED = 42
SOURCE_URL = "https://ieee-dataport.org/open-access/indian-diabetic-retinopathy-image-dataset-idrid"
MIRROR_URL = "https://huggingface.co/datasets/amin-nejad/idrid-disease-grading"
CITATION = (
    "Prasanna Porwal, Samiksha Pachade, Ravi Kamble, Manesh Kokare, Girish Deshmukh, Vivek Sahasrabuddhe, "
    "Fabrice Meriaudeau. Indian Diabetic Retinopathy Image Dataset (IDRiD). IEEE Dataport, 2018. "
    "doi:10.21227/H25W98"
)
LICENSE = "CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)"


def read_parquet(path: Path) -> list[tuple[str, bytes, int]]:
    if config.PYLIBS_DIR.exists():
        sys.path.insert(0, str(config.PYLIBS_DIR))
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    images = table.column("image").to_pylist()
    labels = table.column("label").to_pylist()
    return [(img["path"], img["bytes"], int(label)) for img, label in zip(images, labels)]


def stratified_split(items: list[dict], fraction: float, seed: int) -> tuple[list[dict], list[dict]]:
    rng = random.Random(seed)
    by_class: dict[int, list[dict]] = {}
    for item in items:
        by_class.setdefault(item["label"], []).append(item)
    train, val = [], []
    for label in sorted(by_class):
        group = sorted(by_class[label], key=lambda x: x["file"])
        rng.shuffle(group)
        n_val = max(1, round(len(group) * fraction))
        val.extend(group[:n_val])
        train.extend(group[n_val:])
    return sorted(train, key=lambda x: x["file"]), sorted(val, key=lambda x: x["file"])


def main() -> None:
    raw_dir = config.DATASET_RAW_DIR
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits_raw = {"train": read_parquet(raw_dir / "train.parquet"), "test": read_parquet(raw_dir / "test.parquet")}

    records: dict[str, list[dict]] = {"train": [], "test": []}
    for split, rows in splits_raw.items():
        raw_out = config.DATASET_DIR / "raw_images" / split
        raw_out.mkdir(parents=True, exist_ok=True)
        for name, data, label in rows:
            (raw_out / name).write_bytes(data)
            validation = validate_and_decode(data, name)
            if not validation.ok:
                raise RuntimeError(f"{name} failed validation: {validation.checks}")
            image = torch.from_numpy(validation.array).to(device)
            out = preprocess_reference(image)
            records[split].append(
                {
                    "file": name,
                    "label": label,
                    "width": validation.width,
                    "height": validation.height,
                    "fov_box": out.box.as_list(),
                    "_display": to_display(out.resized),
                }
            )
        print(f"{split}: {len(records[split])} images decoded and preprocessed")

    train, val = stratified_split(records["train"], VAL_FRACTION, SEED)
    final = {"train": train, "val": val, "test": records["test"]}
    for split, items in final.items():
        out_dir = config.DATASET_PROCESSED_DIR / split
        out_dir.mkdir(parents=True, exist_ok=True)
        for item in items:
            stem = Path(item["file"]).stem
            Image.fromarray(item.pop("_display")).save(out_dir / f"{stem}.png", compress_level=3)
            item["processed"] = f"processed/{split}/{stem}.png"
            item["raw"] = f"raw_images/{'test' if split == 'test' else 'train'}/{item['file']}"

    index = {
        "dataset": "IDRiD — Disease Grading",
        "source": SOURCE_URL,
        "mirror": MIRROR_URL,
        "license": LICENSE,
        "citation": CITATION,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "class_names": config.CLASS_NAMES,
        "split_method": (
            f"Official IDRiD train/test split. {VAL_FRACTION:.0%} of the official training set per class "
            f"held out as validation (seed {SEED})."
        ),
        "preprocessing": {
            "input_size": config.INPUT_SIZE,
            "fov_threshold": config.FOV_THRESHOLD,
            "fov_min_fraction": config.FOV_MIN_FRACTION,
            "resize": "antialiased bilinear",
        },
        "splits": {
            split: {
                "count": len(items),
                "class_counts": [Counter(i["label"] for i in items).get(c, 0) for c in range(len(config.CLASS_NAMES))],
                "items": items,
            }
            for split, items in final.items()
        },
    }
    config.DATASET_INDEX.write_text(json.dumps(index, indent=1))
    for split, info in index["splits"].items():
        print(split, info["count"], info["class_counts"])

    # Bundled samples: the first test image (by file name) of every grade. Chosen before
    # training, independent of model behaviour.
    config.SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    samples = []
    raw_lookup = {name: (data, label) for name, data, label in splits_raw["test"]}
    for grade in range(len(config.CLASS_NAMES)):
        name = sorted(n for n, (_, lbl) in raw_lookup.items() if lbl == grade)[0]
        data, _ = raw_lookup[name]
        array = validate_and_decode(data, name).array
        small = thumbnail(array, 1600)
        out_name = f"{Path(name).stem}.jpg"
        (config.SAMPLES_DIR / out_name).write_bytes(encode_jpeg(small, quality=90))
        samples.append(
            {
                "id": Path(name).stem.lower(),
                "file": out_name,
                "title": f"IDRiD test image {Path(name).stem.split('_')[-1]}",
                "ground_truth": grade,
                "ground_truth_name": config.CLASS_NAMES[grade],
                "width": int(small.shape[1]),
                "height": int(small.shape[0]),
                "original_width": int(array.shape[1]),
                "original_height": int(array.shape[0]),
                "note": "Held-out IDRiD test-set image (not used for training), downscaled to 1600 px.",
            }
        )
    (config.SAMPLES_INDEX).write_text(
        json.dumps({"license": LICENSE, "citation": CITATION, "source": SOURCE_URL, "samples": samples}, indent=1)
    )
    print("samples:", [s["file"] for s in samples])

    # Full-resolution image for the preprocessing benchmark (first test image).
    config.BENCHMARK_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    first = sorted(raw_lookup)[0]
    (config.BENCHMARK_IMAGE_DIR / first).write_bytes(raw_lookup[first][0])
    (config.BENCHMARK_IMAGE_DIR / "benchmark.json").write_text(
        json.dumps({"file": first, "license": LICENSE, "citation": CITATION, "source": SOURCE_URL}, indent=1)
    )
    print("benchmark image:", first)


if __name__ == "__main__":
    main()

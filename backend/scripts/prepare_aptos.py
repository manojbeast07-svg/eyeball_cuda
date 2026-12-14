"""Prepare APTOS 2019 as extra pretraining data (alongside DDR), with a check for copies of IDRiD test images.

APTOS 2019 Blindness Detection (Kaggle competition, Asia Pacific Tele-Ophthalmology Society; fundus photographs
from Aravind Eye Hospital, India). Only the 3,662 graded training images are used; the competition's test images
have no public grades. The competition rules allow non-commercial research and education and forbid
redistributing the images, so none of them is served by the app; only weights trained on them are.

Input  data/datasets/aptos/train.csv ("id_code,diagnosis") + train_images/*.png
       (``kaggle competitions download -c aptos2019-blindness-detection``, after accepting the rules)
Output data/datasets/aptos/processed_<size>/train/*.jpg  field-of-view crop + antialiased resize (the app's
       reference preprocessing), JPEG quality 95, and data/datasets/aptos/index.json

Leakage check: every image is compared with the 103 IDRiD test images (and their mirror images) by the
correlation of their high-pass green channel at 256 px inside the field of view, the vessel pattern. A copy scores close to 1 even after
re-encoding, rescaling or mirroring; different eyes stay far below. Images scoring at least ``COPY_THRESHOLD`` are left out.

Run from ``backend/``:  python -m scripts.prepare_aptos [--size 1024]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import config  # noqa: E402
from app.preprocessing import encode_jpeg, preprocess_reference, to_display  # noqa: E402
from scripts.prepare_ddr import decode  # noqa: E402

APTOS_DIR = config.DATA_DIR / "datasets" / "aptos"
LICENSE = ("Kaggle competition rules (APTOS 2019 Blindness Detection): non-commercial research and education only, "
           "no redistribution of the images")
CITATION = ("Asia Pacific Tele-Ophthalmology Society (APTOS). APTOS 2019 Blindness Detection. Kaggle, 2019. "
            "https://www.kaggle.com/competitions/aptos2019-blindness-detection")
# Measured with this signature: test photos shrunk to 1600 px, re-encoded at JPEG quality 70 and half of them mirrored
# still score >= 0.79 against their original; 150 different IDRiD eyes score <= 0.17. 0.5 sits in the gap.
COPY_THRESHOLD = 0.5
SIG_SIZE = 256


def signature(rgb: torch.Tensor) -> torch.Tensor:
    """Unit-norm, zero-mean vessel pattern: the high-pass green channel at 256 px inside the field of view.

    The rim of the field of view is masked out (eroded by 16 px): its sharp edge is the same circle in every photo and
    would otherwise make different eyes look alike. ``rgb``: N x 3 x S x S uint8/float.
    """
    x = F.interpolate(rgb.float(), size=(SIG_SIZE, SIG_SIZE), mode="bilinear", antialias=True, align_corners=False)
    inside = (x.mean(1, keepdim=True) > 20).float()
    inside = -F.max_pool2d(-inside, 33, stride=1, padding=16)  # erode by 16 px
    g = x[:, 1:2]
    blur = F.avg_pool2d(F.pad(g, (3, 3, 3, 3), mode="replicate"), 7, stride=1)
    hp = ((g - blur) * inside).flatten(1)
    m = inside.flatten(1)
    hp = (hp - (hp.sum(1, keepdim=True) / m.sum(1, keepdim=True).clamp_min(1)) * m)
    return hp / hp.norm(dim=1, keepdim=True).clamp_min(1e-6)


def idrid_test_signatures(device: torch.device) -> tuple[list[str], torch.Tensor]:
    """Signatures of the IDRiD test images and of their mirror images (2 x 103 rows)."""
    from PIL import Image

    index = json.loads(config.DATASET_INDEX.read_text())
    items = index["splits"]["test"]["items"]
    arrays = [np.asarray(Image.open(config.DATASET_DIR / it["processed"]).convert("RGB")) for it in items]
    x = torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2).to(device)
    return [it["file"] for it in items], torch.cat([signature(x), signature(x.flip(-1))])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=1024)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = APTOS_DIR / f"processed_{args.size}" / "train"
    out_dir.mkdir(parents=True, exist_ok=True)
    test_files, test_sigs = idrid_test_signatures(device)

    # Calibration: IDRiD's training folder holds one known copy of a test image (IDRiD_118 = test IDRiD_064).
    from PIL import Image

    idrid = json.loads(config.DATASET_INDEX.read_text())
    known = next((it for s in ("train", "val") for it in idrid["splits"][s]["items"] if it["file"] == "IDRiD_118.jpg"), None)
    calibration = None
    if known:
        x = torch.from_numpy(np.asarray(Image.open(config.DATASET_DIR / known["processed"]).convert("RGB"))).permute(2, 0, 1)[None]
        calibration = round(float((signature(x.to(device)) @ test_sigs.T).max()), 3)
        print(f"calibration: IDRiD_118 (known copy of test IDRiD_064) scores {calibration}")

    rows = [(r["id_code"], int(r["diagnosis"])) for r in csv.DictReader((APTOS_DIR / "train.csv").open())]
    items, excluded, skipped, best = [], [], 0, []
    with ThreadPoolExecutor(8) as pool:
        # Decode PNGs on CPU threads (OpenCV releases the GIL), preprocess on the GPU in this thread.
        for (code, grade), array in zip(rows, pool.map(lambda r: decode(APTOS_DIR / "train_images" / f"{r[0]}.png"), rows)):
            if array is None or min(array.shape[:2]) < 224:
                skipped += 1
                continue
            resized = preprocess_reference(torch.from_numpy(array).to(device), size=args.size).resized
            display = to_display(resized)
            sims = signature(torch.from_numpy(display).permute(2, 0, 1)[None].to(device)) @ test_sigs.T
            score, j = float(sims.max()), int(sims.argmax()) % len(test_files)
            best.append(score)
            if score >= COPY_THRESHOLD:
                excluded.append({"file": f"{code}.png", "label": grade, "duplicate_of": test_files[j], "similarity": round(score, 3)})
                continue
            target = out_dir / f"{code}.jpg"
            if not target.exists():
                target.write_bytes(encode_jpeg(display, quality=95))
            items.append({"file": f"processed_{args.size}/train/{target.name}", "label": grade})

    counts = Counter(i["label"] for i in items)
    best_arr = np.array(best)
    index = {
        "dataset": "APTOS 2019 Blindness Detection",
        "source": "https://www.kaggle.com/competitions/aptos2019-blindness-detection",
        "license": LICENSE,
        "citation": CITATION,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "input_size": args.size,
        "preprocessing": "field-of-view crop + square pad + antialiased resize (app reference), JPEG quality 95",
        "leakage_check": {
            "method": f"max correlation of the high-pass green channel at {SIG_SIZE} px with the IDRiD test images and their mirrors",
            "threshold": COPY_THRESHOLD,
            "calibration_known_copy": calibration,
            "best_match_max": round(float(best_arr.max()), 3),
            "best_match_p99": round(float(np.percentile(best_arr, 99)), 3),
            "excluded": excluded,
        },
        "splits": {
            "train": {
                "count": len(items),
                "class_counts": [counts.get(c, 0) for c in range(len(config.CLASS_NAMES))],
                "skipped_unreadable": skipped,
                "items": items,
            }
        },
    }
    (APTOS_DIR / "index.json").write_text(json.dumps(index, indent=1))
    print(f"train: {len(items)} images, class counts {index['splits']['train']['class_counts']}, skipped {skipped}")
    print(f"leakage check: best match {index['leakage_check']['best_match_max']} (99th percentile "
          f"{index['leakage_check']['best_match_p99']}), excluded {len(excluded)}: {excluded}")
    print("wrote", APTOS_DIR / "index.json")


if __name__ == "__main__":
    main()

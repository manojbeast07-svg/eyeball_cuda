"""Prepare the DDR grading set as optional pretraining data (experimental; not used by the app by default).

DDR — Li T., Gao Y., Wang K., Guo S., Liu H., Kang H. Diagnostic Assessment of Deep Learning Algorithms for
Diabetic Retinopathy Screening. Information Sciences 501 (2019) 511-522. Released by Nankai University
(https://github.com/nkicsl/DDR-dataset) under CC BY-NC-SA 4.0: non-commercial use, attribution, share-alike.
A model trained on it should be treated as carrying the same terms.

Input  data/datasets/ddr/raw/DR_grading/{train,valid,test}/*.jpg + {train,valid,test}.txt ("file grade" per line;
       grade 5 = ungradable, skipped)
Output data/datasets/ddr/processed_<size>/{split}/*.jpg  field-of-view crop + antialiased resize (the app's
       reference preprocessing), JPEG quality 95, and data/datasets/ddr/index.json

Run from ``backend/``:  python -m scripts.prepare_ddr [--size 1024]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import config  # noqa: E402
from app.preprocessing import decode_rgb, encode_jpeg, preprocess_reference, to_display  # noqa: E402

DDR_DIR = config.DATA_DIR / "datasets" / "ddr"
RAW = DDR_DIR / "raw" / "DR_grading"
LICENSE = "CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)"
CITATION = (
    "Tao Li, Yingqi Gao, Kai Wang, Song Guo, Hanruo Liu, Hong Kang. Diagnostic Assessment of Deep Learning "
    "Algorithms for Diabetic Retinopathy Screening. Information Sciences 501 (2019) 511-522."
)
UNGRADABLE = 5


def decode(path: Path) -> np.ndarray | None:
    try:
        import cv2

        bgr = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        if bgr is not None:
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    except ImportError:
        pass
    try:
        return decode_rgb(path.read_bytes())
    except Exception:
        return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=1024)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_root = DDR_DIR / f"processed_{args.size}"
    index = {
        "dataset": "DDR — diabetic retinopathy grading",
        "source": "https://github.com/nkicsl/DDR-dataset",
        "mirror": "https://huggingface.co/datasets/ctmedtech/DDR-dataset",
        "license": LICENSE,
        "citation": CITATION,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "input_size": args.size,
        "preprocessing": "field-of-view crop + square pad + antialiased resize (app reference), JPEG quality 95",
        "splits": {},
    }
    for split in ("train", "valid", "test"):
        rows = [line.split() for line in (RAW / f"{split}.txt").read_text().splitlines() if line.strip()]
        rows = [(name, int(grade)) for name, grade in rows if int(grade) != UNGRADABLE]
        out_dir = out_root / split
        out_dir.mkdir(parents=True, exist_ok=True)
        items, skipped = [], 0
        with ThreadPoolExecutor(8) as pool:
            # Decode on CPU threads (OpenCV releases the GIL), preprocess on the GPU in this thread.
            for (name, grade), array in zip(rows, pool.map(lambda r: decode(RAW / split / r[0]), rows)):
                if array is None or min(array.shape[:2]) < 224:
                    skipped += 1
                    continue
                target = out_dir / (Path(name).stem + ".jpg")
                if not target.exists():
                    resized = preprocess_reference(torch.from_numpy(array).to(device), size=args.size).resized
                    target.write_bytes(encode_jpeg(to_display(resized), quality=95))
                items.append({"file": f"processed_{args.size}/{split}/{target.name}", "label": grade})
        counts = Counter(i["label"] for i in items)
        index["splits"][split] = {
            "count": len(items),
            "class_counts": [counts.get(c, 0) for c in range(len(config.CLASS_NAMES))],
            "skipped_unreadable": skipped,
            "items": items,
        }
        print(f"{split}: {len(items)} gradable images, class counts {index['splits'][split]['class_counts']}, skipped {skipped}")
    (DDR_DIR / "index.json").write_text(json.dumps(index, indent=1))
    print("wrote", DDR_DIR / "index.json")


if __name__ == "__main__":
    main()

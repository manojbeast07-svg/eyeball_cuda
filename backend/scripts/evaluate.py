"""Evaluate the trained checkpoint on the held-out IDRiD test set.

Every test image goes through the same path as the web application: raw JPEG
-> validation/decoding -> preprocessing -> model. Metrics are computed for
FP32 and FP16 inference so the speed/quality trade-off can be shown honestly.

Run from ``backend/``:  python -m scripts.evaluate
Writes ``data/results/evaluation.json``.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import config  # noqa: E402  (sets compile-cache locations before torchvision loads)
from app import cuda_kernels as kernels  # noqa: E402
from app.hardware import configure_precision, cpu_info, cuda_info, software_info  # noqa: E402
from app.metrics import bootstrap_ci, summarize  # noqa: E402
from app.model import count_parameters, instantiate, load_checkpoint  # noqa: E402
from app.preprocessing import preprocess_reference, validate_and_decode  # noqa: E402
from torchvision.io import ImageReadMode, decode_jpeg  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=config.CHECKPOINT_PATH)
    parser.add_argument("--out", type=Path, default=config.EVALUATION_PATH, help="report path (default: the app's evaluation)")
    args = parser.parse_args()
    precision_policy = configure_precision()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = load_checkpoint(args.checkpoint)
    meta = ckpt.meta
    class_names = meta.get("class_names", config.CLASS_NAMES)
    model = instantiate(ckpt).to(device)
    model_fp16 = instantiate(ckpt).to(device).half() if device.type == "cuda" else None

    implementation = "cpu_reference"
    if device.type == "cuda":
        kernels.ensure_built(background=False)
        implementation = "custom_cuda" if kernels.status().state == "ready" else "pytorch_cuda"

    index = json.loads(config.DATASET_INDEX.read_text())
    items = index["splits"]["test"]["items"]
    labels, preds32, preds16, probs32, probs16, rows = [], [], [], [], [], []
    # The two fast paths offered by the GPU Lab, checked on the same images:
    #   torch.compile (Inductor + CUDA graphs) FP16, and nvJPEG GPU decoding feeding the custom kernel.
    compiled = None
    if model_fp16 is not None and importlib.util.find_spec("triton") is not None:
        compiled = torch.compile(model_fp16, mode="reduce-overhead", dynamic=False)
    nvjpeg = device.type == "cuda" and implementation == "custom_cuda"
    preds_c, probs_c, preds_nv, probs_nv = [], [], [], []
    size = meta.get("input_size", config.INPUT_SIZE)
    start = time.time()
    with torch.inference_mode():
        for item in items:
            data = (config.DATASET_DIR / item["raw"]).read_bytes()
            validation = validate_and_decode(data, item["file"])
            image = torch.from_numpy(validation.array).to(device)
            if implementation == "custom_cuda":
                tensor, _ = kernels.preprocess(image, size=meta.get("input_size", config.INPUT_SIZE))
            else:
                tensor = preprocess_reference(image, size=meta.get("input_size", config.INPUT_SIZE)).tensor
            x = tensor.unsqueeze(0)
            p32 = torch.softmax(model(x).float(), dim=1)[0].cpu()
            probs32.append(p32.numpy())
            preds32.append(int(p32.argmax()))
            if model_fp16 is not None:
                p16 = torch.softmax(model_fp16(x.half()).float(), dim=1)[0].cpu()
                probs16.append(p16.numpy())
                preds16.append(int(p16.argmax()))
            if compiled is not None:
                torch.compiler.cudagraph_mark_step_begin()
                pc = torch.softmax(compiled(x.half()).float(), dim=1)[0].cpu()
                probs_c.append(pc.numpy())
                preds_c.append(int(pc.argmax()))
            if nvjpeg:
                raw = torch.frombuffer(bytearray(data), dtype=torch.uint8)
                view = decode_jpeg(raw, mode=ImageReadMode.RGB, device="cuda").permute(1, 2, 0)
                tensor_nv, _ = kernels.preprocess(view, size=size)
                pn = torch.softmax(model(tensor_nv.unsqueeze(0)).float(), dim=1)[0].cpu()
                probs_nv.append(pn.numpy())
                preds_nv.append(int(pn.argmax()))
            labels.append(item["label"])
            rows.append(
                {
                    "file": item["file"],
                    "label": item["label"],
                    "predicted": preds32[-1],
                    "confidence": round(float(p32.max()), 4),
                }
            )
    elapsed = time.time() - start

    k = len(class_names)
    test_fp32 = summarize(labels, preds32, k, class_names)
    test_fp32["ci95"] = bootstrap_ci(labels, preds32, k)
    precision_comparison = None
    if preds16:
        test_fp16 = summarize(labels, preds16, k, class_names)
        diff = np.abs(np.stack(probs32) - np.stack(probs16))
        keys = ["accuracy", "balanced_accuracy", "macro_f1", "quadratic_weighted_kappa"]
        precision_comparison = {
            "fp32": {key: test_fp32[key] for key in keys},
            "fp16": {key: test_fp16[key] for key in keys},
            "prediction_agreement": round(float(np.mean(np.array(preds32) == np.array(preds16))), 4),
            "max_abs_prob_diff": round(float(diff.max()), 6),
            "mean_abs_prob_diff": round(float(diff.mean()), 7),
            "n": len(labels),
        }
        if preds_c:
            test_c = summarize(labels, preds_c, k, class_names)
            diff_c = np.abs(np.stack(probs32) - np.stack(probs_c))
            precision_comparison["fp16_compiled"] = {key: test_c[key] for key in keys}
            precision_comparison["compiled_prediction_agreement"] = round(
                float(np.mean(np.array(preds32) == np.array(preds_c))), 4
            )
            precision_comparison["compiled_max_abs_prob_diff"] = round(float(diff_c.max()), 6)

    decoder_comparison = None
    if preds_nv:
        test_nv = summarize(labels, preds_nv, k, class_names)
        diff_nv = np.abs(np.stack(probs32) - np.stack(probs_nv))
        keys = ["accuracy", "balanced_accuracy", "macro_f1", "quadratic_weighted_kappa"]
        decoder_comparison = {
            "decoder": "nvJPEG (GPU)",
            "reference_decoder": "Pillow (CPU)",
            "metrics": {key: test_nv[key] for key in keys},
            "reference_metrics": {key: test_fp32[key] for key in keys},
            "prediction_agreement": round(float(np.mean(np.array(preds32) == np.array(preds_nv))), 4),
            "max_abs_prob_diff": round(float(diff_nv.max()), 6),
            "mean_abs_prob_diff": round(float(diff_nv.mean()), 7),
            "n": len(labels),
        }

    split_info = {
        split: {"count": info["count"], "class_counts": info["class_counts"]} for split, info in index["splits"].items()
    }
    report = {
        "status": "completed",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "evaluation_seconds": round(elapsed, 1),
        "evaluated_split": "test",
        "class_names": class_names,
        "test": test_fp32,
        "validation": meta.get("val_metrics"),
        # Out-of-fold estimate from the cross-validation that chose the training recipe (newer checkpoints).
        "crossval": meta.get("crossval"),
        "precision_comparison": precision_comparison,
        "decoder_comparison": decoder_comparison,
        "predictions": rows,
        "dataset": {
            "name": index["dataset"],
            "source": index["source"],
            "license": index["license"],
            "citation": index["citation"],
            "split_method": index["split_method"],
            "splits": split_info,
        },
        "model": {
            "name": meta.get("name"),
            "version": meta.get("version"),
            "arch": meta.get("arch"),
            "num_parameters": count_parameters(model),
            "input_size": meta.get("input_size"),
            "trained_at": meta.get("trained_at"),
            "training_seconds": meta.get("training_seconds"),
            "best_epoch": meta.get("best_epoch"),
            "selection_metric": meta.get("selection_metric"),
            "train_config": meta.get("train_config"),
            "pretraining": meta.get("pretraining"),
            "train_images": meta.get("train_images"),
            "excluded_from_training": meta.get("excluded_from_training"),
            "checkpoint": args.checkpoint.name,
        },
        "training_history": meta.get("history", []),
        "environment": {
            "device": device.type,
            "gpu": cuda_info().get("name") if device.type == "cuda" else None,
            "cpu": cpu_info()["name"],
            "preprocessing_implementation": implementation,
            "precision_policy": precision_policy,
            **software_info(),
        },
    }
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    print(json.dumps({key: test_fp32[key] for key in ("n", "accuracy", "balanced_accuracy", "macro_f1", "quadratic_weighted_kappa")}))
    print("referable DR:", test_fp32["referable_dr"])
    print("95% CIs:", test_fp32["ci95"]["intervals"])
    print("confusion matrix:", test_fp32["confusion_matrix"])
    print("precision comparison:", precision_comparison)
    print("decoder comparison:", decoder_comparison)
    print(f"wrote {args.out} ({elapsed:.1f}s, preprocessing={implementation})")


if __name__ == "__main__":
    main()

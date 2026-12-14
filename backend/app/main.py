"""RetinaVisionAI FastAPI service.

Run from ``backend/``:  uvicorn app.main:app --port 8000
"""
from __future__ import annotations

import json
import os
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import torch
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import config
from . import cuda_kernels as kernels
from .benchmark import BenchmarkManager, RunConflict, options as benchmark_options
from .hardware import configure_precision, cpu_info, cuda_info, software_info
from .inference import DeviceUnavailable, Engine, ModelUnavailable
from .preprocessing import validate_and_decode
from .schemas import BenchmarkRequest, ClassifyRequest, DeviceComparisonRequest, DeviceRequest, GradCamRequest
from .store import ImageNotFound, ImageStore

engine = Engine()
store = ImageStore()
benchmarks: BenchmarkManager | None = None
precision_policy = ""
started_at = time.time()


def _startup_background() -> None:
    engine.load()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global benchmarks, precision_policy
    precision_policy = configure_precision()
    benchmarks = BenchmarkManager(engine)
    threading.Thread(target=_startup_background, name="model-load", daemon=True).start()
    if os.environ.get("RETINA_SKIP_KERNEL_BUILD") != "1":
        kernels.ensure_built(background=True)
    yield


class _BodyTooLarge(Exception):
    pass


class UploadSizeLimit:
    """Rejects oversized uploads before Starlette spools them to a temporary file.

    Checks Content-Length up front and also counts streamed bytes, so chunked
    requests cannot bypass the limit.
    """

    def __init__(self, app, path: str, limit: int) -> None:
        self.app = app
        self.path = path
        self.limit = limit

    async def _reject(self, send) -> None:
        body = json.dumps(
            error_body(
                "payload_too_large",
                f"The upload exceeds the {config.MAX_UPLOAD_BYTES / 2**20:.0f} MB limit.",
            )
        ).encode()
        await send({"type": "http.response.start", "status": 413, "headers": [(b"content-type", b"application/json")]})
        await send({"type": "http.response.body", "body": body})

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST" or scope["path"] != self.path:
            await self.app(scope, receive, send)
            return
        length = dict(scope["headers"]).get(b"content-length")
        if length is not None and length.isdigit() and int(length) > self.limit:
            await self._reject(send)
            return
        received = 0
        exceeded = False
        responded = False

        async def counted_receive():
            nonlocal received, exceeded
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.limit:
                    exceeded = True
                    raise _BodyTooLarge()
            return message

        async def guarded_send(message):
            # FastAPI turns any body-parsing exception into a generic 400; answer 413 instead.
            nonlocal responded
            if exceeded:
                if message["type"] == "http.response.start" and not responded:
                    responded = True
                    await self._reject(send)
                return
            responded = responded or message["type"] == "http.response.start"
            await send(message)

        try:
            await self.app(scope, counted_receive, guarded_send)
        except _BodyTooLarge:
            if not responded:
                await self._reject(send)


app = FastAPI(
    title="RetinaVisionAI API",
    version=config.API_VERSION,
    description="Explainable diabetic-retinopathy grading with CPU/CUDA performance experiments.",
    lifespan=lifespan,
)
# Multipart overhead is small; allow 1 MB on top of the image limit itself.
app.add_middleware(UploadSizeLimit, path="/api/images", limit=config.MAX_UPLOAD_BYTES + 1_000_000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ------------------------------------------------------------------ errors
def error_body(code: str, message: str, detail=None) -> dict:
    return {"error": {"code": code, "message": message, "detail": detail}}


@app.exception_handler(StarletteHTTPException)
async def http_error(_request: Request, exc: StarletteHTTPException):
    if isinstance(exc.detail, dict) and "code" in exc.detail:
        body = error_body(exc.detail["code"], exc.detail.get("message", ""), exc.detail.get("detail"))
    else:
        body = error_body(f"http_{exc.status_code}", str(exc.detail))
    return JSONResponse(body, status_code=exc.status_code)


@app.exception_handler(RequestValidationError)
async def validation_error(_request: Request, exc: RequestValidationError):
    messages = [f"{'.'.join(str(p) for p in e['loc'][1:])}: {e['msg']}" for e in exc.errors()]
    return JSONResponse(error_body("invalid_request", "; ".join(messages) or "Invalid request"), status_code=422)


@app.exception_handler(Exception)
async def unexpected_error(_request: Request, exc: Exception):
    # Unhandled failures still answer with the documented JSON error shape.
    return JSONResponse(
        error_body("internal_error", f"Unexpected server error ({type(exc).__name__}). See the server log for details."),
        status_code=500,
    )


def fail(status: int, code: str, message: str, detail=None) -> HTTPException:
    return HTTPException(status_code=status, detail={"code": code, "message": message, "detail": detail})


def get_image(image_id: str):
    try:
        return store.get(image_id)
    except ImageNotFound:
        raise fail(404, "image_not_found", "This image is no longer on the server. Please upload it again.") from None


def resolve(device: str) -> torch.device:
    try:
        return engine.resolve_device(device)
    except DeviceUnavailable as exc:
        raise fail(409, "device_unavailable", str(exc)) from None
    except ValueError as exc:
        raise fail(422, "invalid_device", str(exc)) from None


def guarded(fn):
    """Maps engine exceptions to HTTP errors."""
    try:
        return fn()
    except ModelUnavailable as exc:
        raise fail(503, "model_unavailable", str(exc)) from None
    except DeviceUnavailable as exc:
        raise fail(409, "device_unavailable", str(exc)) from None
    except ValueError as exc:
        raise fail(422, "invalid_request", str(exc)) from None
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        raise fail(507, "gpu_out_of_memory", "The GPU ran out of memory. Try again or use the CPU.") from None


# ------------------------------------------------------------------ status
@app.get("/api/health")
def health():
    return {"status": "ok", "version": config.API_VERSION, "time": datetime.now(timezone.utc).isoformat(timespec="seconds")}


def _dataset_status() -> dict:
    if not config.DATASET_INDEX.exists():
        return {"available": False, "detail": "Dataset not prepared. Run python -m scripts.prepare_data."}
    index = json.loads(config.DATASET_INDEX.read_text())
    return {
        "available": True,
        "name": index["dataset"],
        "license": index["license"],
        "source": index["source"],
        "splits": {s: {"count": v["count"], "class_counts": v["class_counts"]} for s, v in index["splits"].items()},
    }


def _evaluation_summary() -> dict:
    if not config.EVALUATION_PATH.exists():
        return {"available": False}
    report = json.loads(config.EVALUATION_PATH.read_text())
    test = report["test"]
    return {
        "available": True,
        "generated_at": report["generated_at"],
        "split": report["evaluated_split"],
        "n": test["n"],
        "accuracy": test["accuracy"],
        "quadratic_weighted_kappa": test["quadratic_weighted_kappa"],
        "macro_f1": test["macro_f1"],
        "balanced_accuracy": test["balanced_accuracy"],
    }


def _latest_benchmark_summary() -> dict | None:
    run = benchmarks.latest() if benchmarks else None
    if run is None:
        return None
    results = run.get("results", [])
    summary = {
        "id": run["id"],
        "finished_at": run.get("finished_at"),
        "result_count": len(results),
        "best_speedup": None,
    }
    cpu = {r["batch_size"]: r for r in results if r["config"] == "cpu_fp32"}
    best = None
    for r in results:
        if r["device"] == "cuda" and r["batch_size"] in cpu:
            s = cpu[r["batch_size"]]["latency_ms"]["median"] / r["latency_ms"]["median"]
            if best is None or s > best["speedup"]:
                best = {"speedup": round(s, 1), "config": r["label"], "batch_size": r["batch_size"],
                        "cpu_ms": cpu[r["batch_size"]]["latency_ms"]["median"], "gpu_ms": r["latency_ms"]["median"]}
    summary["best_speedup"] = best
    return summary


# The three speeds the simple interface compares, from the end-to-end throughput test.
SPEED_TIERS = (("cpu", "cpu_fp32"), ("basic", "cuda_fp32"), ("enhanced", "cuda_optimized"))


def _speed_test_summary() -> dict | None:
    run = benchmarks.latest_pipeline() if benchmarks else None
    if run is None:
        return None
    ladder = (run.get("ladder") or {}).get("steps") or []
    if len(ladder) >= 2:
        # Speed-test ladder: its first rung is the CPU, its second the basic GPU, its last the enhanced GPU.
        picks = [("cpu", ladder[0]), ("basic", ladder[1]), ("enhanced", ladder[-1])] if len(ladder) > 2 else [("cpu", ladder[0]), ("basic", ladder[1])]
        tiers = [
            {
                "id": tier,
                "path": row["id"],
                "images_per_second": row["images_per_second"],
                "ms_per_image": row["ms_per_image"],
                "speedup_vs_cpu": row.get("speedup_vs_cpu"),
                "agreement_vs_reference": row.get("agreement_vs_reference", 1.0),
                "compared_images": row.get("compared_images", row["photos"]),
            }
            for tier, row in picks
        ]
        return {"run_id": run["id"], "finished_at": run.get("finished_at"), "images": run["ladder"]["gpu_photos"], "tiers": tiers}
    pipeline = run["pipeline"]
    paths = {p["id"]: p for p in pipeline["paths"]}
    tiers = [
        {
            "id": tier,
            "path": path_id,
            "images_per_second": paths[path_id]["images_per_second"],
            "ms_per_image": paths[path_id]["ms_per_image"],
            "speedup_vs_cpu": paths[path_id]["speedup_vs_cpu"],
            "agreement_vs_reference": paths[path_id]["agreement_vs_reference"],
            "compared_images": paths[path_id]["compared_images"],
        }
        for tier, path_id in SPEED_TIERS
        if path_id in paths
    ]
    return {"run_id": run["id"], "finished_at": run.get("finished_at"), "images": pipeline["input"]["images"], "tiers": tiers}


@app.get("/api/status")
def status():
    kernel = kernels.status()
    return {
        "api_version": config.API_VERSION,
        "uptime_seconds": round(time.time() - started_at),
        "model": engine.model_info(),
        "hardware": {"cpu": cpu_info(), "cuda": cuda_info()},
        "software": software_info(),
        "precision_policy": precision_policy,
        "custom_kernel": {
            "state": kernel.state,
            "detail": kernel.detail,
            "build_seconds": kernel.build_seconds,
            "arch": kernel.arch,
        },
        "dataset": _dataset_status(),
        "checkpoint": {
            "available": config.CHECKPOINT_PATH.exists(),
            "file": config.CHECKPOINT_PATH.name,
            "size_mb": round(config.CHECKPOINT_PATH.stat().st_size / 2**20, 1) if config.CHECKPOINT_PATH.exists() else None,
        },
        "evaluation": _evaluation_summary(),
        "latest_benchmark": _latest_benchmark_summary(),
        "speed_test": _speed_test_summary(),
        "active_benchmark": next((r["id"] for r in benchmarks.list_runs() if r["status"] in ("queued", "running")), None)
        if benchmarks
        else None,
    }


# ------------------------------------------------------------------ samples
def _samples() -> dict:
    if not config.SAMPLES_INDEX.exists():
        return {"samples": [], "license": None, "citation": None, "source": None}
    return json.loads(config.SAMPLES_INDEX.read_text())


@app.get("/api/samples")
def list_samples():
    payload = _samples()
    for s in payload["samples"]:
        s["url"] = f"/api/samples/{s['id']}/image"
    return payload


@app.get("/api/samples/{sample_id}/image")
def sample_image(sample_id: str):
    sample = next((s for s in _samples()["samples"] if s["id"] == sample_id), None)
    if sample is None:
        raise fail(404, "sample_not_found", f"Unknown sample '{sample_id}'.")
    return FileResponse(config.SAMPLES_DIR / sample["file"], media_type="image/jpeg",
                        headers={"Cache-Control": "public, max-age=3600"})


# --------------------------------------------------------------- photo library
# Every IDRiD photograph, browsable as a folder in the Analyze page: the held-out test photos first, then the
# training photos (IDRiD's training folder, i.e. the train and val splits), which reuse the test file names.
_library_lock = threading.Lock()


def _library_items() -> list[dict]:
    if not config.DATASET_INDEX.exists():
        return []
    splits = json.loads(config.DATASET_INDEX.read_text())["splits"]
    # Training photos the checkpoint left out (copies of test photos) were never trained on.
    excluded = {e["file"]: e for e in (engine.meta.get("excluded_from_training") or [])}
    items = []
    for split in ("test", "train", "val"):
        for it in splits.get(split, {}).get("items", []):
            if not (config.DATASET_DIR / it["raw"]).exists():
                continue
            stem = it["file"].rsplit(".", 1)[0].lower()
            test = split == "test"
            items.append({**it, "id": stem if test else f"train_{stem}", "set": "test" if test else "train",
                          "used_in_training": not test and it["file"] not in excluded, "duplicate": excluded.get(it["file"]) if not test else None})
    return sorted(items, key=lambda it: (it["set"] != "test", it["file"]))


def _library_item(photo_id: str) -> dict:
    item = next((it for it in _library_items() if it["id"] == photo_id), None)
    if item is None:
        raise fail(404, "photo_not_found", f"Unknown image '{photo_id}'.")
    return item


def _library_note(it: dict) -> str:
    if it["set"] == "test":
        return "Held-out IDRiD test image (never used for training), full resolution."
    if it["duplicate"]:
        return (f"IDRiD training image left out of training: it is a copy of test image "
                f"{it['duplicate']['duplicate_of'].rsplit('.', 1)[0]}, which the graders labelled differently.")
    return "IDRiD training image: the AI learned from it, so its result is not a fair test."


@app.get("/api/library")
def library():
    items = _library_items()
    if not items:
        return {"available": False, "reason": "The IDRiD images are not prepared on this server.", "photos": []}
    index = json.loads(config.DATASET_INDEX.read_text())
    photos = []
    for it in items:
        stem = it["file"].rsplit(".", 1)[0]
        photos.append(
            {
                "id": it["id"],
                "file": it["file"],
                "title": f"IDRiD {'test' if it['set'] == 'test' else 'training'} image {stem.split('_')[-1]}",
                "set": it["set"],
                "used_in_training": it["used_in_training"],
                "ground_truth": it["label"],
                "ground_truth_name": config.CLASS_NAMES[it["label"]],
                "width": it["width"],
                "height": it["height"],
                "original_width": it["width"],
                "original_height": it["height"],
                "note": _library_note(it),
                "url": f"/api/library/{it['id']}/image",
                "thumbnail_url": f"/api/library/{it['id']}/thumbnail",
            }
        )
    return {"available": True, "license": index["license"], "citation": index["citation"], "source": index["source"], "photos": photos}


@app.get("/api/library/{photo_id}/image")
def library_image(photo_id: str):
    item = _library_item(photo_id)
    return FileResponse(config.DATASET_DIR / item["raw"], media_type="image/jpeg", headers={"Cache-Control": "public, max-age=3600"})


@app.get("/api/library/{photo_id}/thumbnail")
def library_thumbnail(photo_id: str):
    """320 px square around the retina (cached on disk after the first request)."""
    item = _library_item(photo_id)
    path = config.DATASET_DIR / "thumbs" / f"{photo_id}.jpg"
    with _library_lock:
        if not path.exists():
            from PIL import Image

            path.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(config.DATASET_DIR / item["raw"]) as im:
                full_w, full_h = im.size
                im.draft("RGB", (full_w // 8, full_h // 8))  # decode at reduced size: far faster for 12 MP photos
                im = im.convert("RGB")
                scale = im.width / full_w
                x0, y0, x1, y1 = (v * scale for v in item["fov_box"])
                side = max(x1 - x0, y1 - y0)
                cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
                box = (round(cx - side / 2), round(cy - side / 2), round(cx + side / 2), round(cy + side / 2))
                square = Image.new("RGB", (box[2] - box[0], box[3] - box[1]))
                square.paste(im.crop((max(box[0], 0), max(box[1], 0), min(box[2], im.width), min(box[3], im.height))),
                             (max(-box[0], 0), max(-box[1], 0)))
                square.resize((320, 320), Image.Resampling.LANCZOS).save(path, "JPEG", quality=82, optimize=True)
    return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "public, max-age=86400"})


@app.get("/api/showcase")
def showcase():
    payload = _samples()
    if not engine.ready:
        return {"available": False, "reason": engine.detail}
    samples = payload["samples"]
    if not samples:
        return {"available": False, "reason": "No bundled samples."}
    sample = next((s for s in samples if s["ground_truth"] == 2), samples[0])
    data = (config.SAMPLES_DIR / sample["file"]).read_bytes()
    validation = validate_and_decode(data, sample["file"])
    return guarded(lambda: engine.submit(engine.showcase, sample, validation.array, data))


# ------------------------------------------------------------------ images
@app.post("/api/images", status_code=201)
def upload_image(file: UploadFile = File(...)):
    data = file.file.read(config.MAX_UPLOAD_BYTES + 1)
    validation = validate_and_decode(data, file.filename)
    checks = [c.__dict__ for c in validation.checks]
    if not validation.ok:
        failed = next((c for c in validation.checks if c.status == "failed"), None)
        raise fail(422, "invalid_image", failed.detail if failed else "The image failed validation.", {"checks": checks})
    item = store.add(
        filename=file.filename or "upload",
        array=validation.array,
        fmt=validation.format or "",
        size_bytes=validation.size_bytes,
        data=data,
        decode_ms=validation.decode_ms,
        exif_rotated=validation.exif_rotated,
    )
    return {
        "image_id": item.id,
        "filename": item.filename,
        "width": item.width,
        "height": item.height,
        "format": item.format,
        "mode": validation.mode,
        "size_bytes": item.size_bytes,
        "sha256": item.sha256,
        "decode_ms": round(validation.decode_ms, 2),
        "checks": checks,
        "warnings": [c["detail"] for c in checks if c["status"] == "warning"],
    }


@app.delete("/api/images/{image_id}", status_code=204)
def delete_image(image_id: str):
    store.delete(image_id)


@app.post("/api/images/{image_id}/preprocess")
def preprocess_image(image_id: str, body: DeviceRequest):
    item = get_image(image_id)
    device = resolve(body.device)
    return guarded(lambda: engine.submit(engine.preprocess, item, device))


@app.post("/api/images/{image_id}/classify")
def classify_image(image_id: str, body: ClassifyRequest):
    item = get_image(image_id)
    device = resolve(body.device)
    return guarded(lambda: engine.submit(engine.classify, item, device, body.precision))


@app.post("/api/images/{image_id}/gradcam")
def gradcam_image(image_id: str, body: GradCamRequest):
    item = get_image(image_id)
    device = resolve(body.device)
    return guarded(lambda: engine.submit(engine.gradcam, item, device, body.target_class))


@app.post("/api/images/{image_id}/device-comparison")
def compare_devices(image_id: str, body: DeviceComparisonRequest):
    item = get_image(image_id)
    return guarded(lambda: engine.submit(engine.compare_devices, item, body.cpu_repeats, body.gpu_repeats))


# --------------------------------------------------------------- benchmarks
@app.get("/api/benchmarks/options")
def get_benchmark_options():
    return benchmark_options(engine)


@app.get("/api/benchmarks/runs")
def list_benchmark_runs():
    return {"runs": benchmarks.list_runs()}


@app.post("/api/benchmarks/runs", status_code=202)
def start_benchmark(body: BenchmarkRequest):
    try:
        return benchmarks.start(
            body.configs,
            body.batch_sizes,
            body.iterations,
            body.warmup,
            cpu_threads=body.cpu_threads,
            threads_per_block=body.threads_per_block,
            channels_last=body.channels_last,
            cudnn_benchmark=body.cudnn_benchmark,
            cpu_iterations=body.cpu_iterations,
            image_seed=body.image_seed,
        )
    except RunConflict as exc:
        raise fail(409, "benchmark_running", str(exc)) from None
    except ValueError as exc:
        raise fail(422, "invalid_benchmark", str(exc)) from None


@app.get("/api/benchmarks/runs/latest")
def latest_benchmark():
    run = benchmarks.latest()
    if run is None:
        raise fail(404, "no_benchmarks", "No completed benchmark runs yet.")
    return run


@app.get("/api/benchmarks/runs/{run_id}")
def get_benchmark(run_id: str):
    run = benchmarks.get(run_id)
    if run is None:
        raise fail(404, "run_not_found", f"Benchmark run '{run_id}' does not exist.")
    return run


@app.post("/api/benchmarks/runs/{run_id}/cancel")
def cancel_benchmark(run_id: str):
    run = benchmarks.cancel(run_id)
    if run is None:
        raise fail(404, "run_not_found", f"Benchmark run '{run_id}' does not exist.")
    return run


@app.get("/api/kernel-source")
def kernel_source():
    """The actual source of each preprocessing implementation, so the UI never shows a paraphrase."""
    import inspect

    from . import preprocessing as pre

    files = [
        {"id": "cuda_kernel", "name": "retina_preprocess_kernel.cu", "language": "cuda",
         "content": (config.CUDA_EXT_DIR / "retina_preprocess_kernel.cu").read_text()},
        {"id": "cuda_bindings", "name": "retina_preprocess.cpp", "language": "cpp",
         "content": (config.CUDA_EXT_DIR / "retina_preprocess.cpp").read_text()},
        {"id": "reference", "name": "preprocessing.py (reference)", "language": "python",
         "content": "\n\n".join(inspect.getsource(fn) for fn in (pre.fov_bbox, pre.square_region, pre.crop_square, pre.preprocess_reference))},
    ]
    return {"files": files}


# --------------------------------------------------------------- evaluation
@app.get("/api/evaluation")
def evaluation():
    if not config.EVALUATION_PATH.exists():
        raise fail(
            404,
            "evaluation_not_available",
            "No saved evaluation results. Run `python -m scripts.evaluate` after training.",
        )
    return json.loads(config.EVALUATION_PATH.read_text())


# ------------------------------------------------------------ frontend (built)
@app.api_route("/api/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH"], include_in_schema=False)
def api_not_found(path: str):
    raise fail(404, "not_found", f"Unknown API endpoint /api/{path}")


if config.FRONTEND_DIST.exists():
    assets_dir = config.FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def spa(full_path: str):
        candidate = (config.FRONTEND_DIST / full_path).resolve()
        if full_path and candidate.is_file() and config.FRONTEND_DIST.resolve() in candidate.parents:
            return FileResponse(candidate)
        return FileResponse(config.FRONTEND_DIST / "index.html")

"""API and pipeline tests. Run from backend/:  python -m pytest -q

These exercise the real application (model, preprocessing, Grad-CAM, benchmarks).
Tests that need a trained checkpoint or a CUDA device are skipped when those are absent.
"""
from __future__ import annotations

import io
import time

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from app import config
from app.metrics import bootstrap_ci, quadratic_weighted_kappa, summarize
from app.preprocessing import decode_rgb, fov_bbox, preprocess_reference

CUDA = torch.cuda.is_available()


@pytest.fixture(scope="session")
def client(tmp_path_factory):
    # Keep benchmark runs created by tests out of the real history.
    config.BENCHMARK_DIR = tmp_path_factory.mktemp("benchmarks")
    from app.main import app

    with TestClient(app) as c:
        deadline = time.time() + 180
        while time.time() < deadline:
            state = c.get("/api/status").json()["model"]["state"]
            if state in ("ready", "unavailable", "failed"):
                break
            time.sleep(0.5)
        yield c


@pytest.fixture(scope="session")
def model_ready(client):
    state = client.get("/api/status").json()["model"]["state"]
    if state != "ready":
        pytest.skip(f"model not ready ({state}); train a checkpoint first")
    return True


@pytest.fixture(scope="session")
def sample_bytes(client):
    samples = client.get("/api/samples").json()["samples"]
    if not samples:
        pytest.skip("no bundled samples")
    sample = next(s for s in samples if s["ground_truth"] == 2)
    return client.get(sample["url"]).content


def _png(width: int, height: int, color=(0, 0, 0)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return buf.getvalue()


# --------------------------------------------------------------------- status
def test_health(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok"


def test_status_reports_real_hardware(client):
    body = client.get("/api/status").json()
    assert body["hardware"]["cpu"]["available"] is True
    assert body["hardware"]["cuda"]["available"] is CUDA
    if CUDA:
        assert body["hardware"]["cuda"]["name"] == torch.cuda.get_device_name(0)
    assert body["custom_kernel"]["state"] in {"unavailable", "not_built", "building", "ready", "failed"}


def test_unknown_api_route_is_json_404(client):
    res = client.get("/api/does-not-exist")
    assert res.status_code == 404
    assert res.json()["error"]["code"] == "not_found"


# -------------------------------------------------------------------- uploads
def test_rejects_non_image(client):
    res = client.post("/api/images", files={"file": ("notes.txt", b"hello world", "text/plain")})
    assert res.status_code == 422
    body = res.json()["error"]
    assert body["code"] == "invalid_image"
    assert any(c["id"] == "format" and c["status"] == "failed" for c in body["detail"]["checks"])


def test_rejects_tiny_image(client):
    res = client.post("/api/images", files={"file": ("tiny.png", _png(100, 100), "image/png")})
    assert res.status_code == 422
    assert "too small" in res.json()["error"]["message"]


def test_rejects_truncated_jpeg(client, sample_bytes):
    res = client.post("/api/images", files={"file": ("broken.jpg", sample_bytes[:4000], "image/jpeg")})
    assert res.status_code == 422
    assert "corrupted or truncated" in res.json()["error"]["message"]


def test_warns_on_non_fundus_image(client):
    res = client.post("/api/images", files={"file": ("white.png", _png(400, 400, (240, 240, 240)), "image/png")})
    assert res.status_code == 201
    fundus = next(c for c in res.json()["checks"] if c["id"] == "fundus")
    assert fundus["status"] == "warning"


def test_oversized_upload_rejected_before_parsing(client):
    payload = b"\xff\xd8\xff" + b"0" * (config.MAX_UPLOAD_BYTES + 2_000_000)
    res = client.post("/api/images", files={"file": ("huge.jpg", payload, "image/jpeg")})
    assert res.status_code == 413
    assert res.json()["error"]["code"] == "payload_too_large"


def test_unknown_image_is_404(client):
    res = client.post("/api/images/doesnotexist/classify", json={"device": "cpu"})
    assert res.status_code == 404
    assert res.json()["error"]["code"] == "image_not_found"


# ------------------------------------------------------------------- analysis
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not CUDA, reason="no CUDA device"))])
def test_full_analysis(client, model_ready, sample_bytes, device):
    up = client.post("/api/images", files={"file": ("sample.jpg", sample_bytes, "image/jpeg")})
    assert up.status_code == 201
    image_id = up.json()["image_id"]

    pre = client.post(f"/api/images/{image_id}/preprocess", json={"device": device}).json()
    size = client.get("/api/status").json()["model"]["input_size"]
    assert pre["tensor"]["shape"] == [1, 3, size, size]
    assert pre["device"] == device
    assert pre["fov_found"] is True
    assert pre["images"]["model_input"].startswith("data:image/jpeg;base64,")

    cls = client.post(f"/api/images/{image_id}/classify", json={"device": device}).json()
    probs = [p["probability"] for p in cls["probabilities"]]
    assert len(probs) == 5 and abs(sum(probs) - 1) < 1e-4
    assert cls["predicted_class"] == int(np.argmax(probs))
    assert cls["timing"]["inference_ms"] > 0

    cam = client.post(f"/api/images/{image_id}/gradcam", json={"device": device, "target_class": 3}).json()
    assert cam["target_class"] == 3
    assert cam["cam_resolution"] == [size // 32, size // 32]  # EfficientNet downsamples 32×
    assert len(cam["cam_grid"]) == size // 32 and all(0 <= v <= 1 for row in cam["cam_grid"] for v in row)
    assert {"model_input", "heatmap", "heatmap_rgba", "overlay"} <= cam["images"].keys()


def test_cpu_and_cuda_agree(client, model_ready, sample_bytes):
    if not CUDA:
        pytest.skip("no CUDA device")
    image_id = client.post("/api/images", files={"file": ("s.jpg", sample_bytes, "image/jpeg")}).json()["image_id"]
    a = client.post(f"/api/images/{image_id}/classify", json={"device": "cpu"}).json()
    b = client.post(f"/api/images/{image_id}/classify", json={"device": "cuda"}).json()
    diff = max(abs(x["probability"] - y["probability"]) for x, y in zip(a["probabilities"], b["probabilities"]))
    assert a["predicted_class"] == b["predicted_class"]
    assert diff < 1e-3


def test_gradcam_rejects_bad_target(client, model_ready, sample_bytes):
    image_id = client.post("/api/images", files={"file": ("s.jpg", sample_bytes, "image/jpeg")}).json()["image_id"]
    res = client.post(f"/api/images/{image_id}/gradcam", json={"device": "cpu", "target_class": 9})
    assert res.status_code == 422


def test_device_comparison(client, model_ready, sample_bytes):
    image_id = client.post("/api/images", files={"file": ("s.jpg", sample_bytes, "image/jpeg")}).json()["image_id"]
    body = client.post(f"/api/images/{image_id}/device-comparison", json={"cpu_repeats": 2, "gpu_repeats": 3}).json()
    ids = [r["id"] for r in body["results"]]
    assert ids[0] == "cpu_fp32"
    assert ("cuda_fp32" in ids) is CUDA
    assert all(r["total_ms"] > 0 for r in body["results"])


# ----------------------------------------------------------------- benchmarks
def test_benchmark_validation(client, model_ready):
    res = client.post("/api/benchmarks/runs", json={"configs": ["warp_drive"], "batch_sizes": [1]})
    assert res.status_code == 422
    res = client.post("/api/benchmarks/runs", json={"configs": ["cpu_fp32"], "batch_sizes": [3]})
    assert res.status_code == 422


def test_benchmark_run_completes(client, model_ready):
    configs = ["cpu_fp32"] + (["cuda_fp16"] if CUDA else [])
    run = client.post("/api/benchmarks/runs", json={"configs": configs, "batch_sizes": [1], "iterations": 5, "warmup": 1}).json()
    deadline = time.time() + 120
    while run["status"] in ("queued", "running") and time.time() < deadline:
        time.sleep(0.5)
        run = client.get(f"/api/benchmarks/runs/{run['id']}").json()
    assert run["status"] == "completed", run.get("error")
    assert run["progress"] == {"completed": len(configs), "total": len(configs)}
    for r in run["results"]:
        assert r["latency_ms"]["median"] > 0
        assert r["throughput_ips"] == pytest.approx(r["batch_size"] / (r["latency_ms"]["median"] / 1000), rel=1e-2)
    if CUDA:
        fp16 = next(r for r in run["results"] if r["config"] == "cuda_fp16")
        assert fp16["output_check"]["argmax_agreement"] == 1.0


@pytest.mark.skipif(not CUDA, reason="no CUDA device")
def test_compile_and_preprocessing_benchmarks(client, model_ready):
    options = {c["id"]: c for c in client.get("/api/benchmarks/options").json()["configs"]}
    configs = ["cuda_fp16", "preprocessing"] + (["cuda_compile_fp16"] if options["cuda_compile_fp16"]["available"] else [])
    run = client.post("/api/benchmarks/runs", json={"configs": configs, "batch_sizes": [1], "iterations": 5, "warmup": 1}).json()
    deadline = time.time() + 300
    while run["status"] in ("queued", "running") and time.time() < deadline:
        time.sleep(0.5)
        run = client.get(f"/api/benchmarks/runs/{run['id']}").json()
    assert run["status"] == "completed", run.get("error")

    methods = {m["id"]: m for m in run["preprocessing"]["methods"]}
    assert methods["custom_cuda"]["max_abs_error"] < 1e-4
    assert all(m["decode_ms"] and m["decode_ms"] > 0 for m in methods.values() if m["id"] != "cpu_opencv" or m["decode_ms"])
    if "nvjpeg_custom" in methods:
        nv = methods["nvjpeg_custom"]
        assert nv["decoder"] == "nvJPEG (GPU)" and nv["transfer_ms"] == 0.0
        # A different JPEG decoder: on most photos it moves the detected eye border by a few pixels, so single pixels at
        # the rim can differ a lot (max ≈ 2.9 over all 516 random candidates) while the image as a whole matches (mean ≤ 0.032).
        assert nv["mean_abs_error"] < 0.05
        assert nv["total_ms"] < methods["cpu_reference"]["total_ms"]

    if "cuda_compile_fp16" in configs:
        compiled = next(r for r in run["results"] if r["config"] == "cuda_compile_fp16")
        assert compiled["torch_compile"] is True
        assert compiled["output_check"]["argmax_agreement"] == 1.0
        fusion = run["fusion_kernel_count"]
        assert fusion and fusion["compiled"] < fusion["eager"]


@pytest.mark.skipif(not CUDA, reason="no CUDA device")
def test_pipeline_throughput_benchmark(client, model_ready, monkeypatch):
    from app import benchmark

    # A smaller workload than the GPU Lab's (one CPU batch, two GPU batches) keeps the test quick.
    monkeypatch.setattr(benchmark, "PIPELINE_IMAGES", 32)
    monkeypatch.setattr(benchmark, "PIPELINE_PASSES", {"cuda_fp32": 1, "cuda_fp32_threads": 1, "cuda_optimized": 2})
    run = client.post("/api/benchmarks/runs", json={"configs": ["pipeline"], "batch_sizes": []}).json()
    deadline = time.time() + 300
    while run["status"] in ("queued", "running") and time.time() < deadline:
        time.sleep(0.5)
        run = client.get(f"/api/benchmarks/runs/{run['id']}").json()
    assert run["status"] == "completed", run.get("error")
    pipe = run["pipeline"]
    paths = {p["id"]: p for p in pipe["paths"]}
    assert list(paths) == ["cpu_fp32", "cuda_fp32", "cuda_fp32_threads", "cuda_optimized"]
    assert paths["cpu_fp32"]["images"] == benchmark.PIPELINE_CPU_IMAGES and paths["cuda_optimized"]["images"] == 32
    for p in paths.values():
        assert p["images_per_second"] == pytest.approx(p["images"] / p["seconds_median"], rel=1e-2, abs=0.05)  # rounded to 0.1
        # Same decoder output (Pillow and OpenCV are bit-identical here) → same grades; nvJPEG decodes slightly
        # different pixels and the optimized path runs FP16, which can flip a borderline image.
        assert p["agreement_vs_reference"] >= (0.9 if p["id"] == "cuda_optimized" else 1.0), p["id"]
        assert set(p["stage_ms_per_image"]) == {"decode", "transfer", "preprocess", "inference"}
        assert p["stage_ms_per_image"]["decode"] > 0
    assert paths["cuda_fp32"]["max_abs_prob_diff_vs_reference"] == 0.0
    assert paths["cuda_optimized"]["stage_ms_per_image"]["transfer"] == 0.0
    assert paths["cuda_optimized"]["images_per_second"] > paths["cuda_fp32"]["images_per_second"] > paths["cpu_fp32"]["images_per_second"]
    summary = next(r for r in client.get("/api/benchmarks/runs").json()["runs"] if r["id"] == run["id"])
    assert summary["has_pipeline"] is True
    # The simple interface's CPU / basic GPU / enhanced GPU summary comes from this run.
    speed = client.get("/api/status").json()["speed_test"]
    assert speed["run_id"] == run["id"]
    assert [t["id"] for t in speed["tiers"]] == ["cpu", "basic", "enhanced"]
    assert [t["images_per_second"] for t in speed["tiers"]] == [paths[k]["images_per_second"] for k in ("cpu_fp32", "cuda_fp32", "cuda_optimized")]


@pytest.mark.skipif(not CUDA, reason="no CUDA device")
def test_speed_test_ladder_and_sizes(client, model_ready, monkeypatch):
    from app import benchmark
    from app.main import engine

    monkeypatch.setattr(benchmark, "SPEED_SIZES", [256, 512])  # two photo sizes keep the test quick
    run = client.post("/api/benchmarks/runs", json={"configs": ["ladder", "sizes"]}).json()
    assert [s["id"] for s in run["steps"]] == [f"ladder:{r}" for r, _, _ in benchmark.LADDER_RUNGS] + ["sizes:256", "sizes:512"]
    deadline = time.time() + 600
    while run["status"] in ("queued", "running") and time.time() < deadline:
        time.sleep(1)
        run = client.get(f"/api/benchmarks/runs/{run['id']}").json()
    assert run["status"] == "completed", run.get("error")
    assert all(s["status"] == "completed" for s in run["steps"]), [s.get("error") for s in run["steps"]]

    rungs = run["ladder"]["steps"]
    assert [r["id"] for r in rungs] == ["cpu", "basic", "gpu_decode", "kernel", "fp16", "compile"]
    assert run["ladder"]["batch_size"] == 16 and run["ladder"]["image_size"] == engine.input_size
    by_id = {r["id"]: r for r in rungs}
    assert by_id["compile"]["ms_per_image"] < by_id["basic"]["ms_per_image"] < by_id["cpu"]["ms_per_image"]
    for prev, cur in zip(rungs, rungs[1:]):
        assert cur["speedup_vs_previous"] == pytest.approx(prev["ms_per_image"] / cur["ms_per_image"], rel=0.02)
    for r in rungs:
        # Same grades as the strict FP32 GPU path, apart from close calls tipped by GPU photo decoding / FP16.
        assert r["agreement_vs_reference"] >= 0.9, r["id"]

    points = run["sizes"]["points"]
    assert [p["size"] for p in points] == [256, 512]
    for p in points:
        t = p["tiers"]
        assert t["enhanced"]["ms_per_image"] < t["basic"]["ms_per_image"] < t["cpu"]["ms_per_image"]
        assert t["cpu"]["speedup_vs_cpu"] == 1.0
    assert points[1]["tiers"]["cpu"]["ms_per_image"] > points[0]["tiers"]["cpu"]["ms_per_image"]  # bigger photo, more work
    assert engine._compiled is None  # the sweep's compiled graphs were released

    speed = client.get("/api/status").json()["speed_test"]
    assert speed["run_id"] == run["id"]
    assert [(t["id"], t["path"]) for t in speed["tiers"]] == [("cpu", "cpu"), ("basic", "basic"), ("enhanced", "compile")]
    summary = next(r for r in client.get("/api/benchmarks/runs").json()["runs"] if r["id"] == run["id"])
    assert summary["has_speed"] is True


def test_optimized_device_comparison(client, model_ready, sample_bytes):
    if not CUDA:
        pytest.skip("no CUDA device")
    image_id = client.post("/api/images", files={"file": ("s.jpg", sample_bytes, "image/jpeg")}).json()["image_id"]
    rows = {r["id"]: r for r in client.post(f"/api/images/{image_id}/device-comparison", json={"cpu_repeats": 2, "gpu_repeats": 3}).json()["results"]}
    opt = rows["cuda_optimized"]
    assert opt["decoder"] == "nvJPEG (GPU)" and opt["decode_ms"] > 0
    assert opt["predicted_class"] == rows["cpu_fp32"]["predicted_class"]
    assert all(r["total_ms"] >= r["decode_ms"] for r in rows.values())


def test_benchmark_conflict_and_cancel(client, model_ready):
    run = client.post(
        "/api/benchmarks/runs", json={"configs": ["cpu_fp32"], "batch_sizes": [1, 4, 8, 16, 32], "iterations": 5, "warmup": 1}
    ).json()
    second = client.post("/api/benchmarks/runs", json={"configs": ["cpu_fp32"], "batch_sizes": [1]})
    assert second.status_code == 409 and second.json()["error"]["code"] == "benchmark_running"
    client.post(f"/api/benchmarks/runs/{run['id']}/cancel")
    deadline = time.time() + 120
    while run["status"] in ("queued", "running") and time.time() < deadline:
        time.sleep(0.3)
        run = client.get(f"/api/benchmarks/runs/{run['id']}").json()
    assert run["status"] == "cancelled"
    statuses = [s["status"] for s in run["steps"]]
    assert "skipped" in statuses and run["progress"]["completed"] < run["progress"]["total"]
    # Results only contain steps that actually finished.
    assert len(run["results"]) == statuses.count("completed")


@pytest.mark.skipif(not CUDA, reason="no CUDA device")
def test_out_of_memory_step_is_reported_and_run_continues(client, model_ready, monkeypatch):
    from app.benchmark import BenchmarkManager

    real = BenchmarkManager._bench_model

    def bench(self, cid, *args):
        if cid == "cuda_fp32":
            raise torch.cuda.OutOfMemoryError("CUDA out of memory (simulated)")
        return real(self, cid, *args)

    monkeypatch.setattr(BenchmarkManager, "_bench_model", bench)
    run = client.post("/api/benchmarks/runs", json={"configs": ["cuda_fp32", "cuda_fp16"], "batch_sizes": [1], "iterations": 5, "warmup": 1}).json()
    deadline = time.time() + 120
    while run["status"] in ("queued", "running") and time.time() < deadline:
        time.sleep(0.5)
        run = client.get(f"/api/benchmarks/runs/{run['id']}").json()
    assert run["status"] == "completed"
    fp32, fp16 = run["steps"]
    # A GPU Lab measurement that does not fit is a skipped result with its reason, not a failure.
    assert fp32["status"] == "skipped" and fp32["skip_reason"] == "oom" and fp32["out_of_memory"] is True
    assert "Does not fit in the GPU's" in fp32["error"]
    assert fp16["status"] == "completed" and "out_of_memory" not in fp16
    assert [r["config"] for r in run["results"]] == ["cuda_fp16"]


def test_photo_library(client):
    lib = client.get("/api/library").json()
    if not lib["available"]:
        pytest.skip(lib["reason"])
    photos = lib["photos"]
    assert len({p["id"] for p in photos}) == len(photos) > 0
    # Held-out test photos first, then IDRiD's training folder (same file names, so distinct ids).
    sets = [p["set"] for p in photos]
    assert sets == sorted(sets, key=lambda s: s != "test") and set(sets) <= {"test", "train"}
    assert not any(p["used_in_training"] for p in photos if p["set"] == "test")
    model = client.get("/api/status").json()["model"]
    excluded = {e["file"] for e in model.get("excluded_from_training") or []}
    for p in photos:
        if p["set"] == "train":
            assert p["id"].startswith("train_") and p["used_in_training"] == (p["file"] not in excluded)
    if model.get("train_images") is not None and excluded:
        assert sum(p["used_in_training"] for p in photos) == model["train_images"]
    assert all(0 <= p["ground_truth"] <= 4 and p["ground_truth_name"] == config.CLASS_NAMES[p["ground_truth"]] for p in photos)
    first = photos[0]
    image = client.get(first["url"])
    assert image.status_code == 200 and image.content[:3] == b"\xff\xd8\xff"
    thumb = client.get(first["thumbnail_url"])
    assert thumb.status_code == 200 and thumb.headers["content-type"] == "image/jpeg"
    assert Image.open(io.BytesIO(thumb.content)).size == (320, 320)
    if "train" in sets:
        trained = next(p for p in photos if p["set"] == "train")
        assert client.get(trained["thumbnail_url"]).status_code == 200
    for bad in ("idrid_999", "train_idrid_999", "..%2Fdataset_index"):
        assert client.get(f"/api/library/{bad}/image").status_code == 404


def test_unavailable_configs_explain_why(client):
    options = client.get("/api/benchmarks/options").json()
    for c in options["configs"]:
        assert c["available"] or c["reason"], c


# ----------------------------------------------------------- units: metrics
def test_model_never_trained_on_copies_of_test_images(client, model_ready):
    from scripts.training import test_duplicates

    model = client.get("/api/status").json()["model"]
    if model.get("train_images") is None:
        pytest.skip("checkpoint predates the train/test duplicate check")
    excluded = {e["file"] for e in model["excluded_from_training"]}
    assert {d["file"] for d in test_duplicates()} <= excluded


def test_metrics_perfect_and_chance():
    y = np.array([0, 1, 2, 3, 4, 2, 2])
    perfect = summarize(y, y, 5, config.CLASS_NAMES)
    assert perfect["accuracy"] == 1.0 and perfect["quadratic_weighted_kappa"] == 1.0
    cm = np.array([[5, 5], [5, 5]])
    assert abs(quadratic_weighted_kappa(cm)) < 1e-9


def test_bootstrap_ci_is_deterministic_and_brackets_estimate():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 5, 120)
    pred = np.where(rng.random(120) < 0.7, y, rng.integers(0, 5, 120))
    a = bootstrap_ci(y, pred, 5, n=300, seed=3)
    b = bootstrap_ci(y, pred, 5, n=300, seed=3)
    assert a == b
    point = summarize(y, pred, 5, [str(i) for i in range(5)])
    lo, hi = a["intervals"]["accuracy"]
    assert lo <= point["accuracy"] <= hi and hi - lo > 0


# ------------------------------------------------------- units: preprocessing
def test_decode_rgb_matches_pillow_transform():
    """The copy-free decode gives exactly exif_transpose + convert("RGB"), for every colour mode and rotation."""
    from PIL import ImageOps

    rng = np.random.default_rng(1)
    base = Image.fromarray(rng.integers(0, 255, (240, 320, 3), dtype=np.uint8))
    cases = []
    for mode, fmt in [("RGB", "JPEG"), ("L", "PNG"), ("RGBA", "PNG"), ("P", "PNG"), ("CMYK", "JPEG")]:
        buf = io.BytesIO()
        base.convert(mode).save(buf, format=fmt)
        cases.append(buf.getvalue())
    exif = base.getexif()
    exif[0x0112] = 6  # rotate 90° clockwise on display
    buf = io.BytesIO()
    base.save(buf, format="JPEG", exif=exif)
    cases.append(buf.getvalue())
    for data in cases:
        expected = np.asarray(ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB"))
        out = decode_rgb(data)
        assert out.flags.writeable and out.dtype == np.uint8
        assert np.array_equal(out, expected)
    assert decode_rgb(cases[-1]).shape == (320, 240, 3)


def test_fov_bbox_falls_back_on_black_image():
    box = fov_bbox(torch.zeros(300, 400, 3, dtype=torch.uint8))
    assert box.found is False and box.as_list() == [0, 0, 400, 300]


@pytest.mark.skipif(not CUDA, reason="no CUDA device")
def test_custom_kernel_matches_reference():
    from app import cuda_kernels

    cuda_kernels.ensure_built(background=False)
    if cuda_kernels.status().state != "ready":
        pytest.skip(cuda_kernels.status().detail)
    rng = np.random.default_rng(0)
    for h, w in [(600, 900), (1000, 700), (300, 257)]:
        img = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
        img[:, : w // 5] = 0
        t = torch.from_numpy(img)
        ref = preprocess_reference(t).tensor
        out, bbox = cuda_kernels.preprocess(t.cuda())
        assert bbox.tolist()[:4] == fov_bbox(t).as_list()
        assert (out.cpu() - ref).abs().max().item() < 1e-4


# ------------------------------------------------------- benchmark engine v2
def test_latency_stats_and_noise_rule():
    from app.benchmark import NOISE_ASSUMED_REL, compare, latency_stats

    stats, noise = latency_stats([10.0, 10.2, 9.8, 10.1, 9.9, 10.0, 30.0])
    assert stats["median"] == 10.0 and stats["min"] == 9.8 and stats["max"] == 30.0
    assert stats["mad"] == pytest.approx(0.1) and noise["enough_samples"] is True and noise["basis"] == "measured"
    assert noise["floor_ms"] == pytest.approx(max(1.4826 * 0.1, 0.01 * 10.0), abs=1e-4)  # robust: the 30 ms outlier is ignored
    _, few = latency_stats([5.0, 5.1])
    assert few["enough_samples"] is False and few["floor_ms"] == pytest.approx(NOISE_ASSUMED_REL * 5.05)

    def res(cid, med, floor):
        return {"config": cid, "latency_ms": {"median": med}, "noise": {"floor_ms": floor}}

    a = res("cuda_fp16", 10.0, 0.1)
    assert compare(res("cuda_fp32", 20.0, 0.2), a)["verdict"] == "faster"
    tie = compare(res("cuda_fp32", 10.2, 0.1), a)  # 2 % apart: below the 3 % minimum gap
    assert tie["verdict"] == "within_noise" and tie["meaningful"] is False
    assert compare(res("cuda_fp32", 10.0, 0.1), res("cuda_fp16", 0.0, 0.0))["speedup"] is None  # no division by ~0
    assert compare(None, a) is None


def test_benchmark_request_validation_v2(client, model_ready):
    import os

    def post(**body):
        return client.post("/api/benchmarks/runs", json={"modes": ["cpu_fp32"], "batch_sizes": [1], **body})

    assert post(cpu_threads=0).status_code == 422
    assert post(cpu_threads=(os.cpu_count() or 1) + 1).status_code == 422
    bad = post(threads_per_block=48)
    assert bad.status_code == 422 and "multiple of 32" in bad.json()["error"]["message"]
    assert post(threads_per_block=2048).status_code == 422
    assert post(timed_runs=0).status_code == 422
    assert client.post("/api/benchmarks/runs", json={"modes": ["cpu_fp32"], "batch_sizes": [3]}).status_code == 422
    opts = client.get("/api/benchmarks/options").json()
    assert opts["batch_sizes"] == [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]  # accepted by the API
    assert opts["experiment_batch_sizes"] == [1, 2, 4, 8, 16, 32, 64, 128]  # offered by the GPU Lab
    assert {"cuda_tf32", "cuda_fusion_fp16", "kernel_sweep"} <= {c["id"] for c in opts["configs"]}
    assert opts["limits"]["cpu_threads"] == [1, os.cpu_count()]
    # GPU modes are timed 10 times by default (a measured noise floor), the CPU baseline once.
    assert opts["defaults"]["iterations"] == 10 and opts["defaults"]["cpu_iterations"] == 1
    by = {c["id"]: c for c in opts["configs"]}
    stacked = by["cuda_compile_fp16_fold_groups"]
    assert stacked["fold"] and stacked["groups"] and stacked["reference"] == "cuda_compile_fp16" and not stacked["preset"]
    assert not by["cuda_compile_fp16"]["fold"] and not by["cuda_compile_fp16"]["groups"]
    assert "cuda_tf32_fold" not in by  # folded / grouped variants exist for FP32 and FP16 only


def _wait(client, run, timeout=300):
    deadline = time.time() + timeout
    while run["status"] in ("queued", "running") and time.time() < deadline:
        time.sleep(0.5)
        run = client.get(f"/api/benchmarks/runs/{run['id']}").json()
    return run


def test_cpu_threads_are_applied_and_restored(client, model_ready):
    before = torch.get_num_threads()
    threads = 1 if before != 1 else 2
    run = client.post(
        "/api/benchmarks/runs", json={"modes": ["cpu_fp32"], "batch_sizes": [1], "timed_runs": 3, "warmup_runs": 1, "cpu_threads": threads}
    ).json()
    run = _wait(client, run)
    assert run["status"] == "completed", run.get("error")
    r = run["results"][0]
    assert r["cpu_threads"] == threads and r["timing"]["method"] == "perf_counter"
    assert torch.get_num_threads() == before


@pytest.mark.skipif(not CUDA, reason="no CUDA device")
def test_gpu_modes_use_cuda_events_and_validate(client, model_ready):
    modes = ["cuda_fp32", "cuda_tf32", "cuda_fp16", "cuda_graphs_fp16"]
    run = client.post("/api/benchmarks/runs", json={"modes": modes, "batch_sizes": [2], "timed_runs": 6, "warmup_runs": 2}).json()
    run = _wait(client, run)
    assert run["status"] == "completed", run.get("error")
    by = {r["config"]: r for r in run["results"]}
    assert set(by) == set(modes)
    for r in by.values():
        assert r["timing"]["method"] == "cuda_events" and r["timing"]["timed_runs"] == 6
        lat = r["latency_ms"]
        assert lat["min"] <= lat["median"] <= lat["max"] and lat["std"] >= 0
        assert r["throughput_ips"] == pytest.approx(2 / (lat["median"] / 1000), rel=1e-2)
        assert r["noise"]["enough_samples"] is True and r["h2d_ms"] > 0
    assert by["cuda_fp32"]["output_check"] is None  # it is the reference
    for cid in ("cuda_tf32", "cuda_fp16", "cuda_graphs_fp16"):
        check = by[cid]["output_check"]
        assert check["tolerance"] == 0.02 and check["max_abs_logit_diff"] >= 0 and "within_tolerance" in check
    assert by["cuda_tf32"]["optimizations"]["tf32"] is True and by["cuda_fp32"]["optimizations"]["tf32"] is False
    assert by["cuda_graphs_fp16"]["setup_ms"]["graph_capture"] > 0
    assert by["cuda_fp16"]["comparisons"]["vs_reference"]["baseline"] == "cuda_fp32"
    assert by["cuda_graphs_fp16"]["comparisons"]["vs_reference"]["baseline"] == "cuda_fp16"
    # The step's TF32 setting was restored: the server is back to strict FP32.
    assert torch.backends.cudnn.conv.fp32_precision == "ieee"


def test_each_run_draws_its_own_random_images(client, model_ready):
    def draw(**extra):
        run = client.post("/api/benchmarks/runs", json={"modes": ["cpu_fp32"], "batch_sizes": [2], "timed_runs": 1, "warmup_runs": 1, **extra}).json()
        run = _wait(client, run)
        assert run["status"] == "completed", run.get("error")
        inputs = run["inputs"]
        assert inputs["pool_size"] >= 2 and len(inputs["model_images"]) == 2 == len(set(inputs["model_images"]))
        assert run["results"][0]["input_source"].startswith("2 random images from")
        for image_id in inputs["model_image_ids"]:  # each drawn image has a library thumbnail
            assert client.get(f"/api/library/{image_id}/thumbnail").status_code == 200
        return inputs

    first, second = draw(), draw()
    assert first["seed"] != second["seed"] and first["model_images"] != second["model_images"]
    assert draw(image_seed=7)["model_images"] == draw(image_seed=7)["model_images"]  # a seed reproduces its draw


def test_fold_batchnorm_keeps_the_outputs():
    from app.model import build_model, count_batchnorm, fold_batchnorm

    torch.manual_seed(0)
    model = build_model(pretrained=False).eval()
    for m in model.modules():  # non-trivial running statistics, as in a trained model
        if isinstance(m, torch.nn.BatchNorm2d):
            m.running_mean.uniform_(-0.5, 0.5)
            m.running_var.uniform_(0.5, 2.0)
            m.weight.data.uniform_(0.5, 1.5)
            m.bias.data.uniform_(-0.2, 0.2)
    folded = fold_batchnorm(model)
    assert count_batchnorm(model) == 49 and count_batchnorm(folded) == 0
    x = torch.randn(2, 3, 128, 128)
    with torch.inference_mode():
        assert torch.allclose(model(x), folded(x), atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(not CUDA, reason="no CUDA device")
def test_folded_layers_and_cache_sized_groups(client, model_ready):
    modes = ["cpu_fp32", "cuda_fp32", "cuda_fp16", "cuda_fp16_fold", "cuda_fp16_groups", "cuda_graphs_fp16_fold_groups"]
    run = client.post(
        "/api/benchmarks/runs",
        json={"modes": modes, "batch_sizes": [4], "timed_runs": 5, "cpu_iterations": 1, "warmup_runs": 2},
    ).json()
    run = _wait(client, run)
    assert run["status"] == "completed", run.get("error")
    by = {r["config"]: r for r in run["results"]}
    assert set(by) == set(modes)
    assert by["cpu_fp32"]["timing"]["timed_runs"] == 1 and by["cuda_fp32"]["timing"]["timed_runs"] == 5
    fold = by["cuda_fp16_fold"]
    assert fold["folded_bn"]["batchnorm_layers"] == 49 and fold["optimizations"]["folded_bn"] is True
    assert fold["groups"] is None and fold["comparisons"]["vs_reference"]["baseline"] == "cuda_fp16"
    eager, graphed = by["cuda_fp16_groups"]["groups"], by["cuda_graphs_fp16_fold_groups"]["groups"]
    # Without CUDA graphs a group holds the images whose biggest layer output fits in L2; with graphs, whose working set fits.
    assert eager["images_per_pass"] == min(eager["size"], 4) and graphed["images_per_pass"] == min(graphed["size_with_graphs"], 4)
    assert graphed["size_with_graphs"] <= eager["size"] and graphed["largest_working_set_mb"] >= graphed["largest_output_mb"] > 0
    for g in (eager, graphed):
        assert g["images_per_pass"] * g["passes"] == 4 and g["l2_cache_mb"] > 0
    assert by["cuda_fp16_groups"]["comparisons"]["vs_reference"]["baseline"] == "cuda_fp16"  # same mode without groups
    for cid in ("cuda_fp16_fold", "cuda_fp16_groups", "cuda_graphs_fp16_fold_groups"):
        check = by[cid]["output_check"]
        assert check["within_tolerance"] and check["argmax_agreement"] == 1.0, (cid, check)
        assert by[cid]["peak_memory_mb"] > 0


def test_cpu_batch_beyond_host_memory_is_skipped(client, model_ready, monkeypatch):
    from app import benchmark

    monkeypatch.setattr(benchmark, "_mem_available_bytes", lambda: 64 * 2**20)  # pretend only 64 MB are free
    run = client.post("/api/benchmarks/runs", json={"modes": ["cpu_fp32"], "batch_sizes": [4], "timed_runs": 1}).json()
    run = _wait(client, run)
    step = run["steps"][0]
    assert step["status"] == "skipped" and step["skip_reason"] == "host_memory" and "GB of RAM" in step["error"]
    assert run["results"] == [] and run["status"] == "completed"


@pytest.mark.skipif(not CUDA, reason="no CUDA device")
def test_kernel_block_sizes_give_identical_output():
    from app import cuda_kernels

    cuda_kernels.ensure_built(background=False)
    if cuda_kernels.status().state != "ready":
        pytest.skip(cuda_kernels.status().detail)
    rng = np.random.default_rng(1)
    img = torch.from_numpy(rng.integers(0, 255, (900, 1300, 3), dtype=np.uint8)).cuda()
    box = cuda_kernels.fov_bbox(img)
    ref = cuda_kernels.resize_normalize(img, box, size=512)
    limit = cuda_kernels.max_block_threads()
    assert limit and limit % 32 == 0
    for tpb in [32, 64, 128, 256, 512, 1024]:
        if tpb <= limit:
            assert torch.equal(cuda_kernels.resize_normalize(img, box, size=512, block_threads=tpb), ref)
        else:
            with pytest.raises(RuntimeError, match="threads per block"):
                cuda_kernels.resize_normalize(img, box, size=512, block_threads=tpb)
    with pytest.raises(RuntimeError, match="multiple of 32"):
        cuda_kernels.resize_normalize(img, box, size=512, block_threads=48)


@pytest.mark.skipif(not CUDA, reason="no CUDA device")
def test_threads_per_block_sweep(client, model_ready):
    opts = {c["id"]: c for c in client.get("/api/benchmarks/options").json()["configs"]}
    if not opts["kernel_sweep"]["available"]:
        pytest.skip(opts["kernel_sweep"]["reason"])
    run = client.post("/api/benchmarks/runs", json={"modes": ["kernel_sweep"], "batch_sizes": [2], "timed_runs": 5, "warmup_runs": 1}).json()
    run = _wait(client, run)
    assert run["status"] == "completed", run.get("error")
    cells = run["kernel_sweep"]["cells"]
    assert [c["threads_per_block"] for c in cells] == [32, 64, 128, 256]
    limit = run["kernel_sweep"]["max_threads_per_block"]
    for c in cells:
        if c["threads_per_block"] <= limit:
            assert c["status"] == "completed" and c["identical_to_default"] is True and c["per_image_us"] > 0
        else:  # never invented: unsupported block sizes are reported as such
            assert c["status"] == "skipped" and c["skip_reason"] == "unsupported" and "latency_ms" not in c


@pytest.mark.skipif(not CUDA, reason="no CUDA device")
def test_gpu_telemetry_is_measured_or_explicitly_unavailable(client, model_ready):
    run = client.post("/api/benchmarks/runs", json={"modes": ["cuda_fp16"], "batch_sizes": [16], "timed_runs": 10, "warmup_runs": 2}).json()
    run = _wait(client, run)
    tele = run["results"][0]["telemetry"]
    if tele["available"]:
        assert tele["samples"] >= 2 and tele["mem_total_mb"] > 0 and isinstance(tele["other_processes"], list)
    else:
        assert tele["reason"]


def test_old_request_names_still_work(client, model_ready):
    run = client.post("/api/benchmarks/runs", json={"configs": ["cpu_fp32"], "batch_sizes": [1], "iterations": 2, "warmup": 1}).json()
    assert run["request"]["iterations"] == 2 and run["request"]["configs"] == ["cpu_fp32"]
    run = _wait(client, run)
    assert run["status"] == "completed", run.get("error")


@pytest.mark.skipif(not CUDA, reason="no CUDA device")
def test_optimization_switch_combinations_run(client, model_ready):
    opts = {c["id"]: c for c in client.get("/api/benchmarks/options").json()["configs"]}
    combos = [c for c in ("cuda_graphs_fp32", "cuda_fusion_fp32", "cuda_stacked_fp32", "cuda_graphs_tf32", "cuda_fusion_tf32", "cuda_stacked_tf32")
              if opts[c]["available"]]
    assert combos and all(opts[c]["preset"] is False for c in combos)
    run = client.post("/api/benchmarks/runs", json={"modes": ["cuda_fp32", "cuda_tf32", *combos], "batch_sizes": [2], "timed_runs": 5, "warmup_runs": 2}).json()
    run = _wait(client, run, timeout=900)
    assert run["status"] == "completed", run.get("error")
    assert all(s["status"] == "completed" for s in run["steps"]), [(s["id"], s.get("error")) for s in run["steps"]]
    by = {r["config"]: r for r in run["results"]}
    for cid in combos:
        r, math = by[cid], cid.rsplit("_", 1)[1]
        o = r["optimizations"]
        assert o["precision"] == math and o["tf32"] is (math == "tf32")
        assert o["cuda_graphs"] is ("graphs" in cid or "stacked" in cid)
        assert o["torch_compile"] == ("default" if "fusion" in cid else "reduce-overhead" if "stacked" in cid else None)
        assert r["comparisons"]["vs_reference"]["baseline"] == f"cuda_{math}"
        check = r["output_check"]
        assert check["within_tolerance"] is True and check["argmax_agreement"] == 1.0
        if math == "tf32":  # TF32 maths really ran (strict FP32 would match the reference almost exactly)
            assert check["max_abs_logit_diff"] > 1e-4, (cid, check)
    assert torch.backends.cudnn.conv.fp32_precision == "ieee"


@pytest.mark.skipif(not CUDA, reason="no CUDA device")
def test_kernel_at_chosen_block_size(client, model_ready):
    opts = client.get("/api/benchmarks/options").json()
    if not {c["id"]: c for c in opts["configs"]}["kernel_block"]["available"]:
        pytest.skip("custom kernel not available")
    assert client.post("/api/benchmarks/runs", json={"modes": ["kernel_block"], "batch_sizes": [2]}).status_code == 422
    limit = opts["kernel"]["max_threads_per_block"]
    if limit < 1024:
        too_big = client.post("/api/benchmarks/runs", json={"modes": ["kernel_block"], "batch_sizes": [2], "threads_per_block": limit * 2})
        assert too_big.status_code == 422 and "at most" in too_big.json()["error"]["message"]
    run = client.post("/api/benchmarks/runs", json={"modes": ["kernel_block"], "batch_sizes": [2], "threads_per_block": 64, "timed_runs": 5, "warmup_runs": 1}).json()
    run = _wait(client, run)
    assert run["status"] == "completed", run.get("error")
    (cell,) = run["kernel_sweep"]["cells"]
    assert cell["threads_per_block"] == 64 and cell["block"] == [32, 2] and cell["identical_to_default"] is True

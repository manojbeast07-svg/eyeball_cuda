# RetinaVisionAI

**See the disease. Understand the AI. Measure the acceleration.**

An interactive, end-to-end application for explainable diabetic-retinopathy (DR) grading with measured CPU vs CUDA performance. Upload a retinal fundus photograph and watch it move through validation, preprocessing, classification, Grad-CAM explanation and a CPU/GPU timing run, then explore GPU benchmarks and the model's test-set evaluation.

![Overview](docs/screenshots/overview.jpg)

> **Educational prototype — not a medical device.** The model was trained on 14,093 public eye photos (412 IDRiD, 10,019 DDR, 3,662 APTOS 2019) and has not been clinically validated. Never use it to make medical decisions.

## What is in it

The interface opens in a **simple view** written for everyday users: plain words, one speed comparison everywhere — **CPU vs Basic GPU vs Enhanced GPU** (the standard GPU path, and the same card with GPU JPEG decoding, the custom kernel, FP16 and a compiled CUDA graph). The app has no accuracy section. The **Technical details** switch in the sidebar (remembered per browser) reveals everything below.

| Simple view | What it shows |
|---|---|
| **Analyze Image** | Upload a photo of the back of the eye → the AI's grade with a plain description and how sure it is (a severity dial swings to it) → a heatmap of where it looked → this photo's time on CPU, Basic GPU and Enhanced GPU (longer bar = faster) → a summary. |
| **CPU vs GPU** | A guided page in four steps, with a sticky step navigator that shows what is done: **1 · What we compare** (the six ways to run the AI, each adding one speed-up), **2 · Run the test** (one click, about 2–3 minutes, batch fixed at 16 photos; results fill in live), then the results. **3 · Each speed-up, one at a time:** CPU → Basic GPU → + GPU photo decoding (nvJPEG) → + custom CUDA kernel → + 16-bit maths (FP16) → + compiled, recorded work (torch.compile with CUDA graphs) = Enhanced GPU, each with a one-line explanation, its time per photo and how much faster it is than the step before and than the CPU (12-MP IDRiD photos at the AI's 1024 px). **4 · Bigger photos:** a line chart of time per photo — or times faster than the CPU — for CPU, Basic GPU and Enhanced GPU on 256 to 2048 px photos. |

| Technical view adds | What it does |
|---|---|
| **Analyze Image** | Drag-and-drop upload, server-side validation, a 7-stage pipeline that only advances on real API responses, preprocessing visualization, 5-grade prediction with all class probabilities, Grad-CAM viewer (three synchronized zoomable panels, comparison slider, a lens that shows the heatmap under the pointer or arrow keys, opacity, any target grade, peak marker, PNG export), per-image timing from the uploaded file to a prediction on the CPU, eager GPU paths and a fully optimized GPU path, downloadable JSON report. |
| **CPU vs GPU showcase** | The benchmark lab is a guided showcase plus Measured performance. Pick a batch size (1 … 128, 32 by default), run CPU vs GPU, then add five numbered optimizations to an "enhanced GPU" lane one at a time — 16-bit numbers (FP16), merged steps (kernel fusion), folded layers (BatchNorm folded into the convolutions), cache-sized groups (the batch in groups small enough for the GPU's 96 MB L2 cache) and recorded replay (CUDA Graphs) — pressing Run after each to measure that combination (selecting alone measures nothing). In that order every step is faster than the one before it (measured at batch 4 and above), and the lane says how many images run at a time. Each lane shows its peak GPU memory (the CPU's is shown as not tracked), and a "GPU memory used" bar chart compares every step against the card's capacity. Animated lanes (count-up numbers, speed bars, a live work illustration while measuring, thumbnails of the run's random retina images dealt in like cards, a burst with the step's own gain when it beats the step before), tiles for the batch that regroup into cache-sized groups, a looping illustration of what each optimization does (shown for the one pointed at), a speed-up journey chart on a ×10-per-line scale with a drawn growth line, a marker travelling it to the newest step and each step's own gain or "≈", and a race of 5, 10, 15 or 20 seconds (a toggle) all use the measured times. |
| **Custom CUDA kernel** | `backend/cuda_ext/`: field-of-view detection + square crop + antialiased resize + normalization fused into three kernels, matching the CPU reference to float32 rounding (max error ~1e-6). Stride-aware, so it reads nvJPEG's planar output in place. |

**Motion and interaction.** Every page moves with the content: pages arrive out of a soft blur, the sidebar highlight slides between pages, sections and lists rise in as they scroll into view, cards tilt toward the pointer with a lavender glare, the main buttons lean toward it, and measured numbers count up. The hero has a lens that looks under (or reveals) the heatmap; the upload area pulses and ripples while a file is held over it; the photo is scanned while the server validates it and its field-of-view box draws itself; data dots flow along the pipeline and architecture connectors into the stage that is running; the prediction gets a severity dial; the Grad-CAM viewer reveals each heatmap from its peak and has a lens mode; the per-photo timing has a "Race one image" replay at the measured ratio; finished results celebrate with a burst; and the About page types out its commands with copy buttons. The motion pieces live in `frontend/src/components/motion/`. Every animation has a reduced-motion version; decorative loops run only while on screen and pause while the server is benchmarking (the browser shares this machine's CPU with the measurement); idle loops are compositor transforms, so an idle page costs about 0.5 % of one core on the main thread. Illustrations are labelled as such and never stand for progress or timing.

| Where the AI looked | Getting the photo ready |
|---|---|
| ![Heatmap viewer](docs/screenshots/analyze-gradcam.jpg) | ![Photo preparation](docs/screenshots/analyze-preprocessing.jpg) |
| **CPU vs GPU speed test** | **This photo on CPU, Basic GPU and Enhanced GPU** |
| ![CPU vs GPU](docs/screenshots/gpu-lab.jpg) | ![Speed for one photo](docs/screenshots/analyze-speed.jpg) |

### Truthfulness rules the code follows

- Every number, prediction, heatmap and chart is produced by the backend from real computation. When something has not been measured, the UI says *pending* / *not measured yet* — there are no placeholder results.
- The pipeline never shows a stage as completed before its request succeeds; progress bars only count server-reported steps (or real XHR upload bytes).
- Conceptual illustrations (CPU vs GPU cores, the CUDA Graphs timeline) are labelled as such.
- "GPU FP32" is strict IEEE FP32: TF32 is disabled, otherwise cuDNN would silently run FP32 convolutions on TF32 tensor cores.
- Hardware that is missing is reported as missing; GPU-only options are disabled with the reason (tested with `CUDA_VISIBLE_DEVICES=""`).

## Architecture

```
frontend/  React 19 + TypeScript + Vite · Tailwind 4 · Framer Motion · Recharts · Lucide
   │   typed API client (src/api), pages: Overview · Analyze · GPU Lab · Evaluation · About
   ▼  JSON over /api   (Vite dev proxy, or served by FastAPI in production)
backend/app/  FastAPI
   │   main.py (routes) · inference.py (model registry, Grad-CAM) · preprocessing.py (validation,
   │   reference pipeline) · benchmark.py (background runs) · cuda_kernels.py (JIT build) · hardware.py
   ▼  one dedicated, warmed-up compute thread for all model/GPU work
PyTorch EfficientNet-B0 (5 grades)  ·  custom CUDA C++ kernel (nvcc + pybind11)
   ▼
data/  dataset · checkpoint · results/evaluation.json · results/benchmarks/*.json
```

All model and GPU work runs on a single compute thread. cuDNN/cuBLAS keep per-thread handles, so a fresh request thread pays ~150 ms on its first forward pass; one warmed thread keeps every reported latency representative and prevents requests and benchmarks from overlapping.

## Run a downloaded copy

The repository includes the trained 16 MB checkpoint needed for inference. A fresh checkout does not need the training datasets, cached tensors, or GPU build caches. If no local checkpoint exists under `data/checkpoints/`, the app loads the bundled `backend/assets/models/retinavision_effnet_b0.pt`. You can override this with `RETINA_CHECKPOINT`.

Requirements: Python 3.10+, Node 20+, and PyTorch/TorchVision installed for your machine. CPU inference works without an NVIDIA GPU. CUDA acceleration and the custom CUDA kernel require a compatible NVIDIA setup; on machines without `nvcc`, set `RETINA_SKIP_KERNEL_BUILD=1`.

```bash
python3 -m venv .venv
source .venv/bin/activate
# Install the PyTorch build that matches your OS and hardware from https://pytorch.org/get-started/locally/.
pip install -r backend/requirements.txt
npm --prefix frontend ci
./dev.sh
```

Open <http://localhost:5173>. `dev.sh` uses `.venv` when present. The bundled checkpoint is covered by the non-commercial, attribution, and share-alike terms described under [Model and data](#model-and-data); the application is an educational prototype, not a medical device.

## Quick start (this machine)

The dataset, trained checkpoint and results already exist under `data/` (a symlink to `/data/ubuntu/retinavision`, because the root disk is nearly full).

```bash
./dev.sh                       # API on :8000 + Vite dev server on :5173 → open http://localhost:5173
```

or, as a single production server:

```bash
cd frontend && npm install && npm run build      # builds frontend/dist
cd .. && python3 -m uvicorn --app-dir backend app.main:app --port 8000   # API + built UI → http://localhost:8000
```

## Full setup from scratch

Requirements: Python 3.10+, Node 20+, and for GPU features an NVIDIA GPU with a matching CUDA toolkit (`nvcc`) for the kernel build.

```bash
# 1. Python dependencies (install the CUDA build of PyTorch that matches your driver first)
pip install -r backend/requirements.txt

# 2. Dataset — IDRiD disease grading, CC BY 4.0 (parquet mirror on Hugging Face)
mkdir -p data/datasets/idrid/raw && cd data/datasets/idrid/raw
curl -L -o train.parquet https://huggingface.co/datasets/amin-nejad/idrid-disease-grading/resolve/main/data/train-00000-of-00001-d81b05cdbfbe95cd.parquet
curl -L -o test.parquet  https://huggingface.co/datasets/amin-nejad/idrid-disease-grading/resolve/main/data/test-00000-of-00001-3eaaa0286c6f240e.parquet
cd -

# 3. Pretraining data — DDR grading set, CC BY-NC-SA 4.0 (~14 GB; mirror of https://github.com/nkicsl/DDR-dataset)
pip install --target data/pylibs huggingface_hub
PYTHONPATH=data/pylibs python -c "from huggingface_hub import snapshot_download as d; \
  d('ctmedtech/DDR-dataset', repo_type='dataset', allow_patterns=['DR_grading/*'], local_dir='data/datasets/ddr/raw')"

# 4. More training data — APTOS 2019 (Kaggle; non-commercial, no redistribution). Accept the rules at
#    https://www.kaggle.com/competitions/aptos2019-blindness-detection/rules, put your API token in ~/.kaggle/access_token
#    (newer KGAT_ tokens need Kaggle CLI 2.x, i.e. Python 3.11+), then (~10 GB download; only the graded photos are kept):
uvx --python 3.12 kaggle competitions download -c aptos2019-blindness-detection -p data/datasets/aptos
(cd data/datasets/aptos && unzip -q aptos2019-blindness-detection.zip train.csv 'train_images/*' && rm aptos2019-blindness-detection.zip)

# 5. Prepare, pretrain, train, evaluate (run inside backend/)
cd backend
python -m scripts.prepare_data   # IDRiD: raw JPEGs, index of the official splits, bundled samples
python -m scripts.prepare_ddr    # DDR: field-of-view crop + resize with the app's preprocessing (~10 min)
python -m scripts.prepare_aptos  # APTOS: same preprocessing + a check for copies of IDRiD test photos (~1.5 min)
python -m scripts.pretrain_ddr --size 512 --epochs 15 --aptos   # ImageNet → DDR + APTOS, 13,681 images (~12 min on an L40S)
python -m scripts.train_joint --out ../data/checkpoints/retinavision_effnet_b0.pt   # v4: all 14,093 photos at 1024 px (~45 min)
python -m scripts.evaluate       # held-out test split, FP32 / FP16 / torch.compile / nvJPEG → data/results/evaluation.json
# The v3 route instead fine-tunes on IDRiD only, after a recipe search by 5-fold cross-validation:
#   python -m scripts.pretrain_ddr --size 512 --epochs 15
#   python -m scripts.crossval --name ddr-s1024-ema size=1024 aug=strong ema=0.998 epochs=60 init=../data/checkpoints/ddr_pretrain_efficientnet_b0_512.pt
#   python -m scripts.train --recipe ddr-s1024-ema

# 6. Run
uvicorn app.main:app --port 8000
cd ../frontend && npm install && npm run dev
```

The CUDA extension compiles automatically in the background when the API starts (about 45 s the first time, cached afterwards); its status is shown in the UI.

### Configuration

| Variable | Default | Purpose |
|---|---|---|
| `RETINA_DATA_DIR` | `<repo>/data` | Dataset, checkpoint, results |
| `RETINA_CHECKPOINT` | `$RETINA_DATA_DIR/checkpoints/retinavision_effnet_b0.pt` | Model weights |
| `TORCH_EXTENSIONS_DIR` | `$RETINA_DATA_DIR/torch_extensions` | Kernel build cache |
| `RETINA_SKIP_KERNEL_BUILD` | unset | `1` skips compiling the custom kernel |
| `TORCHINDUCTOR_CACHE_DIR`, `TRITON_CACHE_DIR` | `$RETINA_DATA_DIR/inductor_cache`, `…/triton_cache` | torch.compile caches (kept off `/tmp`) |
| `TORCH_HOME` | `$RETINA_DATA_DIR/torch_home` | Pretrained-weight downloads |

## Model and data

- **Fine-tuning and test data:** [IDRiD disease grading](https://ieee-dataport.org/open-access/indian-diabetic-retinopathy-image-dataset-idrid) (Porwal et al., 2018), CC BY 4.0. Official split: 413 training images and 103 test images. The five bundled samples are held-out test images (one per grade, chosen by file name before training), downscaled to 1600 px.
- **Duplicates in IDRiD:** the copy used here (the Hugging Face parquet mirror) contains six byte-identical pairs. Training image IDRiD_118 (grade 0) is the same file as test image IDRiD_064 (grade 3), so the final model leaves it out of training (412 images) and the test image keeps its official grade; `scripts/train.py` checks this automatically and a test enforces it. Five pairs sit inside the training set — 021/391 (grades 1 and 2), 028/327 (4 and 3) and three same-grade pairs — and affect cross-validation by at most about one point, equally for every recipe. v1 and v2 trained on IDRiD_118, so both graded IDRiD_064 as No DR.
- **Pretraining data:** [DDR](https://github.com/nkicsl/DDR-dataset) (Li et al., 2019), CC BY-NC-SA 4.0: 13,673 graded fundus photographs from clinical sites in China, of which 12,522 are gradable. DDR's train and test splits (10,019 images) are used for pretraining; its validation split (2,503) is only monitored. A vessel-pattern similarity check (high-pass green channel, 128 px, mirror included) found no copy of any IDRiD test image in DDR: the best match scores 0.71, against at least 0.90 for a true copy.
- **Preprocessing:** field-of-view bounding box (rows/columns with ≥1 % pixels brighter than 20/255) → square crop with zero padding → antialiased bilinear resize to the model's input size (1024 × 1024 for the current model; it is stored in the checkpoint) → ImageNet normalization. IDRiD and DDR training images go through exactly this code.
- **Model (v4.0.0, current):** the same network and augmentation as v3, trained differently. ImageNet weights → **pretraining at 512 px on DDR + APTOS 2019** (13,681 photos, 15 epochs; 91.2 % accuracy, QWK 0.937 on DDR's validation split, against 88.7 % for DDR alone) → **one training run at 1024 × 1024 on all 14,093 photos together**: IDRiD's 412 training photos, DDR train + test (10,019) and APTOS 2019 (3,662). That's 12 epochs, batch 16, AdamW 4e-4 with a 1-epoch warm-up and cosine decay, sqrt class weights, label smoothing 0.05, EMA 0.999, about 44 minutes on the L40S. The ~44 GB of images stay in host memory and are copied to the GPU one batch at a time. DDR's validation split (2,503) is only monitored; the last-epoch weights are saved. IDRiD is 3 % of the training photos. Unlike v3, this recipe was not cross-validated on IDRiD: five 45-minute runs were judged too costly. So the comparison below rests on the 103 test photos and on DDR's validation split.
- **APTOS 2019 leakage check:** each APTOS photo is compared with the 103 IDRiD test photos and their mirror images, using the correlation of the high-pass green channel at 256 px inside the field of view (the vessel pattern; the rim of the field of view is masked, since its edge is the same circle in every photo). Calibration: test photos shrunk to 1600 px, re-encoded at JPEG quality 70 and partly mirrored still score at least 0.79 against their original, while 150 different IDRiD eyes score at most 0.17. Cut-off 0.5. The best APTOS match scores 0.21, so no photo was left out.
- **Model (v3.0.0, kept as `retinavision_effnet_b0_v3.pt`):** torchvision EfficientNet-B0 with a new 5-way head. ImageNet weights → **DDR pretraining** (512 px, 15 epochs, batch 32, strong augmentation, EMA 0.999; 88.7 % accuracy, QWK 0.908 on DDR's validation split) → **IDRiD fine-tuning** at 1024 × 1024: AdamW, warm-up + cosine schedule over 60 epochs, label-smoothed cross-entropy with square-root inverse-frequency class weights, weight EMA (decay 0.998 per step), strong GPU augmentation (rotation, flip, zoom 0.88–1.15, shift, brightness/contrast ±25 %, saturation, gamma), bfloat16 autocast. The last-epoch (EMA) weights are saved — no epoch is picked by looking at held-out data.
- **How the recipe was chosen:** stratified 5-fold cross-validation on the 413 IDRiD training images, identical folds for every candidate, judged by out-of-fold predictions. Seeds alone moved accuracy by about ±2 points (and a rerun with the same seed by up to 2 points, from GPU nondeterminism), so finalists were run more than once:

  | Recipe | Runs | Accuracy | Balanced acc. | Macro F1 | QWK | Mild NPDR recall |
  |---|---:|---:|---:|---:|---:|---:|
  | v1 recipe (512 px) | 2 | 69.4 % | 58.6 % | 0.591 | 0.845 | 0.32 |
  | + strong augmentation (512 px) | 2 | 72.9 % | 60.9 % | 0.616 | 0.867 | 0.28 |
  | + strong augmentation + EMA (512 px) | 2 | 73.7 % | 57.5 % | 0.593 | 0.867 | 0.15 |
  | + strong augmentation (1024 px) | 2 | 72.6 % | 60.6 % | 0.609 | 0.896 | 0.28 |
  | + strong augmentation + EMA (1024 px) — v2 | 4 | 73.9 % | 60.9 % | 0.634 | 0.883 | 0.38 |
  | **+ DDR pretraining — v3, chosen** | 1 | **79.9 %** | **69.2 %** | **0.714** | **0.913** | **0.40** |

  DDR pretraining beat each of the four v2-recipe runs by 5.1–7.0 accuracy points (every paired 95 % interval excludes zero) and was equal or better on every fold; severe NPDR recall rose from 0.34–0.45 to 0.57 and proliferative DR from 0.37–0.51 to 0.65. It made one error of three or more grades (a severe image graded No DR; the v2 recipe made none) and missed 8 referable cases (v2 recipe: 7–8).

  Measured but not adopted: mixup (no gain); EfficientNet-B2 at 512 px (72.9 %, one run); dropping the class weights (with EMA it raised accuracy by neglecting mild NPDR, recall 0.12); a "model soup" averaging the weights of two seeds, with BatchNorm statistics re-estimated (74.1 % against 73.5 % for its two members — within noise, for twice the training); a lower fine-tuning learning rate after DDR (1e-4, 3.6 points behind on both folds run before it was stopped); flip test-time augmentation (+0.2 points on average across 20 runs, −1.2 to +1.2, for 4× the inference cost).
- **Test-set results, v4 (n = 103, with 95 % bootstrap confidence intervals):** accuracy 72.8 % (64–82 %), balanced accuracy 63.2 % (53–75 %), macro F1 0.630 (0.52–0.73), quadratic weighted kappa 0.851 (0.77–0.91), referable-DR sensitivity 85.9 % (76–94 %) / specificity 97.4 % (91–100 %). Paired with v3 on the same photos: accuracy +4.9 points (95 % CI −1.9 to +12.6), QWK +0.036 (−0.007 to +0.086). v4 alone is right on 10 photos and v3 alone on 5. Recall per grade, v4 vs v3: No DR 97 % vs 88 %, mild 20 % vs 20 %, moderate 53 % vs 53 %, severe 84 % vs 68 %, proliferative 62 % vs 69 %. Both still grade IDRiD_060 (severe) as No DR, their only error of three or more grades. The gain is consistent but not statistically significant on 103 photos. On DDR's validation split (2,503 photos neither model trained on), v4 scores 92.3 % (QWK 0.953) against 76.7 % (0.794) for v3. That gap is large, but it partly reflects v4 having trained on DDR's camera and population at full resolution.
- **Test-set results, v3 (n = 103):** accuracy 68.0 % (58–77 %), balanced accuracy 59.8 % (50–72 %), macro F1 0.600 (0.49–0.70), quadratic weighted kappa 0.815 (0.73–0.88), referable-DR sensitivity 87.5 % (79–95 %) / specificity 87.2 % (76–97 %). Paired on the same images, against v1 (60.2 %, QWK 0.768): accuracy +7.8 points (95 % CI −1.9 to +17.5), QWK +0.047 (−0.02 to +0.12); against v2 (63.1 %, QWK 0.684): accuracy +4.9 points (−3.9 to +13.6), QWK +0.131 (+0.01 to +0.27). Only one error is three or more grades off (IDRiD_060, severe graded No DR — v1 and v2 make the same error), against two for v1 and four for v2; the two proliferative images v2 called No DR are now graded proliferative (IDRiD_002) and severe (IDRiD_004). The test split scores 9–12 points below cross-validation for every recipe, so it is harder than the training images. Earlier models are kept as `retinavision_effnet_b0_v1.pt` / `_v2.pt` / `_v3.pt` with `evaluation_v1.json` / `_v2.json` / `_v3.json`.
- **Fast paths:** FP16 and FP16 + torch.compile give the same grade as FP32 on all 103 test images. With v4, nvJPEG decoding changes none of the 103 grades (v3: 3 of 103 at 1024 px, none at 512 px), though it still moves probabilities by up to 0.28: its pixels differ slightly from Pillow's, and the larger input makes borderline images more sensitive to that.
- **Grad-CAM:** gradients of the selected grade's logit w.r.t. the last convolutional block (`features.8`, 1280 × 32 × 32 at 1024 px), channel-averaged weights, ReLU, upsampled to the input size. It shows what influenced the score, not where lesions are.

## Benchmark methodology

- **Model latency** = forward pass only, input already on the device, with `torch.cuda.synchronize()` around each timed iteration; the median of the timed iterations is reported (mean, p95, min, std are kept). The GPU Lab times each GPU mode 10 times and the CPU baseline once (`iterations` and `cpu_iterations`, up to 200 through the API), after 5 untimed GPU warm-up runs (at least 3 for torch.compile). Inputs are real retina images, drawn at random for every run from all 516 IDRiD images (training, validation and test sets): as many distinct images as the run's largest batch, the same draw for every step of the run, recorded with the run (`inputs`: seed and image names; `image_seed` in the request reproduces a draw). The throughput and speed tests, the threads-per-block sweep and the preprocessing benchmark draw their original JPEGs at random the same way.
- **CPU** steps warm up on a single image. With more than one iteration they stop after 12 s once 3 iterations are timed, or after 36 s with fewer (at least one): a batch of 128 takes about 65 s on this CPU and a batch of 256 about 129 s. The count is recorded with every result.
- **FP16** = `model.half()`; **CUDA Graphs** = the FP16 forward captured once with `torch.cuda.graph` and replayed (input copy included in the timing); **torch.compile** = the FP16 model compiled with `mode="reduce-overhead"` (Inductor/Triton kernel fusion + CUDA graphs) up to batch 128; above that, `mode="default"` (fusion without CUDA graphs), because recording a graph roughly doubles peak memory and batch 256 then does not fit. Inductor's layout optimization is off: its channels-last conversion hit a 32-bit indexing limit in the depthwise convolutions at large batches, and it was not faster at small ones. Compilation happens once per batch size, is reported separately and is never part of the latency; at least three warm-up calls run first so graph recording stays out of the timing.
- **Folded layers** (`*_fold`) = every BatchNorm folded into the convolution before it (`torch.nn.utils.fusion.fuse_conv_bn_eval`, in FP32, then converted to FP16): the same maths in one pass instead of two. **Cache-sized groups** (`*_groups`) = the batch run as several forward passes inside one timed run, each small enough for its biggest layer output (without CUDA graphs: 2 FP16 images at 1024 px) or its biggest layer input + output (with CUDA graphs, where a group costs one launch: 1 image) to fit in the GPU's L2 cache; the sizes come from forward hooks and the device's L2 size and are reported with each result. Measured at batch 32 on the L40S: FP16 −53 %, + fusion −20 %, + folded −23 %, + groups −40 %, + CUDA graphs −14 % time per image (0.92 ms against 6.2 ms for the basic GPU), and peak memory falls from 7.6 GB to 0.3 GB.
- **Speedup** = CPU median latency ÷ configuration median latency at the same batch size and timing scope.
- **Memory** = `torch.cuda.max_memory_allocated()` during the step (includes weights). A configuration that runs out of GPU memory is marked "does not fit" (`out_of_memory: true` on its step); its memory and any compiled CUDA graphs are released, and the run continues.
- **Output check:** FP16 / Graph / compiled outputs are compared with GPU FP32 on the same batch (max probability difference, argmax agreement). The FP32 reference is computed 32 images at a time, so the check works even at batch sizes where FP32 itself does not fit.
- **Preprocessing:** from the JPEG file to a tensor on the GPU — decode + transfer + compute — for the CPU reference (Pillow + PyTorch), optimized CPU (OpenCV decode + `INTER_AREA`, a fair fast baseline), PyTorch GPU ops, the custom kernel, and nvJPEG GPU decoding feeding the custom kernel, on a 4288 × 2848 photograph; errors are measured against the CPU reference.
- **End-to-end throughput:** images per second from JPEG bytes (held in memory, so disk reads are excluded) to predicted grades, in batches of 16, for four paths: CPU FP32 (first 16 photographs, one pass); standard GPU FP32 (Pillow decode on one thread, PyTorch GPU preprocessing); the same with OpenCV decoding on all CPU threads, prefetching the next batch while the GPU works (the usual data-loader fix, and a deliberately strong baseline); and the fully optimized path (batched nvJPEG → custom kernel writing FP16 → torch.compile FP16). Throughput is the median of the timed passes over 96 IDRiD test photographs; the stage breakdown comes from one extra pass with a GPU synchronization after each stage. Every path's predicted grades are compared with the standard GPU FP32 path.
- **Per-image analysis timing** also starts from the uploaded file: the CPU and eager GPU paths decode with Pillow; the optimized path decodes with nvJPEG, writes FP16 straight from the custom kernel and replays the FP16 network from a CUDA graph.
- **Quality of every fast path** is measured on the full test set by `scripts/evaluate.py` (FP16, FP16 + torch.compile, nvJPEG decoding): metrics, prediction agreement with FP32 and the largest probability change.
- **Measured but not adopted:** channels-last memory format and BF16 gave no speedup for this model on the L40S (channels-last was slightly slower at batch 32), so they are not offered as optimizations. Decoding at ¼ resolution in the JPEG's DCT domain (Pillow `draft`) cut CPU decoding to about 2 ms per photograph on 8 threads, but changed the predicted grade of 4 of the 103 test images (probabilities by up to 0.28), so every path decodes at full resolution.
- **CPU decode helper:** `exif_transpose()` and `convert("RGB")` each return a full-size copy even when there is nothing to do, so `rgb_array()` only calls them when needed (pixels verified identical on all 109 bundled and test photographs). A 12 MP photograph now takes about 83 ms instead of 103 ms to become a NumPy array. Pillow's JPEG decode itself is about 39 ms; most of the rest is exporting Pillow's 4-bytes-per-pixel RGB layout to NumPy. OpenCV decodes straight into a NumPy array with bit-identical pixels on these JPEGs, which is why it is the fast CPU baseline.

Snapshot from this machine for the current model (EfficientNet-B0 at 1024 px; NVIDIA L40S, AMD EPYC 9254 — 4 cores / 8 threads, 4 PyTorch threads; run `20261012-132807`). Timing depends on the architecture and input size, not on the weights. The machine is shared, so CPU timings in particular vary between runs — the GPU Lab always shows the live values:

| Batch | CPU FP32 | GPU FP32 | GPU FP16 | FP16 + CUDA Graphs | FP16 + torch.compile |
|---:|---:|---:|---:|---:|---:|
| 1 | 358 ms | 4.27 ms (84×) | 3.70 ms (97×) | 1.92 ms (186×) | 1.50 ms (239×) |
| 8 | 4.63 s | 44.1 ms (105×) | 18.3 ms (253×) | 18.0 ms (257×) | 16.3 ms (283×) |
| 32 | 18.3 s | 199 ms (92×) | 92.6 ms (198×) | 92.8 ms (197×) | 80.9 ms (227×) |

End-to-end throughput in the same run, from JPEG bytes to a predicted grade, for 12.2 MP IDRiD photographs (median), batch 16:

| Path | Photographs / s | Per photograph | vs CPU | Largest share of time |
|---|---:|---:|---:|---|
| CPU FP32 | 1.3 | 775 ms | 1× | inference 71 % |
| GPU FP32, standard (Pillow, 1 thread) | 26.8 | 37.3 ms | 21× | JPEG decode 77 % |
| GPU FP32 + parallel decode (OpenCV, 8 threads) | 59.2 | 16.9 ms | 46× | preprocessing 42 % |
| **GPU fully optimized** (batched nvJPEG → custom kernel → FP16 torch.compile) | **269** | **3.72 ms** | **207×** | inference 60 % |

The CPU and OpenCV paths predicted exactly the standard GPU path's grades (CPU 16 of 16, OpenCV 96 of 96). The optimized path differed on 3 of 96 photographs (largest probability difference 0.28): nvJPEG's pixels and FP16 rounding tip borderline images at this resolution.

The earlier 512 px model (v1) needed a quarter of the arithmetic per image: with torch.compile it took 0.79 ms at batch 1 (now 1.50 ms) and 16.3 ms at batch 32 (now 80.9 ms), and the optimized path graded 602 photographs/s end to end (now 269; run `20261012-042623`).

What the optimizations teach, in measured numbers:

- **CUDA Graphs matter most at batch size 1.** One forward pass launches about 370 small CUDA kernels; at 512 px the GPU waited on those launches, so FP16 alone did nothing (3.51 vs 3.18 ms), while CUDA Graphs cut it to 0.85 ms. At 1024 px there is enough arithmetic for FP16 to help a little even at batch 1 (3.70 vs 4.27 ms), and graphs still halve the time (1.92 ms). From batch 4 up, FP16's tensor cores make it 2.2–2.5× faster than FP32.
- **torch.compile** fuses element-wise operations — 369 → 201 kernels per forward pass — and is faster than CUDA Graphs alone at every batch size (9–22 %). The price is 10–23 s of compilation per batch size and more GPU memory for its graph pools (7.2 GB vs 3.8 GB at batch 32). Predictions match FP32 on all 103 test images.
- **Decoding is the next bottleneck for a single image.** From a 12 MP JPEG to a 1024 px GPU tensor: Pillow + CPU reference 234 ms, OpenCV 135 ms, Pillow + custom kernel 71 ms (69 ms of it is the CPU decode; the kernel itself takes 0.24 ms), **nvJPEG + custom kernel 5.2 ms (45×)**. End to end per image (file → prediction), the optimized path took 2.8 ms for a 1600 px sample vs 323 ms on the CPU (116×), and 7.1 ms vs 514 ms for a 12 MP photograph (72×).
- **At scale, every stage counts.** The standard GPU path spends 77 % of its time decoding on one CPU thread (Amdahl's law). Eight OpenCV decode threads give a 2.2× gain, and then CPU contention slows GPU preprocessing. Moving decoding to the GPU removes the CPU from the loop; with the larger 1024 px network, inference is again the biggest share of the optimized path, so the model-side optimizations matter as much as the data path. nvJPEG is also much faster in batches: 1.36 ms per photograph for a batch of 16, against 4.9 ms one at a time.
- **nvJPEG is not bit-identical to Pillow:** the model input differs by up to 0.04, which changes 3 of the 103 test-set grades at 1024 px (none with the 512 px model).

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health`, `/api/status` | Liveness; model, hardware, kernel, dataset, evaluation and latest-benchmark status |
| GET | `/api/samples`, `/api/samples/{id}/image` | Bundled held-out sample images with dataset labels |
| GET | `/api/library`, `/api/library/{id}/image` · `/thumbnail` | Not used by the interface (the Analyze page is upload only): every IDRiD photo with its grade, `set` (`test` / `train`; training ids start with `train_`, since both folders reuse file names) and `used_in_training` (412 of 413: IDRiD_118 is a copy of test photo IDRiD_064 and was left out); full-resolution JPEG; 320 px square thumbnail around the retina (cached on disk) |
| POST | `/api/images` | Upload + validation (multipart `file`) → `image_id`, checks |
| POST | `/api/images/{id}/preprocess` · `/classify` · `/gradcam` · `/device-comparison` | Analysis steps (`{"device": "cpu"\|"cuda"\|"auto"}`; Grad-CAM takes `target_class`) |
| GET/POST | `/api/benchmarks/options` · `/api/benchmarks/runs` | Available configurations; start a run |
| GET/POST | `/api/benchmarks/runs/{id}` · `/latest` · `/{id}/cancel` | Poll, latest completed, cancel |
| GET | `/api/evaluation` | Saved test-set evaluation |
| GET | `/api/kernel-source` | The actual preprocessing source code shown in the GPU Lab |
| GET | `/api/showcase` | Live Grad-CAM of a bundled sample for the overview hero |

Errors always use `{"error": {"code", "message", "detail"}}`. Uploads above 20 MB are rejected with 413 before the body is parsed (including chunked requests), so oversized requests never reach the temp directory. TypeScript types for every response are in `frontend/src/api/types.ts`; interactive docs are at `/docs`.

## Tests

```bash
# Backend — 30 tests: API contract, validation failures, oversized uploads, CPU/CUDA analysis,
# Grad-CAM, the photo library API, benchmark runs / conflicts / cancel / out-of-memory steps, torch.compile + preprocessing + end-to-end throughput
# benchmarks, the copy-free decode helper, no training on copies of test images, metrics and bootstrap CIs, kernel vs reference
cd backend && python -m pytest -q

# Frontend — types, production build, then every browser suite against a running app
cd frontend
npm run typecheck && npm run build
npm run e2e                                   # against the dev server (http://127.0.0.1:5173)
BASE_URL=http://127.0.0.1:8000 npm run e2e    # against the production build served by FastAPI
```

The browser suites (`frontend/e2e/`) use `playwright-core` with the system Chrome (`CHROME_PATH` to override): `analyze.mjs` (upload only, no photo folder: upload → validation → run, with the button locked meanwhile; then the technical view via the page's own switch; desktop and mobile), `interactions.mjs` (file picker, rejected files, lost-image recovery, keyboard zoom/pan, mobile drawer, page titles), `gpulab.mjs` (simple speed test, then the technical charts), `keyboard.mjs` (tab order, arrow keys, a focused Run button stays clear of the sticky stage tracker, Enter runs the analysis) and `overflow.mjs` (every page at 390 and 768 px, in both views). `showcase.mjs` walks the showcase from CPU vs GPU through all five optimizations at batch 32, checking that every step is measurably faster than the last (it adds runs to the history), and `docs-shots.mjs` refreshes the README screenshots.

## Accessibility

Keyboard-operable everywhere (skip link, focus-visible rings, radio groups and tabs with arrow keys, an accessible comparison slider), polite live-region announcements for asynchronous steps, a table view for every chart, status always shown as icon + label, chart colours validated for colour-vision deficiency and contrast, glossary tooltips for technical terms, and `prefers-reduced-motion` support.

## Notes on the suggested reference repositories

The reference projects were used as guidance rather than cloned: IDRiD (CC BY 4.0) is the dataset the app shows and tests on. APTOS 2019, whose Kaggle competition rules forbid redistributing the images, and DDR (CC BY-NC-SA 4.0) are used only for training, and none of their images ships with or is served by the app; Grad-CAM is implemented directly with autograd hooks instead of adding the `grad-cam` package; the CUDA extension follows the official PyTorch C++/CUDA extension pattern (`torch.utils.cpp_extension.load`); the interface is built directly with Tailwind rather than from a dashboard template.

## Limitations

Trained mostly on other collections (DDR from China, APTOS 2019 from India): only 412 of its 14,093 training photos come from IDRiD, the source of the test photos; no external validation, wide uncertainty on rare grades (5 mild-NPDR test images), coarse 32 × 32 Grad-CAM, a heuristic (not a classifier) for "is this a fundus photo", and benchmark numbers that describe only the machine they were measured on.

## Licences

- **IDRiD** images and grades: CC BY 4.0. The bundled sample images are IDRiD test images.
- **DDR** images and grades: [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Because the current model was trained on DDR, treat **the trained weights** (`data/checkpoints/retinavision_effnet_b0.pt`) as CC BY-NC-SA 4.0 too: non-commercial use only, with attribution, and models derived from them shared under the same licence. The earlier IDRiD-only checkpoints (`retinavision_effnet_b0_v1.pt`, `_v2.pt`) do not use DDR.
- **APTOS 2019** images and grades: [Kaggle competition rules](https://www.kaggle.com/competitions/aptos2019-blindness-detection/rules), non-commercial research and education only, no redistribution. The v4 weights were trained on them, which is one more reason they are non-commercial. The images are used only on this server and never served.

## Citation

Porwal P., Pachade S., Kamble R., Kokare M., Deshmukh G., Sahasrabuddhe V., Meriaudeau F. *Indian Diabetic Retinopathy Image Dataset (IDRiD).* IEEE Dataport, 2018. doi:10.21227/H25W98

Li T., Gao Y., Wang K., Guo S., Liu H., Kang H. *Diagnostic Assessment of Deep Learning Algorithms for Diabetic Retinopathy Screening.* Information Sciences 501 (2019) 511–522. (DDR dataset)

Asia Pacific Tele-Ophthalmology Society (APTOS). *APTOS 2019 Blindness Detection.* Kaggle, 2019. https://www.kaggle.com/competitions/aptos2019-blindness-detection

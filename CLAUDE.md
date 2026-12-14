# RetinaVisionAI — notes for Claude

Diabetic-retinopathy grading (EfficientNet-B0, 1024 px input) with a CPU/GPU performance lab.
FastAPI backend in `backend/`, React 19 + Vite + Tailwind 4 frontend in `frontend/`. Start both with `./dev.sh`
(API on :8000, UI on :5173). The README documents the model, data and benchmark methodology.

## Commands

- Backend tests (real model and GPU): `cd backend && python3 -m pytest tests -q`
- Frontend: `cd frontend && npm run typecheck && npm run build`
- Browser tests (app must be running): `cd frontend && npm run e2e`, single suite `node e2e/showcase.mjs <outdir>` (real runs).
  Keep the default `TMPDIR` (Chrome fails with the long scratchpad path). Check `/api/status` → `active_benchmark`
  first: a desktop browser on this machine can start a benchmark mid-run and make other suites fail.

## Machine constraints

- Root disk is nearly full: datasets, checkpoints, caches and backups live under `/data/ubuntu/retinavision`
  (the repo's `data` symlink). Inductor, Triton and the CUDA extension build caches are already pointed there.
- The workspace is **not a Git repository**. Before and after each phase of work, keep a tar snapshot of the touched
  files in `/data/ubuntu/retinavision/backups/<task>/` instead of commits. Never delete earlier snapshots.
- The GPU (NVIDIA L40S, 46 GB) is shared with other users' processes; timings can be noisy.

## Theme lock (do not change)

The visual theme is fixed. Never edit `frontend/src/index.css`, Tailwind configuration, fonts or anything in
`frontend/src/components/ui/`. Never introduce new hex/rgb/hsl/oklch colour values, fonts or global styles.
Light theme only (`color-scheme: light`); there is no dark mode.

- Tokens (`@theme` in `src/index.css`): fonts `--font-sans` (Inter Variable), `--font-display` (Plus Jakarta Sans
  Variable), `--font-mono` (JetBrains Mono Variable); colours `--color-brand`, `--color-brand-deep`,
  `--color-brand-bright`, `--color-lavender`, `--color-canvas`, `--color-ink`, `--color-muted`, `--color-line`,
  `--color-line-strong`, `--color-success|warning|danger` (+ `-soft`), chart `--color-cpu`, `--color-gpu-fp32`,
  `--color-gpu-fp16`, `--color-gpu-graphs`, `--color-series-orange`, `--color-series-aqua`; shadows `--shadow-card`,
  `--shadow-float`; animations `--animate-pulse-soft`, `--animate-scan-sweep`, `--animate-indeterminate`.
  Utilities: `card`, `eyebrow`, `tabular`, `dotted-bg`, `checker-bg`, and the `.range` slider class.
- Chart colours come only from `src/lib/colors.ts` (`CONFIG_COLORS`: distinct palette hues per GPU mode — FP32 blue, TF32
  aqua, FP16 violet, Graphs orange, fusion light violet, stacked deep violet; FP16 `_fold` variants aqua, `_groups`
  orange, `_groups` with CUDA graphs deep violet; FP32 variants blue — with a grey CPU baseline,
  `SERIES`, `CHART`, `sequentialViolet()` + `textOn()` for heatmaps). New series reuse values already in that file or
  in the token list.
- Shared components: `Button`, `Segmented`, `Card`/`CardHeader`, `ChartCard`, `ChartTooltipBox`/`LegendItem`,
  `DataTable`, `Badge`, `StatusIndicator`, `StatTile`, `EmptyState`/`ErrorState`, `ScanSweep`, `Spinner`, `Term`,
  `TechnicalExplanation`, `Tabs`, `DetailsSwitch`. Build new UI from these and from existing class patterns.
- Motion: framer-motion (global `MotionConfig reducedMotion="user"`) and the existing keyframe tokens. Every animation
  needs a `motion-reduce` / `useReducedMotion` alternative. Charts: Recharts. No new npm or pip dependencies without
  asking. Shared pieces live in `src/components/motion/` (`Reveal`/`Stagger`, `Tilt`, `Magnetic`, `AnimatedNumber`,
  `DrawCheck`, `FlowDots`, `WordReveal`, `Burst`, `Sheen`, `Float`, `Lens`, `useTypewriter`). Decorative loops go
  through `useAmbientMotion()` / `useAmbientLoop(ref)`: on screen only, never with reduced motion, and paused while
  `/api/status` reports an active benchmark (the desktop browser shares the measured CPU). Write infinite loops as
  `transform` / `opacity` keyframes (compositor), not `x`/`scale`/`left`. `Stagger` drives its items with `animate`
  (not `whileInView`), so items that mount late still appear.

## Benchmark principles (GPU Lab, `backend/app/benchmark.py`)

Every number shown comes from a backend measurement; nothing is estimated, simulated or filled in.

- **One batch size per run from the UI.** The user picks a batch size (1, 2, 4 … 128; the API also accepts 256 and 512), runs it and sees that batch's
  results; picking another batch shows its own results (measured earlier in the session or after running it). The API
  still accepts a list.
- **The lab is always visible** on the GPU Lab page (first section, no Technical-details gate); the quick speed test
  (ladder / photo sizes) follows it. The lab opens with a guided showcase (`lab/OptimizationShowcase.tsx`, batch 32 by
  default): CPU and basic GPU lanes, then an enhanced lane whose five optimizations (1 16-bit numbers, 2 merged steps,
  3 folded layers, 4 cache-sized groups, 5 recorded replay) are selected, then measured with Run (one real run each),
  using the same session runs. In that order each step was measurably faster than the one before at batch 4 and above
  (each removes the bottleneck the previous one exposed); at batch 1–2 some steps cannot help, and the UI shows "≈".
  Its motion pieces live in `lab/ShowcaseMotion.tsx` (image-card deck from `run.inputs.model_image_ids` thumbnails,
  batch tiles, per-optimization explainer, gain burst); each has a still reduced-motion version.
  The lab neither lists nor follows speed-test runs.
- **Modes** (`MODEL_CONFIGS`): presets `cpu_fp32` (baseline), `cuda_fp32` (strict IEEE FP32, the naive GPU path),
  `cuda_tf32` (TF32 math switched on for that step only), `cuda_fp16` (`model.half()`), `cuda_graphs_fp16` (CUDA graph
  captured per batch, replay timed), `cuda_fusion_fp16` (`torch.compile` mode `default`: fusion, no graphs),
  `cuda_compile_fp16` = stacked (`reduce-overhead`: FP16 + fusion + CUDA graphs at every batch size — never a silent
  fallback; out of memory is reported as skipped). The GPU Lab page offers only these presets (no optimization
  switches); the API can also run `cuda_{graphs,fusion,stacked}_{fp32,tf32}` (`preset: False`), each compared with its eager precision.
  FP32 and TF32 compile separate model copies (`Engine.compiled_fp32`) so graphs recorded under one math mode are never
  replayed under the other. Every FP32 / FP16 GPU mode also has `_fold`, `_groups` and `_fold_groups` variants (the
  showcase's folded layers and cache-sized groups), each compared with the same mode without them. **Folded layers:**
  `model.fold_batchnorm` folds all 49 BatchNorms into the preceding convolutions in FP32 (then `.half()`); folded copies
  are cached and compiled separately (`Engine.compiled_mode`). **Cache-sized groups:** the batch runs as several forward
  passes inside one timed run; group size from forward hooks and the L2 size (96 MB on the L40S): without CUDA graphs
  the largest power of two whose biggest layer output fits (2 images in FP16), with CUDA graphs (one launch per group)
  whose biggest layer input + output fits (1 image). Results report `folded_bn` and `groups` (images per pass, passes,
  the measured sizes). Peak memory counts from after compilation (the compiler's scratch memory is excluded).
- **Images:** every run draws its own random images (seed in `run.inputs`, `image_seed` in the request reproduces a
  draw) from all 516 IDRiD images (train, val, test), never a fixed set: the model steps get as many distinct images as
  the run's largest batch (memory-mapped from `datasets/idrid/cache/{pool,test}_1024.pt`, else decoded once), the
  throughput / speed tests and the sweep get random original JPEGs, the preprocessing benchmark one random original.
  Every step of a run uses the same draw (like-for-like). The run records the image names; the showcase lanes show them.
- **Timing:** GPU with CUDA events around the forward pass on a device-resident input (synchronized before each run);
  CPU with `perf_counter`. Decoding, preprocessing and host→device copy are excluded from both; the copy is measured
  separately (`h2d_ms`). Graph capture and compilation are reported separately (`setup_ms`), never inside latency.
  Median is the primary statistic; min, max, std, MAD, mean and p95 are kept. The GPU Lab times each GPU mode 10 times
  (`GPU_LAB_ITERATIONS`, a measured noise floor; `cpu_iterations` 1 for the CPU baseline). CPU timed runs are capped by a time
  budget and the completed count is recorded.
- **Noise rule:** robust σ = 1.4826 × MAD; floor = max(robust σ, 1 % of median, 1 µs) with ≥ 5 timed runs, otherwise
  an assumed 10 % of median ("too few runs"). Two medians differ meaningfully only if the gap exceeds both
  2 × the larger floor and 3 % of the faster median. Otherwise show "within noise" — no %, no ×, no winner.
  Speedups are null when a denominator is missing or below 1 µs.
- **Validation:** every reduced-precision or optimized GPU mode is compared with strict GPU FP32 on the same batch:
  max |Δ probability| (tolerance 0.02, flagged — not failed — when exceeded), max |Δ logit|, relative logit error and
  argmax agreement. Numerical error is never presented as classification accuracy.
- **Out of memory:** a CUDA OOM marks that step `skipped` with `skip_reason: "oom"` (and `out_of_memory: true`), frees
  memory and the run continues. CPU steps are checked first against available host RAM (per-image peak measured once)
  and skipped with `skip_reason: "host_memory"` — a host OOM would kill the server.
- **CPU threads:** `torch.set_num_threads` (and `cv2.setNumThreads`) on the single compute thread for that step, always
  restored. Inter-op threads cannot change after start-up and are shown read-only.
- **Threads per block** applies only to the custom `resize_normalize_kernel` (`backend/cuda_ext`). `0` keeps the
  original 16 × 16 launch; other values launch 32 × (n / 32). Outputs must be bit-identical for every block size — the
  sweep checks this. The GPU Lab page no longer offers it (the threads-per-block card was removed); `kernel_block` and
  `kernel_sweep` remain API-only, and Measured performance still shows sweeps found in a viewed run. The network's
  PyTorch/cuDNN kernels choose their own launch shapes; never imply otherwise.
- **Telemetry:** NVML (`pynvml`, optional) sampled only during GPU steps; utilization is device-wide (includes other
  processes) and other processes on the GPU are reported. Missing telemetry is shown as unavailable, never as zero.
- **Partial results** reach the UI by polling `GET /api/benchmarks/runs/{id}`; there is no SSE/WebSocket.
- **No experiment form or Select Best in the UI** (the showcase replaced them; `selectBest()` remains in
  `lib/benchmarkAnalysis.ts`). The showcase compares only runs started in the current browser tab, using the noise rule.
- **Running state:** an illustrative animation (labelled as such) — never a progress bar, percentage, step checklist or
  ticking counter. It adapts to the mode the backend reports as running and ends on the real terminal status.

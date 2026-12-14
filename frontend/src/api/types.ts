// Typed contract for the RetinaVisionAI FastAPI service (backend/app/main.py).
// Every value rendered by the UI comes from these responses — nothing is simulated.

export type DeviceKind = 'cpu' | 'cuda'
export type DeviceRequest = DeviceKind | 'auto'
export type Precision = 'fp32' | 'fp16'

export interface ApiErrorBody {
  error: { code: string; message: string; detail?: unknown }
}

// ------------------------------------------------------------------ status
export interface HealthResponse {
  status: 'ok'
  version: string
  time: string
}

export type ModelState = 'not_loaded' | 'loading' | 'warming_up' | 'ready' | 'unavailable' | 'failed'

/** Data the network was trained on before IDRiD fine-tuning; its licence applies to the model weights. */
export interface PretrainingInfo {
  checkpoint: string
  dataset: string | null
  license: string | null
  citation: string | null
  images: number | null
  input_size: number | null
}

/** A training image left out because its JPEG is byte-identical to a test image. */
export interface ExcludedImage {
  file: string
  label: number
  duplicate_of: string
  test_label: number
}

export interface TrainingSource {
  name: string
  images: number
  license: string
}

export interface ModelInfo {
  state: ModelState
  detail: string
  name: string
  version: string | null
  arch: string
  input_size: number
  class_names: string[]
  checkpoint: string | null
  trained_at: string | null
  loaded_at: string | null
  num_parameters: number | null
  best_epoch: number | null
  pretraining?: PretrainingInfo | null
  /** IDRiD training photos the model learned from (the photo folder tags these). */
  train_images?: number | null
  excluded_from_training?: ExcludedImage[] | null
  /** Set when the model was trained on several collections in one run (IDRiD, DDR, APTOS 2019). */
  training_sources?: TrainingSource[] | null
  train_images_total?: number | null
  crossval?: {
    folds: number
    n: number
    accuracy: number
    quadratic_weighted_kappa: number
    macro_f1: number
    balanced_accuracy: number
  } | null
  validation: {
    accuracy: number | null
    quadratic_weighted_kappa: number | null
    macro_f1: number | null
    n: number | null
  } | null
}

export interface CpuInfo {
  available: true
  name: string
  architecture: string
  logical_cores: number | null
  torch_threads: number
}

export interface CudaUnavailable {
  available: false
  reason: string
}

export interface CudaAvailable {
  available: true
  name: string
  compute_capability: string
  multiprocessors: number
  total_memory_mb: number
  used_memory_mb: number
  driver_version: string | null
  cuda_runtime: string | null
  cudnn_version: number | null
  fp16_supported: boolean
  tensor_cores: boolean
  bf16_supported: boolean
  cuda_graphs_supported: boolean
  device_count: number
}

export type CudaInfo = CudaUnavailable | CudaAvailable

export type KernelState = 'unavailable' | 'not_built' | 'building' | 'ready' | 'failed'

export interface KernelStatus {
  state: KernelState
  detail: string
  build_seconds: number | null
  arch: string | null
}

export interface SplitCounts {
  count: number
  class_counts: number[]
}

export interface DatasetStatus {
  available: boolean
  detail?: string
  name?: string
  license?: string
  source?: string
  splits?: Record<'train' | 'val' | 'test', SplitCounts>
}

export interface EvaluationSummary {
  available: boolean
  generated_at?: string
  split?: string
  n?: number
  accuracy?: number
  quadratic_weighted_kappa?: number
  macro_f1?: number
  balanced_accuracy?: number
}

export interface BestSpeedup {
  speedup: number
  config: string
  batch_size: number
  cpu_ms: number
  gpu_ms: number
}

export interface LatestBenchmarkSummary {
  id: string
  finished_at: string | null
  result_count: number
  best_speedup: BestSpeedup | null
}

export interface SoftwareInfo {
  python: string
  torch: string
  torchvision: string
  cuda_runtime: string | null
  platform: string
}

export interface SystemStatus {
  api_version: string
  uptime_seconds: number
  model: ModelInfo
  hardware: { cpu: CpuInfo; cuda: CudaInfo }
  software: SoftwareInfo
  precision_policy: string
  custom_kernel: KernelStatus
  dataset: DatasetStatus
  checkpoint: { available: boolean; file: string; size_mb: number | null }
  evaluation: EvaluationSummary
  latest_benchmark: LatestBenchmarkSummary | null
  /** CPU vs basic GPU vs enhanced GPU, from the newest end-to-end throughput test. */
  speed_test?: SpeedTestSummary | null
  active_benchmark: string | null
}

export type SpeedTierId = 'cpu' | 'basic' | 'enhanced'

export interface SpeedTierResult {
  id: SpeedTierId
  path: PipelinePathId
  images_per_second: number
  ms_per_image: number
  speedup_vs_cpu: number | null
  agreement_vs_reference: number
  compared_images: number
}

export interface SpeedTestSummary {
  run_id: string
  finished_at: string | null
  images: number
  tiers: SpeedTierResult[]
}

// ------------------------------------------------------------------ samples
export interface Sample {
  id: string
  file: string
  title: string
  ground_truth: number
  ground_truth_name: string
  width: number
  height: number
  original_width: number
  original_height: number
  note: string
  url: string
  /** Photo-folder photos: IDRiD test or training folder, and whether the AI learned from this photo. */
  set?: 'test' | 'train'
  used_in_training?: boolean
}

export interface SamplesResponse {
  license: string | null
  citation: string | null
  source: string | null
  samples: Sample[]
}

/** A held-out IDRiD test photograph (full resolution) that can be analyzed like a sample. */
export interface LibraryPhoto extends Sample {
  set: 'test' | 'train'
  used_in_training: boolean
  thumbnail_url: string
}

export type LibraryResponse =
  | { available: false; reason: string; photos: [] }
  | { available: true; license: string; citation: string; source: string; photos: LibraryPhoto[] }

export type Showcase =
  | { available: false; reason: string }
  | {
      available: true
      sample: Sample
      prediction: { predicted_class: number; predicted_name: string; confidence: number }
      model: { name: string; version: string | null; arch: string | null; trained_at: string | null }
      device: DeviceKind
      images: { model_input: string; heatmap_rgba: string }
      generated_at: string
    }

// ------------------------------------------------------------------ images
export type CheckStatus = 'passed' | 'warning' | 'failed'

export interface ValidationCheck {
  id: string
  label: string
  status: CheckStatus
  detail: string
}

export interface UploadResponse {
  image_id: string
  filename: string
  width: number
  height: number
  format: string
  mode: string | null
  size_bytes: number
  sha256: string
  decode_ms: number
  checks: ValidationCheck[]
  warnings: string[]
}

export type PreprocessImplementation = 'cpu_reference' | 'pytorch_cuda' | 'custom_cuda'

export interface PreprocessStep {
  id: string
  label: string
  description: string
  ms: number
}

export interface ChannelStats {
  mean: number[]
  std: number[]
  min: number[]
  max: number[]
}

export interface PreprocessResponse {
  image_id: string
  device: DeviceKind
  device_name: string | null
  implementation: PreprocessImplementation
  implementation_label: string
  steps: PreprocessStep[]
  transfer_ms: number
  compute_ms: number
  original_size: [number, number]
  fov_box: [number, number, number, number]
  fov_found: boolean
  square_region: { x: number; y: number; side: number }
  scale_factor: number
  tensor: { shape: number[]; dtype: string; device: string; stats: ChannelStats }
  resized_stats: ChannelStats
  normalization: { mean: number[]; std: number[] }
  images: { model_input: string; normalized_preview: string }
}

export interface ClassProbability {
  class_index: number
  class_name: string
  description: string
  probability: number
}

export interface ClassificationResponse {
  image_id: string
  predicted_class: number
  predicted_name: string
  confidence: number
  probabilities: ClassProbability[]
  model: { name: string; version: string | null; arch: string | null; trained_at: string | null }
  device: DeviceKind
  device_name: string | null
  precision: Precision
  timing: {
    inference_ms: number
    preprocess_ms: number
    transfer_ms: number
    preprocess_performed_in_request: boolean
    preprocessing_implementation: PreprocessImplementation
  }
  created_at: string
}

export interface GradCamResponse {
  image_id: string
  method: string
  target_class: number
  target_name: string
  target_probability: number
  predicted_class: number
  predicted_name: string
  layer: string
  cam_resolution: [number, number]
  cam_grid: number[][]
  flat: boolean
  peak: { x: number; y: number }
  area_above_half: number
  input_size: number
  device: DeviceKind
  timing_ms: number
  colormap: { name: string; stops: string[] }
  images: { model_input: string; heatmap: string; heatmap_rgba: string; overlay: string }
}

export interface DeviceComparisonRow {
  id: 'cpu_fp32' | 'cuda_fp32' | 'cuda_fp16' | 'cuda_optimized'
  label: string
  device: DeviceKind
  device_name: string | null
  precision: Precision
  batch_size: number
  /** JPEG/PNG decoding; absent in results produced before decoding was measured. */
  decode_ms?: number
  decoder?: string
  transfer_ms: number
  preprocess_ms: number
  inference_ms: number
  total_ms: number
  total_ms_min: number
  total_ms_max: number
  runs: number
  warmup_runs: number
  preprocessing_implementation: PreprocessImplementation
  predicted_class: number
  predicted_name: string
  max_abs_prob_diff_vs_cpu: number
  speedup_vs_cpu_total: number | null
  speedup_vs_cpu_inference: number | null
}

export interface DeviceComparisonResponse {
  image_id: string
  cuda_available: boolean
  results: DeviceComparisonRow[]
  notes: string[]
  created_at: string
}

// --------------------------------------------------------------- benchmarks
/** FP32 / FP16 GPU modes that also come with folded BatchNorm and/or cache-sized groups (suffix _fold, _groups). */
export type VariantBaseId =
  | 'cuda_fp32'
  | 'cuda_graphs_fp32'
  | 'cuda_fusion_fp32'
  | 'cuda_stacked_fp32'
  | 'cuda_fp16'
  | 'cuda_graphs_fp16'
  | 'cuda_fusion_fp16'
  | 'cuda_compile_fp16'
export type VariantConfigId = `${VariantBaseId}_fold` | `${VariantBaseId}_groups` | `${VariantBaseId}_fold_groups`

/** Execution modes of the GPU Lab (cuda_compile_fp16 is the stacked mode: FP16 + fusion + CUDA Graphs). */
export type ModelConfigId = BaseModelConfigId | VariantConfigId
export type BaseModelConfigId =
  | 'cpu_fp32'
  | 'cuda_fp32'
  | 'cuda_tf32'
  | 'cuda_fp16'
  | 'cuda_graphs_fp16'
  | 'cuda_fusion_fp16'
  | 'cuda_compile_fp16'
  // Combinations built with the optimization switches (FP32 / TF32 with CUDA Graphs, fusion or both)
  | 'cuda_graphs_fp32'
  | 'cuda_fusion_fp32'
  | 'cuda_stacked_fp32'
  | 'cuda_graphs_tf32'
  | 'cuda_fusion_tf32'
  | 'cuda_stacked_tf32'
export type BenchmarkConfigId = ModelConfigId | 'preprocessing' | 'pipeline' | 'kernel_sweep' | 'kernel_block' | 'ladder' | 'sizes'
export type BenchPrecision = Precision | 'tf32'

export interface BenchmarkConfigOption {
  id: BenchmarkConfigId
  label: string
  kind: 'model' | 'preprocessing' | 'pipeline' | 'kernel_sweep' | 'kernel_block'
  device: DeviceKind
  precision: BenchPrecision
  /** The mode a speedup is measured against (each optimization against the step below it). */
  reference?: ModelConfigId | null
  /** Shown as a mode button (presets) or built with the optimization switches. */
  preset?: boolean
  graphs?: boolean
  compile?: 'default' | 'reduce-overhead' | null
  description: string
  available: boolean
  reason: string | null
}

export interface NoiseRule {
  min_runs: number
  assumed_rel: number
  rel_floor: number
  timer_resolution_ms: number
  gap_factor: number
  min_rel_gap: number
  text: string
}

export interface TelemetryStatus {
  available: boolean
  reason: string | null
  source: string
  note: string
}

export interface BenchmarkOptions {
  configs: BenchmarkConfigOption[]
  batch_sizes: number[]
  /** Batch sizes the experiment form offers (the default is defaults.batch_sizes[0]). */
  experiment_batch_sizes: number[]
  defaults: {
    configs: BenchmarkConfigId[]
    batch_sizes: number[]
    iterations: number
    /** The CPU baseline's timed runs (GPU modes use `iterations`). */
    cpu_iterations?: number
    warmup: number
    cpu_threads?: number
    threads_per_block?: number
    channels_last?: boolean
    cudnn_benchmark?: boolean
  }
  limits: {
    iterations: [number, number]
    warmup: [number, number]
    cpu_threads?: [number, number]
    threads_per_block?: { presets: number[]; min: number; max: number; multiple_of: number }
  }
  cpu?: { name: string; logical_cores: number; default_threads: number; interop_threads: number; interop_note: string }
  kernel?: { state: KernelState; name: string; default_block: number[]; block_rule: string; max_threads_per_block: number | null }
  telemetry?: TelemetryStatus
  noise_rule?: NoiseRule
  validation?: { reference: string; metric: string; tolerance: number; note: string }
  timing_policy?: string[]
  cpu_policy: string
}

export interface BenchmarkRequest {
  configs: BenchmarkConfigId[]
  batch_sizes: number[]
  iterations: number
  warmup: number
  cpu_threads?: number | null
  threads_per_block?: number | null
  channels_last?: boolean
  cudnn_benchmark?: boolean
  /** Timed runs for CPU steps (default: the same as iterations). */
  cpu_iterations?: number | null
  /** Seed of the run's random image draw (default: a fresh random seed per run). */
  image_seed?: number | null
}

export type StepStatus = 'waiting' | 'running' | 'completed' | 'failed' | 'skipped'

export interface BenchmarkStep {
  id: string
  config: BenchmarkConfigId
  label: string
  batch_size: number | null
  status: StepStatus
  error?: string
  /** The configuration did not fit in GPU memory at this batch size. */
  out_of_memory?: boolean
  /** Why a GPU Lab step produced no measurement. */
  skip_reason?: SkipReason
  threads_per_block?: number
  /** Speed-test ladder rung or photo size of this step. */
  rung?: LadderRungId
  size?: number
}

export type SkipReason = 'oom' | 'host_memory' | 'unsupported' | 'cancelled'

export interface LatencyStats {
  median: number
  mean: number
  min: number
  max: number
  p95: number
  std: number
  /** Median absolute deviation (absent in runs recorded before the noise rule). */
  mad?: number
}

export interface NoiseInfo {
  samples: number
  enough_samples: boolean
  robust_sd_ms: number | null
  floor_ms: number
  basis: 'measured' | 'assumed'
}

export interface Comparison {
  baseline: ModelConfigId
  baseline_ms: number
  speedup: number | null
  meaningful: boolean
  verdict: 'faster' | 'slower' | 'within_noise' | 'invalid'
  gap_ms?: number
  threshold_ms?: number
  reason?: string
  /** CPU latency ÷ (GPU latency + host-to-device copy of the batch). */
  speedup_including_transfer?: number
}

export interface TelemetrySummary {
  available: boolean
  reason?: string | null
  samples?: number
  window_ms?: number | null
  gpu_util_pct?: { mean: number | null; max: number | null }
  mem_util_pct?: { mean: number | null; max: number | null }
  mem_used_mb?: { max: number | null }
  mem_total_mb?: number | null
  temperature_c?: { max: number | null }
  power_w?: { mean: number | null; max: number | null }
  sm_clock_mhz?: { mean: number | null; min: number | null }
  mem_clock_mhz?: { mean: number | null }
  other_processes?: { pid: number; used_mb: number | null }[]
  note?: string
}

export interface TelemetrySample {
  t: number
  step: string
  gpu_util_pct: number | null
  mem_util_pct: number | null
  mem_used_mb: number | null
  mem_total_mb: number | null
  temperature_c: number | null
  power_w: number | null
  sm_clock_mhz: number | null
  mem_clock_mhz: number | null
}

export interface OutputCheck {
  reference: string
  max_abs_prob_diff: number
  argmax_agreement: number
  max_abs_logit_diff?: number
  max_rel_logit_diff?: number | null
  tolerance?: number
  tolerance_metric?: string
  within_tolerance?: boolean
}

export interface ModelBenchmarkResult {
  config: ModelConfigId
  label: string
  device: DeviceKind
  device_name: string
  precision: BenchPrecision
  cuda_graphs: boolean
  batch_size: number
  input_shape: number[]
  input_source: string
  iterations: number
  warmup: number
  latency_ms: LatencyStats
  per_image_ms: number
  throughput_ips: number
  peak_memory_mb: number | null
  activation_memory_mb: number | null
  output_check: OutputCheck | null
  measured_at: string
  timing_scope: string
  torch_compile?: boolean
  /** Seconds spent compiling this batch size in this run; null when it was already compiled. */
  compile_seconds?: number | null
  compile_mode?: 'default' | 'reduce-overhead' | null
  // Recorded since the benchmark engine v2 (absent in older runs):
  status?: 'completed'
  noise?: NoiseInfo
  timing?: {
    method: 'cuda_events' | 'perf_counter'
    scope: string
    timed_runs_requested: number
    timed_runs: number
    warmup_runs: number
    warmup_note: string | null
    stopped_by_cpu_budget: boolean
  }
  optimizations?: {
    precision: BenchPrecision
    tf32: boolean
    channels_last: boolean | null
    cudnn_benchmark: boolean | null
    cuda_graphs: boolean
    torch_compile: 'default' | 'reduce-overhead' | null
  }
  setup_ms?: { graph_capture: number | null; compile: number | null }
  /** Folded-layers modes: how many BatchNorm layers were folded into their convolutions. */
  folded_bn?: { batchnorm_layers: number } | null
  /** Cache-sized-groups modes: images per forward pass and how the group size was chosen. */
  groups?: {
    images_per_pass: number
    passes: number
    size: number
    size_with_graphs: number
    l2_cache_mb: number | null
    largest_output_mb: number
    largest_working_set_mb: number
    rule: string
  } | null
  cpu_threads?: number | null
  host_memory?: { estimated_gb: number; available_gb: number } | null
  h2d_ms?: number | null
  h2d_bytes?: number | null
  telemetry?: TelemetrySummary | null
  comparisons?: { vs_cpu: Comparison | null; vs_gpu_fp32: Comparison | null; vs_reference: Comparison | null } | null
}

export interface KernelSweepCell {
  batch_size: number
  threads_per_block: number
  status: 'completed' | 'skipped' | 'failed'
  skip_reason?: SkipReason | null
  error?: string | null
  block?: number[]
  latency_ms?: LatencyStats
  noise?: NoiseInfo
  per_image_us?: number
  images_per_second?: number | null
  iterations?: number
  identical_to_default?: boolean
  max_abs_diff_vs_default?: number
  distinct_images?: number
  telemetry?: TelemetrySummary | null
  measured_at?: string
}

export interface KernelSweep {
  kernel: string
  applies_to: string
  presets: number[]
  default_block: number[]
  block_rule: string
  max_threads_per_block: number | null
  output_size: number
  output_dtype: string
  timing: string
  cells: KernelSweepCell[]
}

export type PreprocessMethodId = 'cpu_reference' | 'cpu_opencv' | 'pytorch_cuda' | 'custom_cuda' | 'nvjpeg_custom'

export interface PreprocessMethodResult {
  id: PreprocessMethodId
  label: string
  device: DeviceKind
  description: string
  /** Absent in runs recorded before decoding was part of the benchmark. */
  decode_ms?: number | null
  decoder?: string
  compute_ms: number
  transfer_ms: number
  transfer_note: string
  iterations: number
  steps: string[]
  total_ms: number
  output_shape: number[]
  output_dtype: string
  max_abs_error: number
  mean_abs_error: number
  speedup_vs_reference_compute: number | null
  speedup_vs_reference_total?: number | null
}

export interface PreprocessingBenchmark {
  image: { file: string; width: number; height: number; megapixels: number; license: string | null }
  output_size: number
  fov: { threshold: number; row_min: number; col_min: number }
  kernel: { state: KernelState; arch: string | null; build_seconds: number | null }
  methods: PreprocessMethodResult[]
  reference: string
  measured_at: string
  notes: string[]
}

export type PipelinePathId = 'cpu_fp32' | 'cuda_fp32' | 'cuda_fp32_threads' | 'cuda_optimized'
export type PipelineStage = 'decode' | 'transfer' | 'preprocess' | 'inference'

export interface PipelinePathResult {
  id: PipelinePathId
  label: string
  description: string
  decoder: string
  preprocessing: string
  inference: string
  images: number
  passes: number
  seconds_median: number
  images_per_second: number
  ms_per_image: number
  /** From a separate pass with a GPU synchronization after every stage. */
  stage_ms_per_image: Record<PipelineStage, number>
  stage_total_ms_per_image: number
  compared_images: number
  agreement_vs_reference: number
  max_abs_prob_diff_vs_reference: number
  speedup_vs_cpu: number | null
}

/** End-to-end throughput: JPEG bytes in memory → predicted grades, in batches. */
export interface PipelineBenchmark {
  batch_size: number
  input: { source: string | null; images: number; distinct_images: number; median_megapixels: number; median_file_mb: number }
  decode_threads: number
  cpu_threads: number
  reference: PipelinePathId
  compile_seconds: number | null
  paths: PipelinePathResult[]
  measured_at: string
  notes: string[]
}

// ------------------------------------------------------------- speed test
export type LadderRungId = 'cpu' | 'basic' | 'gpu_decode' | 'kernel' | 'fp16' | 'compile'

interface SpeedTiming {
  photos: number
  passes: number
  seconds_median: number
  ms_per_image: number
  images_per_second: number
  /** torch.compile time before timing (not counted). */
  compile_seconds: number | null
  speedup_vs_cpu: number | null
}

/** One cumulative rung: everything above it plus one more speed-up. */
export interface LadderStep extends SpeedTiming {
  id: LadderRungId
  label: string
  detail: string
  speedup_vs_previous: number | null
  /** Grades compared with the basic GPU (strict FP32) on the photos both graded. */
  compared_images?: number
  agreement_vs_reference?: number
}

interface SpeedMeta {
  batch_size: number
  image_size: number
  source: string
  median_megapixels: number
  gpu_photos: number
  cpu_photos: number
  passes: number
}

export interface SpeedLadder extends SpeedMeta {
  steps: LadderStep[]
}

export interface SizePoint {
  size: number
  megapixels: number
  tiers: Record<SpeedTierId, SpeedTiming>
}

export interface SpeedSizes extends SpeedMeta {
  points: SizePoint[]
}

export type RunStatus = 'queued' | 'running' | 'completed' | 'failed' | 'cancelled' | 'interrupted'

export interface BenchmarkRun {
  id: string
  status: RunStatus
  created_at: string
  started_at: string | null
  finished_at: string | null
  request: BenchmarkRequest
  steps: BenchmarkStep[]
  /** The run's random image draw (absent in runs recorded before every run drew its own images). */
  inputs?: {
    seed: number
    pool: string | null
    pool_size: number | null
    /** Distinct images of the model steps, e.g. "IDRiD_042 (test)". */
    model_images: string[] | null
    /** Image-library ids of the same images (thumbnails at /api/library/{id}/thumbnail); null for bundled samples. */
    model_image_ids?: (string | null)[] | null
    /** Original JPEGs of the throughput test, the speed test and the threads-per-block sweep. */
    jpeg_images: string[] | null
    jpeg_image_ids?: (string | null)[] | null
    preprocessing_image: string | null
  } | null
  progress: { completed: number; total: number }
  current_step: string | null
  results: ModelBenchmarkResult[]
  preprocessing: PreprocessingBenchmark | null
  /** Absent in runs recorded before the throughput test existed. */
  pipeline?: PipelineBenchmark | null
  ladder?: SpeedLadder | null
  sizes?: SpeedSizes | null
  graph_kernel_count: { kernels_per_forward: number; batch_size: number; precision: string; source: string } | null
  fusion_kernel_count?: { eager: number; compiled: number; batch_size: number; precision: string; source: string } | null
  kernel_sweep?: KernelSweep | null
  /** Newest NVML sample while a GPU step runs (null otherwise). */
  telemetry_live?: TelemetrySample | null
  environment: {
    cpu: CpuInfo & { interop_threads?: number }
    cuda: CudaInfo
    software: SoftwareInfo
    precision_policy: string
    timing_policy?: string[]
    noise_rule?: string
    validation?: { reference: string; metric: string; tolerance: number; note: string }
    telemetry?: TelemetryStatus
    model: { name: string | null; version: string | null; input_size: number }
  }
  error: string | null
}

export interface BenchmarkRunSummary {
  id: string
  status: RunStatus
  created_at: string
  finished_at: string | null
  configs: BenchmarkConfigId[]
  batch_sizes: number[]
  result_count: number
  has_preprocessing: boolean
  has_pipeline?: boolean
  /** The simple speed test (ladder and/or photo sizes). */
  has_speed?: boolean
  has_kernel_sweep?: boolean
}

// --------------------------------------------------------------- evaluation
export interface PerClassMetrics {
  class_index: number
  class_name: string
  precision: number
  recall: number
  f1: number
  support: number
  predicted: number
}

export interface ConfidenceIntervals {
  level: number
  resamples: number
  seed: number
  method: string
  intervals: Record<
    'accuracy' | 'balanced_accuracy' | 'macro_f1' | 'quadratic_weighted_kappa' | 'referable_sensitivity' | 'referable_specificity',
    [number, number]
  >
}

export interface MetricsSummary {
  ci95?: ConfidenceIntervals
  n: number
  accuracy: number
  balanced_accuracy: number
  macro_f1: number
  quadratic_weighted_kappa: number
  confusion_matrix: number[][]
  per_class: PerClassMetrics[]
  referable_dr: {
    definition: string
    sensitivity: number
    specificity: number
    positives: number
    negatives: number
  }
}

/** Per-epoch training log. Validation fields exist only for models selected on a validation split (v1). */
export interface HistoryRow {
  epoch: number
  train_loss: number
  val_loss?: number
  val_accuracy?: number
  val_qwk?: number
  val_macro_f1?: number
  lr: number
}

export interface CrossValCurvePoint {
  epoch: number
  val_loss: number
  val_accuracy: number
  val_qwk: number
  val_macro_f1: number
}

/** Out-of-fold estimate from the k-fold cross-validation that chose the training recipe (v2 models). */
export interface CrossValSummary {
  name: string
  folds: number
  n: number
  accuracy: number
  balanced_accuracy: number
  macro_f1: number
  quadratic_weighted_kappa: number
  referable_dr: { sensitivity: number; specificity: number; positives: number; negatives: number }
  per_class_recall: number[]
  fold_accuracy_mean: number
  fold_accuracy_std: number
  curve: CrossValCurvePoint[]
}

export interface PrecisionMetrics {
  accuracy: number
  balanced_accuracy: number
  macro_f1: number
  quadratic_weighted_kappa: number
}

export interface EvaluationReport {
  status: string
  generated_at: string
  evaluation_seconds: number
  evaluated_split: string
  class_names: string[]
  test: MetricsSummary
  validation: MetricsSummary | null
  crossval?: CrossValSummary | null
  precision_comparison: {
    fp32: PrecisionMetrics
    fp16: PrecisionMetrics
    prediction_agreement: number
    max_abs_prob_diff: number
    mean_abs_prob_diff: number
    n: number
    fp16_compiled?: PrecisionMetrics
    compiled_prediction_agreement?: number
    compiled_max_abs_prob_diff?: number
  } | null
  decoder_comparison?: {
    decoder: string
    reference_decoder: string
    metrics: PrecisionMetrics
    reference_metrics: PrecisionMetrics
    prediction_agreement: number
    max_abs_prob_diff: number
    mean_abs_prob_diff: number
    n: number
  } | null
  predictions: { file: string; label: number; predicted: number; confidence: number }[]
  dataset: {
    name: string
    source: string
    license: string
    citation: string
    split_method: string
    splits: Record<'train' | 'val' | 'test', SplitCounts>
  }
  model: {
    name: string | null
    version: string | null
    arch: string | null
    num_parameters: number
    input_size: number | null
    trained_at: string | null
    training_seconds: number | null
    best_epoch: number | null
    selection_metric: string | null
    train_config: Record<string, string | number> | null
    pretraining?: PretrainingInfo | null
    train_images?: number | null
    excluded_from_training?: ExcludedImage[] | null
    checkpoint: string
  }
  training_history: HistoryRow[]
  environment: {
    device: string
    gpu: string | null
    cpu: string
    preprocessing_implementation: string
    precision_policy: string
    python: string
    torch: string
    torchvision: string
    cuda_runtime: string | null
    platform: string
  }
}

export interface KernelSourceFile {
  id: 'cuda_kernel' | 'cuda_bindings' | 'reference'
  name: string
  language: string
  content: string
}

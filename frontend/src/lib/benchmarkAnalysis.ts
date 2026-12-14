import type {
  BaseModelConfigId,
  BenchmarkRun,
  BenchmarkStep,
  Comparison,
  KernelSweepCell,
  ModelBenchmarkResult,
  ModelConfigId,
  NoiseRule,
} from '../api/types'
import { CONFIG_ORDER, CONFIG_SHORT } from './colors'

// The backend's noise rule (backend/app/benchmark.py, CLAUDE.md). options().noise_rule overrides these when present.
export const DEFAULT_NOISE_RULE: NoiseRule = {
  min_runs: 5,
  assumed_rel: 0.1,
  rel_floor: 0.01,
  timer_resolution_ms: 0.001,
  gap_factor: 2,
  min_rel_gap: 0.03,
  text: '',
}

export const isModelConfig = (id: string): id is ModelConfigId => (CONFIG_ORDER as string[]).includes(id)

/** The mode each one is compared with (backend MODEL_CONFIGS[...].reference): each optimization against the step below it. */
const BASE_REFERENCE: Record<BaseModelConfigId, ModelConfigId | null> = {
  cpu_fp32: null,
  cuda_fp32: 'cpu_fp32',
  cuda_tf32: 'cuda_fp32',
  cuda_fp16: 'cuda_fp32',
  cuda_graphs_fp16: 'cuda_fp16',
  cuda_fusion_fp16: 'cuda_fp16',
  cuda_compile_fp16: 'cuda_fp16',
  cuda_graphs_fp32: 'cuda_fp32',
  cuda_fusion_fp32: 'cuda_fp32',
  cuda_stacked_fp32: 'cuda_fp32',
  cuda_graphs_tf32: 'cuda_tf32',
  cuda_fusion_tf32: 'cuda_tf32',
  cuda_stacked_tf32: 'cuda_tf32',
}

const VARIANT_SUFFIX = /(_fold)?(_groups)?$/
/** The mode without its folded-layers / cache-sized-groups suffix (itself for the other modes). */
export const baseMode = (id: ModelConfigId): BaseModelConfigId => id.replace(VARIANT_SUFFIX, '') as BaseModelConfigId

// Folded / grouped variants are compared with the same mode without them.
export const REFERENCE = Object.fromEntries(
  CONFIG_ORDER.map((c) => [c, c in BASE_REFERENCE ? BASE_REFERENCE[c as BaseModelConfigId] : baseMode(c)]),
) as Record<ModelConfigId, ModelConfigId | null>

export type MathMode = 'fp32' | 'tf32' | 'fp16'

/**
 * The mode a set of optimization switches describes (every combination exists on the server; folded layers and
 * cache-sized groups only with FP32 or FP16 maths).
 */
export function modeFor(math: MathMode, graphs: boolean, fusion: boolean, fold = false, groups = false): ModelConfigId {
  const base: BaseModelConfigId =
    !graphs && !fusion
      ? `cuda_${math}`
      : graphs && !fusion
        ? `cuda_graphs_${math}`
        : !graphs && fusion
          ? `cuda_fusion_${math}`
          : math === 'fp16'
            ? 'cuda_compile_fp16'
            : `cuda_stacked_${math}`
  return `${base}${fold ? '_fold' : ''}${groups ? '_groups' : ''}` as ModelConfigId
}

/** The switches that describe a mode (inverse of modeFor). */
export function switchesFor(id: ModelConfigId): { math: MathMode; graphs: boolean; fusion: boolean; fold: boolean; groups: boolean } | null {
  if (id === 'cpu_fp32') return null
  const base = baseMode(id)
  const math: MathMode = base.endsWith('tf32') ? 'tf32' : base.endsWith('fp16') ? 'fp16' : 'fp32'
  const stacked = base === 'cuda_compile_fp16' || base.startsWith('cuda_stacked')
  return {
    math,
    graphs: stacked || base.startsWith('cuda_graphs'),
    fusion: stacked || base.startsWith('cuda_fusion'),
    fold: /_fold(_groups)?$/.test(id),
    groups: id.endsWith('_groups'),
  }
}

/** Display name of a mode; older runs of the stacked mode above batch 128 ran without CUDA graphs. */
export function modeLabel(r: Pick<ModelBenchmarkResult, 'config' | 'compile_mode'>): string {
  if (r.config === 'cuda_compile_fp16' && r.compile_mode === 'default') return 'FP16 + Compile (no graphs)'
  return CONFIG_SHORT[r.config]
}

/** Noise floor of a result; older results without one fall back to their spread, or the assumed share. */
export function noiseFloor(r: ModelBenchmarkResult | KernelSweepCell, rule: NoiseRule = DEFAULT_NOISE_RULE): number {
  const median = r.latency_ms?.median ?? 0
  if (r.noise) return r.noise.floor_ms
  const runs = 'iterations' in r ? (r.iterations ?? 0) : 0
  if (runs >= rule.min_runs && r.latency_ms) return Math.max(r.latency_ms.std, rule.rel_floor * median, rule.timer_resolution_ms)
  return rule.assumed_rel * median
}

export function noiseBasis(r: ModelBenchmarkResult): 'measured' | 'assumed' | 'older run' {
  if (r.noise) return r.noise.basis
  return (r.iterations ?? 0) >= DEFAULT_NOISE_RULE.min_runs ? 'older run' : 'assumed'
}

/** Speedup of `result` over `base` with the noise rule (same formula as the backend's compare()). */
export function compareResults(
  base: ModelBenchmarkResult | undefined,
  result: ModelBenchmarkResult,
  rule: NoiseRule = DEFAULT_NOISE_RULE,
): Comparison | null {
  if (!base || base === result) return null
  const b = base.latency_ms.median
  const m = result.latency_ms.median
  const out = { baseline: base.config, baseline_ms: b }
  if (!(b >= rule.timer_resolution_ms) || !(m >= rule.timer_resolution_ms)) {
    return { ...out, speedup: null, meaningful: false, verdict: 'invalid', reason: 'A median is missing or below the timer resolution.' }
  }
  const gap = Math.abs(b - m)
  const threshold = Math.max(rule.gap_factor * Math.max(noiseFloor(base, rule), noiseFloor(result, rule)), rule.min_rel_gap * Math.min(b, m))
  const meaningful = gap > threshold
  return {
    ...out,
    speedup: b / m,
    meaningful,
    verdict: meaningful ? (m < b ? 'faster' : 'slower') : 'within_noise',
    gap_ms: gap,
    threshold_ms: threshold,
  }
}

// ------------------------------------------------------------------ pools
export interface PoolResult {
  result: ModelBenchmarkResult
  run: BenchmarkRun
}

export interface PoolOutcome {
  step: BenchmarkStep
  run: BenchmarkRun
}

const key = (config: string, batch: number) => `${config}@${batch}`

/** Settings that make two measurements of the same mode different configurations. */
export function settingsKey(r: ModelBenchmarkResult): string {
  const o = r.optimizations
  return [r.config, `cl=${o?.channels_last ?? '-'}`, `cudnn=${o?.cudnn_benchmark ?? '-'}`, `threads=${r.cpu_threads ?? '-'}`].join('|')
}

export function settingsText(r: ModelBenchmarkResult): string {
  const o = r.optimizations
  const parts: string[] = []
  if (r.device === 'cpu') parts.push(r.cpu_threads ? `${r.cpu_threads} CPU threads` : 'default CPU threads')
  if (o?.channels_last) parts.push('channels-last')
  if (o && o.cudnn_benchmark === false) parts.push('cuDNN autotune off')
  return parts.join(' · ') || (r.device === 'cpu' ? '' : 'defaults')
}

/**
 * The newest measurement of every (mode, batch) across the runs (oldest first), plus, where nothing was measured,
 * the newest step outcome (skipped / failed) with its reason. Real measurements are never hidden by a later skip.
 */
export function mergePool(runs: BenchmarkRun[]) {
  const results = new Map<string, PoolResult>()
  const outcomes = new Map<string, PoolOutcome>()
  for (const run of runs) {
    for (const result of run.results) results.set(key(result.config, result.batch_size), { result, run })
    for (const step of run.steps) {
      if (!isModelConfig(step.config) || step.batch_size == null) continue
      if (step.status === 'skipped' || step.status === 'failed' || step.status === 'running' || step.status === 'waiting') {
        outcomes.set(key(step.config, step.batch_size), { step, run })
      }
    }
  }
  return {
    result: (config: ModelConfigId, batch: number) => results.get(key(config, batch)),
    outcome: (config: ModelConfigId, batch: number) => (results.has(key(config, batch)) ? undefined : outcomes.get(key(config, batch))),
    results: [...results.values()],
    batches: [...new Set([...results.values()].map((p) => p.result.batch_size).concat(
      [...outcomes.values()].map((o) => o.step.batch_size as number),
    ))].sort((a, b) => a - b),
    configs: CONFIG_ORDER.filter((c) => [...results.values()].some((p) => p.result.config === c) || [...outcomes.values()].some((o) => o.step.config === c)),
  }
}
export type Pool = ReturnType<typeof mergePool>

/**
 * One run-shaped view of several runs, so the existing result components (memory, output checks, preprocessing,
 * end-to-end throughput, Inside the GPU) can show the session as a whole.
 */
export function mergedRun(runs: BenchmarkRun[]): BenchmarkRun | null {
  if (!runs.length) return null
  const latest = runs[runs.length - 1]
  const pool = mergePool(runs)
  // Newest step per (mode, batch), except that a measured result keeps the step it came from.
  const steps = new Map<string, BenchmarkStep>()
  for (const run of runs) for (const s of run.steps) if (isModelConfig(s.config) && s.batch_size != null) steps.set(key(s.config, s.batch_size), s)
  for (const p of pool.results) {
    const s = p.run.steps.find((x) => x.config === p.result.config && x.batch_size === p.result.batch_size)
    if (s) steps.set(key(s.config, p.result.batch_size), s)
  }
  const lastWith = <K extends keyof BenchmarkRun>(field: K) => [...runs].reverse().find((r) => r[field])?.[field] ?? null
  return {
    ...latest,
    results: pool.results.map((p) => p.result),
    steps: [...steps.values()],
    preprocessing: lastWith('preprocessing') as BenchmarkRun['preprocessing'],
    pipeline: lastWith('pipeline') as BenchmarkRun['pipeline'],
    graph_kernel_count: lastWith('graph_kernel_count') as BenchmarkRun['graph_kernel_count'],
    fusion_kernel_count: lastWith('fusion_kernel_count') as BenchmarkRun['fusion_kernel_count'],
  }
}

/** Sweep cells of every run (newest wins per batch × block size). */
export function sweepCells(runs: BenchmarkRun[]): KernelSweepCell[] {
  const cells = new Map<string, KernelSweepCell>()
  for (const run of runs) for (const c of run.kernel_sweep?.cells ?? []) cells.set(`${c.batch_size}:${c.threads_per_block}`, c)
  return [...cells.values()]
}

// ------------------------------------------------------------- select best
export interface BestChoice {
  state: 'none' | 'winner' | 'tie'
  batch: number
  message: string
  pick?: PoolResult
  tiedWith?: PoolResult[]
  runnerUp?: { entry: PoolResult; comparison: Comparison | null }
  candidates: number
}

// Simpler first: eager before recorded graphs before compiled modes (no compile time, less memory).
const BASE_COMPLEXITY: Record<BaseModelConfigId, number> = {
  cpu_fp32: 0,
  cuda_fp32: 1,
  cuda_tf32: 2,
  cuda_fp16: 3,
  cuda_graphs_fp32: 4,
  cuda_graphs_tf32: 4,
  cuda_graphs_fp16: 4,
  cuda_fusion_fp32: 5,
  cuda_fusion_tf32: 5,
  cuda_fusion_fp16: 5,
  cuda_stacked_fp32: 6,
  cuda_stacked_tf32: 6,
  cuda_compile_fp16: 6,
}
// Folded layers and cache-sized groups each add one step of complexity to their base mode.
const complexity = (id: ModelConfigId): number => {
  const sw = switchesFor(id)
  return BASE_COMPLEXITY[baseMode(id)] + (sw?.fold ? 1 : 0) + (sw?.groups ? 1 : 0)
}

/**
 * The fastest configuration measured at `batch` in this session's runs, with the noise rule applied. Only completed
 * measurements of the same model and hardware count; the newest measurement of each configuration is used.
 */
export function selectBest(sessionRuns: BenchmarkRun[], batch: number, rule: NoiseRule = DEFAULT_NOISE_RULE): BestChoice {
  const workload = sessionRuns[sessionRuns.length - 1]?.environment
  const latest = new Map<string, PoolResult>()
  for (const run of sessionRuns) {
    const env = run.environment
    if (!workload || env.model.version !== workload.model.version || env.model.input_size !== workload.model.input_size) continue
    if (env.cuda.available && workload.cuda.available && env.cuda.name !== workload.cuda.name) continue
    for (const result of run.results) if (result.batch_size === batch) latest.set(settingsKey(result), { result, run })
  }
  const entries = [...latest.values()].sort((a, b) => a.result.latency_ms.median - b.result.latency_ms.median)
  if (!entries.length) {
    return {
      state: 'none',
      batch,
      candidates: 0,
      message: `Nothing has been measured at batch ${batch} in this session yet. Run a benchmark at batch ${batch} first.`,
    }
  }
  const fastest = entries[0]
  const tied = entries.filter((e) => e === fastest || compareResults(fastest.result, e.result, rule)?.verdict === 'within_noise')
  const pick = [...tied].sort((a, b) => complexity(a.result.config) - complexity(b.result.config))[0]
  const others = tied.filter((e) => e !== pick)
  const runnerUp = entries.find((e) => !tied.includes(e))
  const base = {
    batch,
    candidates: entries.length,
    pick,
    runnerUp: runnerUp ? { entry: runnerUp, comparison: compareResults(runnerUp.result, pick.result, rule) } : undefined,
  }
  if (others.length) {
    return {
      ...base,
      state: 'tie',
      tiedWith: others,
      message: `${modeLabel(pick.result)} is within measurement noise of ${others.map((o) => modeLabel(o.result)).join(', ')}; the simplest of them is applied.`,
    }
  }
  return {
    ...base,
    state: 'winner',
    message:
      entries.length === 1
        ? `${modeLabel(pick.result)} is the only configuration measured at batch ${batch} in this session.`
        : `${modeLabel(pick.result)} is the fastest configuration measured at batch ${batch}, beyond measurement noise.`,
  }
}

// ----------------------------------------------------------------- export
export interface ExportRow {
  run_id: string
  measured_at: string | null
  mode: string
  mode_label: string
  batch_size: number
  status: string
  reason: string
  settings: string
  timing_method: string
  timed_runs: number | null
  warmup_runs: number | null
  median_ms: number | null
  min_ms: number | null
  max_ms: number | null
  std_ms: number | null
  mad_ms: number | null
  noise_floor_ms: number | null
  noise_basis: string
  throughput_ips: number | null
  speedup_vs_reference: number | null
  reference_mode: string
  reference_verdict: string
  speedup_vs_cpu: number | null
  speedup_vs_cpu_incl_transfer: number | null
  h2d_ms: number | null
  graph_capture_ms: number | null
  compile_ms: number | null
  max_abs_prob_diff: number | null
  max_abs_logit_diff: number | null
  tolerance: number | null
  within_tolerance: string
  argmax_agreement: number | null
  peak_memory_mb: number | null
  gpu_util_mean_pct: number | null
  power_mean_w: number | null
  temperature_max_c: number | null
  other_gpu_processes: number | null
}

/** Every measurement and every skipped / failed model step of the runs, exactly as the server reported them. */
export function exportRows(runs: BenchmarkRun[]): ExportRow[] {
  const rows: ExportRow[] = []
  for (const run of runs) {
    for (const r of run.results) {
      const ref = r.comparisons?.vs_reference
      const cpu = r.comparisons?.vs_cpu
      const t = r.telemetry
      rows.push({
        run_id: run.id,
        measured_at: r.measured_at,
        mode: r.config,
        mode_label: modeLabel(r),
        batch_size: r.batch_size,
        status: 'completed',
        reason: '',
        settings: settingsText(r),
        timing_method: r.timing?.method ?? 'perf_counter + synchronize (older run)',
        timed_runs: r.timing?.timed_runs ?? r.iterations,
        warmup_runs: r.timing?.warmup_runs ?? r.warmup,
        median_ms: r.latency_ms.median,
        min_ms: r.latency_ms.min,
        max_ms: r.latency_ms.max,
        std_ms: r.latency_ms.std,
        mad_ms: r.latency_ms.mad ?? null,
        noise_floor_ms: r.noise?.floor_ms ?? null,
        noise_basis: r.noise?.basis ?? 'not recorded',
        throughput_ips: r.throughput_ips,
        speedup_vs_reference: ref?.speedup ?? null,
        reference_mode: ref?.baseline ?? '',
        reference_verdict: ref?.verdict ?? '',
        speedup_vs_cpu: cpu?.speedup ?? null,
        speedup_vs_cpu_incl_transfer: cpu?.speedup_including_transfer ?? null,
        h2d_ms: r.h2d_ms ?? null,
        graph_capture_ms: r.setup_ms?.graph_capture ?? null,
        compile_ms: r.setup_ms?.compile ?? (r.compile_seconds != null ? r.compile_seconds * 1000 : null),
        max_abs_prob_diff: r.output_check?.max_abs_prob_diff ?? null,
        max_abs_logit_diff: r.output_check?.max_abs_logit_diff ?? null,
        tolerance: r.output_check?.tolerance ?? null,
        within_tolerance: r.output_check?.within_tolerance == null ? '' : String(r.output_check.within_tolerance),
        argmax_agreement: r.output_check?.argmax_agreement ?? null,
        peak_memory_mb: r.peak_memory_mb,
        gpu_util_mean_pct: t?.available ? (t.gpu_util_pct?.mean ?? null) : null,
        power_mean_w: t?.available ? (t.power_w?.mean ?? null) : null,
        temperature_max_c: t?.available ? (t.temperature_c?.max ?? null) : null,
        other_gpu_processes: t?.available ? (t.other_processes?.length ?? null) : null,
      })
    }
    for (const s of run.steps) {
      if (!isModelConfig(s.config) || s.batch_size == null || (s.status !== 'skipped' && s.status !== 'failed')) continue
      rows.push({
        run_id: run.id,
        measured_at: null,
        mode: s.config,
        mode_label: CONFIG_SHORT[s.config],
        batch_size: s.batch_size,
        status: s.skip_reason ? `skipped (${s.skip_reason})` : s.out_of_memory ? 'skipped (oom)' : s.status,
        reason: s.error ?? '',
        settings: '',
        timing_method: '',
        timed_runs: null,
        warmup_runs: null,
        median_ms: null,
        min_ms: null,
        max_ms: null,
        std_ms: null,
        mad_ms: null,
        noise_floor_ms: null,
        noise_basis: '',
        throughput_ips: null,
        speedup_vs_reference: null,
        reference_mode: '',
        reference_verdict: '',
        speedup_vs_cpu: null,
        speedup_vs_cpu_incl_transfer: null,
        h2d_ms: null,
        graph_capture_ms: null,
        compile_ms: null,
        max_abs_prob_diff: null,
        max_abs_logit_diff: null,
        tolerance: null,
        within_tolerance: '',
        argmax_agreement: null,
        peak_memory_mb: null,
        gpu_util_mean_pct: null,
        power_mean_w: null,
        temperature_max_c: null,
        other_gpu_processes: null,
      })
    }
  }
  return rows
}

export function toCsv(rows: ExportRow[], sweep: KernelSweepCell[]): string {
  const esc = (v: unknown) => {
    if (v == null) return ''
    const s = String(v)
    return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s
  }
  const lines: string[] = []
  if (rows.length) {
    const cols = Object.keys(rows[0]) as (keyof ExportRow)[]
    lines.push(cols.join(','), ...rows.map((r) => cols.map((c) => esc(r[c])).join(',')))
  }
  if (sweep.length) {
    if (lines.length) lines.push('')
    const cols = ['kernel_sweep_batch_size', 'threads_per_block', 'status', 'reason', 'median_ms', 'min_ms', 'max_ms', 'std_ms', 'per_image_us', 'images_per_second', 'identical_to_default']
    lines.push(cols.join(','))
    for (const c of sweep) {
      lines.push(
        [c.batch_size, c.threads_per_block, c.skip_reason ? `skipped (${c.skip_reason})` : c.status, c.error ?? '', c.latency_ms?.median, c.latency_ms?.min, c.latency_ms?.max, c.latency_ms?.std, c.per_image_us, c.images_per_second, c.identical_to_default]
          .map(esc)
          .join(','),
      )
    }
  }
  return lines.join('\n') + '\n'
}

export function download(filename: string, content: string, type: string): void {
  const url = URL.createObjectURL(new Blob([content], { type }))
  const a = document.createElement('a')
  a.href = url
  a.download = filename
  document.body.appendChild(a)
  a.click()
  a.remove()
  window.setTimeout(() => URL.revokeObjectURL(url), 1000)
}

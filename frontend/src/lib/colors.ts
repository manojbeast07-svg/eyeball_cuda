import type { BaseModelConfigId, ModelConfigId, PipelinePathId, PreprocessMethodId, VariantBaseId, VariantConfigId } from '../api/types'

const SERIES_ORANGE = '#eb6834' // = SERIES.orange / --color-series-orange
const SERIES_AQUA = '#1baf7a' // = SERIES.aqua / --color-series-aqua
const SERIES_BLUE = '#2a78d6' // = SERIES.blue

// Validated chart palette (see index.css header). Text never uses these colours.
// The GPU modes are told apart by distinct hues reused from the palette (no new values), with the CPU baseline in a
// neutral gray. Legend order FP32 → TF32 → FP16 → Graphs → fusion → stacked passes the categorical checks
// (validate_palette.js, adjacent pairs: ΔE ≥ 23 normal and colour-blind). Six identities cannot all be pairwise distinct
// for colour-blind readers, so the charts keep shape markers, legends, direct labels and a table view.
// Combinations built with the switches take the hue of their precision (FP32 blue, TF32 aqua); their marker shapes tell
// Graphs / fusion / stacked apart.
const BASE_COLORS: Record<BaseModelConfigId, string> = {
  cpu_fp32: '#8e869c',
  cuda_fp32: SERIES_BLUE,
  cuda_tf32: SERIES_AQUA,
  cuda_fp16: '#7c3aed',
  cuda_graphs_fp16: SERIES_ORANGE,
  cuda_fusion_fp16: '#a78bfa',
  cuda_compile_fp16: '#5b21b6', // stacked: the darkest, like the enhanced GPU elsewhere
  cuda_graphs_fp32: SERIES_BLUE,
  cuda_fusion_fp32: SERIES_BLUE,
  cuda_stacked_fp32: SERIES_BLUE,
  cuda_graphs_tf32: SERIES_AQUA,
  cuda_fusion_tf32: SERIES_AQUA,
  cuda_stacked_tf32: SERIES_AQUA,
}

const BASE_ORDER: BaseModelConfigId[] = [
  'cpu_fp32',
  'cuda_fp32',
  'cuda_tf32',
  'cuda_fp16',
  'cuda_graphs_fp16',
  'cuda_fusion_fp16',
  'cuda_compile_fp16',
  'cuda_graphs_fp32',
  'cuda_fusion_fp32',
  'cuda_stacked_fp32',
  'cuda_graphs_tf32',
  'cuda_fusion_tf32',
  'cuda_stacked_tf32',
]

const BASE_SHORT: Record<BaseModelConfigId, string> = {
  cpu_fp32: 'CPU FP32',
  cuda_fp32: 'GPU FP32',
  cuda_tf32: 'GPU TF32',
  cuda_fp16: 'GPU FP16',
  cuda_graphs_fp16: 'CUDA Graphs',
  cuda_fusion_fp16: 'Kernel fusion',
  cuda_compile_fp16: 'Stacked',
  cuda_graphs_fp32: 'FP32 + Graphs',
  cuda_fusion_fp32: 'FP32 + fusion',
  cuda_stacked_fp32: 'FP32 stacked',
  cuda_graphs_tf32: 'TF32 + Graphs',
  cuda_fusion_tf32: 'TF32 + fusion',
  cuda_stacked_tf32: 'TF32 stacked',
}

// Folded-layers / cache-sized-groups variants (suffix _fold, _groups) of the FP32 and FP16 modes. FP32 variants keep
// the FP32 blue like the other FP32 combinations; FP16 variants take the next showcase hues: folded aqua, groups orange,
// groups with CUDA graphs the deep stacked violet. In the showcase order (… fusion → folded → groups → replay) every
// new adjacent pair passes validate_palette.js; the journey also labels each column and has a table view.
const VARIANT_BASES: VariantBaseId[] = [
  'cuda_fp32',
  'cuda_graphs_fp32',
  'cuda_fusion_fp32',
  'cuda_stacked_fp32',
  'cuda_fp16',
  'cuda_graphs_fp16',
  'cuda_fusion_fp16',
  'cuda_compile_fp16',
]
const SUFFIXES = [
  { suffix: '_fold', fold: true, groups: false, short: ' + folded' },
  { suffix: '_groups', fold: false, groups: true, short: ' + groups' },
  { suffix: '_fold_groups', fold: true, groups: true, short: ' + folded + groups' },
] as const
const VARIANTS = VARIANT_BASES.flatMap((base) =>
  SUFFIXES.map((v) => {
    const id = `${base}${v.suffix}` as VariantConfigId
    const graphs = base.startsWith('cuda_graphs') || base === 'cuda_compile_fp16' || base.startsWith('cuda_stacked')
    const color = base.endsWith('fp32') ? SERIES_BLUE : v.groups ? (graphs ? '#5b21b6' : SERIES_ORANGE) : SERIES_AQUA
    return { base, id, color, short: BASE_SHORT[base] + v.short }
  }),
)

export const CONFIG_COLORS = {
  ...BASE_COLORS,
  ...Object.fromEntries(VARIANTS.map((v) => [v.id, v.color])),
} as Record<ModelConfigId, string>

// Each variant follows its base mode.
export const CONFIG_ORDER: ModelConfigId[] = BASE_ORDER.flatMap((c) => [c, ...VARIANTS.filter((v) => v.base === c).map((v) => v.id)])

export const CONFIG_SHORT = {
  ...BASE_SHORT,
  ...Object.fromEntries(VARIANTS.map((v) => [v.id, v.short])),
} as Record<ModelConfigId, string>

export const PREPROCESS_COLORS: Record<PreprocessMethodId, string> = {
  cpu_reference: '#8e869c',
  cpu_opencv: '#8e869c',
  pytorch_cuda: '#a78bfa',
  custom_cuda: '#5b21b6',
  nvjpeg_custom: '#3b0f80',
}

// End-to-end paths reuse the same ordinal ladder: gray CPU, then darker violet for each GPU optimization.
// CPU / standard GPU / enhanced GPU match the simple view's tiers (lib/tiers.ts); validated for CVD separation.
export const PIPELINE_COLORS: Record<PipelinePathId, string> = {
  cpu_fp32: '#8e869c',
  cuda_fp32: '#7c3aed',
  cuda_fp32_threads: '#a78bfa',
  cuda_optimized: '#3b0f80',
}

export const PIPELINE_SHORT: Record<PipelinePathId, string> = {
  cpu_fp32: 'CPU FP32',
  cuda_fp32: 'GPU, standard',
  cuda_fp32_threads: 'GPU + parallel decode',
  cuda_optimized: 'GPU, fully optimized',
}

// Stacked time segments, in pipeline order: decode → transfer → preprocess → inference
// (adjacent pairs validated for colour-vision deficiency; every chart also has a table view).
export const SERIES = {
  violet: '#6d28d9',
  orange: SERIES_ORANGE,
  aqua: SERIES_AQUA,
  blue: '#2a78d6',
  muted: '#d9cfea',
} as const

export const CHART = {
  grid: '#eee8f6',
  axis: '#d9cfea',
  tick: '#716782',
  ink: '#1f1635',
  surface: '#ffffff',
} as const

export const VIRIDIS = ['#440154', '#472d7b', '#3b528b', '#2c728e', '#21918c', '#28ae80', '#5ec962', '#addc30', '#fde725']

// Sequential violet ramp (light → dark) for magnitude encodings such as the confusion matrix.
const RAMP = ['#faf8ff', '#ede9fe', '#ddd6fe', '#c4b5fd', '#a78bfa', '#8b5cf6', '#7c3aed', '#6d28d9', '#5b21b6', '#4c1d95']

function hexToRgb(hex: string): [number, number, number] {
  const v = parseInt(hex.slice(1), 16)
  return [(v >> 16) & 255, (v >> 8) & 255, v & 255]
}

export function sequentialViolet(t: number): string {
  const x = Math.min(1, Math.max(0, t)) * (RAMP.length - 1)
  const i = Math.floor(x)
  const f = x - i
  const a = hexToRgb(RAMP[i])
  const b = hexToRgb(RAMP[Math.min(RAMP.length - 1, i + 1)])
  const mix = a.map((c, k) => Math.round(c + (b[k] - c) * f))
  return `rgb(${mix[0]}, ${mix[1]}, ${mix[2]})`
}

/** White or ink text depending on the fill's luminance. */
export function textOn(t: number): string {
  return t > 0.5 ? '#ffffff' : '#1f1635'
}

// Ordinal ramp for DR grades 0–4 (validated: monotone lightness, ΔL ≥ 0.06, light end 2.7:1).
export const GRADE_RAMP = ['#a78bfa', '#8b5cf6', '#7c3aed', '#5b21b6', '#3b0f80']

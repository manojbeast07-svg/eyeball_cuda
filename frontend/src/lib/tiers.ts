import type { DeviceComparisonRow, PipelinePathId, SpeedTierId } from '../api/types'
import { PIPELINE_COLORS } from './colors'

export interface Tier {
  id: SpeedTierId
  name: string
  /** What the hardware is, in everyday words. */
  device: string
  /** One sentence for a non-expert. */
  text: string
  color: string
}

/** The three ways the simple interface compares speed. */
export const TIERS: Record<SpeedTierId, Tier> = {
  cpu: {
    id: 'cpu',
    name: 'CPU',
    device: 'The computer’s main processor',
    text: 'The main chip does all the work on its own, a few steps at a time.',
    color: PIPELINE_COLORS.cpu_fp32,
  },
  basic: {
    id: 'basic',
    name: 'Basic GPU',
    device: 'A graphics card, standard settings',
    text: 'A graphics card runs the AI on thousands of small cores, but the main chip still has to open every image.',
    color: PIPELINE_COLORS.cuda_fp32,
  },
  enhanced: {
    id: 'enhanced',
    name: 'Enhanced GPU',
    device: 'The same graphics card, every speed-up on',
    text: 'The graphics card also opens the images itself, uses lighter maths and plans its work in advance.',
    color: PIPELINE_COLORS.cuda_optimized,
  },
}

export const TIER_ORDER: SpeedTierId[] = ['cpu', 'basic', 'enhanced']

/** Backend measurement paths behind each tier (per-image comparison and throughput test). */
export const TIER_OF_PATH: Partial<Record<DeviceComparisonRow['id'] | PipelinePathId, SpeedTierId>> = {
  cpu_fp32: 'cpu',
  cuda_fp32: 'basic',
  cuda_optimized: 'enhanced',
}

/** Seconds down to a tenth of a second, milliseconds below that. */
export function plainDuration(ms: number): string {
  if (ms >= 1000) return `${(ms / 1000).toFixed(ms >= 10000 ? 0 : 1)} seconds`
  if (ms >= 100) return `${(ms / 1000).toFixed(2)} seconds`
  return `${ms >= 10 ? ms.toFixed(0) : ms.toFixed(1)} ms`
}

/** "about 16,000" style counts for photos per minute. */
export function plainCount(n: number): string {
  if (n >= 10000) return `about ${(Math.round(n / 1000) * 1000).toLocaleString('en-US')}`
  if (n >= 1000) return `about ${(Math.round(n / 100) * 100).toLocaleString('en-US')}`
  if (n >= 100) return `about ${Math.round(n / 10) * 10}`
  return String(Math.round(n))
}

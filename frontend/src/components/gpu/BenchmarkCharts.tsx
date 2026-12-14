// Shared chart helpers for the GPU Lab (axis scale and latency unit).

export type Scale = 'linear' | 'log'
export type LatencyUnit = 'batch' | 'image'

// ---------------------------------------------------------------- helpers
function logDomain(values: number[]): { domain: [number, number]; ticks: number[] } {
  const positive = values.filter((v) => v > 0)
  // Pad below the smallest value so bars sitting exactly on a power of ten (e.g. the 1× baseline) keep a visible length.
  const lo = Math.floor(Math.log10(Math.min(...positive)) - 0.3)
  const hi = Math.ceil(Math.log10(Math.max(...positive)) + 0.05)
  const ticks: number[] = []
  for (let e = lo; e <= hi; e++) ticks.push(10 ** e)
  return { domain: [10 ** lo, 10 ** hi], ticks }
}

export function axisProps(values: number[], scale: Scale) {
  if (scale === 'log' && values.some((v) => v > 0)) {
    const { domain, ticks } = logDomain(values)
    return { scale: 'log' as const, domain, ticks, allowDataOverflow: true }
  }
  return { scale: 'linear' as const, domain: [0, 'auto'] as [number, 'auto'] }
}

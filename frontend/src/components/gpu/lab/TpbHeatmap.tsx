import { Grid3x3, Star } from 'lucide-react'
import { useState } from 'react'
import type { KernelSweep, KernelSweepCell, NoiseRule } from '../../../api/types'
import { sequentialViolet, textOn } from '../../../lib/colors'
import { formatMs, formatNumber } from '../../../lib/format'
import { ChartCard } from '../../ui/ChartCard'
import { cn } from '../../ui/cn'

const REASON: Record<string, string> = {
  unsupported: 'cannot launch',
  oom: 'out of memory',
  cancelled: 'cancelled',
}

function cellFloor(c: KernelSweepCell, rule: NoiseRule): number {
  const median = c.latency_ms?.median ?? 0
  return c.noise?.floor_ms ?? rule.assumed_rel * median
}

/** The fastest block size of a row, if it beats the next one beyond the noise floor. */
function rowWinner(cells: KernelSweepCell[], rule: NoiseRule): KernelSweepCell | null {
  const done = cells.filter((c) => c.status === 'completed' && c.latency_ms).sort((a, b) => a.latency_ms!.median - b.latency_ms!.median)
  if (done.length < 2) return null
  const [a, b] = done
  const gap = b.latency_ms!.median - a.latency_ms!.median
  const threshold = Math.max(rule.gap_factor * Math.max(cellFloor(a, rule), cellFloor(b, rule)), rule.min_rel_gap * a.latency_ms!.median)
  return gap > threshold ? a : null
}

function describe(c: KernelSweepCell | undefined, tpb: number, batch: number): string {
  if (!c) return `${tpb} threads per block at batch ${batch}: not measured`
  if (c.status !== 'completed') return `${tpb} threads per block at batch ${batch}: ${c.status}${c.skip_reason ? ` (${REASON[c.skip_reason] ?? c.skip_reason})` : ''} — ${c.error ?? ''}`
  return `${tpb} threads per block (block ${c.block?.join(' × ')}) at batch ${batch}: ${formatNumber(c.per_image_us, 1)} µs per image, ${formatNumber(c.images_per_second, 0)} images/s, median ${formatMs(c.latency_ms?.median)} for the batch (min ${formatMs(c.latency_ms?.min)}, max ${formatMs(c.latency_ms?.max)}) over ${c.iterations} timed runs · output ${c.identical_to_default ? 'identical to' : 'DIFFERENT from'} the default launch`
}

/** Batch size × threads per block for the custom resize/normalize kernel; colour = images per second within each row. */
export function TpbHeatmap({
  cells,
  meta,
  batch,
  rule,
  selectedTpb,
}: {
  cells: KernelSweepCell[]
  meta: KernelSweep | null
  batch: number
  rule: NoiseRule
  /** The block size set with the slider (its column is marked). */
  selectedTpb: number | null
}) {
  const presets = meta?.presets ?? [32, 64, 128, 256]
  const batches = [...new Set(cells.map((c) => c.batch_size))].sort((a, b) => a - b)
  const [focus, setFocus] = useState<{ batch: number; tpb: number } | null>(null)
  const find = (b: number, t: number) => cells.find((c) => c.batch_size === b && c.threads_per_block === t)
  const focused = focus ?? (batches.includes(batch) ? { batch, tpb: presets.find((t) => find(batch, t)?.status === 'completed') ?? presets[0] } : null)
  return (
    <ChartCard
      icon={Grid3x3}
      title="Threads per block · custom preprocessing kernel"
      description={`${meta?.kernel ?? 'resize_normalize_kernel'}: one launch per image, ${meta?.output_size ?? ''} px output. Darker = more images per second within a row.`}
      table={{
        caption: 'Custom kernel time per image by batch size and threads per block',
        columns: ['Batch', ...presets.map((t) => `${t} threads`)],
        rows: batches.map((b) => [
          String(b),
          ...presets.map((t) => {
            const c = find(b, t)
            if (!c) return '—'
            if (c.status !== 'completed') return `${c.status}${c.skip_reason ? ` (${REASON[c.skip_reason] ?? c.skip_reason})` : ''}`
            return `${formatNumber(c.per_image_us, 1)} µs/img`
          }),
        ]),
      }}
      footer={
        <>
          {meta?.applies_to} {meta?.timing}
          {meta?.max_threads_per_block != null && meta.max_threads_per_block < 1024 && ` Larger blocks cannot launch: the kernel's register use limits it to ${meta.max_threads_per_block} threads per block on this GPU.`}
        </>
      }
    >
      <div className="overflow-x-auto">
        <div className="grid min-w-[480px] gap-1" style={{ gridTemplateColumns: `4.5rem repeat(${presets.length}, minmax(0, 1fr))` }}>
          <span />
          {presets.map((t) => (
            <span key={t} className={cn('pb-1 text-center text-xs font-semibold', t === selectedTpb ? 'text-brand-deep' : 'text-muted')}>
              {t}
              {t === selectedTpb && <span className="block text-xs font-medium">your choice</span>}
            </span>
          ))}
          {batches.map((b) => {
            const row = presets.map((t) => find(b, t))
            const ips = row.map((c) => (c?.status === 'completed' ? (c.images_per_second ?? null) : null)).filter((v): v is number => v != null)
            const lo = Math.min(...ips)
            const hi = Math.max(...ips)
            const winner = rowWinner(row.filter((c): c is KernelSweepCell => Boolean(c)), rule)
            return [
              <span key={`h${b}`} className={cn('self-center text-[13px] font-semibold', b === batch ? 'text-brand-deep' : 'text-ink')}>
                batch {b}
              </span>,
              ...presets.map((t, i) => {
                const c = row[i]
                const ok = c?.status === 'completed' && c.images_per_second != null
                const v = ok ? (hi > lo ? (c!.images_per_second! - lo) / (hi - lo) : 0.5) : 0
                const shade = 0.2 + 0.75 * v
                return (
                  <button
                    key={`${b}-${t}`}
                    type="button"
                    onMouseEnter={() => setFocus({ batch: b, tpb: t })}
                    onFocus={() => setFocus({ batch: b, tpb: t })}
                    aria-label={describe(c, t, b)}
                    className={cn(
                      'flex h-12 flex-col items-center justify-center rounded-md text-xs leading-4 outline-offset-1',
                      !c && 'border border-line bg-canvas text-muted',
                      c && !ok && c.status === 'failed' && 'border border-danger/30 bg-danger-soft text-danger',
                      c && !ok && c.status !== 'failed' && 'border border-dashed border-warning/60 bg-warning-soft text-warning',
                      focused?.batch === b && focused.tpb === t && 'ring-2 ring-brand',
                    )}
                    style={ok ? { background: sequentialViolet(shade), color: textOn(shade) } : undefined}
                  >
                    {ok ? (
                      <>
                        <span className="tabular inline-flex items-center gap-0.5 font-semibold">
                          {winner === c && <Star className="size-3 fill-current" aria-hidden />}
                          {formatNumber(c!.per_image_us, 0)} µs
                        </span>
                        <span className="tabular opacity-80">{formatNumber(c!.images_per_second, 0)}/s</span>
                      </>
                    ) : c ? (
                      <span className="px-1 text-center font-semibold">{c.status === 'failed' ? 'failed' : (REASON[c.skip_reason ?? ''] ?? c.status)}</span>
                    ) : (
                      <span>—</span>
                    )}
                  </button>
                )
              }),
            ]
          })}
        </div>
      </div>
      <p className="mt-3 min-h-10 rounded-lg bg-canvas px-3 py-2 text-[13px] leading-5 text-muted" aria-live="polite">
        {focused ? describe(find(focused.batch, focused.tpb), focused.tpb, focused.batch) : 'Hover or focus a cell for its measurements.'}
      </p>
      <p className="mt-2 text-xs text-muted">★ = fastest block size in its row, beyond measurement noise. Text is µs per image and images per second.</p>
    </ChartCard>
  )
}

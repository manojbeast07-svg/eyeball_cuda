import { Star, Table2 } from 'lucide-react'
import type { ModelBenchmarkResult, ModelConfigId, NoiseRule, SkipReason } from '../../../api/types'
import { compareResults, REFERENCE, type Pool } from '../../../lib/benchmarkAnalysis'
import { CONFIG_COLORS, CONFIG_ORDER, CONFIG_SHORT } from '../../../lib/colors'
import { formatMs, formatSpeedup } from '../../../lib/format'
import { Card, CardHeader } from '../../ui/Card'
import { cn } from '../../ui/cn'

const SKIP_TEXT: Record<SkipReason, string> = {
  oom: 'out of GPU memory',
  host_memory: 'not enough RAM',
  unsupported: 'unsupported',
  cancelled: 'cancelled',
}

/** The fastest mode at a batch, but only if it beats the runner-up beyond the noise floor. */
export function columnWinner(pool: Pool, batch: number, rule: NoiseRule): { winner: ModelBenchmarkResult | null; tied: ModelBenchmarkResult[] } {
  const results = CONFIG_ORDER.map((c) => pool.result(c, batch)?.result)
    .filter((r): r is ModelBenchmarkResult => Boolean(r))
    .sort((a, b) => a.latency_ms.median - b.latency_ms.median)
  if (results.length < 2) return { winner: null, tied: [] }
  const [first, second] = results
  if (compareResults(second, first, rule)?.verdict === 'faster') return { winner: first, tied: [] }
  return { winner: null, tied: results.filter((r) => compareResults(first, r, rule)?.verdict === 'within_noise' || r === first) }
}

export function ResultsMatrix({
  pool,
  batch,
  modes,
  onSelectBatch,
  rule,
  scope,
}: {
  pool: Pool
  batch: number
  /** Modes the server offers (rows shown even before they are measured). */
  modes: ModelConfigId[]
  onSelectBatch: (batch: number) => void
  rule: NoiseRule
  scope: string
}) {
  const batches = [...new Set([...pool.batches, batch])].sort((a, b) => a - b)
  const rows = CONFIG_ORDER.filter((c) => modes.includes(c) || pool.configs.includes(c))
  const winners = new Map(batches.map((b) => [b, columnWinner(pool, b, rule)]))
  const selected = winners.get(batch)
  return (
    <Card className="p-5">
      <CardHeader
        icon={Table2}
        title="Results by mode and batch size"
        description={`Median latency per batch, measured in ${scope}. Pick a column to look at that batch size.`}
      />
      <div className="mt-4 overflow-x-auto rounded-xl border border-line">
        <table className="w-full min-w-[420px] border-collapse text-left text-sm">
          <caption className="sr-only">Median latency by execution mode and batch size, with the speedup over each mode&apos;s reference</caption>
          <thead>
            <tr className="bg-canvas">
              <th scope="col" className="border-b border-line px-3 py-2 text-[13px] font-semibold text-muted">
                Mode
              </th>
              {batches.map((b) => (
                <th key={b} scope="col" className={cn('border-b border-line px-1.5 py-1.5 text-right', b === batch && 'bg-lavender/60')}>
                  <button
                    type="button"
                    aria-pressed={b === batch}
                    onClick={() => onSelectBatch(b)}
                    className={cn(
                      'w-full rounded-lg px-1.5 py-1 text-right text-[13px] font-semibold transition-colors',
                      b === batch ? 'text-brand-deep' : 'text-muted hover:bg-lavender hover:text-ink',
                    )}
                  >
                    batch {b}
                  </button>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((config) => (
              <tr key={config} className="border-b border-line last:border-0">
                <th scope="row" className="whitespace-nowrap px-3 py-2 font-medium text-ink">
                  <span className="inline-flex items-center gap-2">
                    <span aria-hidden className="size-2.5 shrink-0 rounded-[3px]" style={{ background: CONFIG_COLORS[config] }} />
                    {CONFIG_SHORT[config]}
                  </span>
                </th>
                {batches.map((b) => {
                  const entry = pool.result(config, b)
                  const outcome = pool.outcome(config, b)
                  const win = winners.get(b)?.winner === entry?.result && Boolean(entry)
                  const r = entry?.result
                  const refId = REFERENCE[config]
                  const ref = r && refId ? compareResults(pool.result(refId, b)?.result, r, rule) : null
                  return (
                    <td
                      key={b}
                      className={cn('tabular whitespace-nowrap px-3 py-2 text-right align-top', b === batch && 'bg-lavender/30', win && 'font-semibold')}
                    >
                      {r ? (
                        <>
                          <span className="inline-flex items-center gap-1 text-ink">
                            {win && <Star className="size-3 fill-current text-brand" aria-label="Fastest at this batch, beyond noise" />}
                            {formatMs(r.latency_ms.median)}
                          </span>
                          <span className="block text-xs font-normal text-muted">
                            {ref?.verdict === 'within_noise'
                              ? `≈ ${CONFIG_SHORT[ref.baseline]}`
                              : ref?.speedup
                                ? `${formatSpeedup(ref.speedup)} vs ${CONFIG_SHORT[ref.baseline]}`
                                : r.config === 'cpu_fp32'
                                  ? 'baseline'
                                  : ''}
                          </span>
                        </>
                      ) : outcome && (outcome.step.status === 'skipped' || outcome.step.status === 'failed') ? (
                        <span className={cn('text-[13px]', outcome.step.status === 'failed' ? 'text-danger' : 'text-warning')} title={outcome.step.error}>
                          {outcome.step.status === 'failed'
                            ? 'failed'
                            : `skipped · ${SKIP_TEXT[outcome.step.skip_reason ?? (outcome.step.out_of_memory ? 'oom' : 'cancelled')]}`}
                        </span>
                      ) : (
                        <span className="text-muted" aria-label="not measured">
                          —
                        </span>
                      )}
                    </td>
                  )
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="mt-3 text-[13px] leading-5 text-muted">
        {selected?.winner ? (
          <>
            <Star className="mr-1 inline size-3 fill-current text-brand" aria-hidden />
            At batch {batch}, {CONFIG_SHORT[selected.winner.config]} is the fastest, beyond measurement noise.
          </>
        ) : selected && selected.tied.length > 1 ? (
          `At batch ${batch}, ${selected.tied.map((r) => CONFIG_SHORT[r.config]).join(', ')} are within measurement noise of each other — no single fastest mode.`
        ) : (
          'The fastest mode at a batch size is starred only when it beats the next one beyond measurement noise.'
        )}{' '}
        <span className="mt-1.5 block">
          <strong className="font-semibold text-ink">How to read it:</strong> the first line is the time for the whole batch (shorter is faster). The second
          compares the mode with the one it builds on: “2.2×” means 2.2 times faster; “≈” means too close to call from one measurement; ★ marks the clearly
          fastest mode.
        </span>
      </p>
    </Card>
  )
}

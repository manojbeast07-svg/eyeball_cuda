import { ArrowDown, ArrowUp, ArrowUpDown, FileJson, FileSpreadsheet, ListOrdered, Star } from 'lucide-react'
import { useMemo, useState } from 'react'
import type { BenchmarkRun, ModelBenchmarkResult, NoiseRule } from '../../../api/types'
import {
  compareResults,
  download,
  exportRows,
  isModelConfig,
  modeLabel,
  noiseBasis,
  noiseFloor,
  REFERENCE,
  settingsKey,
  settingsText,
  sweepCells,
  toCsv,
  type Pool,
} from '../../../lib/benchmarkAnalysis'
import { CONFIG_COLORS, CONFIG_ORDER, CONFIG_SHORT } from '../../../lib/colors'
import { formatMs, formatNumber, formatScientific, formatSpeedup } from '../../../lib/format'
import { Button } from '../../ui/Button'
import { Card, CardHeader } from '../../ui/Card'
import { Segmented } from '../../ui/Segmented'
import { cn } from '../../ui/cn'
import { columnWinner } from './ResultsMatrix'

interface Row {
  key: string
  config: (typeof CONFIG_ORDER)[number]
  label: string
  batch: number
  settings: string
  status: string
  failed: boolean
  result: ModelBenchmarkResult | null
  min: number | null
  median: number | null
  max: number | null
  std: number | null
  floor: number | null
  throughput: number | null
  speedup: number | null
  speedupText: string
  vsCpu: number | null
  delta: number | null
  deltaOk: boolean | null
  runId: string
  winner: boolean
}

type SortKey = 'mode' | 'batch' | 'min' | 'median' | 'max' | 'std' | 'throughput' | 'speedup' | 'vsCpu' | 'delta'

const COLUMNS: { key: SortKey | null; label: string; right?: boolean }[] = [
  { key: 'mode', label: 'Mode' },
  { key: 'batch', label: 'Batch', right: true },
  { key: null, label: 'Settings' },
  { key: null, label: 'Status' },
  { key: 'min', label: 'Min', right: true },
  { key: 'median', label: 'Median', right: true },
  { key: 'max', label: 'Max', right: true },
  { key: 'std', label: 'Std', right: true },
  { key: null, label: 'Noise ±', right: true },
  { key: 'throughput', label: 'img/s', right: true },
  { key: 'speedup', label: 'vs ref.', right: true },
  { key: 'vsCpu', label: 'vs CPU', right: true },
  { key: 'delta', label: '|Δp| vs FP32', right: true },
]

function buildRows(runs: BenchmarkRun[], pool: Pool, rule: NoiseRule): Row[] {
  // The newest measurement of every configuration (mode + settings) per batch, then skipped / failed steps.
  const latest = new Map<string, { result: ModelBenchmarkResult; run: BenchmarkRun }>()
  for (const run of runs) for (const r of run.results) latest.set(`${settingsKey(r)}@${r.batch_size}`, { result: r, run })
  const winners = new Map(pool.batches.map((b) => [b, columnWinner(pool, b, rule).winner]))
  const rows: Row[] = [...latest.values()].map(({ result: r, run }) => {
    const refId = REFERENCE[r.config]
    const ref = refId ? compareResults(pool.result(refId, r.batch_size)?.result, r, rule) : null
    const cpu = r.config !== 'cpu_fp32' ? compareResults(pool.result('cpu_fp32', r.batch_size)?.result, r, rule) : null
    return {
      key: `${settingsKey(r)}@${r.batch_size}@${run.id}`,
      config: r.config,
      label: modeLabel(r),
      batch: r.batch_size,
      settings: settingsText(r),
      status: r.timing?.stopped_by_cpu_budget ? `${r.iterations} of ${r.timing.timed_runs_requested} runs (CPU time limit)` : 'completed',
      failed: false,
      result: r,
      min: r.latency_ms.min,
      median: r.latency_ms.median,
      max: r.latency_ms.max,
      std: r.latency_ms.std,
      floor: noiseFloor(r, rule),
      throughput: r.throughput_ips,
      speedup: ref?.verdict === 'within_noise' || ref?.verdict === 'invalid' ? null : (ref?.speedup ?? null),
      speedupText: !ref ? (r.config === 'cpu_fp32' ? 'baseline' : '—') : ref.verdict === 'within_noise' ? `≈ ${CONFIG_SHORT[ref.baseline]}` : ref.speedup ? `${formatSpeedup(ref.speedup)} vs ${CONFIG_SHORT[ref.baseline]}` : '—',
      vsCpu: cpu?.verdict === 'faster' || cpu?.verdict === 'slower' ? cpu.speedup : null,
      delta: r.output_check?.max_abs_prob_diff ?? null,
      deltaOk: r.output_check?.within_tolerance ?? null,
      runId: run.id,
      winner: winners.get(r.batch_size) === r,
    }
  })
  for (const config of CONFIG_ORDER) {
    for (const b of pool.batches) {
      const o = pool.outcome(config, b)
      if (!o || (o.step.status !== 'skipped' && o.step.status !== 'failed')) continue
      rows.push({
        key: `${o.step.id}@${o.run.id}`,
        config,
        label: CONFIG_SHORT[config],
        batch: b,
        settings: '',
        status: o.step.status === 'failed' ? `failed — ${o.step.error ?? ''}` : `skipped (${o.step.skip_reason ?? (o.step.out_of_memory ? 'oom' : '?')}) — ${o.step.error ?? ''}`,
        failed: true,
        result: null,
        min: null,
        median: null,
        max: null,
        std: null,
        floor: null,
        throughput: null,
        speedup: null,
        speedupText: '—',
        vsCpu: null,
        delta: null,
        deltaOk: null,
        runId: o.run.id,
        winner: false,
      })
    }
  }
  return rows
}

function sortValue(row: Row, key: SortKey): number | string | null {
  if (key === 'mode') return CONFIG_ORDER.indexOf(row.config)
  if (key === 'batch') return row.batch
  return row[key]
}

export function ResultsTable({ runs, pool, batch, rule, scope }: { runs: BenchmarkRun[]; pool: Pool; batch: number; rule: NoiseRule; scope: 'session' | 'run' }) {
  const [which, setWhich] = useState<'batch' | 'all'>('batch')
  const [sort, setSort] = useState<{ key: SortKey; dir: 1 | -1 }>({ key: 'mode', dir: 1 })
  const all = useMemo(() => buildRows(runs, pool, rule), [runs, pool, rule])
  const rows = all
    .filter((r) => which === 'all' || r.batch === batch)
    .sort((a, b) => {
      const va = sortValue(a, sort.key)
      const vb = sortValue(b, sort.key)
      if (va == null && vb == null) return a.batch - b.batch || CONFIG_ORDER.indexOf(a.config) - CONFIG_ORDER.indexOf(b.config)
      if (va == null) return 1 // missing values stay at the bottom in both directions
      if (vb == null) return -1
      return (va < vb ? -1 : va > vb ? 1 : 0) * sort.dir || a.batch - b.batch || CONFIG_ORDER.indexOf(a.config) - CONFIG_ORDER.indexOf(b.config)
    })
  const stamp = new Date().toISOString().replace(/[:]/g, '-').slice(0, 19)
  const exportable = runs.some((r) => r.results.length || r.steps.some((s) => isModelConfig(s.config) && s.status !== 'waiting') || r.kernel_sweep?.cells.length)
  const exportJson = () =>
    download(
      `retinavision-benchmark-${scope}-${stamp}.json`,
      JSON.stringify({ exported_at: new Date().toISOString(), source: scope === 'session' ? 'runs started in this browser session' : 'one saved run', noise_rule: rule, rows: exportRows(runs), kernel_sweep: sweepCells(runs), runs }, null, 2),
      'application/json',
    )
  const exportCsv = () => download(`retinavision-benchmark-${scope}-${stamp}.csv`, toCsv(exportRows(runs), sweepCells(runs)), 'text/csv')

  return (
    <Card className="p-5">
      <CardHeader
        icon={ListOrdered}
        title="All measurements"
        description="Every configuration measured, with its spread. Click a column heading to sort."
        actions={
          <>
            <Segmented
              size="sm"
              label="Rows to show"
              value={which}
              onChange={setWhich}
              options={[
                { value: 'batch', label: `Batch ${batch}` },
                { value: 'all', label: 'All batches' },
              ]}
            />
            <Button size="sm" variant="secondary" icon={FileJson} onClick={exportJson} disabled={!exportable}>
              JSON
            </Button>
            <Button size="sm" variant="secondary" icon={FileSpreadsheet} onClick={exportCsv} disabled={!exportable}>
              CSV
            </Button>
          </>
        }
      />
      <div className="mt-4 overflow-x-auto rounded-xl border border-line">
        <table className="w-full min-w-[980px] border-collapse text-left text-sm">
          <caption className="sr-only">Benchmark measurements, sortable by column</caption>
          <thead>
            <tr className="bg-canvas">
              {COLUMNS.map((col) => {
                const active = col.key != null && sort.key === col.key
                const Icon = active ? (sort.dir === 1 ? ArrowUp : ArrowDown) : ArrowUpDown
                return (
                  <th
                    key={col.label}
                    scope="col"
                    aria-sort={active ? (sort.dir === 1 ? 'ascending' : 'descending') : undefined}
                    className={cn('whitespace-nowrap border-b border-line px-2.5 py-2 text-[13px] font-semibold text-muted', col.right && 'text-right')}
                  >
                    {col.key ? (
                      <button
                        type="button"
                        onClick={() => setSort((s) => ({ key: col.key!, dir: s.key === col.key ? ((-s.dir) as 1 | -1) : 1 }))}
                        className={cn('inline-flex items-center gap-1 rounded hover:text-ink', active && 'text-ink')}
                      >
                        {col.label}
                        <Icon className="size-3" aria-hidden />
                      </button>
                    ) : (
                      col.label
                    )}
                  </th>
                )
              })}
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.key} className={cn('border-b border-line last:border-0 hover:bg-canvas/70', r.winner && 'bg-lavender/40')}>
                <th scope="row" className="whitespace-nowrap px-3 py-2 font-medium text-ink">
                  <span className="inline-flex items-center gap-2">
                    <span aria-hidden className="size-2.5 shrink-0 rounded-[3px]" style={{ background: CONFIG_COLORS[r.config] }} />
                    {r.label}
                    {r.winner && <Star className="size-3 fill-current text-brand" aria-label="fastest at this batch, beyond noise" />}
                  </span>
                </th>
                <td className="tabular px-2.5 py-2 text-right text-ink">{r.batch}</td>
                <td className="px-2.5 py-2 text-[13px] text-muted">{r.settings || '—'}</td>
                <td className={cn('max-w-[180px] px-2.5 py-2 text-[13px]', r.failed ? (r.status.startsWith('failed') ? 'text-danger' : 'text-warning') : 'text-muted')}>{r.status}</td>
                <td className="tabular whitespace-nowrap px-2.5 py-2 text-right text-ink">{formatMs(r.min)}</td>
                <td className="tabular whitespace-nowrap px-2.5 py-2 text-right font-semibold text-ink">{formatMs(r.median)}</td>
                <td className="tabular whitespace-nowrap px-2.5 py-2 text-right text-ink">{formatMs(r.max)}</td>
                <td className="tabular whitespace-nowrap px-2.5 py-2 text-right text-ink">{formatMs(r.std)}</td>
                <td className="tabular whitespace-nowrap px-2.5 py-2 text-right text-muted" title={r.result ? `noise floor basis: ${noiseBasis(r.result)}` : undefined}>
                  {r.floor != null ? `${formatMs(r.floor)}${r.result && noiseBasis(r.result) === 'assumed' ? '*' : ''}` : '—'}
                </td>
                <td className="tabular whitespace-nowrap px-2.5 py-2 text-right text-ink">{r.throughput != null ? formatNumber(r.throughput, r.throughput < 10 ? 2 : 0) : '—'}</td>
                <td className="tabular whitespace-nowrap px-2.5 py-2 text-right text-ink">{r.speedupText}</td>
                <td className="tabular whitespace-nowrap px-2.5 py-2 text-right text-ink">{r.vsCpu != null ? formatSpeedup(r.vsCpu) : '—'}</td>
                <td className={cn('tabular whitespace-nowrap px-3 py-2 text-right', r.deltaOk === false ? 'text-warning' : 'text-ink')}>
                  {r.delta != null ? `${formatScientific(r.delta)} ${r.deltaOk === false ? '(over tolerance)' : r.deltaOk ? '✓' : ''}` : '—'}
                </td>
              </tr>
            ))}
            {!rows.length && (
              <tr>
                <td colSpan={COLUMNS.length} className="px-3 py-6 text-center text-sm text-muted">
                  Nothing measured at batch {batch} yet.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
      <p className="mt-3 text-[13px] leading-5 text-muted">
        ★ fastest mode at that batch, only when it beats the next beyond noise. Noise ± is the noise floor ({rule.text || 'see the timing notes'}); * = fewer than{' '}
        {rule.min_runs} timed runs, so an assumed {Math.round(rule.assumed_rel * 100)}% is used. Speedups inside the noise show “≈”. Max |Δp| is the largest
        probability difference from strict GPU FP32 on the same batch (tolerance {runs.find((r) => r.environment.validation)?.environment.validation?.tolerance ?? 0.02}
        ) — a numerical check, not accuracy. Exports contain exactly these measurements plus every skipped step.
      </p>
    </Card>
  )
}

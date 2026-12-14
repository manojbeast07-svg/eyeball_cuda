import { Gauge, Rocket, Timer } from 'lucide-react'
import { useState } from 'react'
import { CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Symbols, Tooltip, XAxis, YAxis } from 'recharts'
import type { BaseModelConfigId, Comparison, ModelBenchmarkResult, ModelConfigId, NoiseRule } from '../../../api/types'
import { baseMode, compareResults, REFERENCE, type Pool } from '../../../lib/benchmarkAnalysis'
import { CHART, CONFIG_COLORS, CONFIG_ORDER, CONFIG_SHORT } from '../../../lib/colors'
import { formatCompact, formatMs, formatSpeedup } from '../../../lib/format'
import { ChartCard } from '../../ui/ChartCard'
import { ChartTooltipBox } from '../../ui/ChartTooltip'
import { Segmented } from '../../ui/Segmented'
import { cn } from '../../ui/cn'
import { axisProps, type LatencyUnit, type Scale } from '../BenchmarkCharts'

// Seven modes share one violet ladder, so every series also gets its own marker shape and a named legend chip.
const BASE_SHAPE: Record<BaseModelConfigId, 'circle' | 'square' | 'triangle' | 'diamond' | 'cross' | 'star' | 'wye'> = {
  cpu_fp32: 'circle',
  cuda_fp32: 'square',
  cuda_tf32: 'wye',
  cuda_fp16: 'triangle',
  cuda_graphs_fp16: 'diamond',
  cuda_fusion_fp16: 'cross',
  cuda_compile_fp16: 'star',
  // Switch-built combinations: colour = precision family (FP32 orange, TF32 aqua), shape = the optimization.
  cuda_graphs_fp32: 'diamond',
  cuda_fusion_fp32: 'cross',
  cuda_stacked_fp32: 'star',
  cuda_graphs_tf32: 'diamond',
  cuda_fusion_tf32: 'cross',
  cuda_stacked_tf32: 'star',
}
// Folded / grouped variants keep their base mode's marker (their colour and legend name tell them apart).
const SHAPE = Object.fromEntries(CONFIG_ORDER.map((c) => [c, BASE_SHAPE[baseMode(c)]])) as Record<ModelConfigId, (typeof BASE_SHAPE)[BaseModelConfigId]>

const tick = { fill: CHART.tick, fontSize: 12 }

function SeriesToggles({ configs, hidden, onToggle }: { configs: ModelConfigId[]; hidden: Set<ModelConfigId>; onToggle: (c: ModelConfigId) => void }) {
  return (
    <div className="flex flex-wrap gap-1.5" role="group" aria-label="Show or hide modes">
      {configs.map((c) => (
        <button
          key={c}
          type="button"
          aria-pressed={!hidden.has(c)}
          onClick={() => onToggle(c)}
          className={cn(
            'inline-flex items-center gap-1.5 rounded-lg border px-2 py-1 transition-colors',
            hidden.has(c) ? 'border-line bg-canvas opacity-50' : 'border-line-strong bg-white hover:border-brand/40',
          )}
        >
          <svg width="12" height="12" aria-hidden>
            <Symbols cx={6} cy={6} type={SHAPE[c]} size={40} fill={CONFIG_COLORS[c]} />
          </svg>
          <span className="text-[13px] font-medium text-muted">{CONFIG_SHORT[c]}</span>
        </button>
      ))}
    </div>
  )
}

function useHidden() {
  const [hidden, setHidden] = useState<Set<ModelConfigId>>(new Set())
  const toggle = (c: ModelConfigId) =>
    setHidden((h) => {
      const next = new Set(h)
      if (next.has(c)) next.delete(c)
      else next.add(c)
      return next
    })
  return { hidden, toggle }
}

function batchAxis(batches: number[]) {
  const lo = Math.min(...batches)
  const hi = Math.max(...batches)
  return { domain: [lo / 1.5, hi * 1.5] as [number, number], ticks: batches }
}

/** One line per mode across the batch sizes measured; the x axis is logarithmic (batch sizes double). */
function ModeLineChart({
  pool,
  batch,
  value,
  format,
  scale,
  title,
  description,
  icon,
  tableLabel,
  lowerIsBetter,
}: {
  pool: Pool
  batch: number
  value: (r: ModelBenchmarkResult) => number | null
  format: (v: number) => string
  scale: Scale
  title: string
  description: string
  icon: typeof Timer
  tableLabel: string
  lowerIsBetter: boolean
}) {
  const { hidden, toggle } = useHidden()
  const batches = pool.batches.filter((b) => CONFIG_ORDER.some((c) => pool.result(c, b)))
  const configs = pool.configs.filter((c) => batches.some((b) => pool.result(c, b)))
  if (!batches.length) return null
  const data = batches.map((b) => {
    const row: Record<string, number | null> = { batch: b }
    for (const c of configs) {
      const r = pool.result(c, b)?.result
      row[c] = r ? value(r) : null
    }
    return row
  })
  const visible = configs.filter((c) => !hidden.has(c))
  const values = data.flatMap((row) => visible.map((c) => row[c])).filter((v): v is number => v != null && v > 0)
  const x = batchAxis(batches)
  return (
    <ChartCard
      icon={icon}
      title={title}
      description={description}
      controls={<SeriesToggles configs={configs} hidden={hidden} onToggle={toggle} />}
      table={{
        caption: `${tableLabel} by mode and batch size`,
        columns: ['Mode', ...batches.map((b) => `Batch ${b}`)],
        rows: configs.map((c) => [CONFIG_SHORT[c], ...batches.map((b) => {
          const r = pool.result(c, b)?.result
          const v = r ? value(r) : null
          return v != null ? format(v) : '—'
        })]),
      }}
      footer={
        batches.length < 2
          ? 'Only one batch size measured so far: measure another to see how each mode scales.'
          : `Batch-size axis is logarithmic; ${lowerIsBetter ? 'lower' : 'higher'} is better. Gaps mean a mode was not measured (or did not fit) at that batch size.`
      }
    >
      <div className="h-[300px]">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={data} margin={{ top: 8, right: 16, bottom: 4, left: 4 }}>
            <CartesianGrid stroke={CHART.grid} vertical={false} />
            <XAxis
              dataKey="batch"
              type="number"
              scale="log"
              domain={x.domain}
              ticks={x.ticks}
              allowDataOverflow
              tick={tick}
              tickLine={false}
              axisLine={{ stroke: CHART.axis }}
              tickFormatter={(v: number) => String(v)}
              label={{ value: 'batch size', position: 'insideBottomRight', offset: -2, fill: CHART.tick, fontSize: 12 }}
            />
            <YAxis tick={tick} tickLine={false} axisLine={false} width={64} tickFormatter={(v: number) => (v === 0 ? '0' : format(v))} {...axisProps(values.length ? values : [1], scale)} />
            <ReferenceLine x={batch} stroke={CHART.tick} strokeDasharray="3 3" ifOverflow="hidden" />
            <Tooltip
              cursor={{ stroke: CHART.axis }}
              content={({ active, payload, label }) => {
                if (!active || !payload?.length) return null
                const b = Number(label)
                return (
                  <ChartTooltipBox
                    title={`Batch ${b}`}
                    rows={visible
                      .map((c) => ({ c, r: pool.result(c, b)?.result }))
                      .filter((x): x is { c: ModelConfigId; r: ModelBenchmarkResult } => Boolean(x.r) && value(x.r!) != null)
                      .map(({ c, r }) => ({ label: CONFIG_SHORT[c], value: format(value(r) as number), color: CONFIG_COLORS[c], shape: 'square' as const }))}
                    note="Medians of the timed runs."
                  />
                )
              }}
            />
            {visible.map((c) => (
              <Line
                key={c}
                dataKey={c}
                name={CONFIG_SHORT[c]}
                stroke={CONFIG_COLORS[c]}
                strokeWidth={2}
                connectNulls={false}
                isAnimationActive={false}
                dot={(p: { cx?: number; cy?: number; value?: number | null; index?: number }) =>
                  p.value == null || p.cx == null || p.cy == null ? (
                    <g key={`${c}-${p.index}`} />
                  ) : (
                    <Symbols key={`${c}-${p.index}`} cx={p.cx} cy={p.cy} type={SHAPE[c]} size={64} fill={CONFIG_COLORS[c]} stroke={CHART.surface} strokeWidth={1.5} />
                  )
                }
                activeDot={false}
              />
            ))}
          </LineChart>
        </ResponsiveContainer>
      </div>
    </ChartCard>
  )
}

export function LatencyByBatchChart({ pool, batch, unit, scale }: { pool: Pool; batch: number; unit: LatencyUnit; scale: Scale }) {
  return (
    <ModeLineChart
      pool={pool}
      batch={batch}
      scale={scale}
      icon={Timer}
      title="Latency vs batch size"
      tableLabel="Median latency"
      lowerIsBetter
      description={unit === 'batch' ? 'Median time for one forward pass of the whole batch.' : 'Median batch latency ÷ batch size (ms per image).'}
      value={(r) => (unit === 'batch' ? r.latency_ms.median : r.per_image_ms)}
      format={(v) => formatMs(v)}
    />
  )
}

export function ThroughputByBatchChart({ pool, batch, scale }: { pool: Pool; batch: number; scale: Scale }) {
  return (
    <ModeLineChart
      pool={pool}
      batch={batch}
      scale={scale}
      icon={Gauge}
      title="Throughput vs batch size"
      tableLabel="Throughput (images per second)"
      lowerIsBetter={false}
      description="Images per second = batch size ÷ median batch latency."
      value={(r) => r.throughput_ips}
      format={(v) => `${formatCompact(v)}/s`}
    />
  )
}

type Baseline = 'reference' | 'cpu' | 'gpu'
const BASELINE_ID: Record<Exclude<Baseline, 'reference'>, ModelConfigId> = { cpu: 'cpu_fp32', gpu: 'cuda_fp32' }

function speedupRows(pool: Pool, b: number, baseline: Baseline, rule: NoiseRule) {
  return CONFIG_ORDER.flatMap((c) => {
    const r = pool.result(c, b)?.result
    if (!r) return []
    const baseId = baseline === 'reference' ? REFERENCE[c] : BASELINE_ID[baseline]
    if (!baseId || baseId === c) return []
    const base = pool.result(baseId, b)?.result
    return [{ config: c, baseId, comparison: base ? compareResults(base, r, rule) : null }]
  })
}

function verdictText(c: Comparison | null, baseId: ModelConfigId) {
  if (!c || c.speedup == null) return `no ${CONFIG_SHORT[baseId]} at this batch`
  if (c.verdict === 'within_noise') return `≈ ${CONFIG_SHORT[baseId]} (within noise)`
  return `${formatSpeedup(c.speedup)}${c.verdict === 'slower' ? ' (slower)' : ''}`
}

/** Speedup over a baseline, one small panel per batch size; noise-level differences are drawn faint and say so. */
export function SpeedupPanels({ pool, batch, rule }: { pool: Pool; batch: number; rule: NoiseRule }) {
  const [baseline, setBaseline] = useState<Baseline>('reference')
  const batches = pool.batches.filter((b) => CONFIG_ORDER.some((c) => pool.result(c, b)))
  if (!batches.length) return null
  const ordered = [batch, ...batches.filter((b) => b !== batch)].filter((b) => batches.includes(b))
  const baselineName = baseline === 'reference' ? "each mode's reference" : CONFIG_SHORT[BASELINE_ID[baseline]]
  return (
    <ChartCard
      icon={Rocket}
      title="Speedup over a baseline"
      description={`Baseline median ÷ mode median at the same batch size — against ${baselineName}. Logarithmic: the line marks 1× (no change), bars to its right are faster.`}
      controls={
        <Segmented
          size="sm"
          label="Speedup baseline"
          value={baseline}
          onChange={setBaseline}
          options={[
            { value: 'reference', label: 'Step by step' },
            { value: 'cpu', label: 'vs CPU FP32' },
            { value: 'gpu', label: 'vs GPU FP32' },
          ]}
        />
      }
      table={{
        caption: `Speedup over ${baselineName} by batch size`,
        columns: ['Batch', 'Mode', 'Baseline', 'Speedup', 'Verdict'],
        rows: ordered.flatMap((b) =>
          speedupRows(pool, b, baseline, rule).map((row) => [
            String(b),
            CONFIG_SHORT[row.config],
            CONFIG_SHORT[row.baseId],
            row.comparison?.speedup != null ? `${row.comparison.speedup.toFixed(2)}×` : '—',
            row.comparison ? row.comparison.verdict.replace('_', ' ') : 'baseline not measured',
          ]),
        ),
        align: ['left', 'left', 'left', 'right', 'left'],
      }}
      footer="Faint bars are within measurement noise of their baseline: no speedup is claimed for them."
    >
      <div className="grid gap-3 sm:grid-cols-2">
        {ordered.map((b) => {
          const rows = speedupRows(pool, b, baseline, rule)
          // Log scale around 1×: 1.1× and 98× both stay readable, and a slower mode grows to the left of the line.
          const speeds = rows.map((r) => r.comparison?.speedup).filter((v): v is number => v != null && v > 0)
          const lo = Math.log(Math.min(0.8, ...speeds) / 1.1)
          const hi = Math.log(Math.max(1.25, ...speeds) * 1.1)
          const x = (v: number) => ((Math.log(v) - lo) / (hi - lo)) * 100
          const one = x(1)
          return (
            <div key={b} className={cn('rounded-xl border p-3', b === batch ? 'border-brand/40 bg-lavender/30' : 'border-line')}>
              <p className="mb-2 text-[13px] font-semibold text-muted">
                Batch {b}
                {b === batch ? ' · selected' : ''}
              </p>
              {rows.length ? (
                <ul className="space-y-2">
                  {rows.map((row) => {
                    const s = row.comparison?.speedup
                    const faint = !row.comparison || row.comparison.verdict === 'within_noise' || row.comparison.verdict === 'invalid'
                    return (
                      <li key={row.config} className="grid grid-cols-[6.5rem_minmax(0,1fr)] items-center gap-2" title={verdictText(row.comparison, row.baseId)}>
                        <span className="truncate text-[13px] font-semibold text-ink">{CONFIG_SHORT[row.config]}</span>
                        <span className="min-w-0">
                          <span className="relative block h-4 rounded-r-[4px] bg-canvas" aria-hidden>
                            {s != null && (
                              <span
                                className={cn('absolute inset-y-0', s >= 1 ? 'rounded-r-[4px]' : 'rounded-l-[4px]', faint && 'opacity-35')}
                                style={{ left: `${Math.min(one, x(s))}%`, width: `${Math.abs(x(s) - one)}%`, background: CONFIG_COLORS[row.config] }}
                              />
                            )}
                            <span className="absolute inset-y-[-2px] w-px bg-muted" style={{ left: `${one}%` }} />
                          </span>
                          <span className="tabular mt-0.5 block text-xs text-muted">
                            {verdictText(row.comparison, row.baseId)}
                            {baseline === 'reference' && row.comparison?.speedup != null && row.comparison.verdict !== 'within_noise' ? ` vs ${CONFIG_SHORT[row.baseId]}` : ''}
                          </span>
                        </span>
                      </li>
                    )
                  })}
                </ul>
              ) : (
                <p className="text-[13px] text-muted">Nothing to compare at this batch — the baseline was not measured.</p>
              )}
            </div>
          )
        })}
      </div>
    </ChartCard>
  )
}


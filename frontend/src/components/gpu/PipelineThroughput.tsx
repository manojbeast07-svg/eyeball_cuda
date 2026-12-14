import { CircleCheck, Gauge, Info, Rows3, TriangleAlert, Zap } from 'lucide-react'
import { Bar, BarChart, CartesianGrid, Cell, LabelList, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import type { PipelineBenchmark, PipelinePathResult, PipelineStage } from '../../api/types'
import { CHART, PIPELINE_COLORS, PIPELINE_SHORT, SERIES } from '../../lib/colors'
import { formatCompact, formatMs, formatNumber, formatPercent, formatScientific, formatSpeedup } from '../../lib/format'
import { ChartCard } from '../ui/ChartCard'
import { ChartTooltipBox, LegendItem } from '../ui/ChartTooltip'
import { StatTile } from '../ui/StatTile'
import { Term } from '../ui/Term'
import { axisProps, type Scale } from './BenchmarkCharts'

const STAGES: { key: PipelineStage; label: string; color: string }[] = [
  { key: 'decode', label: 'JPEG decode', color: SERIES.blue },
  { key: 'transfer', label: 'Host → GPU transfer', color: SERIES.orange },
  { key: 'preprocess', label: 'Preprocessing', color: SERIES.aqua },
  { key: 'inference', label: 'Model inference', color: SERIES.violet },
]

const tick = { fill: CHART.tick, fontSize: 11 }
const categoryTick = { fill: CHART.ink, fontSize: 12, fontWeight: 600 }

function ips(value: number): string {
  return `${formatNumber(value, value < 100 ? 1 : 0)} img/s`
}

function ThroughputBars({ paths, scale }: { paths: PipelinePathResult[]; scale: Scale }) {
  const rows = paths.map((p) => ({ id: p.id, label: PIPELINE_SHORT[p.id] ?? p.label, value: p.images_per_second, display: ips(p.images_per_second), path: p }))
  return (
    <div style={{ height: 56 + rows.length * 46 }}>
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={rows} layout="vertical" margin={{ top: 4, right: 84, bottom: 4, left: 4 }} barCategoryGap={12}>
          <CartesianGrid horizontal={false} stroke={CHART.grid} />
          <XAxis
            type="number"
            tick={tick}
            tickLine={false}
            axisLine={{ stroke: CHART.axis }}
            tickFormatter={(v: number) => formatCompact(v)}
            {...axisProps(rows.map((r) => r.value), scale)}
          />
          <YAxis type="category" dataKey="label" width={172} tick={categoryTick} tickLine={false} axisLine={false} />
          <Tooltip
            cursor={{ fill: 'rgba(109, 40, 217, 0.06)' }}
            content={({ active, payload }) => {
              const row = payload?.[0]?.payload as (typeof rows)[number] | undefined
              if (!active || !row) return null
              const p = row.path
              return (
                <ChartTooltipBox
                  title={p.label}
                  rows={[
                    { label: 'images per second', value: formatNumber(p.images_per_second, 1), color: PIPELINE_COLORS[p.id], shape: 'square' },
                    { label: 'per image', value: formatMs(p.ms_per_image) },
                    { label: 'vs CPU', value: formatSpeedup(p.speedup_vs_cpu) },
                  ]}
                  note={`${p.decoder} → ${p.preprocessing} → ${p.inference} · ${p.images} images, median of ${p.passes} pass${p.passes === 1 ? '' : 'es'}`}
                />
              )
            }}
          />
          <Bar dataKey="value" barSize={22} radius={[0, 4, 4, 0]} isAnimationActive={false}>
            {rows.map((r) => (
              <Cell key={r.id} fill={PIPELINE_COLORS[r.id]} />
            ))}
            <LabelList dataKey="display" position="right" style={{ fill: CHART.ink, fontSize: 12, fontWeight: 600 }} />
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  )
}

function StageShares({ paths }: { paths: PipelinePathResult[] }) {
  const rows = paths.map((p) => {
    const total = p.stage_total_ms_per_image || 1
    return {
      id: p.id,
      label: PIPELINE_SHORT[p.id] ?? p.label,
      path: p,
      ...Object.fromEntries(STAGES.map((s) => [s.key, p.stage_ms_per_image[s.key] / total])),
    }
  })
  return (
    <div style={{ height: 56 + rows.length * 46 }}>
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={rows} layout="vertical" margin={{ top: 4, right: 16, bottom: 4, left: 4 }} barCategoryGap={12}>
          <CartesianGrid horizontal={false} stroke={CHART.grid} />
          <XAxis
            type="number"
            domain={[0, 1]}
            ticks={[0, 0.25, 0.5, 0.75, 1]}
            tick={tick}
            tickLine={false}
            axisLine={{ stroke: CHART.axis }}
            tickFormatter={(v: number) => formatPercent(v, 0)}
          />
          <YAxis type="category" dataKey="label" width={172} tick={categoryTick} tickLine={false} axisLine={false} />
          <Tooltip
            cursor={{ fill: 'rgba(109, 40, 217, 0.06)' }}
            content={({ active, payload }) => {
              const row = payload?.[0]?.payload as (typeof rows)[number] | undefined
              if (!active || !row) return null
              const p = row.path
              return (
                <ChartTooltipBox
                  title={p.label}
                  rows={STAGES.map((s) => ({
                    label: `${s.label.toLowerCase()} · ${formatPercent(p.stage_ms_per_image[s.key] / (p.stage_total_ms_per_image || 1), 0)}`,
                    value: formatMs(p.stage_ms_per_image[s.key]),
                    color: s.color,
                    shape: 'square' as const,
                  }))}
                  note={`ms per image, from a pass with a GPU synchronization after each stage (sum ${formatMs(p.stage_total_ms_per_image)})`}
                />
              )
            }}
          />
          {STAGES.map((s, i) => (
            <Bar
              key={s.key}
              dataKey={s.key}
              stackId="share"
              fill={s.color}
              stroke="#fff"
              strokeWidth={2}
              barSize={22}
              radius={i === STAGES.length - 1 ? [0, 4, 4, 0] : undefined}
              isAnimationActive={false}
            />
          ))}
        </BarChart>
      </ResponsiveContainer>
    </div>
  )
}

/** End-to-end throughput: full-resolution JPEG bytes → predicted grades, per execution path. */
export function PipelineThroughput({ data, scale }: { data: PipelineBenchmark; scale: Scale }) {
  const byId = Object.fromEntries(data.paths.map((p) => [p.id, p])) as Partial<Record<PipelinePathResult['id'], PipelinePathResult>>
  const cpu = byId.cpu_fp32
  const standard = byId.cuda_fp32
  const threads = byId.cuda_fp32_threads
  const optimized = byId.cuda_optimized
  const fastest = optimized ?? threads ?? standard
  const allAgree = data.paths.every((p) => p.agreement_vs_reference === 1)
  const differing = data.paths.filter((p) => p.agreement_vs_reference < 1)
  const standardDecodeShare = standard ? standard.stage_ms_per_image.decode / (standard.stage_total_ms_per_image || 1) : null
  const worstDiff = Math.max(...data.paths.map((p) => p.max_abs_prob_diff_vs_reference))
  const source = `${data.input.images} ${data.input.source ?? 'JPEG images'}`

  return (
    <div className="space-y-4">
      <div className="grid gap-3 sm:grid-cols-3">
        <StatTile
          emphasis
          icon={Zap}
          label="Full-resolution images graded per second"
          value={fastest ? ips(fastest.images_per_second) : '—'}
          hint={
            fastest && cpu
              ? `${fastest.label}: ${formatSpeedup(fastest.speedup_vs_cpu)} the CPU's ${ips(cpu.images_per_second)}, from JPEG bytes to a grade.`
              : 'No GPU path was measured.'
          }
        />
        <StatTile
          icon={Gauge}
          label={threads && optimized ? 'Versus the best CPU-decoding pipeline' : 'Standard GPU path'}
          value={threads && optimized ? formatSpeedup(optimized.images_per_second / threads.images_per_second) : standard ? ips(standard.images_per_second) : '—'}
          hint={
            threads && optimized
              ? `${data.decode_threads} decode threads feeding GPU FP32 reach ${ips(threads.images_per_second)}; the standard path, decoding on one thread, ${standard ? ips(standard.images_per_second) : '—'}.`
              : standard && standardDecodeShare !== null
                ? `${formatPercent(standardDecodeShare, 0)} of its time is CPU decoding.`
                : undefined
          }
        />
        <StatTile
          icon={allAgree ? CircleCheck : TriangleAlert}
          label="Same grades on every path?"
          value={allAgree ? 'Yes' : `${formatPercent(Math.min(...differing.map((p) => p.agreement_vs_reference)), 0)} agree`}
          hint={
            allAgree
              ? `Every path predicted the same grade as standard GPU FP32 on every image it graded; largest probability difference ${formatScientific(worstDiff)}.`
              : `${differing
                  .map((p) => `${p.label}: ${Math.round((1 - p.agreement_vs_reference) * p.compared_images)} of ${p.compared_images} grades differ`)
                  .join('; ')}. ${
                  differing.some((p) => p.id === 'cuda_optimized')
                    ? 'nvJPEG decodes slightly different pixels and the path runs in FP16, which can tip a borderline image into the neighbouring grade.'
                    : 'See the table view.'
                }`
          }
        />
      </div>

      <div className="grid gap-4 xl:grid-cols-2">
        <ChartCard
          icon={Gauge}
          title="End-to-end throughput, JPEG file → grade"
          description={`${source} (${data.input.median_megapixels} MP median) in batches of ${data.batch_size} — higher is better.`}
          controls={
            <div className="flex flex-wrap gap-x-4 gap-y-1">
              {data.paths.map((p) => (
                <LegendItem key={p.id} color={PIPELINE_COLORS[p.id]} label={PIPELINE_SHORT[p.id] ?? p.label} />
              ))}
            </div>
          }
          table={{
            caption: 'End-to-end throughput per execution path',
            columns: ['Path', 'Images / s', 'Per image', 'vs CPU', 'Decoder', 'Preprocessing', 'Inference', 'Images × passes', 'Same grade', 'Max |Δ probability|'],
            rows: data.paths.map((p) => [
              p.label,
              formatNumber(p.images_per_second, 1),
              formatMs(p.ms_per_image),
              formatSpeedup(p.speedup_vs_cpu),
              p.decoder,
              p.preprocessing,
              p.inference,
              `${p.images} × ${p.passes}`,
              p.id === data.reference ? 'reference' : `${formatPercent(p.agreement_vs_reference, 0)} of ${p.compared_images}`,
              p.id === data.reference ? '—' : formatScientific(p.max_abs_prob_diff_vs_reference),
            ]),
          }}
          howToRead={
            <>
              <p>
                Each bar is one complete way of grading images: decode the JPEG, get the pixels onto the processor, preprocess, run the
                network. <Term term="throughput">Throughput</Term> is images divided by wall-clock time, so every step counts — not just the model.
              </p>
              <p>
                A faster GPU model alone barely moves the standard path, because decoding on one CPU thread dominates (
                <Term term="Amdahl's law" />). Spreading decoding over CPU threads helps, since OpenCV releases Python&apos;s <Term term="GIL" />.
                The optimized path removes CPU decoding entirely: batched <Term term="nvJPEG" /> decodes on the GPU, the custom kernel writes
                FP16 and the compiled network grades the batch.
              </p>
            </>
          }
        >
          <ThroughputBars paths={data.paths} scale={scale} />
        </ChartCard>

        <ChartCard
          icon={Rows3}
          title="Where each path spends its time"
          description="Share of the time per image spent in each stage. The slowest stage limits the whole path."
          controls={
            <div className="flex flex-wrap gap-x-4 gap-y-1">
              {STAGES.map((s) => (
                <LegendItem key={s.key} color={s.color} label={s.label} />
              ))}
            </div>
          }
          table={{
            caption: 'Time per image by stage (ms), from a pass with a GPU synchronization after each stage',
            columns: ['Path', 'Decode', 'Transfer', 'Preprocessing', 'Inference', 'Sum', 'Decode share'],
            rows: data.paths.map((p) => [
              p.label,
              formatMs(p.stage_ms_per_image.decode),
              formatMs(p.stage_ms_per_image.transfer),
              formatMs(p.stage_ms_per_image.preprocess),
              formatMs(p.stage_ms_per_image.inference),
              formatMs(p.stage_total_ms_per_image),
              formatPercent(p.stage_ms_per_image.decode / (p.stage_total_ms_per_image || 1), 0),
            ]),
          }}
          howToRead={
            <>
              <p>
                Bars are normalized to 100% so the bottleneck is visible on every path, however fast it is; the table view has the milliseconds.
                These come from one extra pass that waits for the GPU after every stage, so each stage&apos;s work is attributed to it.
              </p>
              <p>
                With parallel decoding, “decode” is the time the GPU sat waiting for images the background threads had not finished. Its
                preprocessing also slows down, because the decode threads compete with it for the CPU.
              </p>
            </>
          }
        >
          <StageShares paths={data.paths} />
        </ChartCard>
      </div>

      <div className="rounded-xl border border-line bg-white px-4 py-3">
        <ul className="space-y-1 text-[13px] leading-5 text-muted">
          {data.notes.map((note) => (
            <li key={note} className="flex items-start gap-2">
              <Info className="mt-0.5 size-4 shrink-0 text-brand" aria-hidden />
              <span>{note}</span>
            </li>
          ))}
        </ul>
      </div>
    </div>
  )
}

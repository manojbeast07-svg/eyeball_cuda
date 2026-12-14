import { ArrowRight, Gauge, Info, Zap } from 'lucide-react'
import { Bar, BarChart, CartesianGrid, LabelList, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import type { DeviceComparisonResponse } from '../../api/types'
import { CHART, SERIES } from '../../lib/colors'
import { formatMs, formatScientific, formatSpeedup } from '../../lib/format'
import { ButtonLink } from '../ui/Button'
import { ChartCard } from '../ui/ChartCard'
import { ChartTooltipBox, LegendItem } from '../ui/ChartTooltip'
import { StatTile } from '../ui/StatTile'
import { Term } from '../ui/Term'

interface Row {
  label: string
  decode: number
  transfer: number
  preprocess: number
  inference: number
  total: number
  runs: number
  implementation: string
  decoder: string
}

const IMPLEMENTATION_LABEL: Record<string, string> = {
  cpu_reference: 'CPU reference',
  pytorch_cuda: 'PyTorch GPU ops',
  custom_cuda: 'custom CUDA kernel',
}

export function DeviceComparison({ data }: { data: DeviceComparisonResponse }) {
  const rows: Row[] = data.results.map((r) => ({
    label: r.label,
    decode: r.decode_ms ?? 0,
    transfer: r.transfer_ms,
    preprocess: r.preprocess_ms,
    inference: r.inference_ms,
    total: r.total_ms,
    runs: r.runs,
    implementation: IMPLEMENTATION_LABEL[r.preprocessing_implementation] ?? r.preprocessing_implementation,
    decoder: r.decoder ?? 'not measured',
  }))
  const cpu = data.results.find((r) => r.id === 'cpu_fp32')
  const gpu = data.results.find((r) => r.id === 'cuda_fp32')
  const optimized = data.results.find((r) => r.id === 'cuda_optimized')
  const consistent = new Set(data.results.map((r) => r.predicted_class)).size === 1
  const multiDevice = data.results.length > 1
  const anyTransfer = data.results.some((r) => r.transfer_ms > 0)
  const anyDecode = data.results.some((r) => (r.decode_ms ?? 0) > 0)
  const gpuDecodeShare = gpu?.decode_ms && gpu.total_ms ? gpu.decode_ms / gpu.total_ms : null

  return (
    <div className="space-y-4">
      <div className="grid gap-3 sm:grid-cols-3">
        {optimized && cpu ? (
          <StatTile
            emphasis
            icon={Zap}
            label="Fully optimized, file → prediction"
            value={formatSpeedup(optimized.speedup_vs_cpu_total)}
            hint={`${formatMs(cpu.total_ms)} on CPU → ${formatMs(optimized.total_ms)}: ${optimized.decoder ?? 'GPU'} decode, custom kernel, FP16 CUDA graph`}
          />
        ) : (
          <StatTile
            emphasis
            icon={Gauge}
            label="End-to-end speedup (FP32)"
            value={gpu ? formatSpeedup(gpu.speedup_vs_cpu_total) : 'CPU only'}
            hint={gpu && cpu ? `${formatMs(cpu.total_ms)} on CPU → ${formatMs(gpu.total_ms)} on CUDA` : 'No CUDA device on this server, so only the CPU was measured.'}
          />
        )}
        <StatTile
          icon={Gauge}
          label={optimized ? 'Standard GPU path (FP32)' : 'Model forward pass only'}
          value={gpu ? formatSpeedup(optimized ? gpu.speedup_vs_cpu_total : gpu.speedup_vs_cpu_inference) : formatMs(cpu?.inference_ms)}
          hint={
            optimized && gpu && gpuDecodeShare !== null
              ? `Still decodes on the CPU: ${formatMs(gpu.decode_ms)} of its ${formatMs(gpu.total_ms)} (${Math.round(gpuDecodeShare * 100)}%).`
              : gpu && cpu
                ? `${formatMs(cpu.inference_ms)} → ${formatMs(gpu.inference_ms)}`
                : 'CPU inference latency'
          }
        />
        <StatTile
          label="Same answer on every path?"
          value={multiDevice ? (consistent ? 'Yes' : 'No') : '—'}
          hint={
            !multiDevice
              ? 'Only one device was available, so there is nothing to compare.'
              : consistent
                ? `All predicted ${data.results[0].predicted_name}; max probability difference ${formatScientific(Math.max(...data.results.map((r) => r.max_abs_prob_diff_vs_cpu)))}`
                : `${data.results
                    .filter((r) => r.predicted_class !== cpu?.predicted_class)
                    .map((r) => `${r.label} predicted ${r.predicted_name}`)
                    .join('; ')} (CPU: ${cpu?.predicted_name ?? '—'}). A different JPEG decoder or FP16 rounding can tip a borderline image into the neighbouring grade.`
          }
        />
      </div>

      <ChartCard
        title="Where the time goes for this image"
        description={
          gpu
            ? `From the uploaded file to a prediction. Median of ${cpu?.runs ?? 0} CPU runs and ${gpu.runs} runs per GPU path, batch size 1, with device synchronization.`
            : `From the uploaded file to a prediction. Median of ${cpu?.runs ?? 0} CPU runs, batch size 1 (no CUDA device on this server).`
        }
        controls={
          <div className="flex flex-wrap gap-x-4 gap-y-1">
            {anyDecode && <LegendItem color={SERIES.blue} label="JPEG decode" />}
            {anyTransfer && <LegendItem color={SERIES.orange} label="Host → GPU transfer" />}
            <LegendItem color={SERIES.aqua} label="Preprocessing" />
            <LegendItem color={SERIES.violet} label="Model inference" />
          </div>
        }
        table={{
          caption: 'Per-image latency by execution path (milliseconds)',
          columns: ['Path', 'Decode', 'Decoder', 'Transfer', 'Preprocessing', 'Inference', 'Total', 'Speedup', 'Prediction'],
          rows: data.results.map((r) => [
            r.label,
            r.decode_ms != null ? formatMs(r.decode_ms) : '—',
            r.decoder ?? '—',
            formatMs(r.transfer_ms),
            formatMs(r.preprocess_ms),
            formatMs(r.inference_ms),
            formatMs(r.total_ms),
            formatSpeedup(r.speedup_vs_cpu_total),
            r.predicted_name,
          ]),
        }}
        howToRead={
          <>
            <p>
              Each bar is one execution path handling <em>this</em> image once, from the uploaded file to a prediction: decoding the JPEG,
              copying to the GPU (<Term term="H2D transfer" />), preprocessing and the network forward pass. Shorter is faster.
            </p>
            <p>
              The standard GPU rows still decode on the CPU. Making the network faster cannot remove that step, so for large images it soon
              dominates — the rest of the pipeline only shrinks so far (Amdahl&apos;s law). The optimized row moves decoding to the GPU (<Term term="nvJPEG" />),
              writes FP16 straight from the custom kernel and replays the network from a <Term term="CUDA Graphs">CUDA graph</Term>.
            </p>
            <p>Speedup divides the CPU total by each path&apos;s total for the same image at batch size 1.</p>
          </>
        }
      >
        <div style={{ height: 56 + rows.length * 46 }}>
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={rows} layout="vertical" margin={{ top: 4, right: 64, bottom: 4, left: 4 }} barCategoryGap={14}>
              <CartesianGrid horizontal={false} stroke={CHART.grid} />
              <XAxis
                type="number"
                tick={{ fill: CHART.tick, fontSize: 11 }}
                tickLine={false}
                axisLine={{ stroke: CHART.axis }}
                tickFormatter={(v: number) => `${v} ms`}
              />
              <YAxis type="category" dataKey="label" width={136} tick={{ fill: CHART.ink, fontSize: 12, fontWeight: 600 }} tickLine={false} axisLine={false} />
              <Tooltip
                cursor={{ fill: 'rgba(109, 40, 217, 0.06)' }}
                content={({ active, payload }) => {
                  const row = payload?.[0]?.payload as Row | undefined
                  if (!active || !row) return null
                  return (
                    <ChartTooltipBox
                      title={row.label}
                      rows={[
                        { label: 'total', value: formatMs(row.total) },
                        { label: `JPEG decode (${row.decoder})`, value: formatMs(row.decode), color: SERIES.blue, shape: 'square' },
                        { label: 'host → GPU transfer', value: formatMs(row.transfer), color: SERIES.orange, shape: 'square' },
                        { label: `preprocessing (${row.implementation})`, value: formatMs(row.preprocess), color: SERIES.aqua, shape: 'square' },
                        { label: 'model inference', value: formatMs(row.inference), color: SERIES.violet, shape: 'square' },
                      ]}
                      note={`median of ${row.runs} runs · batch size 1`}
                    />
                  )
                }}
              />
              <Bar dataKey="decode" stackId="t" fill={SERIES.blue} stroke="#fff" strokeWidth={2} barSize={22} isAnimationActive={false} />
              <Bar dataKey="transfer" stackId="t" fill={SERIES.orange} stroke="#fff" strokeWidth={2} barSize={22} isAnimationActive={false} />
              <Bar dataKey="preprocess" stackId="t" fill={SERIES.aqua} stroke="#fff" strokeWidth={2} barSize={22} isAnimationActive={false} />
              <Bar dataKey="inference" stackId="t" fill={SERIES.violet} stroke="#fff" strokeWidth={2} radius={[0, 4, 4, 0]} barSize={22} isAnimationActive={false}>
                <LabelList dataKey="total" position="right" formatter={(v) => formatMs(Number(v))} style={{ fill: CHART.ink, fontSize: 12, fontWeight: 600 }} />
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </ChartCard>

      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-line bg-white px-4 py-3">
        <ul className="min-w-0 flex-1 space-y-1 text-[13px] leading-5 text-muted">
          {data.notes.map((note) => (
            <li key={note} className="flex items-start gap-2">
              <Info className="mt-0.5 size-4 shrink-0 text-brand" aria-hidden />
              <span>{note}</span>
            </li>
          ))}
        </ul>
        <ButtonLink to="/gpu-lab" variant="soft" size="sm" iconRight={ArrowRight}>
          Batch experiments on the CPU vs GPU page
        </ButtonLink>
      </div>
    </div>
  )
}

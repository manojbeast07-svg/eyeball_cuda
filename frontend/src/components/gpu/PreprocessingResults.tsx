import { Microchip, Zap } from 'lucide-react'
import { Bar, BarChart, CartesianGrid, LabelList, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import type { PreprocessingBenchmark, PreprocessMethodResult } from '../../api/types'
import { CHART, SERIES } from '../../lib/colors'
import { formatMs, formatScientific, formatSpeedup } from '../../lib/format'
import { ChartCard } from '../ui/ChartCard'
import { ChartTooltipBox, LegendItem } from '../ui/ChartTooltip'
import { StatTile } from '../ui/StatTile'
import { Term } from '../ui/Term'

interface Row {
  label: string
  decode: number
  transfer: number
  compute: number
  total: number
  method: PreprocessMethodResult
}

/** Below this max error the output is numerically the same tensor as the reference (float32 rounding). */
const EQUIVALENT = 1e-4

export function PreprocessingResults({ data }: { data: PreprocessingBenchmark }) {
  const rows: Row[] = data.methods.map((m) => ({
    label: m.label,
    decode: m.decode_ms ?? 0,
    transfer: m.transfer_ms,
    compute: m.compute_ms,
    total: m.total_ms,
    method: m,
  }))
  const ref = data.methods.find((m) => m.id === 'cpu_reference')
  const custom = data.methods.find((m) => m.id === 'custom_cuda')
  const nvjpeg = data.methods.find((m) => m.id === 'nvjpeg_custom')
  const hasDecode = data.methods.some((m) => m.decode_ms != null)
  const rawMB = (data.image.width * data.image.height * 3) / 2 ** 20

  return (
    <div className="space-y-4">
      <div className="grid gap-3 sm:grid-cols-3">
        {nvjpeg && ref ? (
          <StatTile
            emphasis
            icon={Zap}
            label="File bytes → GPU tensor, fastest path"
            value={formatMs(nvjpeg.total_ms)}
            hint={`nvJPEG + custom kernel: ${formatSpeedup(nvjpeg.speedup_vs_reference_total ?? ref.total_ms / nvjpeg.total_ms)} faster than Pillow + the CPU reference (${formatMs(ref.total_ms)})`}
          />
        ) : (
          <StatTile
            emphasis
            icon={Zap}
            label="Custom kernel compute"
            value={custom ? formatMs(custom.compute_ms) : 'Not run'}
            hint={custom && ref ? `${formatSpeedup(ref.compute_ms / custom.compute_ms)} faster than the CPU reference (${formatMs(ref.compute_ms)})` : 'The kernel was unavailable for this run.'}
          />
        )}
        <StatTile
          label={nvjpeg ? 'Custom kernel compute alone' : 'Including the image transfer'}
          value={nvjpeg ? (custom ? formatMs(custom.compute_ms) : '—') : custom ? formatMs(custom.total_ms) : '—'}
          hint={
            nvjpeg
              ? custom && ref
                ? `${formatSpeedup(ref.compute_ms / custom.compute_ms)} faster than the CPU reference's ${formatMs(ref.compute_ms)}; decoding, not the kernel, now sets the pace.`
                : '—'
              : custom
                ? `${formatMs(custom.transfer_ms)} of that is copying the ${data.image.megapixels} MP raw image to the GPU — now the dominant cost.`
                : '—'
          }
        />
        <StatTile
          label="Kernel vs reference, same pixels"
          value={custom ? formatScientific(custom.max_abs_error) : '—'}
          hint={custom ? (custom.max_abs_error < EQUIVALENT ? 'Float32 rounding only: the same tensor as the CPU reference.' : 'Larger than float32 rounding — investigate.') : '—'}
        />
      </div>

      <ChartCard
        icon={Microchip}
        title="From a full-resolution JPEG to the model's input tensor"
        description={`${data.image.file} · ${data.image.width} × ${data.image.height} px (${data.image.megapixels} MP) → 1 × 3 × ${data.output_size} × ${data.output_size} on the GPU. Median times.`}
        controls={
          <div className="flex flex-wrap gap-x-4 gap-y-1">
            {hasDecode && <LegendItem color={SERIES.blue} label="JPEG decode" />}
            <LegendItem color={SERIES.orange} label="Host → GPU transfer" />
            <LegendItem color={SERIES.violet} label="Preprocessing compute" />
          </div>
        }
        table={{
          caption: 'Preprocessing time per implementation',
          columns: ['Implementation', 'Decode', 'Decoder', 'Transfer', 'Compute', 'Total', 'End-to-end speedup', 'Iterations'],
          rows: data.methods.map((m) => [
            m.label,
            m.decode_ms != null ? formatMs(m.decode_ms) : 'not measured',
            m.decoder ?? '—',
            formatMs(m.transfer_ms),
            formatMs(m.compute_ms),
            formatMs(m.total_ms),
            formatSpeedup(m.speedup_vs_reference_total ?? null),
            m.iterations,
          ]),
        }}
        howToRead={
          <>
            <p>
              Every implementation ends with the tensor the model needs, on the GPU. Bars run from the compressed file: decoding the JPEG, copying
              to the GPU (<Term term="H2D transfer" />) and the preprocessing itself. The CPU methods copy a finished 3 MB tensor; the eager GPU
              methods copy the raw {rawMB.toFixed(1)} MB image; nvJPEG only uploads the compressed file and decodes on the GPU.
            </p>
            <p>
              Once preprocessing takes a fraction of a millisecond, the slowest remaining step is decoding — which is why moving it to the GPU
              matters more than any further kernel tuning. The OpenCV path is a fair, fast CPU baseline.
            </p>
          </>
        }
      >
        <div style={{ height: 56 + rows.length * 48 }}>
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={rows} layout="vertical" margin={{ top: 4, right: 76, bottom: 4, left: 4 }} barCategoryGap={12}>
              <CartesianGrid horizontal={false} stroke={CHART.grid} />
              <XAxis type="number" tick={{ fill: CHART.tick, fontSize: 11 }} tickLine={false} axisLine={{ stroke: CHART.axis }} tickFormatter={(v: number) => `${v} ms`} />
              <YAxis type="category" dataKey="label" width={172} tick={{ fill: CHART.ink, fontSize: 12, fontWeight: 600 }} tickLine={false} axisLine={false} />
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
                        { label: `decode (${row.method.decoder ?? 'not measured'})`, value: formatMs(row.decode), color: SERIES.blue, shape: 'square' },
                        { label: 'transfer', value: formatMs(row.transfer), color: SERIES.orange, shape: 'square' },
                        { label: 'compute', value: formatMs(row.compute), color: SERIES.violet, shape: 'square' },
                      ]}
                      note={row.method.transfer_note}
                    />
                  )
                }}
              />
              <Bar dataKey="decode" stackId="p" fill={SERIES.blue} stroke="#fff" strokeWidth={2} barSize={22} isAnimationActive={false} />
              <Bar dataKey="transfer" stackId="p" fill={SERIES.orange} stroke="#fff" strokeWidth={2} barSize={22} isAnimationActive={false} />
              <Bar dataKey="compute" stackId="p" fill={SERIES.violet} stroke="#fff" strokeWidth={2} radius={[0, 4, 4, 0]} barSize={22} isAnimationActive={false}>
                <LabelList dataKey="total" position="right" formatter={(v) => formatMs(Number(v))} style={{ fill: CHART.ink, fontSize: 12, fontWeight: 600 }} />
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </ChartCard>

    </div>
  )
}

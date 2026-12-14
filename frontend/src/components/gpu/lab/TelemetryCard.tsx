import { Activity, TriangleAlert } from 'lucide-react'
import type { ModelBenchmarkResult } from '../../../api/types'
import { modeLabel, type Pool } from '../../../lib/benchmarkAnalysis'
import { CONFIG_ORDER } from '../../../lib/colors'
import { formatMB, formatNumber } from '../../../lib/format'
import { Card, CardHeader } from '../../ui/Card'
import { DataTable } from '../../ui/DataTable'

const pct = (v: number | null | undefined) => (v != null ? `${formatNumber(v, 0)}%` : '—')

/** GPU telemetry sampled during each GPU mode's timed runs at one batch size — real NVML readings only. */
export function TelemetryCard({ pool, batch }: { pool: Pool; batch: number }) {
  const results = CONFIG_ORDER.map((c) => pool.result(c, batch)?.result).filter((r): r is ModelBenchmarkResult => Boolean(r && r.device === 'cuda'))
  const withData = results.filter((r) => r.telemetry?.available)
  const unavailable = results.find((r) => r.telemetry && !r.telemetry.available)?.telemetry?.reason
  const others = new Map<number, number | null>()
  for (const r of withData) for (const p of r.telemetry?.other_processes ?? []) others.set(p.pid, p.used_mb)
  return (
    <Card className="p-5">
      <CardHeader
        icon={Activity}
        title={`GPU telemetry at batch ${batch}`}
        description="Sampled with NVML during each mode's timed runs. Utilization is device-wide."
      />
      {others.size > 0 && (
        <div role="note" className="mt-4 flex items-start gap-3 rounded-2xl border border-warning/30 bg-warning-soft px-4 py-3 text-sm leading-6 text-warning">
          <TriangleAlert className="mt-1 size-4 shrink-0" aria-hidden />
          <p>
            <strong className="font-semibold">Shared GPU:</strong> {others.size} other process{others.size === 1 ? '' : 'es'} (PID{' '}
            {[...others.entries()].map(([pid, mb]) => `${pid}${mb ? `, ${formatMB(mb)}` : ''}`).join('; ')}) used this GPU during the measurements. Their work
            counts in the utilization below and can add noise to the timings.
          </p>
        </div>
      )}
      {withData.length ? (
        <DataTable
          className="mt-4"
          data={{
            caption: `GPU telemetry during the timed runs at batch ${batch}`,
            columns: ['Mode', 'GPU busy (mean / max)', 'Power (mean / max)', 'Max temp', 'SM clock (mean)', 'Memory used (max)', 'Samples'],
            rows: withData.map((r) => {
              const t = r.telemetry!
              return [
                modeLabel(r),
                `${pct(t.gpu_util_pct?.mean)} / ${pct(t.gpu_util_pct?.max)}`,
                t.power_w?.mean != null ? `${formatNumber(t.power_w.mean, 0)} / ${formatNumber(t.power_w.max, 0)} W` : '—',
                t.temperature_c?.max != null ? `${t.temperature_c.max} °C` : '—',
                t.sm_clock_mhz?.mean != null ? `${formatNumber(t.sm_clock_mhz.mean, 0)} MHz` : '—',
                t.mem_used_mb?.max != null && t.mem_total_mb ? `${formatMB(t.mem_used_mb.max)} of ${formatMB(t.mem_total_mb)}` : '—',
                `${t.samples ?? 0} in ${formatNumber(t.window_ms, 0)} ms`,
              ]
            }),
          }}
        />
      ) : (
        <p className="mt-4 rounded-xl bg-canvas px-4 py-6 text-center text-sm text-muted">
          {unavailable
            ? `Telemetry unavailable: ${unavailable}`
            : results.length
              ? 'These measurements were recorded before telemetry existed.'
              : `No GPU mode measured at batch ${batch} yet.`}
        </p>
      )}
      <p className="mt-3 text-[13px] leading-5 text-muted">
        Short timed loops get only a few samples; NVML utilization is the share of its last sampling period in which any kernel ran, so treat it as a
        rough indicator. The CPU mode is not sampled.
      </p>
    </Card>
  )
}

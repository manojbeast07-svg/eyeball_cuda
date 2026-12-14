import { ArrowRight, Flag } from 'lucide-react'
import { useState } from 'react'
import type { DeviceComparisonResponse } from '../../api/types'
import { formatSpeedup } from '../../lib/format'
import { plainDuration, TIERS, TIER_OF_PATH, TIER_ORDER } from '../../lib/tiers'
import { Button, ButtonLink } from '../ui/Button'
import { Card } from '../ui/Card'
import { SpeedBars } from './SpeedBars'

/** This photo's time from file to grade on the CPU, the basic GPU and the enhanced GPU. */
export function SimpleDeviceComparison({ data }: { data: DeviceComparisonResponse }) {
  const rows = TIER_ORDER.flatMap((tier) => {
    const r = data.results.find((x) => TIER_OF_PATH[x.id] === tier)
    return r ? [{ tier, r }] : []
  })
  const cpu = rows.find((x) => x.tier === 'cpu')?.r
  const enhanced = rows.find((x) => x.tier === 'enhanced')?.r
  const answers = new Set(rows.map((x) => x.r.predicted_class))
  const differing = rows.filter((x) => x.r.predicted_class !== cpu?.predicted_class)
  const [race, setRace] = useState(0)

  if (rows.length < 2 && cpu)
    return (
      <Card className="p-5 text-sm leading-6 text-muted">
        This server has no graphics card, so only the CPU was timed: <strong className="text-ink">{plainDuration(cpu.total_ms)}</strong> for this
        image.
      </Card>
    )

  return (
    <Card className="p-5 sm:p-6">
      <div className="grid gap-8 lg:grid-cols-[1.4fr_1fr]">
        <div className="min-w-0">
          <h3 className="text-[15px] font-bold text-ink">
            {enhanced && cpu
              ? `The enhanced GPU handled this image ${formatSpeedup(enhanced.speedup_vs_cpu_total)} faster than the CPU`
              : 'Time for this image'}
          </h3>
          <p className="mt-1 text-sm text-muted">From opening the file to the final grade, for this one image.</p>
          <div className="mt-5">
            <SpeedBars
              caption="Longer bar = faster. 1 ms is one thousandth of a second."
              rows={rows.map(({ tier, r }) => ({
                tier,
                speed: cpu ? cpu.total_ms / r.total_ms : 1 / r.total_ms,
                value: plainDuration(r.total_ms),
                note: tier === 'cpu' ? 'the starting point' : `${formatSpeedup(r.speedup_vs_cpu_total)} faster than the CPU`,
                ms: r.total_ms,
              }))}
              race={race}
            />
          </div>
          <div className="mt-4 flex flex-wrap items-center gap-3">
            <Button size="sm" variant="soft" icon={Flag} onClick={() => setRace((n) => n + 1)}>
              {race ? 'Race again' : 'Race one image'}
            </Button>
            <p className="min-w-0 flex-1 text-xs text-muted">
              Illustration: each runner takes its measured time for this image, slowed so the CPU takes 3 seconds.
            </p>
          </div>
        </div>
        <div className="space-y-3">
          <div className="rounded-xl bg-canvas px-3.5 py-3 text-sm leading-6 text-muted">
            <strong className="font-semibold text-ink">Same answer?</strong>{' '}
            {answers.size === 1
              ? `Yes: all three said ${rows[0].r.predicted_name}.`
              : `Not quite: ${differing.map((x) => `the ${TIERS[x.tier].name} said ${x.r.predicted_name}`).join(', ')}, the CPU ${cpu?.predicted_name}. A slightly different way of opening the image can tip a close call.`}
          </div>
          <div className="rounded-xl border border-line px-3.5 py-3 text-sm leading-6 text-muted">
            <strong className="font-semibold text-ink">Why such a difference?</strong> The enhanced GPU opens the image on the graphics card itself, uses
            lighter maths and plans its work in advance.
          </div>
          <ButtonLink to="/gpu-lab" variant="soft" size="sm" iconRight={ArrowRight}>
            See the full speed test
          </ButtonLink>
        </div>
      </div>
    </Card>
  )
}

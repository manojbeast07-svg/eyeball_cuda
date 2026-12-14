import { motion } from 'framer-motion'
import { ArrowRight, Check, CircleAlert, LoaderCircle, Play, RotateCcw } from 'lucide-react'
import { useEffect, useState } from 'react'
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import type { BenchmarkRun, LadderRungId, LadderStep, SizePoint, SpeedTierId } from '../../api/types'
import { useSpeedTest } from '../../hooks/useSpeedTest'
import { useSystemStatus } from '../../hooks/useSystemStatus'
import { CHART } from '../../lib/colors'
import { formatSpeedup, timeAgo } from '../../lib/format'
import { RUNGS, rungColor } from '../../lib/rungs'
import { plainDuration, TIERS, TIER_ORDER } from '../../lib/tiers'
import { SectionHeading } from '../layout/PageHeader'
import { Button } from '../ui/Button'
import { Card } from '../ui/Card'
import { ChartCard } from '../ui/ChartCard'
import { ChartTooltipBox, LegendItem } from '../ui/ChartTooltip'
import { ScanSweep } from '../ui/ScanSweep'
import { Segmented } from '../ui/Segmented'
import { Spinner } from '../ui/Spinner'
import { ErrorState } from '../ui/States'
import { cn } from '../ui/cn'
import { Tilt } from '../motion/Tilt'

function useElapsedSeconds(startIso: string | null | undefined): number {
  const [now, setNow] = useState(() => Date.now())
  useEffect(() => {
    if (!startIso) return
    const t = window.setInterval(() => setNow(Date.now()), 500)
    return () => window.clearInterval(t)
  }, [startIso])
  return startIso ? Math.max(0, Math.round((now - new Date(startIso).getTime()) / 1000)) : 0
}

function stepLabel(run: BenchmarkRun): string | null {
  const step = run.steps.find((s) => s.status === 'running')
  if (!step) return null
  const index = run.steps.indexOf(step) + 1
  const what = step.rung ? RUNGS.find((r) => r.id === step.rung)?.name ?? step.label : `images of ${step.size} × ${step.size} pixels`
  return `Measurement ${index} of ${run.steps.length}: ${what}`
}

function WhatWeCompare() {
  return (
    <ol className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3 2xl:grid-cols-6">
      {RUNGS.map((rung, i) => (
        <motion.li
          key={rung.id}
          className="relative"
          initial={{ opacity: 0, y: 14 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true, margin: '-40px' }}
          transition={{ delay: i * 0.07, duration: 0.35 }}
        >
          <Tilt max={6} className="h-full rounded-[18px]">
          <Card className="group flex h-full flex-col p-4">
            <div className="flex items-center justify-between">
              <span
                className="grid size-10 place-items-center rounded-xl text-white transition-transform duration-300 group-hover:-rotate-12 group-hover:scale-110 motion-reduce:transform-none"
                style={{ background: rungColor(rung.id) }}
              >
                <rung.icon className="size-5" aria-hidden />
              </span>
              <span className="font-display text-2xl font-extrabold text-[#ebe4f7]">{i + 1}</span>
            </div>
            <h3 className="mt-3 text-[14px] font-bold text-ink">{rung.name}</h3>
            <p className="mt-1 flex-1 text-[13px] leading-5 text-muted">{rung.text}</p>
            {rung.id === 'compile' && (
              <span className="mt-3 self-start rounded-full bg-lavender px-2 py-0.5 text-[11px] font-semibold text-brand-deep">= Enhanced GPU</span>
            )}
          </Card>
          </Tilt>
          {i < RUNGS.length - 1 && (
            <span aria-hidden className="absolute -right-3 top-1/2 z-10 hidden size-6 -translate-y-1/2 place-items-center rounded-full border border-line bg-white text-brand 2xl:grid">
              <ArrowRight className="size-3" />
            </span>
          )}
        </motion.li>
      ))}
    </ol>
  )
}

type GuideState = 'done' | 'active' | 'todo'

/** The page's four steps with live status; each jumps to its section. */
function Guide({ items }: { items: { id: string; title: string; status: string; state: GuideState }[] }) {
  return (
    <nav aria-label="Steps on this page" className="z-20 mb-10 md:sticky md:top-3">
      <Card className="bg-white/95 p-2 backdrop-blur">
        <ol className="grid grid-cols-2 gap-1 md:grid-cols-4">
          {items.map((item, i) => (
            <li key={item.id}>
              <a
                href={`#${item.id}`}
                className="flex items-center gap-2.5 rounded-xl px-3 py-2 transition-colors hover:bg-lavender focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-brand/40"
              >
                <span
                  className={cn(
                    'grid size-7 shrink-0 place-items-center rounded-full text-[12px] font-bold',
                    item.state === 'done' && 'bg-success text-white',
                    item.state === 'active' && 'bg-brand text-white',
                    item.state === 'todo' && 'bg-canvas text-muted ring-1 ring-line',
                  )}
                >
                  {item.state === 'done' ? (
                    <Check className="size-3.5" strokeWidth={3} aria-hidden />
                  ) : item.state === 'active' && item.status.startsWith('Running') ? (
                    <LoaderCircle className="size-3.5 animate-spin" aria-hidden />
                  ) : (
                    i + 1
                  )}
                </span>
                <span className="min-w-0">
                  <span className="block truncate text-[13px] font-semibold text-ink">{item.title}</span>
                  <span className="block truncate text-[11px] text-muted">{item.status}</span>
                </span>
              </a>
            </li>
          ))}
        </ol>
      </Card>
    </nav>
  )
}

function Ladder({ run }: { run: BenchmarkRun | null }) {
  const measured = run?.ladder?.steps ?? []
  const byId = new Map<LadderRungId, LadderStep>(measured.map((s) => [s.id, s]))
  const max = Math.max(...measured.map((s) => s.images_per_second), 1e-9)
  const statusOf = (id: LadderRungId) => run?.steps.find((s) => s.rung === id)
  const cpuMs = byId.get('cpu')?.ms_per_image
  // Both ratios from the same measured times, so they round consistently.
  const ratios = (i: number, m: LadderStep): string => {
    const prev = byId.get(RUNGS[i - 1]?.id)
    const vsCpu = cpuMs ? `${formatSpeedup(cpuMs / m.ms_per_image)} faster than the CPU` : null
    if (!prev || prev.id === 'cpu') return vsCpu ?? ''
    return [`${formatSpeedup(prev.ms_per_image / m.ms_per_image)} faster than the step before`, vsCpu].filter(Boolean).join(' · ')
  }
  const last = byId.get('compile')
  const differing = last?.agreement_vs_reference != null && last.compared_images ? Math.round((1 - last.agreement_vs_reference) * last.compared_images) : null

  return (
    <Card className="p-5 sm:p-6">
      <ol className="space-y-5">
        {RUNGS.map((rung, i) => {
          const m = byId.get(rung.id)
          const step = statusOf(rung.id)
          return (
            <li key={rung.id} className="grid gap-x-5 gap-y-2 md:grid-cols-[minmax(0,1fr)_minmax(0,1.15fr)] md:items-center">
              <div className="flex min-w-0 gap-3">
                <span
                  className={cn(
                    'mt-0.5 grid size-7 shrink-0 place-items-center rounded-full text-[12px] font-bold',
                    m ? 'text-white' : 'bg-canvas text-muted ring-1 ring-line',
                  )}
                  style={m ? { background: rungColor(rung.id) } : undefined}
                >
                  {i + 1}
                </span>
                <div className="min-w-0">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="text-[14px] font-bold text-ink">{rung.name}</span>
                    {rung.id === 'compile' && (
                      <span className="rounded-full bg-lavender px-2 py-0.5 text-[11px] font-semibold text-brand-deep">= Enhanced GPU</span>
                    )}
                  </div>
                  <p className="mt-0.5 text-[13px] leading-5 text-muted">{rung.tagline}</p>
                </div>
              </div>
              <div className="min-w-0 md:pl-0 pl-10">
                {m ? (
                  <div title={`${rung.name}: ${plainDuration(m.ms_per_image)} per image, ${m.images_per_second} images per second`}>
                    <div className="h-5 rounded-r-[4px] bg-canvas" aria-hidden>
                      <motion.div
                        className="h-full rounded-r-[4px]"
                        style={{ background: rungColor(rung.id) }}
                        initial={{ width: '0%' }}
                        animate={{ width: `${Math.max((m.images_per_second / max) * 100, 1.2)}%` }}
                        transition={{ type: 'spring', stiffness: 90, damping: 18, delay: 0.08 * i }}
                      />
                    </div>
                    <div className="mt-1 flex flex-wrap items-baseline gap-x-2 text-[13px]">
                      <span className="font-bold tabular text-ink">{plainDuration(m.ms_per_image)} per image</span>
                      <span className="text-muted">
                        {rung.id === 'cpu' ? 'the starting point' : ratios(i, m)}
                      </span>
                    </div>
                  </div>
                ) : step?.status === 'running' ? (
                  <p className="flex items-center gap-2 text-[13px] font-semibold text-brand">
                    <LoaderCircle className="size-4 animate-spin" aria-hidden /> Measuring…
                  </p>
                ) : step?.status === 'failed' ? (
                  <p className="flex items-start gap-2 text-[13px] text-danger">
                    <CircleAlert className="mt-0.5 size-4 shrink-0" aria-hidden /> Could not be measured: {step.error}
                  </p>
                ) : (
                  <div className="h-5 rounded-r-[4px] border border-dashed border-line-strong" aria-label="Not measured yet" />
                )}
              </div>
            </li>
          )
        })}
      </ol>
      {last && (
        <p className="mt-6 rounded-xl bg-canvas px-3.5 py-3 text-sm leading-6 text-muted">
          <strong className="font-semibold text-ink">Same answers?</strong>{' '}
          {differing === 0
            ? 'Yes: every step gave the same grade as the basic GPU for every image.'
            : `Almost always: the enhanced GPU gave the same grade as the basic GPU for ${last.compared_images! - differing!} of ${last.compared_images} images. Opening images on the graphics card decodes them very slightly differently, which can tip a close call.`}
        </p>
      )}
    </Card>
  )
}

type SizeView = 'time' | 'times'

function SizeChart({ points }: { points: SizePoint[] }) {
  const [view, setView] = useState<SizeView>('time')
  const sorted = [...points].sort((a, b) => a.size - b.size)
  const rows = sorted.map((p) => ({
    size: p.size,
    cpu: view === 'time' ? p.tiers.cpu.ms_per_image : 1,
    basic: view === 'time' ? p.tiers.basic.ms_per_image : (p.tiers.basic.speedup_vs_cpu ?? 0),
    enhanced: view === 'time' ? p.tiers.enhanced.ms_per_image : (p.tiers.enhanced.speedup_vs_cpu ?? 0),
    point: p,
  }))
  const ratios = sorted.map((p) => p.tiers.enhanced.speedup_vs_cpu ?? 0)
  const small = sorted[0]
  const large = sorted[sorted.length - 1]
  const saved = (p: SizePoint) => plainDuration(p.tiers.cpu.ms_per_image - p.tiers.enhanced.ms_per_image)
  // Round steps: every 0.5 s of time, or every 50× of speed-up.
  const step = view === 'time' ? 500 : 50
  const top = Math.max(step, Math.ceil(Math.max(...rows.flatMap((r) => [r.cpu, r.basic, r.enhanced])) / step) * step)
  const yTicks = Array.from({ length: top / step + 1 }, (_, i) => i * step)
  const yFormat = (v: number) => (view === 'times' ? `${v}×` : `${(v / 1000).toFixed(v % 1000 === 0 ? 0 : 1)} s`)

  return (
    <ChartCard
      title={view === 'time' ? 'Time to grade one image, by image size' : 'How many times faster than the CPU, by image size'}
      description={
        sorted.length > 1
          ? `The enhanced GPU is ${Math.round(Math.min(...ratios))}–${Math.round(Math.max(...ratios))}× faster than the CPU at every size. The CPU's time grows with the number of pixels, so the time saved per image grows from ${saved(small)} at ${small.size} px to ${saved(large)} at ${large.size} px.`
          : 'More sizes appear as they are measured.'
      }
      controls={
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap gap-x-4 gap-y-1">
            {TIER_ORDER.map((id) => (
              <LegendItem key={id} color={TIERS[id].color} label={TIERS[id].name} shape="line" />
            ))}
          </div>
          <Segmented
            size="sm"
            label="Chart shows"
            value={view}
            onChange={setView}
            options={[
              { value: 'time', label: 'Time per image' },
              { value: 'times', label: 'Times faster' },
            ]}
          />
        </div>
      }
      table={{
        caption: 'Time to grade one image by image size (16 images at a time)',
        columns: ['Image size', 'CPU', 'Basic GPU', 'Enhanced GPU', 'Enhanced vs CPU'],
        rows: sorted.map((p) => [
          `${p.size} × ${p.size} px`,
          plainDuration(p.tiers.cpu.ms_per_image),
          plainDuration(p.tiers.basic.ms_per_image),
          plainDuration(p.tiers.enhanced.ms_per_image),
          formatSpeedup(p.tiers.enhanced.speedup_vs_cpu),
        ]),
      }}
      howToRead={
        <>
          <p>
            Each line is one way of running the AI and each point one image size, from {small?.size} to {large?.size} pixels per side.
            {view === 'time'
              ? ' Lower is faster. The CPU line climbs steeply because an image twice as wide has four times as many pixels; the two graphics-card lines stay near the bottom because their times are only milliseconds.'
              : ' Higher is faster. The CPU is the baseline at 1×.'}
          </p>
          <p>The AI works at each image’s own size, so these timings measure speed only: its answers are reliable at its trained size of 1024 px.</p>
        </>
      }
    >
      <div className="h-[300px]">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={rows} margin={{ top: 12, right: 20, bottom: 8, left: 4 }}>
            <CartesianGrid vertical={false} stroke={CHART.grid} />
            <XAxis
              dataKey="size"
              type="number"
              domain={['dataMin', 'dataMax']}
              ticks={sorted.map((p) => p.size)}
              tick={{ fill: CHART.tick, fontSize: 11 }}
              tickLine={false}
              axisLine={{ stroke: CHART.axis }}
              tickFormatter={(v: number) => `${v}`}
              label={{ value: 'image size (pixels per side)', position: 'insideBottomRight', offset: -4, fill: CHART.tick, fontSize: 11 }}
            />
            <YAxis
              domain={[0, top]}
              ticks={yTicks}
              tick={{ fill: CHART.tick, fontSize: 11 }}
              tickLine={false}
              axisLine={false}
              width={48}
              tickFormatter={yFormat}
            />
            <Tooltip
              cursor={{ stroke: CHART.axis }}
              content={({ active, payload }) => {
                const row = payload?.[0]?.payload as (typeof rows)[number] | undefined
                if (!active || !row) return null
                const t = row.point.tiers
                return (
                  <ChartTooltipBox
                    title={`${row.size} × ${row.size} px image`}
                    rows={(['cpu', 'basic', 'enhanced'] as SpeedTierId[]).map((id) => ({
                      label: TIERS[id].name,
                      value: `${plainDuration(t[id].ms_per_image)}${id === 'cpu' ? '' : ` · ${formatSpeedup(t[id].speedup_vs_cpu)}`}`,
                      color: TIERS[id].color,
                      shape: 'line' as const,
                    }))}
                  />
                )
              }}
            />
            {TIER_ORDER.map((id) => (
              <Line
                key={id}
                type="monotone"
                dataKey={id}
                name={TIERS[id].name}
                stroke={TIERS[id].color}
                strokeWidth={2}
                dot={{ r: 4, stroke: '#fff', strokeWidth: 2, fill: TIERS[id].color }}
                activeDot={{ r: 5, stroke: '#fff', strokeWidth: 2 }}
                isAnimationActive={false}
              />
            ))}
          </LineChart>
        </ResponsiveContainer>
      </div>
    </ChartCard>
  )
}

export function SimpleSpeedTest() {
  const test = useSpeedTest()
  const { status } = useSystemStatus()
  const run = test.run
  const elapsed = useElapsedSeconds(test.live?.started_at ?? test.live?.created_at)
  const running = Boolean(test.live) || test.starting
  const done = test.live ? test.live.progress.completed : 0
  const total = test.live ? test.live.progress.total : 0
  const points = run?.sizes?.points ?? []
  const ladder = run?.ladder
  const hasResults = Boolean(ladder?.steps.length || points.length)

  const rungsDone = ladder?.steps.length ?? 0
  // The scan sweep sits on whichever box is being measured right now: the six ways first, then the photo sizes.
  const pending = (config: string) => test.live?.steps.some((s) => s.config === config && (s.status === 'waiting' || s.status === 'running'))
  const ladderScanning = running && (!test.live || Boolean(pending('ladder')))
  const sizesScanning = running && Boolean(test.live) && !pending('ladder') && Boolean(pending('sizes'))
  const sizesDone = points.length
  const guide = [
    { id: 'compare', title: 'What we compare', status: 'CPU, GPU and 4 speed-ups', state: 'done' as GuideState },
    {
      id: 'run',
      title: 'Run the test',
      status: running ? `Running… ${elapsed} s` : run?.finished_at ? `Last run ${timeAgo(run.finished_at)}` : 'About 2–3 minutes',
      state: (running ? 'active' : hasResults ? 'done' : 'active') as GuideState,
    },
    {
      id: 'ladder',
      title: 'Each speed-up',
      status: rungsDone ? `${rungsDone} of ${RUNGS.length} measured` : 'Waiting for the test',
      state: (rungsDone === RUNGS.length ? 'done' : rungsDone ? 'active' : 'todo') as GuideState,
    },
    {
      id: 'sizes',
      title: 'Bigger images',
      status: sizesDone ? `${sizesDone} image sizes measured` : 'Waiting for the test',
      state: (sizesDone && !running ? 'done' : sizesDone ? 'active' : 'todo') as GuideState,
    },
  ]

  return (
    <div>
      <Guide items={guide} />
      <div className="below-sticky-guide space-y-16">
        <section aria-labelledby="compare">
          <SectionHeading
            id="compare"
            step="Step 1 · What we compare"
            title="From the CPU to the enhanced GPU, one speed-up at a time"
            description="Six ways to run the same AI on the same images. Each one keeps everything before it and adds one improvement."
          />
          <WhatWeCompare />
        </section>

        <section aria-labelledby="run">
          <SectionHeading
            id="run"
            step="Step 2 · Run the test"
            title="Measure all six on this server"
            description="The test grades real eye images, always 16 at a time: first each of the six ways above, then the CPU, the basic GPU and the enhanced GPU on images from 256 to 2048 pixels wide. It takes about 2–3 minutes."
          />
          <Card className="p-5 sm:p-6">
            <div className="flex flex-wrap items-center justify-between gap-4">
              <p className="min-w-0 max-w-2xl text-sm leading-6 text-muted" aria-live="polite">
                {running && test.live
                  ? (stepLabel(test.live) ?? 'Starting…')
                  : (test.blockedReason ??
                    (run?.finished_at
                      ? `Last measured ${timeAgo(run.finished_at)}${status?.hardware.cuda.available ? ` on the ${status.hardware.cuda.name}` : ''}. Every number below comes from that run.`
                      : 'No measurements yet: press the button to run the test.'))}
              </p>
              <Button
                icon={hasResults ? RotateCcw : Play}
                onClick={() => void test.start()}
                loading={running}
                disabled={running || Boolean(test.blockedReason)}
              >
                {running ? 'Measuring…' : hasResults ? 'Run the test again' : 'Run the test'}
              </Button>
            </div>
            {running && test.live && (
              <div className="mt-4">
                <div className="flex justify-between text-[12px] text-muted">
                  <span>
                    {done} of {total} measurements
                  </span>
                  <span className="tabular">{elapsed} s</span>
                </div>
                <div className="mt-1.5 h-1.5 overflow-hidden rounded-full bg-canvas" aria-hidden>
                  <div className="h-full rounded-full bg-brand transition-[width] duration-500" style={{ width: `${total ? (done / total) * 100 : 0}%` }} />
                </div>
              </div>
            )}
            {test.error && <ErrorState compact className="mt-4" message={test.error} />}
          </Card>
        </section>

        <section aria-labelledby="ladder">
          <SectionHeading
            id="ladder"
            step="Step 3 · Results"
            title="Each speed-up, one at a time"
            description={`The same ${ladder?.gpu_photos ?? 48} eye images (${ladder?.median_megapixels ?? 12} megapixels each), 16 at a time, at the AI's own size of ${ladder?.image_size ?? 1024} × ${ladder?.image_size ?? 1024} pixels. Longer bar = faster.`}
          />
          {test.loading ? (
            <Spinner label="Loading the latest test…" />
          ) : (
            <div className="relative rounded-[1.25rem]">
              <Ladder run={run} />
              {ladderScanning && <ScanSweep label="MEASURING…" labelPosition="top" />}
            </div>
          )}
        </section>

        <section aria-labelledby="sizes">
          <SectionHeading
            id="sizes"
            step="Step 4 · Bigger images"
            title="The bigger the image, the more time the GPU saves"
            description="The CPU, the basic GPU and the enhanced GPU on images from 256 to 2048 pixels wide, 16 images at a time, from opening each file to the final grade."
          />
          {points.length ? (
            <div className="relative rounded-[1.25rem]">
              <SizeChart points={points} />
              {sizesScanning && <ScanSweep label="MEASURING IMAGE SIZES…" labelPosition="top" />}
            </div>
          ) : (
            <Card className={cn('relative p-5 text-sm text-muted', sizesScanning && 'min-h-48')}>
              {sizesScanning ? (
                <span className="sr-only">Measuring the image sizes…</span>
              ) : running ? (
                'The image sizes are measured after the six ways in step 3…'
              ) : (
                'Run the test (step 2) to draw this chart.'
              )}
              {sizesScanning && <ScanSweep label="MEASURING IMAGE SIZES…" />}
            </Card>
          )}
        </section>
      </div>
    </div>
  )
}

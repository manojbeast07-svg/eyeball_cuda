import { animate, AnimatePresence, LayoutGroup, motion, useReducedMotion } from 'framer-motion'
import {
  ArrowRight,
  CircleCheck,
  Boxes,
  Combine,
  Cpu,
  Flag,
  Layers,
  MemoryStick,
  Microchip,
  Play,
  Repeat,
  RotateCcw,
  Sigma,
  Square,
  Trophy,
  TrendingUp,
  Zap,
  type LucideIcon,
} from 'lucide-react'
import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import type { BenchmarkConfigId, BenchmarkOptions, BenchmarkRequest, ModelBenchmarkResult, ModelConfigId, NoiseRule } from '../../../api/types'
import type { BenchmarkLab } from '../../../hooks/useBenchmarkLab'
import { compareResults, DEFAULT_NOISE_RULE, mergePool, modeFor, switchesFor } from '../../../lib/benchmarkAnalysis'
import { CONFIG_COLORS } from '../../../lib/colors'
import { formatMB, formatMs, formatNumber, formatPercent, formatSpeedup } from '../../../lib/format'
import { Button } from '../../ui/Button'
import { Card } from '../../ui/Card'
import { ChartCard } from '../../ui/ChartCard'
import { ScanSweep } from '../../ui/ScanSweep'
import { Segmented } from '../../ui/Segmented'
import { cn } from '../../ui/cn'
import { Burst, Sheen } from '../../motion/Bits'
import { Tilt } from '../../motion/Tilt'
import { BatchTiles, GainBurst, ImageDeck, OptimizationExplainer } from './ShowcaseMotion'
import { Wavefront, type WaveMode } from './Wavefront'

type Opt = 'fp16' | 'fusion' | 'fold' | 'groups' | 'graphs'

// In this order each one builds on the ones before it, so adding them 1 → 5 speeds the GPU up at every step (measured
// at batch 4 and above on the L40S: each removes the bottleneck the previous one exposed).
const OPTS: { id: Opt; name: string; plain: string; icon: LucideIcon }[] = [
  { id: 'fp16', name: '16-bit numbers', plain: 'FP16: half-size numbers, half the memory traffic', icon: Sigma },
  { id: 'fusion', name: 'Merged steps', plain: 'kernel fusion: small steps merged into bigger ones', icon: Combine },
  { id: 'fold', name: 'Folded layers', plain: 'BatchNorm folding: 49 normalization layers baked into the layers before them', icon: Layers },
  { id: 'groups', name: 'Cache-sized groups', plain: 'a few images at a time, so the data stays in the on-chip cache', icon: Boxes },
  { id: 'graphs', name: 'Recorded replay', plain: 'CUDA Graphs: the work recorded once, replayed in one go', icon: Repeat },
]

const configFor = (on: ReadonlySet<Opt>) =>
  modeFor(on.has('fp16') ? 'fp16' : 'fp32', on.has('graphs'), on.has('fusion'), on.has('fold'), on.has('groups'))

function enhancedName(on: ReadonlySet<Opt>): string {
  if (!on.size) return 'No optimizations yet'
  if (on.size === OPTS.length) return 'All five optimizations'
  return OPTS.filter((o) => on.has(o.id)).map((o) => o.name).join(' + ')
}

/** The illustration shown while a configuration is measured (shape only: never progress or timing). */
function waveFor(config: BenchmarkConfigId | undefined): WaveMode {
  if (!config || config === 'cpu_fp32') return 'cpu'
  const sw = switchesFor(config as ModelConfigId)
  if (!sw) return 'gpu'
  if (sw.graphs && sw.fusion) return 'stacked'
  if (sw.graphs) return 'graphs'
  if (sw.fusion) return 'fusion'
  return sw.math === 'fp32' ? 'gpu' : 'reduced'
}

const RACE_SECONDS = [5, 10, 15, 20]

/** The optimizations a GPU mode contains (empty for the basic GPU). */
function optsOf(config: ModelConfigId): Set<Opt> {
  const sw = switchesFor(config)
  const set = new Set<Opt>()
  if (!sw) return set
  if (sw.math === 'fp16') set.add('fp16')
  if (sw.fusion) set.add('fusion')
  if (sw.fold) set.add('fold')
  if (sw.groups) set.add('groups')
  if (sw.graphs) set.add('graphs')
  return set
}

/** "+ 16-bit numbers + Merged steps", "− Recorded replay": what changed since the previous step. */
function changeLabel(prev: ModelConfigId, next: ReadonlySet<Opt>): string {
  const before = optsOf(prev)
  const parts = [
    ...OPTS.filter((o) => next.has(o.id) && !before.has(o.id)).map((o) => `+ ${o.name}`),
    ...OPTS.filter((o) => !next.has(o.id) && before.has(o.id)).map((o) => `− ${o.name}`),
  ]
  return parts.length ? parts.join(' ') : 'Same mix, measured again'
}

interface JourneyStep {
  config: ModelConfigId
  change: string
}

/** Animates a number to a new value (instant with reduced motion). */
function CountUp({ value, format }: { value: number; format: (v: number) => string }) {
  const reduce = useReducedMotion()
  const [shown, setShown] = useState(value)
  const from = useRef(value)
  useEffect(() => {
    if (reduce) {
      setShown(value)
      from.current = value
      return
    }
    const controls = animate(from.current, value, { duration: 0.9, ease: 'easeOut', onUpdate: setShown })
    from.current = value
    return () => controls.stop()
  }, [value, reduce])
  return <>{format(shown)}</>
}

function Verdict({ base, result, rule, against }: { base?: ModelBenchmarkResult; result?: ModelBenchmarkResult; rule: NoiseRule; against: string }) {
  if (!base || !result) return null
  const c = compareResults(base, result, rule)
  if (!c || c.verdict === 'invalid') return null
  if (c.verdict === 'within_noise') return <span className="text-muted">≈ {against} (within noise)</span>
  const faster = c.verdict === 'faster'
  return (
    <span className={faster ? 'text-ink' : 'text-warning'}>
      <strong className="font-extrabold">
        <CountUp value={faster ? (c.speedup ?? 1) : 1 / (c.speedup ?? 1)} format={formatSpeedup} />
      </strong>{' '}
      {faster ? 'faster' : 'slower'} than {against}
    </span>
  )
}

/** Photos per second against the fastest lane measured so far (linear, so the CPU's bar is honestly tiny). */
function SpeedBar({ value, max, color }: { value: number; max: number; color: string }) {
  return (
    <div className="mt-3">
      <div className="relative h-2.5 overflow-hidden rounded-r-[4px] bg-canvas" aria-hidden>
        <motion.div
          className="h-full rounded-r-[4px]"
          style={{ background: color }}
          initial={{ width: 0 }}
          animate={{ width: `${Math.max((value / max) * 100, 0.6)}%` }}
          transition={{ type: 'spring', stiffness: 90, damping: 18 }}
        />
        <Sheen key={value} delay={0.7} />
      </div>
      <p className="mt-1 text-xs text-muted">speed, compared with the fastest lane</p>
    </div>
  )
}

const share = (x: number) => formatPercent(x, x < 0.01 ? 1 : 0)

/** Peak GPU memory of a measurement, with its share of the card. Never shown as zero when it was not measured. */
function MemoryLine({ result, capacityMb }: { result?: ModelBenchmarkResult; capacityMb: number | null }) {
  if (!result) return null
  if (result.peak_memory_mb == null) return <p className="text-muted">Peak memory: not tracked on the CPU</p>
  return (
    <p className="text-ink">
      <MemoryStick className="mr-1.5 inline size-4 align-[-3px] text-brand" aria-hidden />
      Peak GPU memory: <strong className="font-semibold">{formatMB(result.peak_memory_mb)}</strong>
      {capacityMb ? <span className="text-muted"> · {share(result.peak_memory_mb / capacityMb)} of the card</span> : null}
    </p>
  )
}

/** Peak GPU memory of every measured GPU step, against the card's capacity (animated bars, with a table view). */
function MemoryChart({ rows, capacityMb }: { rows: { label: string; result: ModelBenchmarkResult }[]; capacityMb: number | null }) {
  const measured = rows.filter((r) => r.result.peak_memory_mb != null)
  if (!measured.length) return null
  const top = capacityMb ?? Math.max(...measured.map((r) => r.result.peak_memory_mb ?? 0), 1)
  return (
    <ChartCard
      title="GPU memory used"
      icon={MemoryStick}
      description={`Peak memory each step needed on the graphics card${capacityMb ? `; a full bar is the card's ${formatMB(capacityMb)}` : ''}.`}
      table={{
        caption: 'Peak GPU memory per step',
        columns: ['Step', 'Mode', 'Peak GPU memory', 'Share of the card'],
        align: ['left', 'left', 'right', 'right'],
        rows: measured.map((r) => [r.label, r.result.label, formatMB(r.result.peak_memory_mb), capacityMb ? share((r.result.peak_memory_mb ?? 0) / capacityMb) : '—']),
      }}
      howToRead={
        <p>
          Each bar is the most memory the step needed at once, including the AI&apos;s weights, measured on this server. Bigger batches need more; 16-bit
          numbers need about half the space of 32-bit ones; cache-sized groups only ever hold a couple of images&apos; working memory, whatever the batch
          size; recorded replay keeps its own copy of that working memory.
        </p>
      }
    >
      <ul className="space-y-3">
        <AnimatePresence initial={false}>
          {measured.map((r, i) => {
            const mb = r.result.peak_memory_mb ?? 0
            return (
              <motion.li
                key={`${i}-${r.result.config}`}
                layout
                initial={{ opacity: 0, x: -8 }}
                animate={{ opacity: 1, x: 0 }}
                exit={{ opacity: 0 }}
                className="grid grid-cols-[minmax(0,11rem)_minmax(0,1fr)] items-center gap-3"
              >
                <span className="truncate text-[13px] font-semibold text-ink" title={r.label}>
                  {r.label}
                </span>
                <span className="min-w-0">
                  <span className="block h-5 overflow-hidden rounded-r-[4px] bg-canvas" aria-hidden>
                    <motion.span
                      className="block h-full rounded-r-[4px]"
                      style={{ background: CONFIG_COLORS[r.result.config] }}
                      initial={{ width: 0 }}
                      animate={{ width: `${Math.max((mb / top) * 100, 0.8)}%` }}
                      transition={{ type: 'spring', stiffness: 90, damping: 18, delay: 0.05 * i }}
                    />
                  </span>
                  <span className="mt-0.5 block text-xs text-muted">
                    {formatMB(mb)}
                    {capacityMb ? ` · ${share(mb / capacityMb)} of the card` : ''}
                  </span>
                </span>
              </motion.li>
            )
          })}
        </AnimatePresence>
      </ul>
    </ChartCard>
  )
}

function Lane({
  title,
  subtitle,
  icon: Icon,
  color,
  result,
  maxIps,
  measuring,
  wave,
  note,
  badges,
  deck,
  overlay,
  children,
}: {
  title: string
  subtitle: string
  icon: LucideIcon
  color: string
  result?: ModelBenchmarkResult
  maxIps: number
  measuring: boolean
  wave: WaveMode
  note?: string | null
  badges?: ReactNode
  /** The random images this measurement graded (its run's draw), dealt in as thumbnails. */
  deck?: { ids?: (string | null)[] | null; names: string[]; key: string } | null
  /** Shown over the lane (the gain burst). */
  overlay?: ReactNode
  children?: ReactNode
}) {
  return (
    <Tilt max={3} className="h-full rounded-[18px]">
    <Card className="relative flex h-full flex-col p-5 lg:min-h-[280px]">
      {measuring && <ScanSweep label="MEASURING…" labelPosition="top" />}
      {overlay}
      <div className="flex items-center gap-2.5">
        <motion.span
          className={cn('grid size-10 shrink-0 place-items-center rounded-xl text-white', measuring && 'animate-pulse-soft motion-reduce:animate-none')}
          animate={{ backgroundColor: color }}
          transition={{ duration: 0.4 }}
          style={{ backgroundColor: color }}
        >
          <Icon className="size-5" aria-hidden />
        </motion.span>
        <div className="min-w-0">
          <h3 className="text-[15px] font-bold text-ink">{title}</h3>
          <p className="truncate text-[13px] text-muted">{subtitle}</p>
        </div>
      </div>
      {badges && <div className="mt-2.5 flex min-h-7 flex-wrap gap-1.5">{badges}</div>}
      {measuring ? (
        <div className="mt-4 flex-1">
          <Wavefront mode={wave} className="max-w-full" />
          <p className="mt-2 text-xs text-muted">Illustration of the kind of work running: not progress, not timing.</p>
        </div>
      ) : result ? (
        <motion.div key={`${result.config}-${result.measured_at}`} initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} className="mt-4 flex-1">
          <p className="text-3xl font-extrabold tracking-tight text-ink">
            <CountUp value={result.per_image_ms} format={(v) => formatMs(v)} />
            <span className="ml-1.5 text-sm font-semibold text-muted">per image</span>
          </p>
          <p className="tabular mt-0.5 text-sm text-muted">
            <CountUp value={result.throughput_ips} format={(v) => formatNumber(v, v < 10 ? 1 : 0)} /> images per second
          </p>
          <SpeedBar value={result.throughput_ips} max={maxIps} color={color} />
          <div className="mt-3 space-y-1 text-sm">{children}</div>
          {deck?.names.length ? <ImageDeck ids={deck.ids} names={deck.names} drawKey={deck.key} /> : null}
        </motion.div>
      ) : (
        <p className="mt-4 flex-1 text-sm leading-6 text-muted">{note ?? 'Not measured yet.'}</p>
      )}
    </Card>
    </Tilt>
  )
}

/** Speed-up over the CPU for each step, on a ×10-per-line scale, with a growth line drawn through the columns. */
/** Size of an element in CSS pixels, kept up to date (for drawing an SVG line in real pixel coordinates). */
function useSize<T extends HTMLElement>() {
  const ref = useRef<T>(null)
  const [size, setSize] = useState({ w: 0, h: 0 })
  useEffect(() => {
    const el = ref.current
    if (!el) return
    const ro = new ResizeObserver(([e]) => setSize({ w: e.contentRect.width, h: e.contentRect.height }))
    ro.observe(el)
    return () => ro.disconnect()
  }, [])
  return [ref, size] as const
}

function Journey(props: { steps: { step: JourneyStep; result: ModelBenchmarkResult }[]; cpu?: ModelBenchmarkResult; rule: NoiseRule }) {
  if (!props.cpu || props.steps.length < 2) return null
  return <JourneyChart {...props} cpu={props.cpu} />
}

function JourneyChart({ steps, cpu, rule }: { steps: { step: JourneyStep; result: ModelBenchmarkResult }[]; cpu: ModelBenchmarkResult; rule: NoiseRule }) {
  const [plot, size] = useSize<HTMLDivElement>()
  const reduce = useReducedMotion()
  // Pointing at a column spotlights it (the others dim) and shows its measured time.
  const [focus, setFocus] = useState<number | null>(null)
  const rows = steps.map(({ step, result }, i) => {
    const vsCpu = cpu.latency_ms.median / result.latency_ms.median
    const prev = i > 0 ? steps[i - 1].result : undefined
    const c = prev ? compareResults(prev, result, rule) : null
    const stepText = !c
      ? 'baseline'
      : c.verdict === 'within_noise'
        ? '≈ within noise'
        : c.verdict === 'faster'
          ? `${formatSpeedup(c.speedup)} faster`
          : c.verdict === 'slower'
            ? `${formatSpeedup(1 / (c.speedup ?? 1))} slower`
            : '—'
    return { step, result, vsCpu, stepText, i }
  })
  const max = Math.max(...rows.map((r) => r.vsCpu), 10)
  const decades = Math.max(1, Math.ceil(Math.log10(max)))
  const height = (v: number) => Math.max((Math.max(Math.log10(Math.max(v, 1)), 0) / decades) * 100, 1.5)
  const n = rows.length
  return (
    <ChartCard
      title="The speed-up journey"
      icon={TrendingUp}
      description="How many times faster than the CPU each step is. Every grid line is 10 times the one below it."
      table={{
        caption: 'Speed-up over the CPU, step by step',
        columns: ['Step', 'Mode', 'Time per image', 'vs CPU', 'vs previous step'],
        align: ['left', 'left', 'right', 'right', 'right'],
        rows: rows.map((r) => [r.step.change, r.result.label, formatMs(r.result.per_image_ms), formatSpeedup(r.vsCpu), r.stepText]),
      }}
      howToRead={
        <p>
          The scale is logarithmic: going up one grid line means 10 times faster. Equal steps up mean the speed was multiplied by the same factor, which is
          what exponential growth looks like. The label under each column is that step&apos;s own gain; “≈” means the gap is too small to call from the
          timed runs (the noise rule).
        </p>
      }
    >
      <div className="relative h-64 pl-12 pr-2" role="img" aria-label={`Speed-up over the CPU: ${rows.map((r) => `${r.step.change} ${formatSpeedup(r.vsCpu)}`).join(', ')}`}>
        {Array.from({ length: decades + 1 }, (_, d) => (
          <div key={d} className="absolute inset-x-0 border-t border-line" style={{ bottom: `${(d / decades) * 100}%` }} aria-hidden>
            <span className="tabular absolute -top-2.5 left-0 w-10 text-right text-xs text-muted">{formatNumber(10 ** d)}×</span>
          </div>
        ))}
        <div ref={plot} className="relative flex h-full items-end gap-2 pl-1">
          <AnimatePresence initial={false}>
            {rows.map((r) => (
              <motion.div
                key={`${r.i}-${r.step.config}`}
                layout
                initial={{ opacity: 0, scale: 0.9 }}
                animate={{ opacity: focus == null || focus === r.i ? 1 : 0.35, scale: 1 }}
                exit={{ opacity: 0 }}
                className="flex h-full min-w-0 flex-1 cursor-default flex-col justify-end"
                onMouseEnter={() => setFocus(r.i)}
                onMouseLeave={() => setFocus(null)}
              >
                <motion.div
                  className="relative mx-auto w-full max-w-16 rounded-t-[4px]"
                  style={{ background: CONFIG_COLORS[r.result.config] }}
                  initial={{ height: '0%' }}
                  animate={{ height: `${height(r.vsCpu)}%` }}
                  transition={{ type: 'spring', stiffness: 110, damping: 17, delay: 0.05 }}
                >
                  <motion.span
                    initial={{ opacity: 0, y: 6 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ delay: 0.35 }}
                    className="tabular absolute -top-6 left-1/2 -translate-x-1/2 whitespace-nowrap text-[13px] font-bold text-ink"
                  >
                    {formatSpeedup(r.vsCpu)}
                  </motion.span>
                  <AnimatePresence>
                    {focus === r.i && (
                      <motion.span
                        initial={{ opacity: 0, y: 6, scale: 0.9 }}
                        animate={{ opacity: 1, y: 0, scale: 1 }}
                        exit={{ opacity: 0, y: 4 }}
                        transition={{ duration: 0.15 }}
                        className="tabular pointer-events-none absolute -top-[3.4rem] left-1/2 z-10 -translate-x-1/2 whitespace-nowrap rounded-lg bg-ink px-2 py-1 text-center text-[11px] font-semibold leading-4 text-white shadow-[var(--shadow-float)]"
                      >
                        {formatMs(r.result.per_image_ms)} per image
                        <span className="block font-normal text-white/75">{r.stepText === 'baseline' ? 'the baseline' : r.stepText}</span>
                      </motion.span>
                    )}
                  </AnimatePresence>
                </motion.div>
              </motion.div>
            ))}
          </AnimatePresence>
          {size.w > 0 && (
            // Growth line through the column tops, in real pixel coordinates (columns: 4 px left padding, 8 px gaps).
            <svg className="pointer-events-none absolute inset-0 overflow-visible" width={size.w} height={size.h} viewBox={`0 0 ${size.w} ${size.h}`} aria-hidden>
              {(() => {
                const col = (size.w - 4 - 8 * (n - 1)) / n
                const xy = rows.map((r, i) => [4 + i * (col + 8) + col / 2, size.h * (1 - height(r.vsCpu) / 100)] as const)
                const pts = xy.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(' ')
                const [lx, ly] = xy[xy.length - 1]
                const lastColor = CONFIG_COLORS[rows[rows.length - 1].result.config]
                return (
                  <>
                  <motion.polyline
                    key={pts}
                    points={pts}
                    fill="none"
                    stroke="currentColor"
                    className="text-ink/60"
                    strokeWidth={2}
                    strokeLinejoin="round"
                    strokeLinecap="round"
                    initial={{ pathLength: 0 }}
                    animate={{ pathLength: 1 }}
                    transition={{ duration: 0.9, ease: 'easeInOut', delay: 0.3 }}
                  />
                  {/* A marker travels the line to the newest step, then a ring keeps pulsing there. */}
                  <motion.circle
                    key={`dot-${pts}`}
                    r={6}
                    fill={lastColor}
                    stroke="white"
                    strokeWidth={2}
                    initial={reduce ? false : { cx: xy[0][0], cy: xy[0][1] }}
                    animate={{ cx: reduce ? lx : xy.map((p) => p[0]), cy: reduce ? ly : xy.map((p) => p[1]) }}
                    transition={reduce ? { duration: 0 } : { duration: 1.2, ease: 'easeInOut', delay: 0.3 }}
                  />
                  {!reduce && (
                    <motion.circle
                      key={`ring-${pts}`}
                      cx={lx}
                      cy={ly}
                      fill="none"
                      stroke={lastColor}
                      strokeWidth={2}
                      initial={{ r: 6, opacity: 0 }}
                      animate={{ r: [6, 18], opacity: [0.7, 0] }}
                      transition={{ duration: 1.4, repeat: Infinity, ease: 'easeOut', delay: 1.5 }}
                    />
                  )}
                  </>
                )
              })()}
            </svg>
          )}
        </div>
      </div>
      <div className="mt-2 flex gap-2 pl-[3.25rem] pr-2">
        {rows.map((r) => (
          <div key={`${r.i}-label`} className="min-w-0 flex-1 text-center">
            <p className="truncate text-[13px] font-semibold text-ink" title={r.step.change}>
              {r.step.change}
            </p>
            <p className={cn('text-xs', r.stepText.startsWith('≈') ? 'text-muted' : 'text-ink')}>{r.stepText}</p>
          </div>
        ))}
      </div>
    </ChartCard>
  )
}

/** 5–20 real seconds at the measured time per photo of each lane. */
function Race({ lanes }: { lanes: { name: string; color: string; msPerPhoto: number }[] }) {
  const reduce = useReducedMotion()
  const [seconds, setSeconds] = useState(RACE_SECONDS[0])
  const raceMs = seconds * 1000
  const [elapsed, setElapsed] = useState<number | null>(null)
  const [racing, setRacing] = useState(false)
  const frame = useRef<number | null>(null)
  useEffect(
    () => () => {
      if (frame.current != null) cancelAnimationFrame(frame.current)
    },
    [],
  )
  const key = `${lanes.map((l) => l.msPerPhoto).join('|')}@${seconds}`
  useEffect(() => {
    if (frame.current != null) cancelAnimationFrame(frame.current)
    frame.current = null
    setRacing(false)
    setElapsed(null)
  }, [key])
  const start = () => {
    if (frame.current != null) cancelAnimationFrame(frame.current)
    if (reduce) {
      setElapsed(raceMs)
      return
    }
    const t0 = performance.now()
    setRacing(true)
    setElapsed(0)
    const tick = () => {
      const t = Math.min(raceMs, performance.now() - t0)
      setElapsed(t)
      if (t < raceMs) frame.current = requestAnimationFrame(tick)
      else {
        frame.current = null
        setRacing(false)
      }
    }
    frame.current = requestAnimationFrame(tick)
  }
  const t = elapsed ?? 0
  const max = Math.max(...lanes.map((l) => Math.floor(raceMs / l.msPerPhoto)), 1)
  const counts = lanes.map((l) => Math.floor(t / l.msPerPhoto))
  const finished = elapsed === raceMs
  const winner = lanes.reduce((best, l, i) => (l.msPerPhoto < lanes[best].msPerPhoto ? i : best), 0)
  return (
    <Card className="p-5 sm:p-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h3 className="text-[15px] font-bold text-ink">Race them for {seconds} real seconds</h3>
          <p className="text-[13px] text-muted">Each lane grades images at its measured time per image.</p>
        </div>
        <div className="flex flex-wrap items-center gap-3">
          <Segmented
            size="sm"
            label="Race length"
            value={String(seconds)}
            onChange={(v) => setSeconds(Number(v))}
            options={RACE_SECONDS.map((n) => ({ value: String(n), label: `${n} s`, disabled: racing }))}
          />
          <Button icon={racing ? Flag : elapsed != null ? RotateCcw : Play} onClick={start} disabled={racing}>
            {racing ? `Racing… ${(t / 1000).toFixed(1)} s` : elapsed != null ? 'Race again' : `Race for ${seconds} seconds`}
          </Button>
        </div>
      </div>
      <div className="mt-4 space-y-3.5">
        {lanes.map((l, i) => (
          <div key={l.name}>
            <div className="flex items-baseline justify-between gap-3">
              <span className="flex items-center gap-1.5 text-sm font-bold text-ink">
                {l.name} <span className="font-normal text-muted">· {formatMs(l.msPerPhoto)} per image</span>
                <AnimatePresence>
                  {finished && i === winner && (
                    <motion.span
                      initial={{ scale: 0, rotate: -30 }}
                      animate={{ scale: 1, rotate: 0 }}
                      exit={{ scale: 0 }}
                      transition={{ type: 'spring', stiffness: 400, damping: 14 }}
                      className="relative inline-flex items-center gap-1 rounded-full bg-lavender px-2 py-0.5 text-xs font-semibold text-brand-deep"
                    >
                      <Trophy className="size-3.5" aria-hidden /> fastest
                      <Burst count={16} radius={48} />
                    </motion.span>
                  )}
                </AnimatePresence>
              </span>
              <span className="tabular text-lg font-extrabold text-ink">
                {formatNumber(counts[i])} <span className="text-xs font-semibold text-muted">images</span>
              </span>
            </div>
            <div className="relative mt-1.5 h-4 overflow-hidden rounded-r-[4px] bg-canvas" aria-hidden>
              <div className="h-full rounded-r-[4px]" style={{ width: `${Math.min(100, (counts[i] / max) * 100)}%`, background: l.color }} />
              {racing && (
                <span
                  className="absolute top-1/2 size-3 -translate-y-1/2 rounded-full border-2 bg-white animate-pulse-soft motion-reduce:animate-none"
                  style={{ left: `max(0px, calc(${Math.min(100, (counts[i] / max) * 100)}% - 12px))`, borderColor: l.color }}
                />
              )}
            </div>
          </div>
        ))}
      </div>
      <p className="mt-3 text-sm text-muted" aria-live="polite">
        {finished
          ? `In ${seconds} seconds: ${lanes.map((l, i) => `${l.name} ${formatNumber(counts[i])}`).join(' · ')} images.`
          : racing
            ? 'Grading images side by side, in real time…'
            : 'Press Race to watch the lanes grade images side by side, in real time.'}
      </p>
    </Card>
  )
}

/**
 * Guided showcase: CPU and basic GPU as fixed baselines, and an "enhanced GPU" lane that gains one optimization per
 * click. Every number is a real measurement (or the newest one from this session) at the chosen batch size.
 */
export function OptimizationShowcase({
  lab,
  options,
  disabledReason,
  batch,
  onBatch,
}: {
  lab: BenchmarkLab
  options: BenchmarkOptions
  disabledReason: string | null
  batch: number
  onBatch: (batch: number) => void
}) {
  const rule = options.noise_rule ?? DEFAULT_NOISE_RULE
  const [on, setOn] = useState<ReadonlySet<Opt>>(new Set())
  // The optimization the explainer shows: the one pointed at, else the last one clicked, else the next one to add.
  const [pointed, setPointed] = useState<Opt | null>(null)
  const [lastClicked, setLastClicked] = useState<Opt | null>(null)
  const reduce = useReducedMotion()
  const [journeys, setJourneys] = useState<Record<number, JourneyStep[]>>({})
  const pool = useMemo(() => mergePool(lab.sessionRuns), [lab.sessionRuns])
  const res = (c: ModelConfigId) => pool.result(c, batch)?.result
  const deckOf = (c: ModelConfigId) => {
    const entry = pool.result(c, batch)
    const inputs = entry?.run.inputs
    return entry && inputs?.model_images ? { ids: inputs.model_image_ids, names: inputs.model_images, key: `${entry.run.id}-${inputs.seed}` } : null
  }
  const outcomeText = (c: ModelConfigId) => {
    const o = pool.outcome(c, batch)
    if (!o || (o.step.status !== 'skipped' && o.step.status !== 'failed')) return null
    return o.step.skip_reason === 'oom' ? 'Did not fit in GPU memory at this batch size.' : (o.step.error ?? `Step ${o.step.status}.`)
  }
  const available = (c: ModelConfigId) => options.configs.some((o) => o.id === c && o.available)
  const runningStep = lab.live?.steps.find((s) => s.status === 'running')
  const running = runningStep?.config
  const busy = lab.active || lab.starting
  const blocked = disabledReason
  const cpu = res('cpu_fp32')
  const gpu = res('cuda_fp32')
  const current = configFor(on)
  const enhanced = on.size ? res(current) : undefined
  const journey = journeys[batch] ?? []
  const sizes = options.experiment_batch_sizes?.length ? options.experiment_batch_sizes : options.batch_sizes
  const env = [...lab.sessionRuns].reverse().find((r) => r.environment?.cuda?.available)?.environment.cuda
  const capacityMb = env && env.available ? env.total_memory_mb : null
  const lanesMeasured = [cpu, gpu, enhanced].filter((r): r is ModelBenchmarkResult => Boolean(r))
  const maxIps = Math.max(...lanesMeasured.map((r) => r.throughput_ips), 1)
  const best = [gpu, enhanced].filter((r): r is ModelBenchmarkResult => Boolean(r)).sort((a, b) => a.latency_ms.median - b.latency_ms.median)[0]

  const request = (configs: BenchmarkConfigId[], tpb: number | null = null): BenchmarkRequest => ({
    configs,
    batch_sizes: [batch],
    iterations: options.defaults.iterations,
    cpu_iterations: options.defaults.cpu_iterations ?? null,
    warmup: options.defaults.warmup,
    cpu_threads: configs.includes('cpu_fp32') ? (options.defaults.cpu_threads ?? null) : null,
    threads_per_block: tpb,
    channels_last: options.defaults.channels_last ?? false,
    cudnn_benchmark: options.defaults.cudnn_benchmark ?? true,
  })
  const addToJourney = (step: JourneyStep) =>
    setJourneys((j) => {
      const list = j[batch] ?? []
      if (list.length && list[list.length - 1].config === step.config) return j
      return { ...j, [batch]: [...list, step] }
    })

  const runBaselines = async () => {
    const missing = (['cpu_fp32', 'cuda_fp32'] as ModelConfigId[]).filter((c) => !res(c))
    if (missing.length && !(await lab.start(request(missing)))) return
    setOn(new Set())
    setJourneys((j) => ({ ...j, [batch]: [{ config: 'cpu_fp32', change: 'CPU' }, { config: 'cuda_fp32', change: 'Basic GPU' }] }))
  }
  // Clicking an optimization only selects it; "Run enhanced GPU" measures the selected combination.
  const toggle = (opt: Opt) => {
    setLastClicked(opt)
    const next = new Set(on)
    if (next.has(opt)) next.delete(opt)
    else next.add(opt)
    setOn(next)
  }
  const runEnhanced = async () => {
    if (!on.size) return
    const prev = journey.length ? journey[journey.length - 1].config : 'cuda_fp32'
    const change = changeLabel(prev, on)
    if (!(await lab.start(request([current])))) return
    addToJourney({ config: current, change })
  }
  const remeasure = () => void lab.start(request([...new Set<ModelConfigId>(['cpu_fp32', 'cuda_fp32', ...(on.size ? [current] : [])])]))
  const chooseBatch = (b: number) => {
    onBatch(b)
    setOn(new Set())
  }

  const baselinesReady = Boolean(cpu && gpu)
  const journeySteps = journey.flatMap((step) => {
    const r = res(step.config)
    return r ? [{ step, result: r }] : []
  })
  const raceLanes =
    cpu && gpu
      ? [
          { name: 'CPU', color: CONFIG_COLORS.cpu_fp32, msPerPhoto: cpu.per_image_ms },
          { name: 'Basic GPU', color: CONFIG_COLORS.cuda_fp32, msPerPhoto: gpu.per_image_ms },
          ...(enhanced ? [{ name: 'Enhanced GPU', color: CONFIG_COLORS[enhanced.config], msPerPhoto: enhanced.per_image_ms }] : []),
        ]
      : []
  const disabled = Boolean(blocked) || busy
  const timedRuns = options.defaults.iterations
  const cpuRuns = options.defaults.cpu_iterations ?? timedRuns
  // The next optimization in the suggested order (the first one not selected yet).
  const nextOpt = baselinesReady ? OPTS.find((o) => !on.has(o.id))?.id : undefined
  const explained: Opt = pointed ?? lastClicked ?? nextOpt ?? 'fp16'
  const l2Mb = pool.results.find((p) => p.result.groups?.l2_cache_mb)?.result.groups?.l2_cache_mb ?? null
  const tileGroup = on.has('groups') && enhanced?.groups ? enhanced.groups.images_per_pass : null

  // A burst over the lane when the newest journey step is measured faster than the step before it (once per measurement).
  const seenBursts = useRef(new Set<string>())
  const [burst, setBurst] = useState<{ key: string; text: string } | null>(null)
  const lastStep = journeySteps[journeySteps.length - 1]
  const prevStep = journeySteps[journeySteps.length - 2]
  const lastKey = lastStep && prevStep ? `${lastStep.result.config}-${lastStep.result.measured_at}` : null
  useEffect(() => {
    if (!lastKey || !lastStep || !prevStep || seenBursts.current.has(lastKey)) return
    seenBursts.current.add(lastKey)
    const c = compareResults(prevStep.result, lastStep.result, rule)
    if (c?.verdict === 'faster') {
      const against = prevStep.result.config === 'cpu_fp32' ? 'the CPU' : 'the last step'
      setBurst({ key: lastKey, text: `${formatSpeedup(c.speedup)} faster than ${against}` })
    }
    // Once per new measurement.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [lastKey])
  const burstFor = (r?: ModelBenchmarkResult) =>
    burst && r && burst.key === `${r.config}-${r.measured_at}` ? <GainBurst burstKey={burst.key} text={burst.text} /> : null

  return (
    <LayoutGroup>
      <div className="space-y-4">
        <Card className="p-5 sm:p-6">
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div className="min-w-0 max-w-2xl">
              <p className="text-sm leading-6 text-muted">
                <strong className="font-semibold text-ink">1.</strong> Pick how many images the AI grades at once.{' '}
                <strong className="font-semibold text-ink">2.</strong> Measure the CPU and the basic graphics card.{' '}
                <strong className="font-semibold text-ink">3.</strong> Add the five optimizations to the enhanced GPU one at a time, in order, and watch the
                speed-up grow. Every number is measured live on this server: each GPU mode {timedRuns} times, the CPU {cpuRuns === 1 ? 'once' : `${cpuRuns} times`},
                after a few untimed practice runs. Every run grades a new random set of retina images.
              </p>
              <AnimatePresence>
                {cpu && best && (
                  <motion.p initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }} className="mt-3 text-lg font-bold text-ink" aria-live="polite">
                    Best so far:{' '}
                    <motion.span
                      key={Math.round(cpu.latency_ms.median / best.latency_ms.median)}
                      className="inline-block text-2xl font-extrabold text-brand-deep"
                      initial={reduce ? false : { scale: 1.35, rotate: -4 }}
                      animate={{ scale: 1, rotate: 0 }}
                      transition={{ type: 'spring', stiffness: 380, damping: 12 }}
                    >
                      <CountUp value={cpu.latency_ms.median / best.latency_ms.median} format={formatSpeedup} />
                    </motion.span>{' '}
                    faster than the CPU
                  </motion.p>
                )}
              </AnimatePresence>
            </div>
            <div className="min-w-0">
              <span className="mb-1.5 block text-[13px] font-semibold text-muted">Images at once (batch size)</span>
              <Segmented
                className="flex-wrap"
                size="sm"
                label="Batch size for the showcase"
                value={String(batch)}
                onChange={(v) => chooseBatch(Number(v))}
                options={sizes.map((b) => ({ value: String(b), label: String(b) }))}
              />
              <p className="mt-1 text-xs text-muted">1 = one patient&apos;s image · 16–128 = a screening batch</p>
              <BatchTiles count={batch} group={tileGroup} />
              <p className="mt-1.5 max-w-[15rem] text-xs text-muted">
                {batch === 1 ? 'One image goes' : `${batch} images go`} through the AI together
                {tileGroup ? `, ${tileGroup === 1 ? 'one' : tileGroup} at a time in cache-sized groups` : ''}
              </p>
            </div>
          </div>
          <div className="mt-4 flex flex-wrap items-center gap-3">
            <Button size="lg" icon={baselinesReady ? RotateCcw : Play} onClick={baselinesReady ? remeasure : () => void runBaselines()} loading={lab.starting} disabled={disabled}>
              {baselinesReady ? 'Measure again' : 'Run CPU vs GPU'}
            </Button>
            {lab.live && (
              <Button variant="danger" icon={Square} onClick={() => void lab.cancel()} loading={lab.cancelling}>
                Cancel
              </Button>
            )}
            {lab.live && runningStep && <span className="text-sm text-muted">Measuring on the server: {runningStep.label}</span>}
            {blocked && !lab.live && <span className="text-sm text-warning">{blocked}</span>}
            {lab.startError && <span className="text-sm text-warning">{lab.startError}</span>}
            {lab.runError && !lab.live && <span className="text-sm text-warning">{lab.runError}</span>}
          </div>
        </Card>

        <div className="grid gap-4 lg:grid-cols-3">
          <Lane
            title="CPU"
            subtitle="the baseline: the computer's main chip"
            icon={Cpu}
            color={CONFIG_COLORS.cpu_fp32}
            result={cpu}
            maxIps={maxIps}
            measuring={running === 'cpu_fp32'}
            wave="cpu"
            deck={deckOf('cpu_fp32')}
            note={outcomeText('cpu_fp32') ?? 'Press “Run CPU vs GPU”.'}
          >
            <p className="text-muted">Everything is compared with this.</p>
            <MemoryLine result={cpu} capacityMb={capacityMb} />
          </Lane>
          <Lane
            title="Basic GPU"
            subtitle="graphics card, no optimizations"
            icon={Microchip}
            color={CONFIG_COLORS.cuda_fp32}
            result={gpu}
            maxIps={maxIps}
            measuring={running === 'cuda_fp32'}
            wave="gpu"
            deck={deckOf('cuda_fp32')}
            overlay={burstFor(gpu)}
            note={outcomeText('cuda_fp32') ?? 'Press “Run CPU vs GPU”.'}
          >
            <Verdict base={cpu} result={gpu} rule={rule} against="the CPU" />
            <MemoryLine result={gpu} capacityMb={capacityMb} />
          </Lane>
          <Lane
            title="Enhanced GPU"
            subtitle={enhancedName(on)}
            icon={Zap}
            color={on.size ? CONFIG_COLORS[current] : CONFIG_COLORS.cuda_compile_fp16}
            result={enhanced}
            maxIps={maxIps}
            measuring={Boolean(on.size) && running === current}
            wave={waveFor(current)}
            deck={on.size ? deckOf(current) : null}
            overlay={burstFor(enhanced)}
            note={outcomeText(current) ?? (!baselinesReady ? 'Measure the CPU and the basic GPU first.' : on.size ? 'Not measured yet: press “Run enhanced GPU”.' : 'Select optimizations below, then press “Run enhanced GPU”.')}
            badges={
              <AnimatePresence>
                {OPTS.filter((o) => on.has(o.id)).map((o) => (
                  <motion.span
                    key={o.id}
                    layoutId={`opt-${o.id}`}
                    initial={{ opacity: 0, scale: 0.6 }}
                    animate={{ opacity: 1, scale: 1 }}
                    exit={{ opacity: 0, scale: 0.6 }}
                    transition={{ type: 'spring', stiffness: 380, damping: 26 }}
                    className="inline-flex items-center gap-1 rounded-full px-2.5 py-1 text-xs font-semibold text-white"
                    style={{ backgroundColor: CONFIG_COLORS[current] }}
                  >
                    <o.icon className="size-3.5" aria-hidden /> {o.name}
                  </motion.span>
                ))}
              </AnimatePresence>
            }
          >
            <p>
              <Verdict base={cpu} result={enhanced} rule={rule} against="the CPU" />
            </p>
            <p>
              <Verdict base={gpu} result={enhanced} rule={rule} against="the basic GPU" />
            </p>
            <MemoryLine result={enhanced} capacityMb={capacityMb} />
            {enhanced?.groups && (
              <p className="text-muted">
                <Boxes className="mr-1.5 inline size-4 align-[-3px] text-brand" aria-hidden />
                {enhanced.groups.images_per_pass === 1 ? '1 image' : `${enhanced.groups.images_per_pass} images`} at a time
                {enhanced.groups.l2_cache_mb ? ` (on-chip cache: ${formatMB(enhanced.groups.l2_cache_mb)})` : ''}
              </p>
            )}
          </Lane>
        </div>

        <Card className="p-5 sm:p-6">
          <h3 className="text-[15px] font-bold text-ink">Add or remove optimizations, then run</h3>
          <p className="mt-0.5 text-[13px] text-muted">
            Add them in order, 1 → 5, and press Run after each: every one removes the bottleneck the one before it exposed, so each step is faster than the
            last. Any mix can be measured; out of order, some help less.
          </p>
          <div className="mt-3 flex flex-wrap items-center gap-2" role="group" aria-label="Optimizations for the enhanced GPU">
            {OPTS.map((o, i) => {
              const active = on.has(o.id)
              const next = new Set(on)
              if (active) next.delete(o.id)
              else next.add(o.id)
              const ok = available(configFor(next))
              const off = !baselinesReady || disabled
              return (
                <motion.span
                  key={o.id}
                  className="flex items-center gap-2"
                  initial={reduce ? false : { opacity: 0, y: 10, scale: 0.94 }}
                  animate={{ opacity: 1, y: 0, scale: 1 }}
                  transition={{ delay: 0.05 + i * 0.07, type: 'spring', stiffness: 320, damping: 24 }}
                >
                  {i > 0 && <ArrowRight className="size-4 text-line-strong" aria-hidden />}
                  <motion.button
                    type="button"
                    aria-pressed={active}
                    disabled={off}
                    onClick={() => toggle(o.id)}
                    onMouseEnter={() => setPointed(o.id)}
                    onMouseLeave={() => setPointed(null)}
                    onFocus={() => setPointed(o.id)}
                    onBlur={() => setPointed(null)}
                    title={o.plain}
                    whileHover={off ? undefined : { y: -2 }}
                    whileTap={off ? undefined : { scale: 0.96 }}
                    className={cn(
                      'inline-flex min-h-11 items-center gap-2 rounded-xl border px-3.5 py-1.5 text-left text-sm font-semibold transition-colors disabled:cursor-not-allowed disabled:opacity-50',
                      active ? 'border-brand bg-lavender/60 text-brand-deep' : 'border-line-strong bg-white text-ink hover:border-brand/50',
                    )}
                  >
                    {active ? (
                      <CircleCheck className="size-4 shrink-0 text-brand" aria-hidden />
                    ) : (
                      <motion.span layoutId={`opt-${o.id}`} className="grid size-6 shrink-0 place-items-center rounded-full bg-lavender text-brand">
                        <o.icon className="size-3.5" aria-hidden />
                      </motion.span>
                    )}
                    <span className="flex flex-col leading-tight">
                      <span className="flex items-center gap-1.5">
                        <span className="tabular text-xs font-bold text-muted">{i + 1}.</span>
                        {active ? '' : '+ '}
                        {o.name}
                        {nextOpt === o.id && !off && (
                          <span className="rounded-full bg-brand px-1.5 py-px text-[11px] font-semibold text-white animate-pulse-soft motion-reduce:animate-none">
                            next
                          </span>
                        )}
                      </span>
                      <span className="text-xs font-normal text-muted">{active ? 'selected · click to remove' : o.plain}</span>
                      {!ok && <span className="text-xs font-normal text-warning">not available on this server</span>}
                    </span>
                  </motion.button>
                </motion.span>
              )
            })}
          </div>
          <OptimizationExplainer opt={explained} name={OPTS.find((o) => o.id === explained)?.name ?? ''} l2Mb={l2Mb} />
          <div className="mt-4 flex flex-wrap items-center gap-3 border-t border-line pt-4">
            <motion.div whileTap={disabled || !on.size ? undefined : { scale: 0.97 }}>
              <Button
                size="lg"
                icon={enhanced ? RotateCcw : Play}
                onClick={() => void runEnhanced()}
                loading={lab.starting}
                disabled={!baselinesReady || disabled || !on.size || !available(current)}
              >
                {enhanced ? 'Run again' : 'Run enhanced GPU'}
              </Button>
            </motion.div>
            <p className="min-w-0 text-sm text-muted">
              {!baselinesReady
                ? 'Measure the CPU and the basic GPU first.'
                : on.size
                  ? <>Selected: <strong className="font-semibold text-ink">{enhancedName(on)}</strong>{enhanced ? ' (already measured: Run measures it again)' : ''}</>
                  : 'Select at least one optimization.'}
            </p>
          </div>
          {lab.live && (
            <p className="mt-3 text-[13px] text-muted">Modes with merged steps compile once per batch size (or group size) first; that time is never counted.</p>
          )}
        </Card>

        <Journey steps={journeySteps} cpu={cpu} rule={rule} />
        <MemoryChart rows={journeySteps.filter((j) => j.result.config !== 'cpu_fp32').map((j) => ({ label: j.step.change, result: j.result }))} capacityMb={capacityMb} />
        {raceLanes.length >= 2 && <Race lanes={raceLanes} />}

      </div>
    </LayoutGroup>
  )
}

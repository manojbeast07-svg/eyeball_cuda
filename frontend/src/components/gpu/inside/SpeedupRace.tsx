import { useReducedMotion } from 'framer-motion'
import { ArrowRight, Check, Flag, Play, RotateCcw } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import type { LadderRungId, LadderStep } from '../../../api/types'
import { useSpeedTest } from '../../../hooks/useSpeedTest'
import { formatNumber, formatSpeedup } from '../../../lib/format'
import { RUNGS, rungColor } from '../../../lib/rungs'
import { Button } from '../../ui/Button'
import { Card } from '../../ui/Card'
import { cn } from '../../ui/cn'

const RACE_MS = 5000

const perPhoto = (ms: number) => (ms >= 1000 ? `${(ms / 1000).toFixed(2)} s` : ms >= 10 ? `${Math.round(ms)} ms` : `${ms.toFixed(1)} ms`)

function Lane({ name, color, msPerPhoto, count, max, active }: { name: string; color: string; msPerPhoto: number; count: number; max: number; active: boolean }) {
  return (
    <div>
      <div className="flex items-baseline justify-between gap-3">
        <span className="text-[13px] font-bold text-ink">
          {name} <span className="font-normal text-muted">· {perPhoto(msPerPhoto)} per image</span>
        </span>
        <span className={cn('tabular text-lg font-extrabold tracking-tight', active ? 'text-ink' : 'text-muted')}>
          {formatNumber(count)} <span className="text-xs font-semibold text-muted">images</span>
        </span>
      </div>
      <div className="mt-1.5 h-4 overflow-hidden rounded-r-[4px] bg-canvas" aria-hidden>
        <div className="h-full rounded-r-[4px]" style={{ width: `${max ? Math.min(100, (count / max) * 100) : 0}%`, background: color }} />
      </div>
    </div>
  )
}

/** Turn the speed-ups on one by one, then race the CPU for five real seconds at the measured time per photo. */
export function SpeedupRace() {
  const { run } = useSpeedTest()
  const reduce = useReducedMotion()
  const byId = new Map<LadderRungId, LadderStep>((run?.ladder?.steps ?? []).map((s) => [s.id, s]))
  const [level, setLevel] = useState(1) // index into RUNGS; 1 = basic GPU, 5 = every speed-up (the enhanced GPU)
  const [elapsed, setElapsed] = useState<number | null>(null)
  const [racing, setRacing] = useState(false)
  const frame = useRef<number | null>(null)

  const stop = () => {
    if (frame.current != null) cancelAnimationFrame(frame.current)
    frame.current = null
    setRacing(false)
  }
  useEffect(() => () => {
    if (frame.current != null) cancelAnimationFrame(frame.current)
  }, [])

  const cpu = byId.get('cpu')
  const rung = RUNGS[level]
  const gpu = byId.get(rung.id)
  if (!cpu || !gpu) {
    return (
      <Card className="p-5 text-sm leading-6 text-muted">
        The race uses the times measured by the quick speed test. Run it further down this page (about 2 minutes), and the race appears here.
      </Card>
    )
  }

  const choose = (i: number) => {
    stop()
    setElapsed(null)
    setLevel(i)
  }
  const race = () => {
    stop()
    if (reduce) {
      setElapsed(RACE_MS)
      return
    }
    const t0 = performance.now()
    setRacing(true)
    setElapsed(0)
    const tick = () => {
      const t = Math.min(RACE_MS, performance.now() - t0)
      setElapsed(t)
      if (t < RACE_MS) frame.current = requestAnimationFrame(tick)
      else {
        frame.current = null
        setRacing(false)
      }
    }
    frame.current = requestAnimationFrame(tick)
  }

  const t = elapsed ?? 0
  const cpuCount = Math.floor(t / cpu.ms_per_image)
  const gpuCount = Math.floor(t / gpu.ms_per_image)
  const max = Math.floor(RACE_MS / gpu.ms_per_image)
  const finished = elapsed === RACE_MS
  const vsCpu = cpu.ms_per_image / gpu.ms_per_image
  const prev = byId.get(RUNGS[level - 1].id)
  const stepGain = prev ? prev.ms_per_image / gpu.ms_per_image : null
  const Icon = rung.icon

  return (
    <Card className="p-5 sm:p-6">
      <h3 className="text-base font-bold text-ink">Switch the speed-ups on, then race the CPU</h3>
      <p className="mt-1 text-sm leading-6 text-muted">
        Each speed-up builds on the ones to its left. The times are real: measured by this server&apos;s last speed test on {run?.ladder?.image_size ?? 1024} px eye images.
      </p>

      <div className="mt-4 flex flex-wrap items-center gap-2" role="group" aria-label="Speed-ups switched on">
        {RUNGS.slice(1).map((r, j) => {
          const i = j + 1
          const on = i <= level
          const RIcon = r.icon
          return (
            <span key={r.id} className="flex items-center gap-2">
              {j > 0 && <ArrowRight className="size-3.5 text-line-strong" aria-hidden />}
              <button
                type="button"
                aria-pressed={on}
                disabled={i === 1}
                onClick={() => choose(on ? i - 1 : i)}
                title={i === 1 ? 'The starting point: the AI on the graphics card, always on' : on ? `Switch off ${r.name.replace('+ ', '')}` : `Switch on ${r.name.replace('+ ', '')}`}
                className={cn(
                  'inline-flex h-9 items-center gap-1.5 rounded-full border px-3 text-[13px] font-semibold transition-colors focus-visible:outline-none focus-visible:ring-4 focus-visible:ring-brand/30',
                  on ? 'border-transparent text-white' : 'border-line-strong bg-white text-ink hover:border-brand/50',
                  i === 1 && 'cursor-default',
                )}
                style={on ? { background: rungColor(r.id) } : undefined}
              >
                {on ? <Check className="size-3.5" strokeWidth={3} aria-hidden /> : <RIcon className="size-3.5" aria-hidden />}
                {r.name.replace('+ ', '')}
              </button>
            </span>
          )
        })}
      </div>

      <div className="mt-4 flex items-start gap-3 rounded-xl bg-lavender/60 px-4 py-3">
        <span className="mt-0.5 grid size-8 shrink-0 place-items-center rounded-lg text-white" style={{ background: rungColor(rung.id) }}>
          <Icon className="size-4" aria-hidden />
        </span>
        <p className="text-sm leading-6 text-ink">
          <strong className="font-semibold">{level === 1 ? 'Starting point: ' : 'Just switched on: '}</strong>
          {rung.text}
          {stepGain && level > 1 ? <span className="text-muted"> This step alone: {formatSpeedup(stepGain)} faster.</span> : null}
        </p>
      </div>

      <div className="mt-5 space-y-4">
        <Lane name="CPU" color={rungColor('cpu')} msPerPhoto={cpu.ms_per_image} count={cpuCount} max={max} active={elapsed != null} />
        <Lane
          name={level === 1 ? 'Graphics card (basic)' : level === RUNGS.length - 1 ? 'Graphics card (every speed-up)' : `Graphics card (+${level - 1} speed-up${level > 2 ? 's' : ''})`}
          color={rungColor(rung.id)}
          msPerPhoto={gpu.ms_per_image}
          count={gpuCount}
          max={max}
          active={elapsed != null}
        />
      </div>

      <div className="mt-5 flex flex-wrap items-center gap-3">
        <Button icon={racing ? Flag : elapsed != null ? RotateCcw : Play} onClick={race} disabled={racing}>
          {racing ? `Racing… ${(t / 1000).toFixed(1)} s` : elapsed != null ? 'Race again' : 'Race for 5 seconds'}
        </Button>
        <p className="min-w-0 basis-full text-sm text-muted sm:basis-auto sm:flex-1" aria-live="polite">
          {finished
            ? `In 5 seconds the CPU graded ${formatNumber(cpuCount)} image${cpuCount === 1 ? '' : 's'}; the graphics card graded ${formatNumber(gpuCount)}. That's ${formatSpeedup(vsCpu)} faster.`
            : racing
              ? 'Both are grading images in real time…'
              : `The graphics card is ${formatSpeedup(vsCpu)} faster${level > 1 ? ' with these speed-ups' : ', even with no speed-ups on'}. Press Race to watch it in real time.`}
        </p>
      </div>
    </Card>
  )
}

import { motion, useReducedMotion } from 'framer-motion'
import { Play, RotateCcw } from 'lucide-react'
import { useState } from 'react'
import { formatMs } from '../../../lib/format'
import { Button } from '../../ui/Button'

const CPU_DEMO_S = 2.4 // the CPU lane's length on screen; the GPU lane is scaled by the measured ratio

function Stages({ name, stages, total, play, color }: { name: string; stages: string[]; total: number; play: number; color: string }) {
  const reduce = useReducedMotion()
  const each = total / stages.length
  return (
    <div>
      <p className="text-xs font-semibold text-ink">{name}</p>
      <div key={play} className="mt-1 flex gap-1">
        {stages.map((s, i) => (
          <div key={s} className="relative h-6 min-w-0 flex-1 overflow-hidden rounded-md bg-canvas">
            <motion.div
              className="absolute inset-y-0 left-0"
              style={{ background: color }}
              initial={{ width: '0%' }}
              animate={{ width: play ? '100%' : '0%' }}
              transition={reduce ? { duration: 0 } : { duration: Math.max(each, 0.04), delay: i * each, ease: 'linear' }}
            />
            <span className="relative block truncate px-1.5 text-[10px] font-semibold leading-6 text-ink mix-blend-normal">{s}</span>
          </div>
        ))}
      </div>
    </div>
  )
}

/** Preparing one photo: three separate CPU steps against the custom GPU program, at the measured speed ratio. */
export function KernelDemo({ cpuMs, gpuMs }: { cpuMs: number | null; gpuMs: number | null }) {
  const [play, setPlay] = useState(0)
  const ratio = cpuMs && gpuMs ? gpuMs / cpuMs : 0.01
  return (
    <div>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <p className="text-xs text-muted">Preparing one image for the AI</p>
        <Button size="sm" variant="soft" icon={play ? RotateCcw : Play} onClick={() => setPlay((p) => p + 1)}>
          {play ? 'Play again' : 'Play'}
        </Button>
      </div>
      <div className="mt-3 space-y-2.5">
        <Stages name={`CPU: 3 separate steps${cpuMs ? ` · ${formatMs(cpuMs)}` : ''}`} stages={['Find the eye', 'Crop + resize', 'Normalize']} total={CPU_DEMO_S} play={play} color="#d9cfea" />
        <Stages
          name={`Custom GPU program${gpuMs ? ` · ${formatMs(gpuMs)}` : ''}`}
          stages={['Find the eye', 'Crop + resize + normalize, one pass']}
          total={CPU_DEMO_S * ratio}
          play={play}
          color="#c4b5fd"
        />
      </div>
      <p className="mt-2.5 text-xs leading-5 text-muted" aria-live="polite">
        {play
          ? cpuMs && gpuMs
            ? `The GPU finished before you could see it: ${Math.round(cpuMs / gpuMs)}× faster. Bar times follow the measured ratio.`
            : 'Bar times are an illustration; run a benchmark with Custom CUDA preprocessing to measure them.'
          : 'Press Play to prepare one image both ways.'}
      </p>
    </div>
  )
}

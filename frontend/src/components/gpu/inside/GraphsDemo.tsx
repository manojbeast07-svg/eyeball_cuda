import { motion, useReducedMotion } from 'framer-motion'
import { Cpu, Microchip, Play, RotateCcw } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { Button } from '../../ui/Button'
import { Segmented } from '../../ui/Segmented'

type Mode = 'separate' | 'recorded'
const N = 8
const TRIP = 0.32 // seconds per CPU → GPU trip in the illustration
const GAP = 0.12

/** Illustration: the CPU sends 8 GPU programs one by one, or one recording of all 8. */
export function GraphsDemo({ programs }: { programs: number | null }) {
  const reduce = useReducedMotion()
  const [mode, setMode] = useState<Mode>('separate')
  const [play, setPlay] = useState(0) // bumps on every Play, restarting the animation
  const [done, setDone] = useState(0)
  const [trips, setTrips] = useState(0)
  const timers = useRef<number[]>([])

  const clear = () => {
    timers.current.forEach((t) => window.clearTimeout(t))
    timers.current = []
  }
  useEffect(() => clear, [])

  const start = (m: Mode = mode) => {
    clear()
    setDone(0)
    setTrips(0)
    setPlay((p) => p + 1)
    if (reduce) {
      setDone(N)
      setTrips(m === 'separate' ? N : 1)
      return
    }
    if (m === 'separate') {
      for (let i = 0; i < N; i++) {
        timers.current.push(window.setTimeout(() => {
          setDone(i + 1)
          setTrips(i + 1)
        }, (i * (TRIP + GAP) + TRIP) * 1000))
      }
    } else {
      timers.current.push(window.setTimeout(() => setTrips(1), TRIP * 1000))
      for (let i = 0; i < N; i++) timers.current.push(window.setTimeout(() => setDone(i + 1), (TRIP + 0.05 * (i + 1)) * 1000))
    }
  }
  const finished = play > 0 && done === N

  return (
    <div>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <Segmented
          size="sm"
          label="How the CPU sends the work"
          value={mode}
          onChange={(m) => {
            setMode(m)
            start(m)
          }}
          options={[
            { value: 'separate', label: 'One by one' },
            { value: 'recorded', label: 'Recorded' },
          ]}
        />
        <Button size="sm" variant="soft" icon={play ? RotateCcw : Play} onClick={() => start()}>
          {play ? 'Play again' : 'Play'}
        </Button>
      </div>
      <div className="mt-3 flex items-center gap-2">
        <span className="grid w-14 shrink-0 justify-items-center gap-0.5 rounded-lg border border-line bg-white py-1.5 text-[11px] font-semibold text-muted">
          <Cpu className="size-4 text-[#8e869c]" aria-hidden /> CPU
        </span>
        <div key={`${mode}-${play}`} className="relative h-8 flex-1 rounded-full bg-canvas" aria-hidden>
          {play > 0 &&
            !reduce &&
            (mode === 'separate' ? (
              Array.from({ length: N }).map((_, i) => (
                <motion.span
                  key={i}
                  className="absolute top-1/2 size-3 -translate-y-1/2 rounded-full bg-brand"
                  initial={{ left: '2%', opacity: 0 }}
                  animate={{ left: ['2%', '92%'], opacity: [0, 1, 1, 0] }}
                  transition={{ duration: TRIP, delay: i * (TRIP + GAP), ease: 'linear' }}
                />
              ))
            ) : (
              <motion.span
                className="absolute top-1/2 -translate-y-1/2 whitespace-nowrap rounded-full bg-brand px-2 py-0.5 text-[10px] font-bold text-white"
                initial={{ left: '2%', opacity: 0 }}
                animate={{ left: ['2%', '62%'], opacity: [0, 1, 1, 0] }}
                transition={{ duration: TRIP, ease: 'linear' }}
              >
                all {N} at once
              </motion.span>
            ))}
        </div>
        <span className="grid w-14 shrink-0 justify-items-center gap-0.5 rounded-lg border border-line bg-white py-1.5 text-[11px] font-semibold text-muted">
          <Microchip className="size-4 text-brand" aria-hidden />
          <span className="tabular text-ink">{done}/{N}</span>
        </span>
      </div>
      <p className="mt-2.5 text-xs leading-5 text-muted" aria-live="polite">
        {finished
          ? mode === 'separate'
            ? `${trips} separate trips: the GPU waits a moment for every command.`
            : '1 trip: the GPU gets the whole recording and runs it back to back.'
          : 'Press Play, then switch between the two ways.'}{' '}
        Illustration with {N} of the {programs ? `${programs}` : 'hundreds of'} programs in one prediction.
      </p>
    </div>
  )
}

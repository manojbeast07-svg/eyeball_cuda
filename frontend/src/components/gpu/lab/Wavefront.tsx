import { motion, useReducedMotion } from 'framer-motion'
import type { CSSProperties } from 'react'
import { cn } from '../../ui/cn'

export type WaveMode = 'cpu' | 'gpu' | 'reduced' | 'graphs' | 'fusion' | 'stacked' | 'sweep'

const COLS = 24
const ROWS = 6
const CYCLE_S = 1.6 // the duration of the existing pulse-soft keyframe token

interface Unit {
  span: number
  delay: number
  active: boolean
}

/** Cells per row for a mode; `delay` places each cell on the wave (negative, so the loop is already running). */
function layout(mode: WaveMode, lanes: number, warps: number): Unit[][] {
  const rows: Unit[][] = []
  for (let r = 0; r < ROWS; r++) {
    const row: Unit[] = []
    const span = mode === 'fusion' || mode === 'stacked' ? 3 : mode === 'sweep' ? Math.max(1, Math.min(warps, 8)) : 1
    for (let c = 0; c < COLS; c += span) {
      const s = Math.min(span, COLS - c)
      let phase: number
      if (mode === 'cpu') phase = c * 0.19 + r * 0.05 // a few lanes stepping through items one after another
      else if (mode === 'graphs' || mode === 'stacked') phase = c * 0.06 // one band: the whole recorded sequence at once
      else phase = (c + r) * 0.07 // a diagonal wave across many parallel units
      row.push({ span: s, delay: -(phase % CYCLE_S), active: mode !== 'cpu' || r < lanes })
    }
    rows.push(row)
  }
  return rows
}

/**
 * Conceptual "wavefront" shown while the server measures: rows of processing units with a wave of activity passing
 * through them, shaped by the mode the server reports as running. It is decoration only — it is not driven by, and
 * does not represent, real kernel launches, progress or timing. Opacity-only CSS animation (the existing pulse-soft
 * token), so it costs the browser almost nothing while the server is benchmarking.
 */
export function Wavefront({
  mode,
  lanes = 4,
  warps = 8,
  paused = false,
  half: halfCells,
  className,
}: {
  mode: WaveMode
  /** CPU mode: one lit row per CPU thread (up to the grid's height). */
  lanes?: number
  /** Sweep mode: warps per block (threads per block ÷ 32) — cells pulse together in blocks of this size. */
  warps?: number
  paused?: boolean
  /** Split each unit in two (reduced-precision maths: FP16 or TF32). Defaults from the mode. */
  half?: boolean
  className?: string
}) {
  const reduce = useReducedMotion()
  const rows = layout(mode, Math.max(1, Math.min(lanes, ROWS)), warps)
  const half = halfCells ?? (mode === 'reduced' || mode === 'stacked')
  return (
    <motion.div
      key={`${mode}-${lanes}-${warps}`}
      aria-hidden
      initial={reduce ? false : { opacity: 0 }}
      animate={{ opacity: 1 }}
      transition={{ duration: 0.25 }}
      className={cn('grid gap-1', className)}
      style={{ gridTemplateColumns: `repeat(${COLS}, minmax(0, 1fr))` }}
    >
      {rows.flatMap((row, r) =>
        row.map((u, i) => {
          const cell = cn(
            'rounded-[3px]',
            u.active ? 'bg-brand-bright animate-pulse-soft motion-reduce:animate-none' : 'bg-line',
            paused && '[animation-play-state:paused]',
          )
          const style: CSSProperties = {
            animationDelay: `${u.delay}s`,
            ...(mode === 'cpu' ? { animationDuration: `${CYCLE_S * 2}s` } : null),
            // Reduced motion: a still pattern with the same shape.
            ...(reduce && u.active ? { opacity: 0.55 + 0.45 * Math.abs(Math.sin(u.delay * 2)) } : null),
          }
          return (
            <span key={`${r}-${i}`} className="flex h-3.5 flex-col gap-px sm:h-4" style={{ gridColumn: `span ${u.span}` }}>
              {half ? (
                <>
                  <span className={cn(cell, 'flex-1')} style={style} />
                  <span className={cn(cell, 'flex-1')} style={{ ...style, animationDelay: `${u.delay - 0.4}s` }} />
                </>
              ) : (
                <span className={cn(cell, 'flex-1')} style={style} />
              )}
            </span>
          )
        }),
      )}
    </motion.div>
  )
}

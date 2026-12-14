import { AnimatePresence, motion, useReducedMotion } from 'framer-motion'
import type { SpeedTierId } from '../../api/types'
import { TIERS } from '../../lib/tiers'
import { DrawCheck } from '../motion/Bits'

export interface SpeedBarRow {
  tier: SpeedTierId
  /** Bar length: higher means faster (photos per second, or speed relative to the CPU). */
  speed: number
  value: string
  note?: string
  /** Measured time for one image, for the race replay. */
  ms?: number
}

const RACE_S = 3 // the slowest runner's time on screen; the others follow the measured ratio

/**
 * Three labelled bars, longer = faster, that grow in when they come into view. Every number is printed, so colour is
 * never the only cue. With `race` (a counter) each row's runner crosses its track in its measured time, scaled so the
 * slowest takes RACE_S seconds.
 */
export function SpeedBars({ rows, caption, race = 0 }: { rows: SpeedBarRow[]; caption: string; race?: number }) {
  const reduce = useReducedMotion()
  const max = Math.max(...rows.map((r) => r.speed), 1e-9)
  const slowest = Math.max(...rows.map((r) => r.ms ?? 0), 1e-9)
  return (
    <figure>
      <ul className="space-y-3.5">
        {rows.map((r, i) => {
          const tier = TIERS[r.tier]
          const width = Math.max((r.speed / max) * 100, 1.2)
          const seconds = r.ms ? (r.ms / slowest) * RACE_S : 0
          return (
            <li key={r.tier} className="grid grid-cols-[6.5rem_minmax(0,1fr)] items-start gap-x-3">
              <div className="pt-0.5 text-[13px] font-bold text-ink">{tier.name}</div>
              <div className="min-w-0" title={`${tier.name}: ${r.value}${r.note ? ` · ${r.note}` : ''}`}>
                <div className="relative h-5 rounded-r-[4px] bg-canvas" aria-hidden>
                  <motion.div
                    className="h-full rounded-r-[4px]"
                    style={{ background: tier.color }}
                    initial={{ width: reduce ? `${width}%` : '0%' }}
                    whileInView={{ width: `${width}%` }}
                    viewport={{ once: true }}
                    transition={{ type: 'spring', stiffness: 90, damping: 18, delay: 0.15 * i }}
                  />
                  <AnimatePresence>
                    {race > 0 && r.ms != null && (
                      <motion.span
                        key={`${race}-runner`}
                        className="absolute top-1/2 grid size-6 -translate-x-1/2 -translate-y-1/2 place-items-center rounded-full border-2 border-white text-white shadow-[var(--shadow-float)]"
                        style={{ background: tier.color }}
                        initial={{ left: reduce ? '100%' : '0%' }}
                        animate={{ left: '100%' }}
                        exit={{ opacity: 0 }}
                        transition={reduce ? { duration: 0 } : { duration: Math.max(seconds, 0.05), ease: 'linear' }}
                      >
                        <motion.span
                          className="grid"
                          initial={{ scale: 0 }}
                          animate={{ scale: 1 }}
                          transition={{ delay: reduce ? 0 : Math.max(seconds, 0.05), type: 'spring', stiffness: 500, damping: 14 }}
                        >
                          <DrawCheck className="size-3.5" delay={reduce ? 0 : Math.max(seconds, 0.05)} />
                        </motion.span>
                      </motion.span>
                    )}
                  </AnimatePresence>
                </div>
                <div className="mt-1 flex flex-wrap items-baseline gap-x-2 text-[13px]">
                  <span className="font-bold tabular text-ink">{r.value}</span>
                  {r.note && <span className="text-muted">{r.note}</span>}
                </div>
              </div>
            </li>
          )
        })}
      </ul>
      <figcaption className="mt-3 text-xs text-muted">{caption}</figcaption>
    </figure>
  )
}

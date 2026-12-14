import { AnimatePresence, motion, useReducedMotion } from 'framer-motion'
import { useMemo, useRef } from 'react'
import { useAmbientLoop } from '../../motion/ambient'
import { SERIES } from '../../../lib/colors'
import { formatNumber } from '../../../lib/format'
import { cn } from '../../ui/cn'

/**
 * Motion pieces for the GPU Lab showcase. Every one is an illustration of what happens (never progress or timing) and
 * has a still version for reduced motion.
 */

/** Thumbnails of the random retina images a measurement graded, dealt in like cards when a new draw arrives. */
export function ImageDeck({ ids, names, drawKey }: { ids?: (string | null)[] | null; names: string[]; drawKey: string }) {
  const reduce = useReducedMotion()
  const cards = (ids ?? [])
    .map((id, i) => ({ id, name: names[i] }))
    .filter((c): c is { id: string; name: string } => Boolean(c.id))
    .slice(0, 5)
  return (
    <div className="mt-3 flex items-center gap-2.5">
      {cards.length > 0 && (
        <div className="flex shrink-0 items-center pl-1" aria-hidden>
          {cards.map((c, i) => (
            <motion.img
              key={`${drawKey}-${c.id}`}
              src={`/api/library/${c.id}/thumbnail`}
              alt=""
              loading="lazy"
              width={32}
              height={32}
              title={c.name}
              className="-ml-2 size-8 rounded-full border-2 border-white bg-ink object-cover shadow-card first:ml-0"
              initial={reduce ? false : { opacity: 0, y: -26, x: 18, rotate: -40, scale: 0.5 }}
              animate={{ opacity: 1, y: 0, x: 0, rotate: (i - (cards.length - 1) / 2) * 7, scale: 1 }}
              transition={{ type: 'spring', stiffness: 300, damping: 18, delay: reduce ? 0 : 0.12 + 0.09 * i }}
              whileHover={reduce ? undefined : { y: -5, scale: 1.3, rotate: 0, zIndex: 10 }}
            />
          ))}
        </div>
      )}
      <span className="text-xs leading-4 text-muted" title={names.join(', ')}>
        Graded {formatNumber(names.length)} randomly picked retina image{names.length === 1 ? '' : 's'} ({names.slice(0, 2).join(', ')}
        {names.length > 2 ? ', …' : ''})
      </span>
    </div>
  )
}

/**
 * The batch as tiles: one per image going through the AI together. With cache-sized groups the tiles regroup into the
 * measured group size.
 */
export function BatchTiles({ count, group }: { count: number; group?: number | null }) {
  const reduce = useReducedMotion()
  const size = Math.max(1, group && group < count ? group : count)
  const groups = Array.from({ length: Math.ceil(count / size) }, (_, k) => Math.min(size, count - k * size))
  const tile = count <= 8 ? 'size-3.5' : count <= 32 ? 'size-2.5' : 'size-[7px]'
  let n = 0
  return (
    <div className="mt-2.5" aria-hidden>
      <motion.div layout className={cn('flex max-w-[15rem] flex-wrap', size < count ? 'gap-1.5' : 'gap-[3px]')}>
        {groups.map((g, k) => (
          <motion.div
            layout
            key={`${size}-${k}`}
            // One ungrouped batch wraps inside the box like the groups do.
            className={cn('flex gap-[3px]', size < count ? 'rounded-[4px] bg-lavender p-[2px]' : 'w-full flex-wrap')}
            transition={{ type: 'spring', stiffness: 260, damping: 24 }}
          >
            {Array.from({ length: g }, () => {
              const i = n++
              return (
                <motion.span
                  layout
                  key={i}
                  className={cn('block rounded-[2px] bg-brand', tile)}
                  initial={reduce ? false : { scale: 0, opacity: 0 }}
                  animate={{ scale: 1, opacity: 1 }}
                  transition={{ type: 'spring', stiffness: 420, damping: 22, delay: reduce ? 0 : Math.min(i * 0.006, 0.6) }}
                />
              )
            })}
          </motion.div>
        ))}
      </motion.div>
    </div>
  )
}

const loop = (duration: number, reduce: boolean | null) =>
  reduce ? { duration: 0 } : { duration, repeat: Infinity, ease: 'easeInOut' as const, repeatDelay: 0.6 }

function FP16Picture({ reduce }: { reduce: boolean | null }) {
  return (
    <div className="space-y-2.5">
      {[32, 16].map((bits, row) => (
        <div key={bits} className="flex items-center gap-3">
          <span className="tabular w-14 shrink-0 text-right text-xs font-semibold text-muted">{bits}-bit</span>
          <div className="flex gap-[2px]">
            {Array.from({ length: 32 }, (_, i) => (
              <motion.span
                key={i}
                className="block h-4 w-1.5 rounded-[1px] bg-brand sm:w-2"
                initial={false}
                animate={
                  row === 0 || i < 16
                    ? { opacity: 1, scaleY: 1 }
                    : reduce
                      ? { opacity: 0.12, scaleY: 0.4 }
                      : { opacity: [1, 1, 0.12, 0.12, 1], scaleY: [1, 1, 0.4, 0.4, 1] }
                }
                transition={row === 0 || i < 16 ? undefined : { ...loop(3.2, reduce), delay: reduce ? 0 : (i - 16) * 0.03 }}
              />
            ))}
          </div>
        </div>
      ))}
      <p className="pl-[4.25rem] text-xs text-muted">Half the bits per number: half the bytes to move, and the tensor cores work in 16-bit.</p>
    </div>
  )
}

function FusionPicture({ reduce }: { reduce: boolean | null }) {
  const steps = ['multiply', 'add', 'sigmoid', 'scale']
  return (
    <div>
      <div className="relative flex h-12 items-center justify-center">
        {steps.map((name, i) => {
          const spread = (i - 1.5) * 76
          return (
            <motion.span
              key={name}
              className="absolute grid h-9 w-[68px] place-items-center rounded-lg border border-brand/40 bg-white text-xs font-semibold text-brand-deep"
              initial={false}
              animate={reduce ? { x: spread } : { x: [spread, spread, 0, 0, spread], opacity: [1, 1, 0, 0, 1] }}
              transition={loop(3.6, reduce)}
            >
              {name}
            </motion.span>
          )
        })}
        {!reduce && (
          <motion.span
            className="absolute grid h-10 place-items-center rounded-lg bg-brand px-4 text-xs font-bold text-white shadow-card"
            initial={false}
            animate={{ opacity: [0, 0, 1, 1, 0], scale: [0.6, 0.6, 1, 1, 0.6] }}
            transition={loop(3.6, reduce)}
          >
            one merged GPU program
          </motion.span>
        )}
      </div>
      <p className="mt-2 text-center text-xs text-muted">
        Small steps that each read and write the graphics memory become one program that reads once and writes once.
      </p>
    </div>
  )
}

function FoldPicture({ reduce }: { reduce: boolean | null }) {
  return (
    <div>
      <div className="flex h-12 items-center justify-center gap-2 [perspective:600px]">
        <span className="grid h-10 w-32 place-items-center rounded-lg bg-brand text-xs font-bold text-white shadow-card">convolution</span>
        <motion.span
          className="grid h-10 w-32 origin-left place-items-center rounded-lg border border-dashed border-brand/60 bg-lavender text-xs font-semibold text-brand-deep"
          initial={false}
          animate={reduce ? { rotateY: 0 } : { rotateY: [0, 0, -95, -95, 0], x: [0, 0, -70, -70, 0], opacity: [1, 1, 0, 0, 1] }}
          transition={loop(3.6, reduce)}
        >
          normalization
        </motion.span>
      </div>
      <p className="mt-2 text-center text-xs text-muted">
        Each of the 49 normalization layers is folded into the convolution before it, ahead of time: the same maths in one pass instead of two.
      </p>
    </div>
  )
}

function GroupsPicture({ reduce, l2Mb }: { reduce: boolean | null; l2Mb?: number | null }) {
  const pairs = [0, 1, 2, 3]
  return (
    <div>
      <div className="relative h-14 overflow-hidden rounded-lg">
        <div className="absolute inset-y-1 left-1/2 w-24 -translate-x-1/2 rounded-lg border-2 border-dashed border-brand/50 bg-lavender/60" />
        <span className="absolute bottom-1 left-1/2 -translate-x-1/2 text-[10px] font-semibold text-brand-deep">
          on-chip cache{l2Mb ? ` · ${formatNumber(l2Mb, 0)} MB` : ''}
        </span>
        {pairs.map((p) => (
          <motion.div
            key={p}
            className="absolute top-2 flex gap-[3px]"
            initial={false}
            animate={reduce ? { left: `${12 + p * 6}%`, opacity: 1 } : { left: ['-8%', '44%', '44%', '104%'], opacity: [0, 1, 1, 0] }}
            transition={reduce ? { duration: 0 } : { duration: 3.2, times: [0, 0.35, 0.65, 1], repeat: Infinity, ease: 'easeInOut', delay: p * 0.8 }}
          >
            <span className="block size-4 rounded-[3px] bg-brand" />
            <span className="block size-4 rounded-[3px] bg-brand" />
          </motion.div>
        ))}
      </div>
      <p className="mt-2 text-center text-xs text-muted">
        A couple of images at a time, so each layer&apos;s results stay in the fast on-chip cache instead of the slower graphics memory.
      </p>
    </div>
  )
}

function ReplayPicture({ reduce }: { reduce: boolean | null }) {
  const rows = [
    { label: 'Without replay', dots: 9, big: false },
    { label: 'Replay', dots: 1, big: true },
  ]
  return (
    <div className="space-y-2">
      {rows.map((r) => (
        <div key={r.label} className="flex items-center gap-3">
          <span className="w-24 shrink-0 text-right text-xs font-semibold text-muted">{r.label}</span>
          <span className="shrink-0 rounded-md bg-canvas px-1.5 py-0.5 text-[10px] font-bold text-muted ring-1 ring-line">CPU</span>
          <div className="relative h-4 min-w-0 flex-1 overflow-hidden">
            <span className="absolute inset-x-0 top-1/2 border-t border-dashed border-line-strong" />
            {Array.from({ length: r.dots }, (_, i) => (
              <motion.span
                key={i}
                className={cn('absolute top-1/2 -translate-y-1/2 rounded-full bg-brand', r.big ? 'h-3 w-8 rounded-md' : 'size-2')}
                initial={false}
                animate={reduce ? { left: `${(i / r.dots) * 85}%` } : { left: ['-6%', '100%'] }}
                transition={
                  reduce
                    ? { duration: 0 }
                    : { duration: r.big ? 1.6 : 1.4, repeat: Infinity, ease: 'linear', delay: i * (3 / r.dots), repeatDelay: r.big ? 1.4 : 1.6 }
                }
              />
            ))}
          </div>
          <span className="shrink-0 rounded-md bg-brand px-1.5 py-0.5 text-[10px] font-bold text-white">GPU</span>
        </div>
      ))}
      <p className="text-center text-xs text-muted">The CPU sends one recorded command instead of one per GPU program, so the graphics card never waits for it.</p>
    </div>
  )
}

export type ExplainerOpt = 'fp16' | 'fusion' | 'fold' | 'groups' | 'graphs'

/** What one optimization does, as a looping illustration (a still drawing with reduced motion). */
export function OptimizationExplainer({ opt, name, l2Mb }: { opt: ExplainerOpt; name: string; l2Mb?: number | null }) {
  const ref = useRef<HTMLDivElement>(null)
  // The loops run only on screen, and pause while the server measures (a still drawing then).
  const reduce = !useAmbientLoop(ref)
  return (
    <div ref={ref} className="mt-4 overflow-hidden rounded-xl border border-line bg-canvas/60 p-4">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <p className="text-[13px] font-bold text-ink">
          What <span className="text-brand-deep">{name}</span> does
        </p>
        <p className="text-[11px] text-muted">Illustration · point at an optimization to see it</p>
      </div>
      <AnimatePresence mode="wait" initial={false}>
        <motion.div
          key={opt}
          initial={reduce ? false : { opacity: 0, y: 8 }}
          animate={{ opacity: 1, y: 0 }}
          exit={reduce ? undefined : { opacity: 0, y: -8 }}
          transition={{ duration: 0.25 }}
          className="mt-3"
        >
          {opt === 'fp16' && <FP16Picture reduce={reduce} />}
          {opt === 'fusion' && <FusionPicture reduce={reduce} />}
          {opt === 'fold' && <FoldPicture reduce={reduce} />}
          {opt === 'groups' && <GroupsPicture reduce={reduce} l2Mb={l2Mb} />}
          {opt === 'graphs' && <ReplayPicture reduce={reduce} />}
        </motion.div>
      </AnimatePresence>
    </div>
  )
}

const BURST_COLORS = [SERIES.violet, SERIES.orange, SERIES.aqua, SERIES.blue]

/** A burst and a rising badge when a measured step beats the one before it (a still badge with reduced motion). */
export function GainBurst({ text, burstKey }: { text: string; burstKey: string }) {
  const reduce = useReducedMotion()
  const particles = useMemo(
    () =>
      Array.from({ length: 16 }, (_, i) => {
        const angle = (i / 16) * Math.PI * 2 + (i % 2 ? 0.2 : 0)
        const r = 46 + (i % 3) * 16
        return { x: Math.cos(angle) * r, y: Math.sin(angle) * r, color: BURST_COLORS[i % BURST_COLORS.length], size: 5 + (i % 3) * 2 }
      }),
    [],
  )
  if (reduce) {
    return (
      <span className="pointer-events-none absolute right-4 top-4 rounded-full bg-success-soft px-2.5 py-1 text-xs font-bold text-success" role="status">
        {text}
      </span>
    )
  }
  return (
    <div key={burstKey} className="pointer-events-none absolute right-10 top-16 z-10" role="status">
      {particles.map((p, i) => (
        <motion.span
          key={i}
          className="absolute left-0 top-0 rounded-full"
          style={{ background: p.color, width: p.size, height: p.size }}
          initial={{ x: 0, y: 0, opacity: 1, scale: 0.4 }}
          animate={{ x: p.x, y: p.y, opacity: 0, scale: 1 }}
          transition={{ duration: 1.1, ease: 'easeOut', delay: 0.05 }}
        />
      ))}
      <motion.span
        className="absolute -left-10 -top-3 whitespace-nowrap rounded-full bg-success-soft px-2.5 py-1 text-xs font-bold text-success shadow-card"
        initial={{ opacity: 0, y: 10, scale: 0.6 }}
        animate={{ opacity: [0, 1, 1, 0], y: [10, -14, -26, -44], scale: [0.6, 1.1, 1, 1] }}
        transition={{ duration: 2.6, times: [0, 0.15, 0.75, 1], ease: 'easeOut' }}
      >
        {text}
      </motion.span>
    </div>
  )
}

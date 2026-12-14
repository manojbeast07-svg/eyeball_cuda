import { animate, motion, useInView, useReducedMotion } from 'framer-motion'
import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { SERIES } from '../../lib/colors'
import { cn } from '../ui/cn'
import { useAmbientLoop } from './ambient'

/** Counts up to a value the first time it is on screen, and glides to new values (instant with reduced motion). */
export function AnimatedNumber({ value, format, duration = 1.1, className }: { value: number; format: (v: number) => string; duration?: number; className?: string }) {
  const ref = useRef<HTMLSpanElement>(null)
  const inView = useInView(ref, { once: true })
  const reduce = useReducedMotion()
  const [shown, setShown] = useState(reduce ? value : 0)
  const from = useRef(0)
  useEffect(() => {
    if (!inView) return
    if (reduce) {
      setShown(value)
      from.current = value
      return
    }
    const controls = animate(from.current, value, { duration, ease: [0.16, 1, 0.3, 1], onUpdate: setShown })
    from.current = value
    return () => controls.stop()
  }, [inView, value, reduce, duration])
  return (
    <span ref={ref} className={className}>
      {format(shown)}
    </span>
  )
}

/** A check mark that draws itself. */
export function DrawCheck({ className, delay = 0 }: { className?: string; delay?: number }) {
  const reduce = useReducedMotion()
  return (
    <svg viewBox="0 0 24 24" className={className} fill="none" stroke="currentColor" strokeWidth={3} strokeLinecap="round" strokeLinejoin="round" aria-hidden>
      <motion.path
        d="M5 12.5l4.5 4.5L19 7.5"
        initial={reduce ? false : { pathLength: 0 }}
        animate={{ pathLength: 1 }}
        transition={{ duration: 0.45, delay, ease: 'easeOut' }}
      />
    </svg>
  )
}

/**
 * Dots travelling along a connector, as an illustration of data moving between two steps (on screen only). Each dot
 * rides a full-size carrier that is translated across the track, so the loop runs on the compositor.
 */
export function FlowDots({
  vertical,
  count = 3,
  duration = 1.8,
  active = true,
  tone = 'brand',
  className,
}: {
  vertical?: boolean
  count?: number
  duration?: number
  active?: boolean
  /** White dots read on a filled (violet) connector, violet ones on an empty track. */
  tone?: 'brand' | 'white'
  className?: string
}) {
  const ref = useRef<HTMLSpanElement>(null)
  const run = useAmbientLoop(ref) && active
  const path = vertical ? ['translateY(-15%)', 'translateY(115%)'] : ['translateX(-15%)', 'translateX(115%)']
  return (
    <span ref={ref} aria-hidden className={cn('pointer-events-none absolute inset-0 overflow-hidden rounded-[inherit]', className)}>
      {run &&
        Array.from({ length: count }, (_, i) => (
          <motion.span
            key={i}
            className="absolute inset-0"
            initial={{ transform: path[0], opacity: 0 }}
            animate={{ transform: path, opacity: [0, 1, 1, 0] }}
            transition={{ duration, repeat: Infinity, ease: 'linear', delay: (i * duration) / count }}
          >
            <span
              className={cn(
                'absolute rounded-full',
                tone === 'white' ? 'bg-white' : 'bg-brand-bright',
                vertical ? 'left-1/2 top-0 h-2 w-[5px] -translate-x-1/2' : 'left-0 top-1/2 h-[5px] w-2 -translate-y-1/2',
              )}
            />
          </motion.span>
        ))}
    </span>
  )
}

/** Words that rise into place one after another; screen readers get the plain text once. */
export function WordReveal({ text, className, delay = 0, stagger = 0.07 }: { text: string; className?: string; delay?: number; stagger?: number }) {
  const reduce = useReducedMotion()
  const words = text.split(' ')
  return (
    <span className={className}>
      <span className="sr-only">{text}</span>
      <span aria-hidden className="[perspective:600px]">
        {words.map((w, i) => (
          <motion.span
            key={`${w}-${i}`}
            className="inline-block origin-bottom"
            initial={reduce ? { opacity: 0 } : { opacity: 0, y: '0.55em', rotateX: -55 }}
            animate={{ opacity: 1, y: 0, rotateX: 0 }}
            transition={reduce ? { duration: 0.3, delay } : { type: 'spring', stiffness: 220, damping: 20, delay: delay + i * stagger }}
          >
            {w}
            {i < words.length - 1 ? ' ' : ''}
          </motion.span>
        ))}
      </span>
    </span>
  )
}

const BURST = [SERIES.violet, SERIES.orange, SERIES.aqua, SERIES.blue]

/** One-shot burst of coloured dots from the centre of its (relative) parent, for a finished result. */
export function Burst({ count = 18, radius = 70, className }: { count?: number; radius?: number; className?: string }) {
  const reduce = useReducedMotion()
  const dots = useMemo(
    () =>
      Array.from({ length: count }, (_, i) => {
        const a = (i / count) * Math.PI * 2 + (i % 2 ? 0.18 : 0)
        const r = radius * (0.65 + ((i * 37) % 10) / 22)
        return { x: Math.cos(a) * r, y: Math.sin(a) * r, color: BURST[i % BURST.length], size: 4 + (i % 3) * 2 }
      }),
    [count, radius],
  )
  if (reduce) return null
  return (
    <span aria-hidden className={cn('pointer-events-none absolute left-1/2 top-1/2 z-20', className)}>
      {dots.map((d, i) => (
        <motion.span
          key={i}
          className="absolute left-0 top-0 rounded-full"
          style={{ background: d.color, width: d.size, height: d.size }}
          initial={{ x: 0, y: 0, opacity: 1, scale: 0.3 }}
          animate={{ x: d.x, y: d.y, opacity: 0, scale: 1 }}
          transition={{ duration: 1.2, ease: 'easeOut', delay: 0.05 + (i % 4) * 0.03 }}
        />
      ))}
    </span>
  )
}

/** A one-time sheen that sweeps across its (relative, overflow-hidden) parent, e.g. when a result arrives. */
export function Sheen({ delay = 0.2, className }: { delay?: number; className?: string }) {
  const reduce = useReducedMotion()
  if (reduce) return null
  return (
    <motion.span
      aria-hidden
      className={cn('pointer-events-none absolute inset-y-0 left-0 z-10 w-1/2 bg-gradient-to-r from-transparent via-white/60 to-transparent', className)}
      initial={{ x: '-120%' }}
      animate={{ x: '320%' }}
      transition={{ duration: 1.1, delay, ease: 'easeInOut' }}
    />
  )
}

/** Gently bobs its child up and down while on screen (ambient). */
export function Float({ children, className, distance = 6, duration = 3.2 }: { children: ReactNode; className?: string; distance?: number; duration?: number }) {
  const ref = useRef<HTMLSpanElement>(null)
  const run = useAmbientLoop(ref)
  // A plain transform keyframe list, so the browser runs the loop off the main thread.
  return (
    <motion.span
      ref={ref}
      className={cn('inline-block', className)}
      animate={{ transform: run ? ['translateY(0px)', `translateY(${-distance}px)`, 'translateY(0px)'] : 'translateY(0px)' }}
      transition={run ? { duration, repeat: Infinity, ease: 'easeInOut' } : { duration: 0.3 }}
    >
      {children}
    </motion.span>
  )
}

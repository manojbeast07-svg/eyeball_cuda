import { motion, useInView, useMotionTemplate, useMotionValue, useReducedMotion, useSpring } from 'framer-motion'
import { useEffect, useRef, useState, type KeyboardEvent, type PointerEvent, type ReactNode } from 'react'
import { cn } from '../ui/cn'

/**
 * A square image with a second image revealed inside a round lens that follows the pointer (arrow keys move it too,
 * Home centres it). With reduced motion the lens jumps instead of gliding.
 */
export function Lens({
  base,
  overlay,
  overlayOpacity = 1,
  label,
  radius = 19,
  className,
  children,
}: {
  base: string
  overlay: string
  overlayOpacity?: number
  /** Accessible description of what the lens shows. */
  label: string
  /** Lens radius as a percentage of the image's width. */
  radius?: number
  className?: string
  children?: ReactNode
}) {
  const reduce = useReducedMotion()
  const mx = useMotionValue(50)
  const my = useMotionValue(50)
  const sx = useSpring(mx, reduce ? { stiffness: 10000, damping: 1000 } : { stiffness: 380, damping: 34 })
  const sy = useSpring(my, reduce ? { stiffness: 10000, damping: 1000 } : { stiffness: 380, damping: 34 })
  const mask = useMotionTemplate`radial-gradient(ellipse ${radius}% ${radius}% at ${sx}% ${sy}%, black 97%, transparent 100%)`
  const left = useMotionTemplate`${sx}%`
  const top = useMotionTemplate`${sy}%`
  const set = (x: number, y: number) => {
    mx.set(Math.max(0, Math.min(100, x)))
    my.set(Math.max(0, Math.min(100, y)))
  }
  const move = (e: PointerEvent<HTMLDivElement>) => {
    const r = e.currentTarget.getBoundingClientRect()
    set(((e.clientX - r.left) / r.width) * 100, ((e.clientY - r.top) / r.height) * 100)
  }
  const key = (e: KeyboardEvent<HTMLDivElement>) => {
    const step = e.shiftKey ? 12 : 5
    const moves: Record<string, [number, number]> = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] }
    if (moves[e.key]) {
      e.preventDefault()
      set(mx.get() + moves[e.key][0], my.get() + moves[e.key][1])
    } else if (e.key === 'Home') {
      e.preventDefault()
      set(50, 50)
    }
  }
  return (
    <div
      className={cn(
        'relative aspect-square cursor-none overflow-hidden rounded-xl bg-ink ring-1 ring-line focus-visible:outline-none focus-visible:ring-4 focus-visible:ring-brand/50',
        className,
      )}
      style={{ touchAction: 'pan-y' }}
      tabIndex={0}
      role="img"
      aria-label={`${label}. Move the pointer, or use the arrow keys, to move the lens.`}
      onPointerMove={move}
      onKeyDown={key}
    >
      <img src={base} alt="" className="absolute inset-0 size-full object-cover" draggable={false} />
      <motion.img
        src={overlay}
        alt=""
        className="absolute inset-0 size-full object-cover"
        style={{ opacity: overlayOpacity, maskImage: mask, WebkitMaskImage: mask }}
        draggable={false}
      />
      <motion.span
        aria-hidden
        className="pointer-events-none absolute aspect-square -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-white/90 shadow-[var(--shadow-float)]"
        style={{ left, top, width: `${radius * 2}%` }}
      />
      {children}
    </div>
  )
}

/** Characters of a block of text revealed over time once it is on screen: [ref for the block, characters shown]. */
export function useTypewriter(total: number, charMs = 9) {
  const ref = useRef<HTMLDivElement>(null)
  const inView = useInView(ref, { once: true, margin: '0px 0px -40px 0px' })
  const reduce = useReducedMotion()
  const [chars, setChars] = useState(reduce ? total : 0)
  useEffect(() => {
    if (reduce) {
      setChars(total)
      return
    }
    if (!inView) return
    let frame = 0
    const t0 = performance.now()
    const tick = () => {
      const c = Math.min(total, Math.floor((performance.now() - t0) / charMs))
      setChars(c)
      if (c < total) frame = requestAnimationFrame(tick)
    }
    frame = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(frame)
  }, [inView, reduce, total, charMs])
  return [ref, chars] as const
}

import { motion, useMotionTemplate, useMotionValue, useReducedMotion, useSpring } from 'framer-motion'
import type { PointerEvent, ReactNode } from 'react'
import { cn } from '../ui/cn'

/**
 * Tilts toward a mouse pointer in 3-D with a soft lavender glare under it. Touch and pen do not tilt; with reduced
 * motion it stays flat.
 */
export function Tilt({
  children,
  className,
  max = 6,
  glare = true,
  lift = true,
}: {
  children: ReactNode
  className?: string
  /** Largest rotation in degrees. */
  max?: number
  glare?: boolean
  lift?: boolean
}) {
  const reduce = useReducedMotion()
  const rx = useSpring(0, { stiffness: 220, damping: 18 })
  const ry = useSpring(0, { stiffness: 220, damping: 18 })
  const lifted = useSpring(0, { stiffness: 260, damping: 22 })
  const gx = useMotionValue(50)
  const gy = useMotionValue(50)
  const shine = useMotionValue(0)
  const background = useMotionTemplate`radial-gradient(circle at ${gx}% ${gy}%, var(--color-lavender), transparent 62%)`

  const move = (e: PointerEvent<HTMLDivElement>) => {
    if (reduce || e.pointerType !== 'mouse') return
    const r = e.currentTarget.getBoundingClientRect()
    const px = (e.clientX - r.left) / r.width
    const py = (e.clientY - r.top) / r.height
    ry.set((px - 0.5) * 2 * max)
    rx.set(-(py - 0.5) * 2 * max)
    gx.set(px * 100)
    gy.set(py * 100)
    shine.set(1)
    if (lift) lifted.set(-4)
  }
  const leave = () => {
    rx.set(0)
    ry.set(0)
    lifted.set(0)
    shine.set(0)
  }

  return (
    <motion.div
      className={cn('relative', className)}
      style={reduce ? undefined : { rotateX: rx, rotateY: ry, y: lifted, transformPerspective: 900 }}
      onPointerMove={move}
      onPointerLeave={leave}
    >
      {children}
      {glare && !reduce && (
        <motion.span
          aria-hidden
          className="pointer-events-none absolute inset-0 z-10 rounded-[inherit] mix-blend-multiply transition-opacity duration-300"
          style={{ background, opacity: shine }}
        />
      )}
    </motion.div>
  )
}

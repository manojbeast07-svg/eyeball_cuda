import { motion, useReducedMotion, useSpring } from 'framer-motion'
import type { PointerEvent, ReactNode } from 'react'
import { cn } from '../ui/cn'

/** Leans its child (usually a button) a few pixels toward a mouse pointer and springs back when it leaves. */
export function Magnetic({ children, className, strength = 0.3, limit = 7 }: { children: ReactNode; className?: string; strength?: number; limit?: number }) {
  const reduce = useReducedMotion()
  const x = useSpring(0, { stiffness: 320, damping: 16 })
  const y = useSpring(0, { stiffness: 320, damping: 16 })
  const clamp = (v: number) => Math.max(-limit, Math.min(limit, v))
  const move = (e: PointerEvent<HTMLSpanElement>) => {
    if (reduce || e.pointerType !== 'mouse') return
    const r = e.currentTarget.getBoundingClientRect()
    x.set(clamp((e.clientX - (r.left + r.width / 2)) * strength))
    y.set(clamp((e.clientY - (r.top + r.height / 2)) * strength))
  }
  const leave = () => {
    x.set(0)
    y.set(0)
  }
  return (
    <motion.span className={cn('inline-flex', className)} style={reduce ? undefined : { x, y }} onPointerMove={move} onPointerLeave={leave}>
      {children}
    </motion.span>
  )
}

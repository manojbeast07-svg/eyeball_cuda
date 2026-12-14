import { motion, useInView, useReducedMotion, type Variants } from 'framer-motion'
import { useRef, type ReactNode } from 'react'

/** Rises and fades in the first time it scrolls into view (just fades with reduced motion). */
export function Reveal({ children, className, delay = 0, y = 18 }: { children: ReactNode; className?: string; delay?: number; y?: number }) {
  const reduce = useReducedMotion()
  return (
    <motion.div
      className={className}
      initial={{ opacity: 0, y: reduce ? 0 : y }}
      whileInView={{ opacity: 1, y: 0 }}
      viewport={{ once: true, margin: '0px 0px -60px 0px' }}
      transition={{ duration: 0.5, ease: [0.22, 1, 0.36, 1], delay }}
    >
      {children}
    </motion.div>
  )
}

const group: Variants = { hidden: {}, shown: (stagger: number) => ({ transition: { staggerChildren: stagger } }) }
const itemMotion: Variants = {
  hidden: { opacity: 0, y: 16, scale: 0.98 },
  shown: { opacity: 1, y: 0, scale: 1, transition: { type: 'spring', stiffness: 260, damping: 24 } },
}
const itemStill: Variants = { hidden: { opacity: 0 }, shown: { opacity: 1, transition: { duration: 0.3 } } }

/**
 * A list whose items (StaggerItem) arrive one after another when it scrolls into view. It drives its items with
 * `animate` (not a scroll gesture), so an item that mounts later, e.g. when its data loads, still animates in.
 */
export function Stagger({
  children,
  className,
  as = 'div',
  stagger = 0.07,
  label,
}: {
  children: ReactNode
  className?: string
  as?: 'div' | 'ul' | 'ol' | 'dl'
  stagger?: number
  label?: string
}) {
  const Tag = as === 'ul' ? motion.ul : as === 'ol' ? motion.ol : as === 'dl' ? motion.dl : motion.div
  // One ref that fits whichever of the four tags is rendered.
  const ref = useRef<HTMLDivElement & HTMLUListElement & HTMLOListElement & HTMLDListElement>(null)
  const inView = useInView(ref, { once: true, margin: '0px 0px -40px 0px' })
  return (
    <Tag
      ref={ref}
      className={className}
      aria-label={label}
      variants={group}
      custom={stagger}
      initial="hidden"
      animate={inView ? 'shown' : 'hidden'}
    >
      {children}
    </Tag>
  )
}

export function StaggerItem({ children, className, as = 'div' }: { children: ReactNode; className?: string; as?: 'div' | 'li' }) {
  const reduce = useReducedMotion()
  const Tag = as === 'li' ? motion.li : motion.div
  return (
    <Tag className={className} variants={reduce ? itemStill : itemMotion}>
      {children}
    </Tag>
  )
}

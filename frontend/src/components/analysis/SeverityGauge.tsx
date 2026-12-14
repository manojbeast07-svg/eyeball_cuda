import { motion, useReducedMotion, useSpring, useTransform } from 'framer-motion'
import { useEffect, useState } from 'react'
import type { ClassificationResponse } from '../../api/types'
import { sequentialViolet } from '../../lib/colors'
import { formatPercent } from '../../lib/format'

const CX = 110
const CY = 112
const R = 90
const GAP = 2.5 // degrees between segments
const NEEDLE = R - 24

const point = (deg: number, r = R) => [CX + r * Math.cos((deg * Math.PI) / 180), CY + r * Math.sin((deg * Math.PI) / 180)] as const

function arc(from: number, to: number) {
  const [x0, y0] = point(from)
  const [x1, y1] = point(to)
  return `M ${x0.toFixed(2)} ${y0.toFixed(2)} A ${R} ${R} 0 0 1 ${x1.toFixed(2)} ${y1.toFixed(2)}`
}

/**
 * The five grades as a half-dial, light (healthy) to dark (most severe); the needle swings to the predicted grade.
 * Pointing at a segment shows that grade's probability. Every value is the model's own output for this image.
 */
export function SeverityGauge({ result }: { result: ClassificationResponse }) {
  const reduce = useReducedMotion()
  const [hover, setHover] = useState<number | null>(null)
  const n = result.probabilities.length
  const span = 180 / n
  const shown = hover ?? result.predicted_class
  const p = result.probabilities[shown]
  const target = (result.predicted_class + 0.5) * span - 90 // needle angle from straight up, in degrees
  // The needle's tip is computed from a spring-driven angle (no CSS rotation, so it always turns about the hub).
  const angle = useSpring(reduce ? target : -90, { stiffness: 55, damping: 8 })
  useEffect(() => {
    if (reduce) {
      angle.jump(target)
      return
    }
    const t = window.setTimeout(() => angle.set(target), 350)
    return () => window.clearTimeout(t)
  }, [angle, target, reduce])
  const tipX = useTransform(angle, (a) => CX + NEEDLE * Math.sin((a * Math.PI) / 180))
  const tipY = useTransform(angle, (a) => CY - NEEDLE * Math.cos((a * Math.PI) / 180))
  return (
    <figure className="w-full max-w-[240px]">
      <svg
        viewBox="0 0 220 128"
        className="w-full overflow-visible"
        role="img"
        aria-label={`Severity dial: grade ${result.predicted_class} of ${n - 1}, ${result.predicted_name}, ${formatPercent(result.confidence, 0)} sure`}
        onMouseLeave={() => setHover(null)}
      >
        {result.probabilities.map((g, i) => {
          const from = 180 + i * span + GAP / 2
          const to = 180 + (i + 1) * span - GAP / 2
          const predicted = i === result.predicted_class
          const [lx, ly] = point(180 + (i + 0.5) * span, R + 17)
          return (
            <g key={g.class_index}>
              <motion.path
                d={arc(from, to)}
                fill="none"
                stroke={sequentialViolet(0.18 + (i / (n - 1)) * 0.8)}
                strokeLinecap="round"
                className="cursor-pointer"
                initial={reduce ? false : { pathLength: 0, opacity: 0 }}
                animate={{ pathLength: 1, opacity: predicted || hover === i ? 1 : 0.32, strokeWidth: predicted ? 19 : hover === i ? 17 : 14 }}
                transition={{ pathLength: { duration: 0.5, delay: 0.08 * i }, opacity: { duration: 0.25 }, strokeWidth: { type: 'spring', stiffness: 400, damping: 20 } }}
                onMouseEnter={() => setHover(i)}
              />
              <text x={lx} y={ly + 4} textAnchor="middle" className={`tabular text-[11px] font-bold ${predicted ? 'fill-ink' : 'fill-muted'}`}>
                {g.class_index}
              </text>
            </g>
          )
        })}
        {/* The needle: a spring with a little overshoot, from grade 0 to the predicted grade. */}
        <motion.line x1={CX} y1={CY} x2={tipX} y2={tipY} className="stroke-ink" strokeWidth={4} strokeLinecap="round" />
        <motion.circle cx={tipX} cy={tipY} r={4} className="fill-brand" />
        <circle cx={CX} cy={CY} r={9} className="fill-ink" />
        <circle cx={CX} cy={CY} r={3.5} className="fill-white" />
      </svg>
      <figcaption className="-mt-1 text-center text-xs text-muted">
        <span className="font-semibold text-ink">Grade {p.class_index}</span> · {p.class_name} · {formatPercent(p.probability, p.probability < 0.01 ? 1 : 0)}
        {hover == null ? ' (predicted)' : ''}
      </figcaption>
    </figure>
  )
}

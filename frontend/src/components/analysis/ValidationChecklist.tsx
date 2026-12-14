import { motion, useReducedMotion } from 'framer-motion'
import type { ValidationCheck } from '../../api/types'
import { StatusDot } from '../ui/StatusIndicator'

/** The server's checks, arriving one after another with a pop on each status dot. */
export function ValidationChecklist({ checks }: { checks: ValidationCheck[] }) {
  const reduce = useReducedMotion()
  return (
    <ul className="space-y-1.5" aria-label="Server validation checks">
      {checks.map((check, i) => (
        <motion.li
          key={check.id}
          className="flex items-start gap-2 text-[13px] leading-5"
          initial={reduce ? { opacity: 0 } : { opacity: 0, x: -10 }}
          animate={{ opacity: 1, x: 0 }}
          transition={{ delay: i * 0.09, type: 'spring', stiffness: 320, damping: 26 }}
        >
          <motion.span
            className="mt-0.5"
            initial={reduce ? false : { scale: 0 }}
            animate={{ scale: [0, 1.5, 1] }}
            transition={{ delay: 0.1 + i * 0.09, duration: 0.45 }}
          >
            <StatusDot status={check.status === 'passed' ? 'completed' : check.status === 'warning' ? 'warning' : 'failed'} />
          </motion.span>
          <span className="min-w-0">
            <span className="font-semibold text-ink">{check.label}</span>
            <span className="text-muted"> — {check.detail}</span>
          </span>
        </motion.li>
      ))}
    </ul>
  )
}

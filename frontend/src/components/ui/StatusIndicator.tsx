import { CircleCheck, CircleDashed, CircleX, LoaderCircle, TriangleAlert, type LucideIcon } from 'lucide-react'
import { cn } from './cn'

export type IndicatorStatus = 'waiting' | 'in_progress' | 'completed' | 'failed' | 'warning' | 'unavailable'

const MAP: Record<IndicatorStatus, { icon: LucideIcon; label: string; className: string; spin?: boolean }> = {
  waiting: { icon: CircleDashed, label: 'Waiting', className: 'text-muted bg-[#f4f1f9]' },
  in_progress: { icon: LoaderCircle, label: 'In progress', className: 'text-brand bg-lavender', spin: true },
  completed: { icon: CircleCheck, label: 'Completed', className: 'text-success bg-success-soft' },
  failed: { icon: CircleX, label: 'Failed', className: 'text-danger bg-danger-soft' },
  warning: { icon: TriangleAlert, label: 'Warning', className: 'text-warning bg-warning-soft' },
  unavailable: { icon: CircleDashed, label: 'Unavailable', className: 'text-muted bg-[#f4f1f9]' },
}

/** Status is always icon + label (never colour alone). */
export function StatusIndicator({
  status,
  label,
  size = 'md',
  className,
}: {
  status: IndicatorStatus
  label?: string
  size?: 'sm' | 'md'
  className?: string
}) {
  const cfg = MAP[status]
  const Icon = cfg.icon
  return (
    <span
      className={cn(
        'inline-flex items-center gap-1.5 rounded-full font-semibold',
        size === 'sm' ? 'px-2 py-0.5 text-[11px]' : 'px-2.5 py-1 text-xs',
        cfg.className,
        className,
      )}
    >
      <Icon className={cn(size === 'sm' ? 'size-3' : 'size-3.5', cfg.spin && 'animate-spin')} aria-hidden />
      {label ?? cfg.label}
    </span>
  )
}

export function StatusDot({ status }: { status: IndicatorStatus }) {
  const cfg = MAP[status]
  const Icon = cfg.icon
  return <Icon className={cn('size-4 shrink-0', cfg.className.split(' ')[0], cfg.spin && 'animate-spin')} aria-label={cfg.label} />
}

import type { LucideIcon } from 'lucide-react'
import type { ReactNode } from 'react'
import { cn } from './cn'

export function StatTile({
  label,
  value,
  hint,
  icon: Icon,
  className,
  emphasis,
}: {
  label: ReactNode
  value: ReactNode
  hint?: ReactNode
  icon?: LucideIcon
  className?: string
  emphasis?: boolean
}) {
  return (
    <div
      className={cn(
        'rounded-2xl border p-4',
        emphasis ? 'border-brand/25 bg-gradient-to-br from-lavender to-white' : 'border-line bg-white',
        className,
      )}
    >
      <div className="flex items-center gap-2 text-[13px] font-medium text-muted">
        {Icon && <Icon className="size-4 text-brand" aria-hidden />}
        <span>{label}</span>
      </div>
      <div className="mt-1.5 text-2xl font-bold tracking-tight text-ink">{value}</div>
      {hint && <div className="mt-1 text-xs leading-5 text-muted">{hint}</div>}
    </div>
  )
}

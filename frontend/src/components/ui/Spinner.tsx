import { LoaderCircle } from 'lucide-react'
import { cn } from './cn'

export function Spinner({ className, label = 'Loading' }: { className?: string; label?: string }) {
  return (
    <span role="status" className="inline-flex items-center gap-2 text-sm text-muted">
      <LoaderCircle className={cn('size-4 animate-spin text-brand', className)} aria-hidden />
      <span>{label}</span>
    </span>
  )
}

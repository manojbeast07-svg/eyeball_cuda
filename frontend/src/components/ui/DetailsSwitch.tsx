import { SlidersHorizontal } from 'lucide-react'
import { useId } from 'react'
import { useDetails } from '../../hooks/useDetails'
import { Button } from './Button'
import { cn } from './cn'

export function DetailsSwitch({ className }: { className?: string }) {
  const { technical, setTechnical } = useDetails()
  const hint = useId()
  return (
    <button
      type="button"
      role="switch"
      aria-checked={technical}
      aria-label="Technical details"
      aria-describedby={hint}
      onClick={() => setTechnical(!technical)}
      className={cn(
        'flex w-full items-center gap-3 rounded-xl border border-line bg-white px-3 py-2.5 text-left transition-colors hover:border-brand/40',
        className,
      )}
    >
      <SlidersHorizontal className="size-4 shrink-0 text-brand" aria-hidden />
      <span className="min-w-0 flex-1">
        <span className="block text-[13px] font-semibold text-ink">Technical details</span>
        <span id={hint} className="block text-[11px] leading-4 text-muted">
          {technical ? 'Showing every measurement' : 'Off: simple view'}
        </span>
      </span>
      <span aria-hidden className={cn('relative h-5 w-9 shrink-0 rounded-full transition-colors', technical ? 'bg-brand' : 'bg-line-strong')}>
        <span
          className={cn('absolute top-0.5 size-4 rounded-full bg-white shadow transition-transform', technical ? 'translate-x-[18px]' : 'translate-x-0.5')}
        />
      </span>
    </button>
  )
}

/** End-of-page pointer to the hidden expert content; nothing is shown once it is visible. */
export function TechnicalHint({ children }: { children: string }) {
  const { technical, setTechnical } = useDetails()
  if (technical) return null
  return (
    <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-dashed border-line-strong bg-white/70 px-4 py-3">
      <p className="min-w-0 flex-1 text-sm leading-6 text-muted">
        <strong className="font-semibold text-ink">Want more detail?</strong> {children}
      </p>
      <Button size="sm" variant="soft" icon={SlidersHorizontal} onClick={() => setTechnical(true)}>
        Show technical details
      </Button>
    </div>
  )
}

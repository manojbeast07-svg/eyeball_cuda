import { Stethoscope } from 'lucide-react'
import { cn } from './cn'

export function Disclaimer({ className, compact }: { className?: string; compact?: boolean }) {
  return (
    <div
      role="note"
      className={cn(
        'flex items-start gap-2.5 rounded-xl border border-warning/25 bg-warning-soft text-[13px] leading-5 text-[#7c3a06]',
        compact ? 'px-3 py-2' : 'px-4 py-3',
        className,
      )}
    >
      <Stethoscope className="mt-0.5 size-4 shrink-0 text-warning" aria-hidden />
      <p>
        <strong className="font-semibold">Educational prototype — not a clinical diagnosis.</strong>{' '}
        {!compact &&
          'RetinaVisionAI was trained on public research datasets and has not been clinically validated. Never use it to make medical decisions.'}
      </p>
    </div>
  )
}

import { AnimatePresence, motion } from 'framer-motion'
import { ChevronDown, Lightbulb, type LucideIcon } from 'lucide-react'
import { useId, useState, type ReactNode } from 'react'
import { cn } from './cn'

/** Expandable plain-language explanation ("What is happening?", "How to read this chart"). */
export function TechnicalExplanation({
  title = 'What is happening?',
  children,
  defaultOpen = false,
  icon: Icon = Lightbulb,
  className,
}: {
  title?: string
  children: ReactNode
  defaultOpen?: boolean
  icon?: LucideIcon
  className?: string
}) {
  const [open, setOpen] = useState(defaultOpen)
  const id = useId()
  return (
    <div className={cn('rounded-xl border border-line bg-canvas', className)}>
      <button
        type="button"
        aria-expanded={open}
        aria-controls={id}
        onClick={() => setOpen((o) => !o)}
        className="flex w-full items-center gap-2 rounded-xl px-3.5 py-2.5 text-left text-[13px] font-semibold text-ink transition-colors hover:text-brand"
      >
        <Icon className="size-4 shrink-0 text-brand" aria-hidden />
        <span className="flex-1">{title}</span>
        <ChevronDown className={cn('size-4 text-muted transition-transform', open && 'rotate-180')} aria-hidden />
      </button>
      <AnimatePresence initial={false}>
        {open && (
          <motion.div
            id={id}
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: 'auto', opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            transition={{ duration: 0.2, ease: 'easeOut' }}
            className="overflow-hidden"
          >
            <div className="space-y-2 px-3.5 pb-3.5 text-[13px] leading-6 text-muted">{children}</div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  )
}

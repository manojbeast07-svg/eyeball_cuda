import { useEffect, useId, useLayoutEffect, useRef, useState, type ReactNode } from 'react'
import { createPortal } from 'react-dom'
import { GLOSSARY, type GlossaryTerm } from '../../lib/glossary'

interface Position {
  left: number
  top: number
  width: number
  above: boolean
}

/** A technical term with an accessible definition tooltip (hover, focus or tap). */
export function Term({ term, children }: { term: GlossaryTerm; children?: ReactNode }) {
  const [open, setOpen] = useState(false)
  const [pos, setPos] = useState<Position | null>(null)
  const ref = useRef<HTMLButtonElement>(null)
  const hideTimer = useRef<number | undefined>(undefined)
  const id = useId()

  useLayoutEffect(() => {
    if (!open || !ref.current) return
    const r = ref.current.getBoundingClientRect()
    const width = Math.min(300, window.innerWidth - 24)
    const left = Math.min(Math.max(12, r.left + r.width / 2 - width / 2), window.innerWidth - width - 12)
    const above = r.top > 160
    setPos({ left, top: above ? r.top - 8 : r.bottom + 8, width, above })
  }, [open])

  useEffect(() => {
    if (!open) return
    const close = () => setOpen(false)
    window.addEventListener('scroll', close, { passive: true, capture: true })
    window.addEventListener('resize', close)
    return () => {
      window.removeEventListener('scroll', close, { capture: true })
      window.removeEventListener('resize', close)
    }
  }, [open])

  const show = () => {
    window.clearTimeout(hideTimer.current)
    setOpen(true)
  }
  const hide = () => {
    hideTimer.current = window.setTimeout(() => setOpen(false), 80)
  }

  return (
    <>
      <button
        ref={ref}
        type="button"
        aria-describedby={open ? id : undefined}
        className="cursor-help bg-transparent p-0 font-[inherit] text-inherit underline decoration-brand/45 decoration-dotted decoration-[1.5px] underline-offset-[3px] hover:decoration-brand"
        onMouseEnter={show}
        onMouseLeave={hide}
        onFocus={show}
        onBlur={hide}
        onClick={() => setOpen((o) => !o)}
        onKeyDown={(e) => {
          if (e.key === 'Escape') setOpen(false)
        }}
      >
        {children ?? term}
      </button>
      {open &&
        pos &&
        createPortal(
          <div
            role="tooltip"
            id={id}
            style={{
              position: 'fixed',
              left: pos.left,
              top: pos.top,
              width: pos.width,
              transform: pos.above ? 'translateY(-100%)' : undefined,
            }}
            className="pointer-events-none z-[60] rounded-xl bg-ink px-3.5 py-2.5 text-xs leading-5 text-white shadow-[var(--shadow-float)]"
          >
            <span className="font-semibold text-[#ddd6fe]">{term}. </span>
            {GLOSSARY[term]}
          </div>,
          document.body,
        )}
    </>
  )
}

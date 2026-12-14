import { cn } from './cn'

const TICKS = [10, 20, 30, 40, 50, 60, 70, 80, 90]

/**
 * "Scan sweep" loading overlay for a box whose contents are being measured: a glowing line sweeps down every 1.8 s
 * over scale marks on the left and top edges, with an optional label. Decorative and never a progress bar (it moves
 * at the same speed however long the server takes); it ignores the pointer and is hidden from assistive technology,
 * since the surrounding UI already reports progress. With reduced motion only the marks and the label remain.
 *
 * Place it as the last child of a `relative` element; it clips to that element's rounded corners.
 */
export function ScanSweep({
  label,
  labelPosition = 'center',
  className,
}: {
  label?: string
  /** `center` for an empty box; `top` once real content is showing, so the label never covers it. */
  labelPosition?: 'center' | 'top'
  className?: string
}) {
  return (
    <div aria-hidden className={cn('pointer-events-none absolute inset-0 z-10 overflow-hidden rounded-[inherit]', className)}>
      {TICKS.map((t) => (
        <span key={`left-${t}`} className="absolute left-0 h-px w-2 bg-line-strong" style={{ top: `${t}%` }} />
      ))}
      {TICKS.map((t) => (
        <span key={`top-${t}`} className="absolute top-0 h-2 w-px bg-line-strong" style={{ left: `${t}%` }} />
      ))}
      <div className="absolute inset-0 animate-scan-sweep motion-reduce:hidden">
        <div className="h-0.5 w-full bg-brand-bright shadow-[0_0_12px_2px_rgb(139_92_246/0.55)]" />
      </div>
      {label &&
        (labelPosition === 'center' ? (
          <div className="absolute inset-0 grid place-items-center">
            <span className="rounded-md bg-white/85 px-2.5 py-1 font-mono text-[11px] font-semibold tracking-[0.22em] text-brand-deep backdrop-blur-sm">
              {label}
            </span>
          </div>
        ) : (
          <span className="absolute left-1/2 top-1 -translate-x-1/2 rounded-md bg-white/90 px-2 py-px font-mono text-[10px] font-semibold tracking-[0.22em] text-brand-deep">
            {label}
          </span>
        ))}
    </div>
  )
}

import type { ReactNode } from 'react'

export interface TooltipRow {
  label: ReactNode
  value: ReactNode
  color?: string
  shape?: 'line' | 'square'
}

/** Tooltip body in the house style: values lead, labels follow, line keys for series. */
export function ChartTooltipBox({ title, rows, note }: { title?: ReactNode; rows: TooltipRow[]; note?: ReactNode }) {
  return (
    <div className="min-w-[180px] max-w-[300px] rounded-xl border border-line bg-white px-3 py-2.5 text-xs shadow-[var(--shadow-float)]">
      {title && <div className="mb-1.5 font-semibold text-ink">{title}</div>}
      <div className="space-y-1">
        {rows.map((row, i) => (
          <div key={i} className="flex items-center gap-2">
            {row.color && (
              <span
                aria-hidden
                className={row.shape === 'square' ? 'size-2.5 rounded-[3px]' : 'h-[3px] w-3 rounded-full'}
                style={{ background: row.color }}
              />
            )}
            <span className="tabular font-semibold text-ink">{row.value}</span>
            <span className="text-muted">{row.label}</span>
          </div>
        ))}
      </div>
      {note && <div className="mt-1.5 border-t border-line pt-1.5 leading-4 text-muted">{note}</div>}
    </div>
  )
}

export function LegendItem({ color, label, shape = 'square' }: { color: string; label: ReactNode; shape?: 'line' | 'square' }) {
  return (
    <span className="inline-flex items-center gap-1.5 text-xs font-medium text-muted">
      <span
        aria-hidden
        className={shape === 'square' ? 'size-2.5 rounded-[3px]' : 'h-[3px] w-3.5 rounded-full'}
        style={{ background: color }}
      />
      {label}
    </span>
  )
}

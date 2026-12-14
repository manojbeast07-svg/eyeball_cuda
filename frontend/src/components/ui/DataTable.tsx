import type { ReactNode } from 'react'
import { cn } from './cn'

export interface TableData {
  caption: string
  columns: string[]
  rows: ReactNode[][]
  align?: Array<'left' | 'right'>
}

export function DataTable({ data, className }: { data: TableData; className?: string }) {
  return (
    <div className={cn('overflow-x-auto rounded-xl border border-line', className)}>
      <table className="w-full min-w-[420px] border-collapse text-left text-[13px]">
        <caption className="sr-only">{data.caption}</caption>
        <thead>
          <tr className="bg-canvas">
            {data.columns.map((col, i) => (
              <th
                key={col}
                scope="col"
                className={cn(
                  'border-b border-line px-3 py-2 text-xs font-semibold text-muted',
                  (data.align?.[i] ?? (i === 0 ? 'left' : 'right')) === 'right' && 'text-right',
                )}
              >
                {col}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {data.rows.map((row, r) => (
            <tr key={r} className="border-b border-line last:border-0 hover:bg-canvas/70">
              {row.map((cell, i) => {
                const right = (data.align?.[i] ?? (i === 0 ? 'left' : 'right')) === 'right'
                return i === 0 ? (
                  <th key={i} scope="row" className="px-3 py-2 font-medium text-ink">
                    {cell}
                  </th>
                ) : (
                  <td key={i} className={cn('tabular whitespace-nowrap px-3 py-2 text-ink', right && 'text-right')}>
                    {cell}
                  </td>
                )
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

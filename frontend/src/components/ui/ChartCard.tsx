import { ChartColumn, Table2, type LucideIcon } from 'lucide-react'
import { useState, type ReactNode } from 'react'
import { Card, CardHeader } from './Card'
import { DataTable, type TableData } from './DataTable'
import { Segmented } from './Segmented'
import { TechnicalExplanation } from './TechnicalExplanation'
import { cn } from './cn'

/** Chart container: title, controls, chart ⇄ table view and a "How to read this chart" note. */
export function ChartCard({
  title,
  description,
  icon,
  controls,
  table,
  howToRead,
  children,
  footer,
  className,
  id,
}: {
  title: ReactNode
  description?: ReactNode
  icon?: LucideIcon
  controls?: ReactNode
  table?: TableData
  howToRead?: ReactNode
  children: ReactNode
  footer?: ReactNode
  className?: string
  id?: string
}) {
  const [view, setView] = useState<'chart' | 'table'>('chart')
  return (
    <Card className={cn('flex flex-col p-5', className)} id={id}>
      <CardHeader
        title={title}
        description={description}
        icon={icon}
        actions={
          table ? (
            <Segmented
              size="sm"
              label="Chart or table view"
              value={view}
              onChange={setView}
              options={[
                {
                  value: 'chart',
                  label: (
                    <>
                      <ChartColumn className="size-3.5" aria-hidden /> Chart
                    </>
                  ),
                },
                {
                  value: 'table',
                  label: (
                    <>
                      <Table2 className="size-3.5" aria-hidden /> Table
                    </>
                  ),
                },
              ]}
            />
          ) : undefined
        }
      />
      {controls && <div className="mt-4 flex flex-wrap items-center gap-2">{controls}</div>}
      <div className="mt-4 min-h-0 min-w-0 flex-1">{view === 'chart' || !table ? children : <DataTable data={table} />}</div>
      {footer && <div className="mt-3 text-xs leading-5 text-muted">{footer}</div>}
      {howToRead && (
        <TechnicalExplanation title="How to read this chart" className="mt-4">
          {howToRead}
        </TechnicalExplanation>
      )}
    </Card>
  )
}

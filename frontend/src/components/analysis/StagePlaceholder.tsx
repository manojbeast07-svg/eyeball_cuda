import { LoaderCircle } from 'lucide-react'
import { Float } from '../motion/Bits'
import { ScanSweep } from '../ui/ScanSweep'
import type { StageState } from '../../hooks/useAnalysis'
import { STAGES, type StageId } from '../../lib/pipeline'
import { Card } from '../ui/Card'
import { StatusIndicator } from '../ui/StatusIndicator'
import { ErrorState } from '../ui/States'

/** Shown in a section until its stage has produced real output. */
export function StagePlaceholder({
  stage,
  state,
  waitingText,
  runningText,
  onRetry,
}: {
  stage: StageId
  state: StageState
  waitingText: string
  runningText?: string
  onRetry?: () => void
}) {
  const def = STAGES.find((s) => s.id === stage)!
  const Icon = def.icon
  if (state.status === 'failed')
    return <ErrorState title={`${def.title} failed`} message={state.error} onRetry={onRetry} retryLabel={state.errorCode === 'image_not_found' ? 'Re-upload and retry' : 'Retry'} />
  return (
    <Card className="relative flex flex-col items-center gap-3 overflow-hidden border-dashed px-6 py-10 text-center sm:flex-row sm:text-left">
      {state.status === 'in_progress' ? (
        <span className="grid size-12 shrink-0 place-items-center rounded-2xl bg-lavender text-brand animate-pulse-soft motion-reduce:animate-none">
          <LoaderCircle className="size-6 animate-spin" aria-hidden />
        </span>
      ) : (
        <Float distance={5} duration={3.4} className="shrink-0">
          <span className="grid size-12 place-items-center rounded-2xl bg-lavender text-brand">
            <Icon className="size-6" aria-hidden />
          </span>
        </Float>
      )}
      <div className="min-w-0 flex-1">
        <StatusIndicator status={state.status} size="sm" />
        <p className="mt-1.5 text-sm leading-6 text-muted">
          {state.status === 'in_progress' ? (runningText ?? 'Running on the server…') : waitingText}
        </p>
      </div>
      {state.status === 'in_progress' && <ScanSweep label="WORKING…" labelPosition="top" />}
    </Card>
  )
}

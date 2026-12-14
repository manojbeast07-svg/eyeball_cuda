import { motion, useReducedMotion } from 'framer-motion'
import { Check, ChevronDown, RefreshCw, X } from 'lucide-react'
import { useState, type ReactNode } from 'react'
import { Link } from 'react-router'
import type { Stages } from '../hooks/useAnalysis'
import { formatMs } from '../lib/format'
import { STAGES, STATUS_LABEL, type StageDefinition, type StageId, type StageStatus } from '../lib/pipeline'
import { FlowDots } from './motion/Bits'
import { Button } from './ui/Button'
import { StatusIndicator } from './ui/StatusIndicator'
import { cn } from './ui/cn'

const NODE: Record<StageStatus, string> = {
  waiting: 'bg-white text-[#9c93ad] ring-1 ring-line-strong',
  in_progress: 'bg-brand text-white ring-4 ring-brand/20',
  completed: 'bg-lavender text-brand-deep ring-1 ring-brand/30',
  failed: 'bg-danger-soft text-danger ring-1 ring-danger/40',
}

function Node({ stage, status, size = 'md' }: { stage: StageDefinition; status: StageStatus; size?: 'sm' | 'md' }) {
  const Icon = stage.icon
  const reduce = useReducedMotion()
  const dims = size === 'sm' ? 'size-9' : 'size-12'
  const pop = reduce ? false : { scale: 0, rotate: -45 }
  return (
    <span
      className={cn(
        'relative grid shrink-0 place-items-center rounded-2xl transition-[background-color,color,transform] duration-300 group-hover/stage:scale-110 motion-reduce:group-hover/stage:scale-100',
        dims,
        NODE[status],
      )}
    >
      {status === 'in_progress' && (
        <motion.span
          aria-hidden
          className="absolute inset-0 rounded-2xl bg-brand"
          animate={{ opacity: [0.35, 0, 0.35], scale: [1, 1.25, 1] }}
          transition={{ duration: 1.8, repeat: Infinity, ease: 'easeInOut' }}
        />
      )}
      <Icon className={cn('relative', size === 'sm' ? 'size-[18px]' : 'size-[22px]')} aria-hidden />
      {status === 'completed' && (
        <motion.span
          initial={pop}
          animate={{ scale: 1, rotate: 0 }}
          transition={{ type: 'spring', stiffness: 520, damping: 16 }}
          className="absolute -right-1.5 -top-1.5 grid size-5 place-items-center rounded-full bg-success text-white ring-2 ring-white"
        >
          <Check className="size-3" strokeWidth={3} aria-hidden />
        </motion.span>
      )}
      {status === 'failed' && (
        <motion.span
          initial={pop}
          animate={{ scale: 1, rotate: 0 }}
          transition={{ type: 'spring', stiffness: 520, damping: 16 }}
          className="absolute -right-1.5 -top-1.5 grid size-5 place-items-center rounded-full bg-danger text-white ring-2 ring-white"
        >
          <X className="size-3" strokeWidth={3} aria-hidden />
        </motion.span>
      )}
    </span>
  )
}

/** The link between two stages; data dots flow along it while the stage after it is running. */
function Connector({ filled, vertical, flowing }: { filled: boolean; vertical?: boolean; flowing?: boolean }) {
  return (
    <span
      aria-hidden
      className={cn('relative overflow-hidden rounded-full bg-line', vertical ? 'mx-auto h-full w-[3px]' : 'h-[3px] w-full')}
    >
      <motion.span
        className={cn('absolute rounded-full bg-gradient-to-r from-brand-bright to-brand', vertical ? 'inset-x-0 top-0' : 'inset-y-0 left-0')}
        initial={false}
        animate={vertical ? { height: filled ? '100%' : '0%' } : { width: filled ? '100%' : '0%' }}
        transition={{ duration: 0.45, ease: 'easeOut' }}
      />
      {flowing && <FlowDots vertical={vertical} tone={filled ? 'white' : 'brand'} count={2} duration={1.1} />}
    </span>
  )
}

interface PipelineProps {
  stages: Stages
  variant?: 'full' | 'compact'
  /** Builds a link for a stage (e.g. "/analyze#prediction"); stages become navigable. */
  linkFor?: (stage: StageDefinition) => string
  onRetry?: (stage: StageId) => void
  retryDisabled?: boolean
  className?: string
}

function StageLabel({ stage, status, ms, full }: { stage: StageDefinition; status: StageStatus; ms: number | null; full: boolean }) {
  const pill = (
    <span className="inline-flex flex-wrap items-center justify-center gap-1">
      <StatusIndicator status={status} size="sm" />
      {status === 'completed' && ms != null && <span className="tabular text-[11px] text-muted">{formatMs(ms)}</span>}
    </span>
  )
  if (!full)
    return (
      <>
        <span className="block text-[13px] font-bold text-ink">{stage.short}</span>
        <span className="mt-1 block">{pill}</span>
      </>
    )
  // Status first so the pills line up across columns regardless of description length.
  return (
    <>
      {pill}
      <span className="mt-1.5 block text-sm font-bold text-ink">{stage.title}</span>
      <span className="mt-1 block text-xs leading-[1.45] text-muted">{stage.description}</span>
    </>
  )
}

// Failures caused by the file itself: retrying the same file cannot help, so recovery is choosing another image.
const REJECTED = new Set(['client_validation', 'invalid_image'])

// What to tell the visitor when a stage is the next one to happen (not yet running).
const NEXT_HINT: Partial<Record<StageId, string>> = {
  image: 'Drop an image of the back of the eye below, or browse for one.',
  validation: 'The image is waiting to be uploaded and checked by the server.',
  preprocessing: 'Press “Run analysis” to send the image through every remaining stage.',
}

/** One plain-language line describing what is happening now (compact tracker only). */
function Narration({ stages }: { stages: Stages }) {
  if (STAGES.some((s) => stages[s.id].status === 'failed')) return null
  const active = STAGES.find((s) => stages[s.id].status === 'in_progress')
  const next = STAGES.find((s) => stages[s.id].status === 'waiting')
  const stage = active ?? next
  if (!stage)
    return (
      <p className="flex items-center gap-2 text-[13px] leading-5 text-ink">
        <Check className="size-4 shrink-0 text-success" aria-hidden />
        <span>
          <strong className="font-semibold">All {STAGES.length} stages completed.</strong>{' '}
          <span className="text-muted">Scroll down to explore each result, or click a stage to jump to it.</span>
        </span>
      </p>
    )
  const Icon = stage.icon
  return (
    <p className="flex items-center gap-2 text-[13px] leading-5 text-ink">
      <Icon className={cn('size-4 shrink-0', active ? 'text-brand' : 'text-muted')} aria-hidden />
      <span>
        <strong className="font-semibold">
          {active ? 'Now' : stage.id === 'image' ? 'Start here' : 'Next'} · {stage.title}.
        </strong>{' '}
        <span className="text-muted">{active ? stage.description : (NEXT_HINT[stage.id] ?? stage.description)}</span>
      </span>
    </p>
  )
}

/** The seven-stage pipeline. Horizontal on wide screens, vertical stepper on narrow ones. */
export function WorkflowPipeline({ stages, variant = 'full', linkFor, onRetry, retryDisabled, className }: PipelineProps) {
  const full = variant === 'full'
  const failed = STAGES.find((s) => stages[s.id].status === 'failed')
  const active = STAGES.find((s) => stages[s.id].status === 'in_progress')
  const [expanded, setExpanded] = useState(false)
  const completedCount = STAGES.filter((s) => stages[s.id].status === 'completed').length

  const wrap = (stage: StageDefinition, content: ReactNode, cls: string) => {
    const label = `${stage.title}: ${STATUS_LABEL[stages[stage.id].status]}`
    return linkFor ? (
      <Link to={linkFor(stage)} className={cn(cls, 'group/stage rounded-2xl transition-colors hover:bg-lavender/50')} aria-label={label}>
        {content}
      </Link>
    ) : (
      <div className={cn(cls, 'group/stage')} aria-label={label} role="group">
        {content}
      </div>
    )
  }

  return (
    <div className={className}>
      {/* Horizontal pipeline */}
      <ol className={cn('hidden items-start', full ? 'xl:flex' : 'md:flex')} aria-label="Analysis pipeline">
        {STAGES.map((stage, i) => {
          const st = stages[stage.id]
          return (
            <li key={stage.id} className="flex min-w-0 flex-1 items-start">
              {wrap(
                stage,
                <>
                  <Node stage={stage} status={st.status} size={full ? 'md' : 'sm'} />
                  <span className={cn('block text-center', full ? 'mt-2.5' : 'mt-1.5')}>
                    <StageLabel stage={stage} status={st.status} ms={st.ms} full={full} />
                  </span>
                </>,
                cn(
                  'flex w-full min-w-0 flex-col items-center px-1.5',
                  full ? 'py-2' : 'py-1',
                  st.status === 'in_progress' && 'bg-lavender/70',
                ),
              )}
              {i < STAGES.length - 1 && (
                <span className={cn('flex w-6 shrink-0 items-center lg:w-8', full ? 'mt-[30px]' : 'mt-[24px]')}>
                  <Connector filled={st.status === 'completed'} flowing={stages[STAGES[i + 1].id].status === 'in_progress'} />
                </span>
              )}
            </li>
          )
        })}
      </ol>
      {!full && (
        <div className="mt-1.5 hidden border-t border-line px-1.5 pt-2.5 md:block">
          <Narration stages={stages} />
        </div>
      )}

      {/* Vertical stepper (narrow screens) */}
      <div className={cn(full ? 'xl:hidden' : 'md:hidden')}>
        {!full && (
          <button
            type="button"
            onClick={() => setExpanded((e) => !e)}
            aria-expanded={expanded}
            className="mb-2 flex w-full items-center justify-between rounded-xl border border-line bg-white px-3 py-2.5 text-left text-sm"
          >
            <span className="font-semibold text-ink">
              {active ? `Now: ${active.title}` : failed ? `Failed: ${failed.title}` : `${completedCount} of ${STAGES.length} stages completed`}
            </span>
            <span className="inline-flex items-center gap-1 text-xs font-semibold text-brand">
              {expanded ? 'Hide stages' : 'Show stages'}
              <ChevronDown className={cn('size-4 transition-transform', expanded && 'rotate-180')} aria-hidden />
            </span>
          </button>
        )}
        {!full && !expanded && (
          <div className="px-1 pb-1">
            <Narration stages={stages} />
          </div>
        )}
        {(full || expanded) && (
          <ol className="flex flex-col" aria-label="Analysis pipeline">
            {STAGES.map((stage, i) => {
              const st = stages[stage.id]
              return (
                <li key={stage.id} className="grid grid-cols-[48px_1fr] gap-x-3">
                  <div className="flex flex-col items-center">
                    <Node stage={stage} status={st.status} size="sm" />
                    {i < STAGES.length - 1 && (
                      <span className="flex min-h-5 w-full flex-1 py-1">
                        <Connector filled={st.status === 'completed'} vertical flowing={stages[STAGES[i + 1].id].status === 'in_progress'} />
                      </span>
                    )}
                  </div>
                  {wrap(
                    stage,
                    <>
                      <span className="flex flex-wrap items-center gap-2">
                        <span className="text-sm font-bold text-ink">{stage.title}</span>
                        <StatusIndicator status={st.status} size="sm" />
                        {st.status === 'completed' && st.ms != null && (
                          <span className="tabular text-[11px] text-muted">{formatMs(st.ms)}</span>
                        )}
                      </span>
                      <span className="mt-0.5 block text-xs leading-5 text-muted">{stage.description}</span>
                    </>,
                    cn('-mt-0.5 mb-3 block px-2 py-1.5', st.status === 'in_progress' && 'bg-lavender/70'),
                  )}
                </li>
              )
            })}
          </ol>
        )}
      </div>

      {failed && stages[failed.id].error && (
        <div role="alert" className="mt-4 flex flex-wrap items-center gap-3 rounded-xl border border-danger/25 bg-danger-soft px-4 py-3">
          <X className="size-4 shrink-0 text-danger" aria-hidden />
          <p className="min-w-0 flex-1 text-sm text-[#7f1d1d]">
            <strong className="font-semibold text-danger">{failed.title} failed.</strong> {stages[failed.id].error}
          </p>
          {onRetry && !REJECTED.has(stages[failed.id].errorCode ?? '') && (
            <Button size="sm" variant="danger" icon={RefreshCw} onClick={() => onRetry(failed.id)} disabled={retryDisabled}>
              {stages[failed.id].errorCode === 'image_not_found' ? 'Re-upload and retry' : `Retry ${failed.short.toLowerCase()}`}
            </Button>
          )}
          {REJECTED.has(stages[failed.id].errorCode ?? '') && linkFor && (
            <Link to={linkFor(STAGES[0])} className="text-sm font-semibold text-danger underline underline-offset-2">
              Choose a different image
            </Link>
          )}
        </div>
      )}
    </div>
  )
}

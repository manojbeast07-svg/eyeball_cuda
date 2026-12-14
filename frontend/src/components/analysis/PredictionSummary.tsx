import { motion, useReducedMotion } from 'framer-motion'
import { BrainCircuit, CircleCheck, Clock3, Cpu, Microchip, TriangleAlert } from 'lucide-react'
import type { ClassificationResponse, Sample } from '../../api/types'
import { formatDateTime, formatMs, formatPercent } from '../../lib/format'
import { Badge } from '../ui/Badge'
import { Card } from '../ui/Card'
import { Disclaimer } from '../ui/Disclaimer'
import { Term } from '../ui/Term'
import { cn } from '../ui/cn'
import { useDetails } from '../../hooks/useDetails'
import { PLAIN_GRADE } from '../../lib/grades'
import { AnimatedNumber, WordReveal } from '../motion/Bits'
import { SeverityGauge } from './SeverityGauge'

/** Five-class probabilities in emphasis form: predicted grade in violet, the rest muted, values labelled. */
export function ClassProbabilityChart({ result }: { result: ClassificationResponse }) {
  const { technical } = useDetails()
  return (
    <div>
      <div className="flex items-baseline justify-between">
        <h4 className="text-[13px] font-bold text-ink">{technical ? 'Probability for every grade' : 'How sure the AI is about each grade'}</h4>
        <span className="text-xs text-muted">{technical ? 'softmax output · sums to 100%' : 'adds up to 100%'}</span>
      </div>
      <ul className="mt-3 space-y-2.5" aria-label="Class probabilities">
        {result.probabilities.map((p) => {
          const top = p.class_index === result.predicted_class
          return (
            <li
              key={p.class_index}
              className="group -mx-1.5 grid grid-cols-[minmax(0,9.5rem)_1fr_3.75rem] items-center gap-3 rounded-lg px-1.5 py-0.5 transition-colors hover:bg-lavender/50 sm:grid-cols-[11rem_1fr_4rem]"
            >
              <span className="min-w-0">
                <span className={cn('block truncate text-[13px] font-semibold', top ? 'text-ink' : 'text-[#4d4560]')}>{p.class_name}</span>
                <span className="block text-[11px] text-muted">Grade {p.class_index}</span>
              </span>
              <span className="relative h-3 overflow-hidden rounded-full bg-[#f1ecf8]" aria-hidden title={p.description}>
                <motion.span
                  className={cn('absolute inset-y-0 left-0 rounded-full transition-colors', top ? 'bg-brand' : 'bg-[#cbbfe0] group-hover:bg-brand-bright')}
                  initial={{ width: 0 }}
                  animate={{ width: `${Math.max(p.probability * 100, p.probability > 0 ? 0.6 : 0)}%` }}
                  transition={{ duration: 0.7, ease: 'easeOut', delay: 0.05 * p.class_index }}
                />
              </span>
              <span className={cn('tabular text-right text-[13px]', top ? 'font-bold text-ink' : 'text-muted')}>
                {formatPercent(p.probability, p.probability < 0.001 ? 2 : 1)}
              </span>
            </li>
          )
        })}
      </ul>
    </div>
  )
}

export function PredictionSummary({ result, sample }: { result: ClassificationResponse; sample: Sample | null }) {
  const { technical } = useDetails()
  const reduce = useReducedMotion()
  const predicted = result.probabilities[result.predicted_class]
  const matches = sample ? sample.ground_truth === result.predicted_class : null
  const DeviceIcon = result.device === 'cuda' ? Microchip : Cpu
  return (
    <Card className="overflow-hidden">
      <div className="grid lg:grid-cols-[minmax(0,0.9fr)_minmax(0,1.1fr)]">
        <div className="relative border-b border-line bg-gradient-to-br from-lavender via-white to-white p-5 sm:p-6 lg:border-b-0 lg:border-r">
          <div className="flex items-center gap-2 text-[13px] font-semibold text-brand-deep">
            <BrainCircuit className="size-4" aria-hidden /> {technical ? 'Predicted severity' : 'The AI’s answer'}
          </div>
          <p className="mt-3 font-display text-[30px] font-extrabold leading-tight tracking-tight text-ink sm:text-[34px]">
            <WordReveal key={result.created_at} text={result.predicted_name} />
          </p>
          <div className="mt-2 flex flex-wrap items-center gap-2">
            <Badge tone="brand">Grade {result.predicted_class} of 4</Badge>
            <span className="text-sm text-muted">{technical ? 'ICDR scale' : '0 = healthy, 4 = most severe'}</span>
          </div>
          <p className="mt-3 text-sm leading-6 text-muted">{technical ? predicted.description : (PLAIN_GRADE[result.predicted_class] ?? predicted.description)}</p>

          <div className="mt-5 flex flex-wrap items-end justify-between gap-x-4 gap-y-3">
            <div className="flex items-end gap-3">
              <AnimatedNumber
                key={result.created_at}
                className="tabular text-[44px] font-extrabold leading-none tracking-tight text-ink"
                value={result.confidence}
                format={(v) => formatPercent(v)}
                duration={1.3}
              />
              <span className="pb-1.5 text-sm leading-5 text-muted">
                {technical ? 'model confidence' : 'how sure'}
                <br />
                {technical ? 'for this grade' : 'the AI is'}
              </span>
            </div>
            <SeverityGauge result={result} />
          </div>

          {sample && (
            <motion.div
              initial={{ opacity: 0, y: reduce ? 0 : 10 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ delay: 1, type: 'spring', stiffness: 260, damping: 24 }}
              className={cn(
                'mt-5 flex items-start gap-2 rounded-xl border px-3 py-2.5 text-[13px] leading-5',
                matches ? 'border-success/25 bg-success-soft text-[#14532d]' : 'border-warning/25 bg-warning-soft text-[#7c3a06]',
              )}
            >
              {matches ? (
                <CircleCheck className="mt-0.5 size-4 shrink-0 text-success" aria-hidden />
              ) : (
                <TriangleAlert className="mt-0.5 size-4 shrink-0 text-warning" aria-hidden />
              )}
              <span>
                <strong className="font-semibold">
                  {matches ? (technical ? 'Matches the dataset label.' : 'The AI agrees with the eye doctors.') : technical ? 'Differs from the dataset label.' : 'The AI disagrees with the eye doctors.'}
                </strong>{' '}
                {technical ? 'IDRiD graders labelled' : 'Doctors graded'} this image <strong className="font-semibold">grade {sample.ground_truth} · {sample.ground_truth_name}</strong>.
                {sample.used_in_training &&
                  (technical
                    ? ' This image is in the training set, so agreement here says little about accuracy on new images.'
                    : ' The AI learned from this image during training, so agreeing here is expected and is not a fair test.')}
              </span>
            </motion.div>
          )}
        </div>

        <div className="space-y-5 p-5 sm:p-6">
          <ClassProbabilityChart result={result} />
          {technical && (
          <dl className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            <div className="rounded-xl bg-canvas px-3 py-2.5">
              <dt className="text-[11px] font-semibold text-muted">Model</dt>
              <dd className="mt-0.5 text-[13px] font-bold text-ink">
                <Term term="EfficientNet-B0">EffNet-B0</Term> v{result.model.version}
              </dd>
            </div>
            <div className="rounded-xl bg-canvas px-3 py-2.5">
              <dt className="flex items-center gap-1 text-[11px] font-semibold text-muted">
                <DeviceIcon className="size-3" aria-hidden /> Device
              </dt>
              <dd className="mt-0.5 truncate text-[13px] font-bold text-ink" title={result.device_name ?? 'CPU'}>
                {result.device === 'cuda' ? 'CUDA' : 'CPU'} · {result.precision.toUpperCase()}
              </dd>
            </div>
            <div className="rounded-xl bg-canvas px-3 py-2.5">
              <dt className="flex items-center gap-1 text-[11px] font-semibold text-muted">
                <Clock3 className="size-3" aria-hidden /> <Term term="latency">Inference</Term>
              </dt>
              <dd className="tabular mt-0.5 text-[13px] font-bold text-ink">{formatMs(result.timing.inference_ms)}</dd>
            </div>
            <div className="rounded-xl bg-canvas px-3 py-2.5">
              <dt className="text-[11px] font-semibold text-muted">Preprocessing</dt>
              <dd className="tabular mt-0.5 text-[13px] font-bold text-ink">{formatMs(result.timing.preprocess_ms)}</dd>
            </div>
          </dl>
          )}
          {technical && (
          <p className="text-xs leading-5 text-muted">
            Inference latency is the model forward pass for this request, measured on the server with device synchronization. Predicted{' '}
            {formatDateTime(result.created_at)}.
          </p>
          )}
          <Disclaimer compact />
        </div>
      </div>
    </Card>
  )
}

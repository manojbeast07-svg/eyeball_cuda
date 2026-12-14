import { motion, useReducedMotion } from 'framer-motion'
import { FileImage, RefreshCw, Trash2 } from 'lucide-react'
import { useRef } from 'react'
import type { PreprocessResponse } from '../../api/types'
import type { AnalysisState } from '../../hooks/useAnalysis'
import { formatBytes } from '../../lib/format'
import { Badge } from '../ui/Badge'
import { Button } from '../ui/Button'
import { Card } from '../ui/Card'
import { StatusIndicator } from '../ui/StatusIndicator'
import { ErrorState } from '../ui/States'
import { ScanSweep } from '../ui/ScanSweep'
import { useAmbientMotion } from '../motion/ambient'
import { Sheen } from '../motion/Bits'
import { ACCEPT } from './ImageUploadDropzone'
import { ValidationChecklist } from './ValidationChecklist'

/** Field-of-view box and square crop region drawn over the original photograph (real backend output). */
export function FovAnnotation({ pre, width, height }: { pre: PreprocessResponse; width: number; height: number }) {
  const [x0, y0, x1, y1] = pre.fov_box
  const sq = pre.square_region
  const stroke = Math.max(2, Math.round(Math.max(width, height) / 300))
  const reduce = useReducedMotion()
  const ambient = useAmbientMotion()
  const dash = stroke * 7
  return (
    <svg viewBox={`0 0 ${width} ${height}`} className="pointer-events-none absolute inset-0 size-full" aria-hidden>
      {/* The square crop's dashes march; the detected field of view draws itself once. */}
      <motion.rect
        x={sq.x}
        y={sq.y}
        width={sq.side}
        height={sq.side}
        fill="none"
        stroke="#ffffff"
        strokeOpacity={0.85}
        strokeWidth={stroke}
        strokeDasharray={`${stroke * 4} ${stroke * 3}`}
        animate={ambient ? { strokeDashoffset: [0, -dash] } : { strokeDashoffset: 0 }}
        transition={ambient ? { duration: 1.2, repeat: Infinity, ease: 'linear' } : { duration: 0 }}
      />
      <motion.rect
        x={x0}
        y={y0}
        width={x1 - x0}
        height={y1 - y0}
        fill="rgba(139,92,246,0.10)"
        stroke="#8B5CF6"
        strokeWidth={stroke * 1.5}
        initial={reduce ? false : { pathLength: 0, fillOpacity: 0 }}
        animate={{ pathLength: 1, fillOpacity: 1 }}
        transition={{ pathLength: { duration: 1.1, ease: 'easeInOut' }, fillOpacity: { duration: 0.6, delay: 0.9 } }}
      />
    </svg>
  )
}

export function ImagePreview({
  state,
  onReplace,
  onRemove,
  onRetryValidation,
}: {
  state: AnalysisState
  onReplace: (file: File) => void
  onRemove: () => void
  onRetryValidation: () => void
}) {
  const input = useRef<HTMLInputElement>(null)
  const { file, previewUrl, upload, localSize, stages, uploadProgress, checks, preprocess, sample } = state
  if (!file || !previewUrl) return null
  const validation = stages.validation
  const dims = upload ? { width: upload.width, height: upload.height } : localSize
  const showFov = preprocess && upload && preprocess.original_size[0] === upload.width

  return (
    <Card className="overflow-hidden">
      <div className="relative overflow-hidden bg-ink">
        <div className="relative mx-auto" style={dims ? { aspectRatio: `${dims.width} / ${dims.height}`, maxHeight: 420 } : undefined}>
          <motion.img
            key={previewUrl}
            src={previewUrl}
            alt={`Uploaded retinal image ${file.name}`}
            className="block size-full object-contain"
            initial={{ opacity: 0, scale: 0.96 }}
            animate={{ opacity: 1, scale: 1 }}
            transition={{ duration: 0.5, ease: [0.22, 1, 0.36, 1] }}
          />
          {showFov && dims && <FovAnnotation pre={preprocess} width={dims.width} height={dims.height} />}
        </div>
        {validation.status === 'in_progress' && <ScanSweep label="CHECKING…" labelPosition="top" />}
        {validation.status === 'completed' && <Sheen key={`${file.name}-${file.size}`} delay={0.1} />}
        {showFov && (
          <div className="absolute bottom-2 left-2 flex flex-wrap gap-1.5 text-[11px] font-semibold">
            <span className="inline-flex items-center gap-1.5 rounded-full bg-white/90 px-2 py-0.5 text-ink">
              <span className="size-2.5 rounded-sm border-2 border-brand-bright" aria-hidden /> Detected field of view
            </span>
            <span className="inline-flex items-center gap-1.5 rounded-full bg-white/90 px-2 py-0.5 text-ink">
              <span className="size-2.5 rounded-sm border border-dashed border-ink" aria-hidden /> Square crop sent to the model
            </span>
          </div>
        )}
      </div>
      <div className="space-y-4 p-4 sm:p-5">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <FileImage className="size-4 shrink-0 text-brand" aria-hidden />
              <p className="truncate text-sm font-bold text-ink" title={file.name}>
                {file.name}
              </p>
            </div>
            <p className="tabular mt-1 text-xs text-muted">
              {dims ? `${dims.width} × ${dims.height} px` : 'Reading dimensions…'} · {formatBytes(file.size)}
              {upload ? ` · ${upload.format}` : ''}
            </p>
            {sample && (
              <div className="mt-2 flex flex-wrap gap-1.5">
                <Badge tone="outline">
                  Dataset label: Grade {sample.ground_truth} · {sample.ground_truth_name}
                </Badge>
                {sample.set && <Badge tone="neutral">{sample.set === 'test' ? 'Test image · never trained on' : sample.used_in_training ? 'Training image · AI learned from it' : 'Training image · left out of training'}</Badge>}
              </div>
            )}
          </div>
          <StatusIndicator
            status={validation.status === 'completed' ? (checks?.some((c) => c.status === 'warning') ? 'warning' : 'completed') : validation.status}
            label={
              validation.status === 'completed'
                ? checks?.some((c) => c.status === 'warning')
                  ? 'Accepted with warnings'
                  : 'Validated'
                : validation.status === 'in_progress'
                  ? 'Validating…'
                  : validation.status === 'failed'
                    ? 'Rejected'
                    : 'Waiting'
            }
          />
        </div>

        {validation.status === 'in_progress' && uploadProgress !== null && (
          <div>
            <div className="flex justify-between text-xs text-muted">
              <span>{uploadProgress < 1 ? 'Uploading' : 'Server is validating and decoding'}</span>
              <span className="tabular">{Math.round(uploadProgress * 100)}% uploaded</span>
            </div>
            <div
              className="mt-1 h-1.5 overflow-hidden rounded-full bg-line"
              role="progressbar"
              aria-label="Upload progress"
              aria-valuenow={Math.round(uploadProgress * 100)}
              aria-valuemin={0}
              aria-valuemax={100}
            >
              <div className="h-full rounded-full bg-brand transition-[width]" style={{ width: `${uploadProgress * 100}%` }} />
            </div>
          </div>
        )}

        {validation.status === 'failed' && (
          <ErrorState
            compact
            title="This image was rejected"
            message={validation.error}
            onRetry={validation.errorCode === 'network_error' ? onRetryValidation : undefined}
            retryLabel="Retry upload"
          />
        )}

        {checks && checks.length > 0 && <ValidationChecklist checks={checks} />}

        <div className="flex flex-wrap gap-2">
          <input
            ref={input}
            type="file"
            accept={ACCEPT}
            className="sr-only"
            tabIndex={-1}
            aria-hidden
            onChange={(e) => {
              const next = e.target.files?.[0]
              if (next) onReplace(next)
              e.target.value = ''
            }}
          />
          <Button size="sm" variant="secondary" icon={RefreshCw} onClick={() => input.current?.click()} disabled={state.running}>
            Choose another image
          </Button>
          <Button size="sm" variant="ghost" icon={Trash2} onClick={onRemove} disabled={state.running}>
            Remove
          </Button>
        </div>
      </div>
    </Card>
  )
}

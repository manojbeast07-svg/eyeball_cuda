import { motion, useReducedMotion } from 'framer-motion'
import { ArrowRight, Cpu, Crop, Microchip, Server, Sparkles } from 'lucide-react'
import { useRef, type ReactNode } from 'react'
import { useAmbientLoop } from '../motion/ambient'
import { Stagger, StaggerItem } from '../motion/Reveal'
import { ScanSweep } from '../ui/ScanSweep'
import type { PreprocessResponse } from '../../api/types'
import { formatMs } from '../../lib/format'
import { Badge } from '../ui/Badge'
import { Card, CardHeader } from '../ui/Card'
import { TechnicalExplanation } from '../ui/TechnicalExplanation'
import { Term } from '../ui/Term'
import { cn } from '../ui/cn'
import { useDetails } from '../../hooks/useDetails'

function Tile({
  index,
  title,
  caption,
  badge,
  children,
}: {
  index: number
  title: string
  caption: ReactNode
  badge: ReactNode
  children: ReactNode
}) {
  return (
    <StaggerItem className="flex min-w-0 flex-1">
    <figure className="group flex min-w-0 flex-1 flex-col">
      <div className="relative aspect-square overflow-hidden rounded-xl bg-ink ring-1 ring-line transition-shadow duration-300 group-hover:shadow-[var(--shadow-float)]">
        {/* Hover zooms in a little, to look closer at each stage. */}
        <div className="absolute inset-0 transition-transform duration-500 ease-out group-hover:scale-110 motion-reduce:group-hover:scale-100">{children}</div>
        <span className="absolute left-2 top-2 grid size-6 place-items-center rounded-full bg-white/90 text-[11px] font-bold text-brand-deep">
          {index}
        </span>
      </div>
      <figcaption className="mt-2.5">
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="text-[13px] font-bold text-ink">{title}</span>
          {badge}
        </div>
        <p className="mt-1 text-xs leading-5 text-muted">{caption}</p>
      </figcaption>
    </figure>
    </StaggerItem>
  )
}

/** The arrow between two stages nudges along the direction the image travels (on screen only). */
function FlowArrow() {
  const ref = useRef<HTMLSpanElement>(null)
  const ambient = useAmbientLoop(ref)
  return (
    <StaggerItem className="flex shrink-0 items-center justify-center self-center lg:mt-[-56px]">
      <span ref={ref} aria-hidden className="flex items-center justify-center text-brand">
        <span className="grid size-7 rotate-90 place-items-center rounded-full border border-line bg-white lg:rotate-0">
          <motion.span
            className="inline-flex"
            animate={{ transform: ambient ? ['translateX(0px)', 'translateX(3px)', 'translateX(0px)'] : 'translateX(0px)' }}
            transition={ambient ? { duration: 1.3, repeat: Infinity, ease: 'easeInOut' } : { duration: 0.2 }}
          >
            <ArrowRight className="size-3.5" />
          </motion.span>
        </span>
      </span>
    </StaggerItem>
  )
}

const BACKEND = (
  <Badge tone="success" icon={Server}>
    Backend output
  </Badge>
)

function CropView({ pre, previewUrl, width, height }: { pre: PreprocessResponse; previewUrl: string; width: number; height: number }) {
  const sq = pre.square_region
  const reduce = useReducedMotion()
  return (
    <svg viewBox={`${sq.x} ${sq.y} ${sq.side} ${sq.side}`} className="size-full" role="img" aria-label="Square crop around the field of view, with black padding outside the image">
      <rect x={sq.x} y={sq.y} width={sq.side} height={sq.side} fill="#000" />
      <image href={previewUrl} x={0} y={0} width={width} height={height} />
      <motion.rect
        x={pre.fov_box[0]}
        y={pre.fov_box[1]}
        width={pre.fov_box[2] - pre.fov_box[0]}
        height={pre.fov_box[3] - pre.fov_box[1]}
        fill="none"
        stroke="#8B5CF6"
        strokeWidth={Math.max(3, sq.side / 150)}
        initial={reduce ? false : { pathLength: 0 }}
        whileInView={{ pathLength: 1 }}
        viewport={{ once: true }}
        transition={{ duration: 1.2, ease: 'easeInOut', delay: 0.3 }}
      />
    </svg>
  )
}

function StepTimeline({ pre }: { pre: PreprocessResponse }) {
  const rows = [
    ...(pre.device === 'cuda'
      ? [{ id: 'transfer', label: 'Copy image to GPU (H2D)', description: 'Raw uint8 pixels move from CPU memory to the GPU.', ms: pre.transfer_ms }]
      : []),
    ...pre.steps,
  ]
  const max = Math.max(...rows.map((r) => r.ms), 1e-6)
  return (
    <ol className="space-y-2.5">
      {rows.map((row) => (
        <li key={row.id}>
          <div className="flex items-baseline justify-between gap-3 text-[13px]">
            <span className="font-semibold text-ink">{row.label}</span>
            <span className="tabular shrink-0 text-xs font-semibold text-ink">{formatMs(row.ms)}</span>
          </div>
          <div className="mt-1 h-1.5 overflow-hidden rounded-full bg-[#f1ecf8]" aria-hidden>
            <motion.div
              className={cn('h-full rounded-full', row.id === 'transfer' ? 'bg-series-orange' : 'bg-brand')}
              initial={{ width: '0%' }}
              whileInView={{ width: `${Math.max(2, (row.ms / max) * 100)}%` }}
              viewport={{ once: true }}
              transition={{ type: 'spring', stiffness: 120, damping: 20 }}
            />
          </div>
          <p className="mt-0.5 text-xs text-muted">{row.description}</p>
        </li>
      ))}
    </ol>
  )
}

export function PreprocessingComparison({
  pre,
  previewUrl,
  originalSize,
  status,
}: {
  pre: PreprocessResponse | null
  previewUrl: string | null
  originalSize: { width: number; height: number } | null
  status: 'waiting' | 'in_progress' | 'completed' | 'failed'
}) {
  const { technical } = useDetails()
  if (!pre || !previewUrl || !originalSize) {
    const labels = technical ? ['Original image', 'Field-of-view crop', 'Model input', 'Normalized tensor'] : ['Your image', 'Cut out the eye', 'What the AI sees']
    return (
      <Card className="p-5">
        <div className={cn('grid gap-4 sm:grid-cols-2', technical ? 'lg:grid-cols-4' : 'lg:grid-cols-3')}>
          {labels.map((label, i) => (
            <div key={label}>
              <div
                className={cn(
                  'relative grid aspect-square place-items-center overflow-hidden rounded-xl border border-dashed border-line-strong bg-canvas text-center text-xs text-muted',
                  status === 'in_progress' && 'animate-pulse',
                )}
              >
                {status === 'in_progress' && <ScanSweep />}
                <span className="px-3">
                  <span className="mx-auto mb-1 grid size-7 place-items-center rounded-full bg-lavender text-[11px] font-bold text-brand-deep">
                    {i + 1}
                  </span>
                  {status === 'in_progress' ? 'Processing on the server…' : 'Waiting for analysis'}
                </span>
              </div>
              <p className="mt-2 text-[13px] font-semibold text-ink">{label}</p>
            </div>
          ))}
        </div>
      </Card>
    )
  }

  const deviceIcon = pre.device === 'cuda' ? Microchip : Cpu
  return (
    <Card className="p-4 sm:p-5">
      <CardHeader
        icon={Crop}
        title={technical ? 'From image to tensor' : 'Getting the image ready'}
        description={
          technical
            ? `${originalSize.width} × ${originalSize.height} px → ${pre.tensor.shape.join(' × ')} ${pre.tensor.dtype} on ${pre.tensor.device}`
            : 'The AI only needs the round part of the image that shows the eye, always at the same size.'
        }
        actions={
          technical ? (
            <Badge tone="brand" icon={deviceIcon}>
              {pre.implementation_label}
            </Badge>
          ) : undefined
        }
      />
      <Stagger className="mt-5 flex flex-col gap-3 lg:flex-row lg:items-start" stagger={0.12}>
        <Tile
          index={1}
          title={technical ? 'Original' : 'Your image'}
          badge={technical ? <Badge tone="outline">Your upload</Badge> : null}
          caption={technical ? `${originalSize.width} × ${originalSize.height} px, colour fundus image.` : `${originalSize.width} × ${originalSize.height} pixels.`}
        >
          <img src={previewUrl} alt="" className="size-full object-contain" />
        </Tile>
        <FlowArrow />
        <Tile
          index={2}
          title={technical ? 'Crop to field of view' : 'Cut out the eye'}
          badge={technical ? BACKEND : null}
          caption={
            technical ? (
              <>
                Retina box {pre.fov_box[2] - pre.fov_box[0]} × {pre.fov_box[3] - pre.fov_box[1]} px, squared to {pre.square_region.side} px with black
                padding.
              </>
            ) : (
              'Only the round eye area is kept, squared off with a black border.'
            )
          }
        >
          <CropView pre={pre} previewUrl={previewUrl} width={originalSize.width} height={originalSize.height} />
        </Tile>
        <FlowArrow />
        <Tile
          index={3}
          title={technical ? 'Resize' : 'What the AI sees'}
          badge={technical ? BACKEND : null}
          caption={
            technical ? (
              <>
                <Term term="antialiased resize">Antialiased</Term> {pre.scale_factor.toFixed(2)}× downscale to {pre.tensor.shape[3]} × {pre.tensor.shape[2]}.
              </>
            ) : (
              `Resized to ${pre.tensor.shape[3]} × ${pre.tensor.shape[2]} pixels, the size the AI learned from.`
            )
          }
        >
          <img src={pre.images.model_input} alt={`Model input image, ${pre.tensor.shape[3]} by ${pre.tensor.shape[2]} pixels`} className="size-full object-cover" />
        </Tile>
        {technical && <FlowArrow />}
        {technical && (
        <Tile
          index={4}
          title="Normalize"
          badge={
            <Badge tone="warning" icon={Sparkles}>
              Visualization
            </Badge>
          }
          caption="Real normalized values; each channel is rescaled to 0–255 only so it can be displayed."
        >
          <img src={pre.images.normalized_preview} alt="Visualization of the normalized tensor" className="size-full object-cover" />
        </Tile>
        )}
      </Stagger>

      {technical && (
        <div className="mt-6 min-w-0">
          <h4 className="text-[13px] font-bold text-ink">Measured steps on the server</h4>
          <p className="mb-3 mt-0.5 text-xs text-muted">
            Total {formatMs(pre.compute_ms)} of compute{pre.device === 'cuda' ? ` + ${formatMs(pre.transfer_ms)} transfer` : ''}, timed with device
            synchronization.
          </p>
          <StepTimeline pre={pre} />
        </div>
      )}

      {technical && (
      <TechnicalExplanation className="mt-5">
        <p>
          <strong className="text-ink">Why crop?</strong> Fundus cameras record a bright circular retina on a black background. The server finds the rows
          and columns that contain enough bright pixels (the <Term term="field of view" />) and cuts a square around them, so the network spends its
          resolution on the retina instead of empty background.
        </p>
        <p>
          <strong className="text-ink">Why resize?</strong> The network was trained on {pre.tensor.shape[3]} × {pre.tensor.shape[2]} inputs. Averaging all source pixels under each output
          pixel (antialiasing) keeps small lesions from flickering in and out the way naive sampling would.
        </p>
        <p>
          <strong className="text-ink">Why normalize?</strong> Each colour channel is shifted and scaled with ImageNet statistics (mean{' '}
          {pre.normalization.mean.join(' / ')}, standard deviation {pre.normalization.std.join(' / ')} for R / G / B), the same transformation used
          when the backbone was pre-trained, so inputs arrive on the scale the network expects. Everyday images land near 0 after this step; fundus
          images are much redder, so their green and blue channels end up clearly negative.
        </p>
        <p>
          Tiles marked <em>Backend output</em> are images produced by the server from the actual tensor. The <em>Visualization</em> tile shows the same
          real numbers rescaled for display, because normalized values are not pixel intensities.
        </p>
      </TechnicalExplanation>
      )}
    </Card>
  )
}

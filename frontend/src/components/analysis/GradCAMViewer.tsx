import { motion, useReducedMotion } from 'framer-motion'
import { Crosshair, Download, LoaderCircle, Minus, Plus, RotateCcw, ScanEye, TriangleAlert } from 'lucide-react'
import { useEffect, useRef, useState, type CSSProperties, type ReactNode } from 'react'
import type { ClassificationResponse, GradCamResponse } from '../../api/types'
import { VIRIDIS } from '../../lib/colors'
import { formatMs, formatPercent } from '../../lib/format'
import { Button } from '../ui/Button'
import { Card, CardHeader } from '../ui/Card'
import { Segmented } from '../ui/Segmented'
import { ErrorState } from '../ui/States'
import { TechnicalExplanation } from '../ui/TechnicalExplanation'
import { useDetails } from '../../hooks/useDetails'
import { Term } from '../ui/Term'
import { cn } from '../ui/cn'
import { useAmbientMotion } from '../motion/ambient'
import { Lens } from '../motion/Lens'
import { ImageComparisonSlider } from './ImageComparisonSlider'

interface View {
  scale: number
  tx: number // translation as a fraction of panel size (origin top-left), range [1 - scale, 0]
  ty: number
}

const IDENTITY: View = { scale: 1, tx: 0, ty: 0 }
const MAX_ZOOM = 6

const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v))

function clampView(v: View): View {
  const min = 1 - v.scale
  return { scale: v.scale, tx: clamp(v.tx, min, 0), ty: clamp(v.ty, min, 0) }
}

function zoomAround(v: View, factor: number, cx = 0.5, cy = 0.5): View {
  const scale = clamp(v.scale * factor, 1, MAX_ZOOM)
  const u = (cx - v.tx) / v.scale
  const w = (cy - v.ty) / v.scale
  return clampView({ scale, tx: cx - u * scale, ty: cy - w * scale })
}

/** One panel of the synchronized viewer. Drag to pan when zoomed, double-click or Ctrl/⌘ + wheel to zoom. */
function ZoomPanel({
  view,
  onView,
  label,
  children,
  dimmed,
}: {
  view: View
  onView: (v: View) => void
  label: string
  children: ReactNode
  dimmed?: boolean
}) {
  const ref = useRef<HTMLDivElement>(null)
  const drag = useRef<{ x: number; y: number; tx: number; ty: number } | null>(null)
  const viewRef = useRef(view)
  viewRef.current = view

  useEffect(() => {
    const el = ref.current
    if (!el) return
    const onWheel = (e: WheelEvent) => {
      if (!(e.ctrlKey || e.metaKey)) return
      e.preventDefault()
      const r = el.getBoundingClientRect()
      onView(zoomAround(viewRef.current, e.deltaY < 0 ? 1.15 : 1 / 1.15, (e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height))
    }
    el.addEventListener('wheel', onWheel, { passive: false })
    return () => el.removeEventListener('wheel', onWheel)
  }, [onView])

  return (
    <figure className="min-w-0">
      <div
        ref={ref}
        className={cn(
          'relative aspect-square overflow-hidden rounded-xl bg-ink ring-1 ring-line transition-opacity focus-visible:outline-none focus-visible:ring-4 focus-visible:ring-brand/50',
          view.scale > 1 ? 'cursor-grab active:cursor-grabbing' : 'cursor-zoom-in',
          dimmed && 'opacity-50',
        )}
        style={{ touchAction: view.scale > 1 ? 'none' : 'pan-y' }}
        tabIndex={0}
        role="group"
        aria-label={`${label}, zoom ${Math.round(view.scale * 100)}%. Arrow keys pan, plus and minus zoom, 0 resets.`}
        onKeyDown={(e) => {
          const step = 0.08 / view.scale
          const moves: Record<string, [number, number]> = {
            ArrowLeft: [step, 0],
            ArrowRight: [-step, 0],
            ArrowUp: [0, step],
            ArrowDown: [0, -step],
          }
          if (moves[e.key] && view.scale > 1) {
            e.preventDefault()
            onView(clampView({ scale: view.scale, tx: view.tx + moves[e.key][0], ty: view.ty + moves[e.key][1] }))
          } else if (e.key === '+' || e.key === '=') {
            e.preventDefault()
            onView(zoomAround(view, 1.5))
          } else if (e.key === '-' || e.key === '_') {
            e.preventDefault()
            onView(zoomAround(view, 1 / 1.5))
          } else if (e.key === '0') {
            e.preventDefault()
            onView(IDENTITY)
          }
        }}
        onPointerDown={(e) => {
          if (view.scale <= 1) return
          e.currentTarget.setPointerCapture(e.pointerId)
          drag.current = { x: e.clientX, y: e.clientY, tx: view.tx, ty: view.ty }
        }}
        onPointerMove={(e) => {
          if (!drag.current || !ref.current) return
          const r = ref.current.getBoundingClientRect()
          onView(
            clampView({
              scale: view.scale,
              tx: drag.current.tx + (e.clientX - drag.current.x) / r.width,
              ty: drag.current.ty + (e.clientY - drag.current.y) / r.height,
            }),
          )
        }}
        onPointerUp={() => {
          drag.current = null
        }}
        onDoubleClick={(e) => {
          const r = e.currentTarget.getBoundingClientRect()
          onView(view.scale >= MAX_ZOOM / 1.5 ? IDENTITY : zoomAround(view, 2, (e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height))
        }}
      >
        <div
          className="absolute inset-0 will-change-transform"
          style={{ transform: `translate(${view.tx * 100}%, ${view.ty * 100}%) scale(${view.scale})`, transformOrigin: '0 0' }}
        >
          {children}
        </div>
      </div>
      <figcaption className="mt-2 text-center text-[13px] font-semibold text-ink">{label}</figcaption>
    </figure>
  )
}

function ViridisLegend({ target, technical }: { target: string; technical: boolean }) {
  return (
    <div className="min-w-[220px] flex-1">
      <div className="flex justify-between text-[11px] font-semibold text-muted">
        <span>Low influence</span>
        <span>High influence</span>
      </div>
      <div className="mt-1 h-2.5 rounded-full" style={{ background: `linear-gradient(to right, ${VIRIDIS.join(', ')})` }} aria-hidden />
      {technical ? (
        <p className="mt-1 text-[11px] leading-4 text-muted">
          Relative contribution to the score for <strong className="font-semibold text-ink">{target}</strong>, scaled to this image&apos;s maximum.
          In the overlay, low values are transparent.
        </p>
      ) : (
        <p className="mt-1 text-[11px] leading-4 text-muted">
          Brighter colours mattered more for the answer <strong className="font-semibold text-ink">{target}</strong>.
        </p>
      )}
    </div>
  )
}

async function composeOverlay(base: string, heat: string, opacity: number): Promise<string> {
  const load = (src: string) =>
    new Promise<HTMLImageElement>((resolve, reject) => {
      const img = new Image()
      img.onload = () => resolve(img)
      img.onerror = reject
      img.src = src
    })
  const [a, b] = await Promise.all([load(base), load(heat)])
  const canvas = document.createElement('canvas')
  canvas.width = a.naturalWidth
  canvas.height = a.naturalHeight
  const ctx = canvas.getContext('2d')!
  ctx.drawImage(a, 0, 0)
  ctx.globalAlpha = opacity
  ctx.drawImage(b, 0, 0, canvas.width, canvas.height)
  return canvas.toDataURL('image/png')
}

export function GradCAMViewer({
  gradcam,
  classification,
  pending,
  error,
  onTarget,
  disabled,
}: {
  gradcam: GradCamResponse
  classification: ClassificationResponse | null
  pending: number | null
  error: string | null
  onTarget: (target: number) => void
  disabled?: boolean
}) {
  const [mode, setMode] = useState<'panels' | 'compare' | 'lens'>('panels')
  const { technical } = useDetails()
  const reduce = useReducedMotion()
  const ambient = useAmbientMotion()
  const [opacity, setOpacity] = useState(0.8)
  const [view, setView] = useState<View>(IDENTITY)
  const [showPeak, setShowPeak] = useState(true)
  const [downloading, setDownloading] = useState(false)
  const busy = pending !== null
  const peakStyle: CSSProperties = {
    left: `${(gradcam.peak.x / gradcam.input_size) * 100}%`,
    top: `${(gradcam.peak.y / gradcam.input_size) * 100}%`,
  }
  // Each new heatmap spreads out as a circle from its hottest point (from the centre for an empty map).
  const origin = gradcam.flat ? '50% 50%' : `${peakStyle.left} ${peakStyle.top}`
  const reveal = {
    initial: reduce ? false : ({ clipPath: `circle(0% at ${origin})` } as const),
    animate: { clipPath: `circle(150% at ${origin})` },
    transition: { duration: 1.1, ease: [0.22, 1, 0.36, 1] as const, delay: 0.1 },
  }

  const download = async () => {
    setDownloading(true)
    try {
      const url = await composeOverlay(gradcam.images.model_input, gradcam.images.heatmap_rgba, opacity)
      const a = document.createElement('a')
      a.href = url
      a.download = `gradcam-${gradcam.target_name.toLowerCase().replace(/\s+/g, '-')}.png`
      a.click()
    } finally {
      setDownloading(false)
    }
  }

  // Counter-scaled so the marker keeps its size while the panels are zoomed.
  const peakMarker = technical && showPeak && !gradcam.flat && (
    <span
      className="pointer-events-none absolute grid size-7 place-items-center rounded-full border-2 border-white text-white shadow-[0_0_0_1px_rgb(31_22_53/0.4)]"
      style={{ ...peakStyle, transform: `translate(-50%, -50%) scale(${1 / view.scale})` }}
      aria-hidden
    >
      <Crosshair className="size-4" />
      <motion.span
        className="absolute inset-0 rounded-full border-2 border-white"
        animate={ambient ? { transform: ['scale(1)', 'scale(2.4)'], opacity: [0.85, 0] } : { transform: 'scale(1)', opacity: 0 }}
        transition={ambient ? { duration: 1.6, repeat: Infinity, ease: 'easeOut' } : { duration: 0.2 }}
      />
    </span>
  )

  return (
    <Card className="p-4 sm:p-5">
      <CardHeader
        icon={ScanEye}
        title={
          technical ? (
            <>
              <Term term="Grad-CAM" /> explanation
            </>
          ) : (
            'Where the AI looked'
          )
        }
        description={
          technical
            ? `Which regions increased the model's score for “${gradcam.target_name}”?`
            : `Bright colours mark the parts of the image that mattered most for the answer “${gradcam.target_name}”.`
        }
        actions={
          <Segmented
            size="sm"
            label="Viewer mode"
            value={mode}
            onChange={setMode}
            options={[
              { value: 'panels', label: 'Side by side' },
              { value: 'compare', label: 'Compare slider' },
              { value: 'lens', label: 'Lens' },
            ]}
          />
        }
      />

      {/* Target class */}
      {technical && (
      <fieldset className="mt-4">
        <legend className="text-xs font-semibold text-muted">Explain the score for</legend>
        <div className="mt-2 flex flex-wrap gap-1.5">
          {(classification?.probabilities ?? []).map((p) => {
            const selected = gradcam.target_class === p.class_index
            const isPending = pending === p.class_index
            return (
              <button
                key={p.class_index}
                type="button"
                disabled={disabled || busy}
                aria-pressed={selected}
                onClick={() => onTarget(p.class_index)}
                className={cn(
                  'inline-flex items-center gap-1.5 rounded-full border px-3 py-1.5 text-xs font-semibold transition-colors disabled:cursor-not-allowed',
                  selected ? 'border-brand bg-brand text-white' : 'border-line-strong bg-white text-ink hover:border-brand/50 disabled:opacity-60',
                )}
              >
                {isPending && <LoaderCircle className="size-3 animate-spin" aria-hidden />}
                {p.class_name}
                <span className={cn('tabular', selected ? 'text-white/80' : 'text-muted')}>{formatPercent(p.probability, 0)}</span>
                {p.class_index === classification?.predicted_class && (
                  <span className={cn('rounded-full px-1.5 text-[10px] uppercase', selected ? 'bg-white/20' : 'bg-lavender text-brand-deep')}>
                    predicted
                  </span>
                )}
              </button>
            )
          })}
        </div>
      </fieldset>
      )}

      {error && <ErrorState compact className="mt-4" title="Grad-CAM request failed" message={error} />}

      <div className="relative mt-5">
        {mode === 'panels' ? (
          <div className="grid gap-3 sm:grid-cols-3">
            <ZoomPanel view={view} onView={setView} label="Image the AI sees" dimmed={busy}>
              <img src={gradcam.images.model_input} alt="Model input image" className="size-full object-cover" draggable={false} />
            </ZoomPanel>
            <ZoomPanel view={view} onView={setView} label="Heatmap" dimmed={busy}>
              <motion.img
                key={gradcam.images.heatmap}
                src={gradcam.images.heatmap}
                alt={`Grad-CAM heatmap for ${gradcam.target_name}`}
                className="size-full object-cover"
                draggable={false}
                {...reveal}
              />
              {peakMarker}
            </ZoomPanel>
            <ZoomPanel view={view} onView={setView} label="Heatmap on the image" dimmed={busy}>
              <img src={gradcam.images.model_input} alt="" aria-hidden className="absolute inset-0 size-full object-cover" draggable={false} />
              <motion.img
                key={gradcam.images.heatmap_rgba}
                src={gradcam.images.heatmap_rgba}
                alt={`Heatmap overlaid on the retina at ${Math.round(opacity * 100)}% opacity`}
                className="absolute inset-0 size-full object-cover"
                style={{ opacity }}
                draggable={false}
                {...reveal}
              />
              {peakMarker}
            </ZoomPanel>
          </div>
        ) : mode === 'lens' ? (
          <div className={cn('mx-auto max-w-[560px] transition-opacity', busy && 'opacity-50')}>
            <Lens
              base={gradcam.images.model_input}
              overlay={gradcam.images.heatmap_rgba}
              overlayOpacity={opacity}
              label={`Retina with a lens showing the Grad-CAM heatmap for ${gradcam.target_name}`}
            />
            <p className="mt-2 text-center text-xs text-muted">Move over the image to look through the lens, or focus it and use the arrow keys (Home centres it).</p>
          </div>
        ) : (
          <div className={cn('mx-auto max-w-[560px] transition-opacity', busy && 'opacity-50')}>
            <ImageComparisonSlider
              before={gradcam.images.model_input}
              after={gradcam.images.heatmap_rgba}
              afterOpacity={opacity}
              beforeLabel="Retina"
              afterLabel="Grad-CAM"
              alt={`Comparison of the retina and its Grad-CAM heatmap for ${gradcam.target_name}`}
            />
            <p className="mt-2 text-center text-xs text-muted">Drag across the image, or focus it and use the arrow keys.</p>
          </div>
        )}
        {busy && (
          <div className="absolute inset-0 grid place-items-center" role="status">
            <span className="inline-flex items-center gap-2 rounded-full bg-white px-4 py-2 text-sm font-semibold text-brand-deep shadow-[var(--shadow-float)]">
              <LoaderCircle className="size-4 animate-spin" aria-hidden />
              Computing Grad-CAM for {classification?.probabilities[pending]?.class_name}…
            </span>
          </div>
        )}
      </div>

      {gradcam.flat && (
        <p className="mt-4 flex items-start gap-2 rounded-xl border border-warning/25 bg-warning-soft px-3 py-2.5 text-[13px] leading-5 text-[#7c3a06]">
          <TriangleAlert className="mt-0.5 size-4 shrink-0 text-warning" aria-hidden />
          The heatmap is empty: no region increased the score for {gradcam.target_name} (all weighted activations were ≤ 0). This is common
          for grades the model considers very unlikely.
        </p>
      )}

      {/* Controls */}
      <div className="mt-5 flex flex-wrap items-end gap-x-6 gap-y-4">
        <label className="min-w-[200px] flex-1">
          <span className="flex justify-between text-xs font-semibold text-muted">
            <span>Heatmap opacity</span>
            <span className="tabular text-ink">{Math.round(opacity * 100)}%</span>
          </span>
          <input
            type="range"
            className="range mt-1"
            min={0}
            max={100}
            value={Math.round(opacity * 100)}
            onChange={(e) => setOpacity(Number(e.target.value) / 100)}
            style={{ '--fill': `${opacity * 100}%` } as CSSProperties}
          />
        </label>
        {mode === 'panels' && (
          <div>
            <span className="block text-xs font-semibold text-muted">{technical ? 'Synchronized zoom' : 'Zoom'}</span>
            <div className="mt-1 flex items-center gap-1">
              <Button size="sm" variant="secondary" icon={Minus} aria-label="Zoom out" onClick={() => setView((v) => zoomAround(v, 1 / 1.5))} disabled={view.scale <= 1} />
              <span className="tabular w-12 text-center text-xs font-semibold text-ink" aria-live="polite">
                {Math.round(view.scale * 100)}%
              </span>
              <Button size="sm" variant="secondary" icon={Plus} aria-label="Zoom in" onClick={() => setView((v) => zoomAround(v, 1.5))} disabled={view.scale >= MAX_ZOOM} />
              <Button size="sm" variant="ghost" icon={RotateCcw} onClick={() => setView(IDENTITY)} disabled={view.scale === 1}>
                Reset
              </Button>
            </div>
          </div>
        )}
        <div className="flex flex-wrap gap-2">
          {technical && (
            <Button size="sm" variant={showPeak ? 'soft' : 'secondary'} icon={Crosshair} aria-pressed={showPeak} onClick={() => setShowPeak((s) => !s)} disabled={gradcam.flat}>
              Peak marker
            </Button>
          )}
          <Button size="sm" variant="secondary" icon={Download} loading={downloading} onClick={() => void download()}>
            Download overlay
          </Button>
        </div>
      </div>

      <div className="mt-5 flex flex-wrap items-start gap-x-8 gap-y-4 rounded-xl border border-line bg-canvas p-3.5">
        <ViridisLegend target={gradcam.target_name} technical={technical} />
        {technical && (
        <dl className="grid grid-cols-2 gap-x-6 gap-y-1.5 text-xs sm:grid-cols-4">
          <div>
            <dt className="text-muted">Score explained</dt>
            <dd className="font-semibold text-ink">
              {gradcam.target_name} · {formatPercent(gradcam.target_probability)}
            </dd>
          </div>
          <div>
            <dt className="text-muted">Resolution</dt>
            <dd className="tabular font-semibold text-ink">
              {gradcam.cam_resolution.join(' × ')} → {gradcam.input_size} × {gradcam.input_size}
            </dd>
          </div>
          <div>
            <dt className="text-muted">Area ≥ 50% of peak</dt>
            <dd className="tabular font-semibold text-ink">{formatPercent(gradcam.area_above_half)}</dd>
          </div>
          <div>
            <dt className="text-muted">Computed in</dt>
            <dd className="tabular font-semibold text-ink">
              {formatMs(gradcam.timing_ms)} · {gradcam.device.toUpperCase()}
            </dd>
          </div>
        </dl>
        )}
      </div>

      {technical ? (
        <TechnicalExplanation title="How Grad-CAM works — and what it cannot tell you" className="mt-4">
          <ol className="list-decimal space-y-1 pl-5">
            <li>The image runs forward through the network. The last convolutional block ({gradcam.layer}) produces 1,280 feature maps of {gradcam.cam_resolution.join(' × ')} cells.</li>
            <li>The server back-propagates the score of the selected grade to those feature maps.</li>
            <li>Averaging each map&apos;s gradients gives one importance weight per map.</li>
            <li>The weighted sum of the maps, with negative values set to zero, becomes the {gradcam.cam_resolution.join(' × ')} heatmap; it is upsampled to {gradcam.input_size} × {gradcam.input_size} and coloured.</li>
          </ol>
          <p>
            <strong className="text-ink">Limitations.</strong> The heatmap shows which regions <em>influenced the model&apos;s score</em>. It does not prove that a
            highlighted region contains a lesion, it can miss small findings because of its coarse {gradcam.cam_resolution[0]} × {gradcam.cam_resolution[1]} grid,
            and a confident but wrong prediction can still produce a convincing-looking map.
          </p>
        </TechnicalExplanation>
      ) : (
        <p className="mt-4 text-[13px] leading-5 text-muted">
          This shows where the AI looked when it chose its answer. It is not a medical outline of the disease.
        </p>
      )}
    </Card>
  )
}

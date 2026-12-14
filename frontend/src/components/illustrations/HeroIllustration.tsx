import { AnimatePresence, motion, useMotionTemplate, useMotionValue, useReducedMotion, useSpring } from 'framer-motion'
import { Eye, EyeOff, LoaderCircle, ScanEye } from 'lucide-react'
import { useRef, useState, type PointerEvent } from 'react'
import { api } from '../../api/client'
import { useAsync } from '../../hooks/useAsync'
import { useSystemStatus } from '../../hooks/useSystemStatus'
import { formatPercent } from '../../lib/format'
import { useAmbientLoop } from '../motion/ambient'
import { Float } from '../motion/Bits'
import { Tilt } from '../motion/Tilt'

const LENS = 21 // lens radius, % of the image width

/**
 * Hero visual assembled from real application output: a held-out IDRiD image and the model's Grad-CAM. Pointing at the
 * image opens a lens that shows the other layer: the plain retina under the heatmap, or the heatmap when it is hidden.
 */
export function HeroIllustration() {
  const { status } = useSystemStatus()
  const reduce = useReducedMotion()
  const ready = status?.model.state === 'ready'
  const showcase = useAsync(() => (ready ? api.showcase() : Promise.resolve(null)), [ready])
  const [showHeat, setShowHeat] = useState(true)
  const [lens, setLens] = useState(false)
  const data = showcase.data && showcase.data.available ? showcase.data : null
  const glow = useRef<HTMLDivElement>(null)
  const ambient = useAmbientLoop(glow)

  const mx = useMotionValue(50)
  const my = useMotionValue(50)
  const sx = useSpring(mx, { stiffness: 420, damping: 36 })
  const sy = useSpring(my, { stiffness: 420, damping: 36 })
  const inside = useMotionTemplate`radial-gradient(ellipse ${LENS}% ${LENS}% at ${sx}% ${sy}%, black 96%, transparent 100%)`
  const outside = useMotionTemplate`radial-gradient(ellipse ${LENS}% ${LENS}% at ${sx}% ${sy}%, transparent 96%, black 100%)`
  const left = useMotionTemplate`${sx}%`
  const top = useMotionTemplate`${sy}%`
  const mask = lens ? (showHeat ? outside : inside) : 'none'
  const move = (e: PointerEvent<HTMLDivElement>) => {
    if (!data || e.pointerType !== 'mouse') return
    const r = e.currentTarget.getBoundingClientRect()
    mx.set(((e.clientX - r.left) / r.width) * 100)
    my.set(((e.clientY - r.top) / r.height) * 100)
    if (!lens) {
      sx.jump(mx.get())
      sy.jump(my.get())
      setLens(true)
    }
  }

  return (
    <div className="relative mx-auto w-full max-w-[440px]">
      <motion.div
        ref={glow}
        aria-hidden
        className="absolute -inset-6 -z-10 rounded-[40px] bg-gradient-to-br from-lavender via-white to-[#efe7ff] blur-2xl"
        animate={{ transform: ambient ? ['scale(1) rotate(0deg)', 'scale(1.06) rotate(4deg)', 'scale(1) rotate(0deg)'] : 'scale(1) rotate(0deg)' }}
        transition={ambient ? { duration: 9, repeat: Infinity, ease: 'easeInOut' } : { duration: 0.3 }}
      />
      <Tilt max={5} className="rounded-[18px]">
        <figure className="card relative overflow-hidden p-3 pb-14">
          <div
            className={`relative aspect-square overflow-hidden rounded-[14px] bg-ink ${lens ? 'cursor-none' : ''}`}
            onPointerMove={move}
            onPointerLeave={() => setLens(false)}
          >
            {data ? (
              <>
                <motion.img
                  src={data.images.model_input}
                  alt={`Fundus image: ${data.sample.title}`}
                  className="absolute inset-0 size-full object-cover"
                  initial={reduce ? false : { scale: 1.12, opacity: 0 }}
                  animate={{ scale: 1, opacity: 1 }}
                  transition={{ duration: 1.2, ease: [0.22, 1, 0.36, 1] }}
                />
                <motion.img
                  src={data.images.heatmap_rgba}
                  alt=""
                  aria-hidden
                  className="absolute inset-0 size-full object-cover mix-blend-normal"
                  style={{ maskImage: mask, WebkitMaskImage: mask }}
                  initial={{ opacity: 0 }}
                  animate={{ opacity: showHeat || lens ? 0.85 : 0 }}
                  transition={{ duration: lens ? 0.2 : 0.8, delay: showHeat && !lens ? 0.3 : 0 }}
                />
                {lens && (
                  <motion.span
                    aria-hidden
                    className="pointer-events-none absolute aspect-square -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-white/90 shadow-[var(--shadow-float)]"
                    style={{ left, top, width: `${LENS * 2}%` }}
                    initial={reduce ? false : { scale: 0.4, opacity: 0 }}
                    animate={{ scale: 1, opacity: 1 }}
                    transition={{ type: 'spring', stiffness: 420, damping: 24 }}
                  />
                )}
                {/* One scan over the image when the live result arrives (illustration). */}
                {!reduce && (
                  <motion.span
                    aria-hidden
                    className="pointer-events-none absolute inset-x-0 h-0.5 bg-brand-bright"
                    initial={{ top: '0%', opacity: 0 }}
                    animate={{ top: ['0%', '100%'], opacity: [0, 1, 1, 0] }}
                    transition={{ duration: 1.6, delay: 0.5, ease: 'easeInOut' }}
                  />
                )}
                <div className="absolute left-3 top-3 inline-flex items-center gap-1.5 rounded-full bg-white/90 px-2.5 py-1 text-[11px] font-semibold text-brand-deep backdrop-blur">
                  <span className="relative grid size-3.5 place-items-center">
                    <span className="absolute size-2 rounded-full bg-brand-bright animate-pulse-soft motion-reduce:animate-none" aria-hidden />
                    <ScanEye className="relative size-3.5" aria-hidden />
                  </span>{' '}
                  Heatmap · live from the AI
                </div>
                <div className="absolute inset-x-3 bottom-3 flex flex-wrap gap-1.5">
                  <Float distance={4} duration={3.6}>
                    <span className="block rounded-full bg-ink/80 px-2.5 py-1 text-[11px] font-semibold text-white backdrop-blur">
                      AI: {data.prediction.predicted_name} · {formatPercent(data.prediction.confidence, 0)}
                    </span>
                  </Float>
                  <Float distance={4} duration={4.1}>
                    <span className="block rounded-full bg-white/90 px-2.5 py-1 text-[11px] font-semibold text-ink backdrop-blur">
                      Doctors: {data.sample.ground_truth_name}
                    </span>
                  </Float>
                </div>
              </>
            ) : (
              <div className="absolute inset-0 grid place-items-center text-center text-sm text-white/80">
                {showcase.loading || !status ? (
                  <span className="inline-flex items-center gap-2">
                    <LoaderCircle className="size-4 animate-spin" aria-hidden /> Generating a live explanation…
                  </span>
                ) : (
                  <span className="max-w-[260px] px-4">
                    Live explanation unavailable: {showcase.data && !showcase.data.available ? showcase.data.reason : status?.model.detail}
                  </span>
                )}
              </div>
            )}
          </div>
          <figcaption className="flex flex-wrap items-center justify-between gap-2 px-1 pt-3">
            <span className="text-xs leading-5 text-muted">
              {data ? `${data.sample.title} (held-out test image, CC BY 4.0)` : 'IDRiD fundus image'}
              {data && <span className="hidden sm:inline"> · point at the image to look under the {showHeat ? 'heatmap' : 'surface'}</span>}
            </span>
            <button
              type="button"
              onClick={() => setShowHeat((v) => !v)}
              disabled={!data}
              aria-pressed={showHeat}
              className="inline-flex items-center gap-1.5 rounded-lg px-2 py-1 text-xs font-semibold text-brand hover:bg-lavender disabled:opacity-40"
            >
              <AnimatePresence mode="wait" initial={false}>
                <motion.span
                  key={showHeat ? 'hide' : 'show'}
                  className="inline-flex"
                  initial={reduce ? false : { rotate: -90, scale: 0.4, opacity: 0 }}
                  animate={{ rotate: 0, scale: 1, opacity: 1 }}
                  exit={reduce ? undefined : { rotate: 90, scale: 0.4, opacity: 0 }}
                  transition={{ duration: 0.18 }}
                >
                  {showHeat ? <EyeOff className="size-3.5" aria-hidden /> : <Eye className="size-3.5" aria-hidden />}
                </motion.span>
              </AnimatePresence>
              {showHeat ? 'Hide heatmap' : 'Show heatmap'}
            </button>
          </figcaption>
        </figure>
      </Tilt>
    </div>
  )
}

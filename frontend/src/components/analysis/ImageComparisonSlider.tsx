import { MoveHorizontal } from 'lucide-react'
import { useState, type CSSProperties } from 'react'

/**
 * Before/after comparison. A transparent native range input covers the image, so the divider can be
 * dragged anywhere with the pointer and moved with arrow keys; screen readers announce its value.
 */
export function ImageComparisonSlider({
  before,
  after,
  afterOpacity,
  beforeLabel,
  afterLabel,
  alt,
}: {
  before: string
  after: string
  afterOpacity: number
  beforeLabel: string
  afterLabel: string
  alt: string
}) {
  const [position, setPosition] = useState(50)
  return (
    <div className="relative aspect-square w-full overflow-hidden rounded-xl bg-ink select-none has-[input:focus-visible]:ring-4 has-[input:focus-visible]:ring-brand/50">
      <img src={before} alt={alt} className="absolute inset-0 size-full object-cover" draggable={false} />
      <div className="absolute inset-0" style={{ clipPath: `inset(0 0 0 ${position}%)` }}>
        <img src={before} alt="" aria-hidden className="absolute inset-0 size-full object-cover" draggable={false} />
        <img src={after} alt="" aria-hidden className="absolute inset-0 size-full object-cover" style={{ opacity: afterOpacity }} draggable={false} />
      </div>
      <div className="pointer-events-none absolute inset-y-0" style={{ left: `${position}%` }} aria-hidden>
        <div className="absolute inset-y-0 -left-px w-0.5 bg-white shadow-[0_0_0_1px_rgb(31_22_53/0.25)]" />
        <div className="absolute left-1/2 top-1/2 grid size-9 -translate-x-1/2 -translate-y-1/2 place-items-center rounded-full border-2 border-white bg-brand text-white shadow-lg">
          <MoveHorizontal className="size-4" />
        </div>
      </div>
      <span className="pointer-events-none absolute left-2 top-2 rounded-full bg-white/90 px-2 py-0.5 text-[11px] font-semibold text-ink">{beforeLabel}</span>
      <span className="pointer-events-none absolute right-2 top-2 rounded-full bg-ink/80 px-2 py-0.5 text-[11px] font-semibold text-white">{afterLabel}</span>
      <input
        type="range"
        min={0}
        max={100}
        step={1}
        value={position}
        onChange={(e) => setPosition(Number(e.target.value))}
        aria-label={`Comparison divider: ${beforeLabel} on the left, ${afterLabel} on the right`}
        aria-valuetext={`${position}% ${beforeLabel}`}
        className="absolute inset-0 size-full cursor-ew-resize opacity-0"
        style={{ '--fill': `${position}%` } as CSSProperties}
      />
    </div>
  )
}

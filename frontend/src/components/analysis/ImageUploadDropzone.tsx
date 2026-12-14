import { motion, useMotionTemplate, useMotionValue, useReducedMotion } from 'framer-motion'
import { ImageUp, Upload } from 'lucide-react'
import { useRef, useState, type DragEvent } from 'react'
import { useAmbientLoop } from '../motion/ambient'
import { cn } from '../ui/cn'

export const ACCEPT = 'image/jpeg,image/png,.jpg,.jpeg,.png'

/** Large drag-and-drop target. The whole area is keyboard-operable and opens the file picker. */
export function ImageUploadDropzone({
  onFile,
  disabled,
  compact,
}: {
  onFile: (file: File) => void
  disabled?: boolean
  compact?: boolean
}) {
  const input = useRef<HTMLInputElement>(null)
  const zone = useRef<HTMLDivElement>(null)
  const [dragging, setDragging] = useState(false)
  const depth = useRef(0)
  const reduce = useReducedMotion()
  const ambient = useAmbientLoop(zone)
  // A soft lavender spotlight follows the pointer across the drop area.
  const px = useMotionValue(50)
  const py = useMotionValue(50)
  const spotlight = useMotionTemplate`radial-gradient(circle at ${px}% ${py}%, var(--color-lavender), transparent 58%)`

  const open = () => {
    if (!disabled) input.current?.click()
  }

  const onDrop = (event: DragEvent) => {
    event.preventDefault()
    depth.current = 0
    setDragging(false)
    if (disabled) return
    const file = event.dataTransfer.files?.[0]
    if (file) onFile(file)
  }

  return (
    <div
      ref={zone}
      role="button"
      tabIndex={disabled ? -1 : 0}
      aria-disabled={disabled || undefined}
      aria-label="Upload a retinal image: drop a file here or press Enter to browse"
      onClick={open}
      onKeyDown={(e) => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault()
          open()
        }
      }}
      onDragEnter={(e) => {
        e.preventDefault()
        depth.current += 1
        setDragging(true)
      }}
      onDragOver={(e) => e.preventDefault()}
      onDragLeave={() => {
        depth.current -= 1
        if (depth.current <= 0) setDragging(false)
      }}
      onDrop={onDrop}
      onPointerMove={(e) => {
        const r = e.currentTarget.getBoundingClientRect()
        px.set(((e.clientX - r.left) / r.width) * 100)
        py.set(((e.clientY - r.top) / r.height) * 100)
      }}
      className={cn(
        'group relative flex cursor-pointer flex-col items-center justify-center overflow-hidden rounded-2xl border-2 border-dashed text-center transition-colors',
        compact ? 'px-4 py-6' : 'min-h-[300px] px-6 py-12',
        dragging ? 'border-brand bg-lavender' : 'border-line-strong bg-white hover:border-brand/50 hover:bg-[#fcfaff]',
        disabled && 'pointer-events-none opacity-60',
      )}
    >
      <input
        ref={input}
        type="file"
        accept={ACCEPT}
        className="sr-only"
        tabIndex={-1}
        aria-hidden
        onChange={(e) => {
          const file = e.target.files?.[0]
          if (file) onFile(file)
          e.target.value = ''
        }}
      />
      {!reduce && (
        <motion.span aria-hidden className="pointer-events-none absolute inset-0 opacity-0 transition-opacity duration-300 group-hover:opacity-100" style={{ background: spotlight }} />
      )}
      <span className="relative grid place-items-center">
        {/* Pulse rings: slow while waiting, fast while a file is held over the area (illustration only). */}
        {!reduce &&
          [0, 1, 2].map((i) => (
            <motion.span
              key={i}
              aria-hidden
              className="absolute inset-0 rounded-3xl border-2 border-brand/35"
              initial={false}
              animate={
                dragging
                  ? { transform: ['scale(1)', 'scale(2.1)'], opacity: [0.7, 0] }
                  : ambient
                    ? { transform: ['scale(1)', 'scale(1.7)'], opacity: [0.5, 0] }
                    : { transform: 'scale(1)', opacity: 0 }
              }
              transition={
                dragging
                  ? { duration: 0.9, repeat: Infinity, delay: i * 0.3, ease: 'easeOut' }
                  : ambient
                    ? { duration: 3, repeat: Infinity, delay: i * 1, ease: 'easeOut' }
                    : { duration: 0.2 }
              }
            />
          ))}
        {!compact && !reduce && (
          <motion.svg
            aria-hidden
            viewBox="0 0 100 100"
            className="pointer-events-none absolute -inset-5 size-[calc(100%+2.5rem)] text-brand/40"
            animate={{ transform: ambient || dragging ? ['rotate(0deg)', 'rotate(360deg)'] : 'rotate(0deg)' }}
            transition={ambient || dragging ? { duration: dragging ? 3 : 14, repeat: Infinity, ease: 'linear' } : { duration: 0.4 }}
          >
            <circle cx="50" cy="50" r="47" fill="none" stroke="currentColor" strokeWidth="1.5" strokeDasharray="4 7" strokeLinecap="round" />
          </motion.svg>
        )}
        <motion.span
          className={cn(
            'relative grid place-items-center rounded-3xl bg-lavender text-brand transition-[background-color,color] group-hover:scale-105',
            compact ? 'size-12' : 'size-16',
            dragging && 'bg-brand text-white',
          )}
          animate={dragging && !reduce ? { y: [0, -7, 0], scale: 1.12 } : { y: 0, scale: 1 }}
          transition={dragging && !reduce ? { duration: 0.7, repeat: Infinity, ease: 'easeInOut' } : { type: 'spring', stiffness: 300, damping: 20 }}
        >
          <ImageUp className={compact ? 'size-6' : 'size-8'} aria-hidden />
        </motion.span>
      </span>
      <motion.p
        key={dragging ? 'release' : 'drop'}
        initial={reduce ? false : { opacity: 0, y: 6 }}
        animate={{ opacity: 1, y: 0 }}
        className={cn('relative font-bold text-ink', compact ? 'mt-3 text-sm' : 'mt-7 text-lg')}
      >
        {dragging ? 'Release to upload' : 'Drop a retinal image here'}
      </motion.p>
      {!compact && <p className="relative mt-1 text-sm text-muted">or</p>}
      {/* Presentational: the whole dropzone is the (single) interactive control. */}
      <span
        aria-hidden
        className={cn(
          'relative mt-3 inline-flex items-center gap-2 rounded-xl font-semibold transition-[background-color,transform] group-hover:-translate-y-0.5 motion-reduce:group-hover:translate-y-0',
          compact
            ? 'h-8 border border-line-strong bg-white px-3 text-[13px] text-ink group-hover:border-brand/40'
            : 'h-10 bg-brand px-4 text-sm text-white shadow-[0_1px_2px_rgb(76_29_149/0.3)] group-hover:bg-brand-deep',
        )}
      >
        <Upload className="size-4" />
        Browse files
      </span>
      <p className="relative mt-4 text-xs leading-5 text-muted">JPEG or PNG · up to 20 MB · at least 224 px per side</p>
    </div>
  )
}

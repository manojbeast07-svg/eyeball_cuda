import { useState } from 'react'
import { cn } from '../../ui/cn'

/** IEEE 754 binary16 bits of a number, rounded to nearest even (what `.half()` stores). */
export function toHalfBits(value: number): number {
  const f = new Float32Array([value])
  const x = new Uint32Array(f.buffer)[0]
  const sign = (x >>> 16) & 0x8000
  const exp32 = (x >>> 23) & 0xff
  const mant = x & 0x7fffff
  if (exp32 === 0xff) return sign | 0x7c00 | (mant ? 0x200 : 0)
  const exp = exp32 - 127 + 15
  if (exp >= 0x1f) return sign | 0x7c00 // too large: infinity
  if (exp <= 0) {
    if (exp < -10) return sign
    const full = mant | 0x800000
    const shift = 14 - exp
    let half = full >>> shift
    const rest = full & ((1 << shift) - 1)
    const halfway = 1 << (shift - 1)
    if (rest > halfway || (rest === halfway && half & 1)) half++
    return sign | half
  }
  let half = sign | (exp << 10) | (mant >>> 13)
  const rest = mant & 0x1fff
  if (rest > 0x1000 || (rest === 0x1000 && half & 1)) half++
  return half
}

export function halfValue(h: number): number {
  const s = h & 0x8000 ? -1 : 1
  const e = (h >>> 10) & 0x1f
  const m = h & 0x3ff
  if (e === 0) return s * m * 2 ** -24
  if (e === 31) return m ? NaN : s * Infinity
  return s * (1 + m / 1024) * 2 ** (e - 15)
}

function floatBits(value: number): number {
  return new Uint32Array(new Float32Array([value]).buffer)[0]
}

const PART = { sign: 'bg-[#8e869c]', exponent: 'bg-[#a78bfa]', fraction: 'bg-brand' } as const

function Bits({ bits, total, exponent }: { bits: number; total: 32 | 16; exponent: number }) {
  const cells = Array.from({ length: total }, (_, i) => (bits >>> (total - 1 - i)) & 1)
  return (
    <div className="grid grid-cols-[repeat(32,minmax(0,1fr))] gap-px" aria-hidden>
      {cells.map((bit, i) => {
        const part = i === 0 ? 'sign' : i <= exponent ? 'exponent' : 'fraction'
        return <span key={i} className={cn('h-4 rounded-[2px]', PART[part], bit ? 'opacity-100' : 'opacity-25')} />
      })}
    </div>
  )
}

const PRESETS = ['0.1234567', '3.14159265', '1000.0625', '70000']

/** Type a number and see how it is stored in 32 and in 16 bits. */
export function Fp16Demo() {
  const [text, setText] = useState(PRESETS[0])
  const value = Number(text)
  const ok = text.trim() !== '' && Number.isFinite(value)
  const v32 = Math.fround(value)
  const h = toHalfBits(value)
  const v16 = halfValue(h)
  const tooBig = !Number.isFinite(v16)
  const diff = Math.abs(v32 - v16)
  const rel = v32 !== 0 ? diff / Math.abs(v32) : 0
  return (
    <div>
      <div className="flex flex-wrap items-center gap-2">
        <label className="text-xs font-semibold text-muted" htmlFor="fp16-number">
          Type a number
        </label>
        <input
          id="fp16-number"
          inputMode="decimal"
          value={text}
          onChange={(e) => setText(e.target.value)}
          className="tabular h-8 w-32 rounded-lg border border-line-strong bg-white px-2 text-[13px] text-ink outline-none focus:border-brand focus:ring-2 focus:ring-brand/20"
        />
        {PRESETS.map((p) => (
          <button
            key={p}
            type="button"
            onClick={() => setText(p)}
            className={cn('tabular h-7 rounded-full border px-2.5 text-[12px] font-semibold', text === p ? 'border-brand bg-lavender text-brand-deep' : 'border-line text-muted hover:border-brand/40')}
          >
            {p}
          </button>
        ))}
      </div>
      {ok ? (
        <div className="mt-3 space-y-2.5">
          <div>
            <p className="flex justify-between text-xs">
              <span className="font-semibold text-ink">32-bit · 4 bytes</span>
              <span className="tabular text-ink">{v32.toPrecision(9)}</span>
            </p>
            <div className="mt-1">
              <Bits bits={floatBits(value)} total={32} exponent={8} />
            </div>
          </div>
          <div>
            <p className="flex justify-between text-xs">
              <span className="font-semibold text-ink">16-bit · 2 bytes</span>
              <span className="tabular text-ink">{tooBig ? 'too big (max 65,504)' : v16.toPrecision(5)}</span>
            </p>
            <div className="mt-1">
              <Bits bits={h} total={16} exponent={5} />
            </div>
          </div>
          <p className="text-xs leading-5 text-muted" aria-live="polite">
            {tooBig
              ? '16-bit numbers stop at 65,504. Network values stay far smaller, so this never happens inside the AI.'
              : `16-bit keeps about 3–4 digits: off by ${rel < 0.0001 ? 'less than 0.01' : (rel * 100).toFixed(2)} %. Half the space, and the card's tensor cores calculate it much faster.`}
          </p>
          <p className="flex flex-wrap gap-x-3 text-[11px] text-muted">
            <span><span className={cn('mr-1 inline-block size-2 rounded-[2px]', PART.sign)} aria-hidden />sign</span>
            <span><span className={cn('mr-1 inline-block size-2 rounded-[2px]', PART.exponent)} aria-hidden />size (exponent)</span>
            <span><span className={cn('mr-1 inline-block size-2 rounded-[2px]', PART.fraction)} aria-hidden />digits (fraction)</span>
          </p>
        </div>
      ) : (
        <p className="mt-3 text-xs text-muted">Type a number, such as 0.5 or 123.456.</p>
      )}
    </div>
  )
}

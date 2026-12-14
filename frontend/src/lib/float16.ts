// IEEE-754 binary16 / binary32 helpers for the "FP32 vs FP16" explorer.

const f32 = new Float32Array(1)
const u32 = new Uint32Array(f32.buffer)

export function float32Bits(value: number): string {
  f32[0] = value
  return u32[0].toString(2).padStart(32, '0')
}

export function toFloat32(value: number): number {
  return Math.fround(value)
}

/** Round-half-to-even conversion of a JS number to an IEEE binary16 bit pattern. */
export function float16BitsOf(value: number): number {
  f32[0] = value
  const x = u32[0]
  const sign = (x >>> 16) & 0x8000
  const exp = (x >>> 23) & 0xff
  const mant = x & 0x7fffff
  if (exp === 0xff) return sign | 0x7c00 | (mant ? 0x200 : 0) // Inf / NaN
  let e = exp - 112 // re-bias 127 → 15
  if (e >= 0x1f) return sign | 0x7c00 // overflow → ±Inf
  if (e <= 0) {
    if (e < -10) return sign // underflow → ±0
    const full = mant | 0x800000
    const shift = 14 - e
    let half = full >>> shift
    const rem = full & ((1 << shift) - 1)
    const halfway = 1 << (shift - 1)
    if (rem > halfway || (rem === halfway && half & 1)) half += 1
    return sign | half // a carry correctly promotes to the smallest normal
  }
  let half = mant >>> 13
  const rem = mant & 0x1fff
  if (rem > 0x1000 || (rem === 0x1000 && half & 1)) {
    half += 1
    if (half === 0x400) {
      half = 0
      e += 1
      if (e >= 0x1f) return sign | 0x7c00
    }
  }
  return sign | (e << 10) | half
}

export function float16FromBits(bits: number): number {
  const sign = bits & 0x8000 ? -1 : 1
  const exp = (bits >> 10) & 0x1f
  const frac = bits & 0x3ff
  if (exp === 0) return sign * 2 ** -14 * (frac / 1024)
  if (exp === 0x1f) return frac ? NaN : sign * Infinity
  return sign * 2 ** (exp - 15) * (1 + frac / 1024)
}

export function float16Bits(value: number): string {
  return float16BitsOf(value).toString(2).padStart(16, '0')
}

export function toFloat16(value: number): number {
  return float16FromBits(float16BitsOf(value))
}

export const FLOAT16_MAX = 65504

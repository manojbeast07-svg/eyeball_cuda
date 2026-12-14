import { useId } from 'react'
import { Link } from 'react-router'

export function LogoMark({ className = 'size-9' }: { className?: string }) {
  // Unique gradient id per instance: a duplicate id inside a display:none subtree breaks url(#id) in Chrome.
  const gradient = `rv-logo-${useId().replace(/:/g, '')}`
  return (
    <svg viewBox="0 0 64 64" className={className} aria-hidden>
      <defs>
        <linearGradient id={gradient} x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stopColor="#8B5CF6" />
          <stop offset="1" stopColor="#4C1D95" />
        </linearGradient>
      </defs>
      <rect width="64" height="64" rx="16" fill={`url(#${gradient})`} />
      {/* The iris widens and the glint moves when the logo is pointed at (motion-safe only). */}
      <circle cx="32" cy="32" r="17" fill="none" stroke="#fff" strokeWidth="4" className="origin-center transition-transform duration-500 [transform-box:fill-box] motion-safe:group-hover:scale-110" />
      <circle cx="32" cy="32" r="7" fill="#fff" className="origin-center transition-transform duration-500 [transform-box:fill-box] motion-safe:group-hover:scale-75" />
      <circle cx="38.5" cy="25.5" r="3" fill="#F3EEFF" className="transition-transform duration-500 motion-safe:group-hover:-translate-x-[3px] motion-safe:group-hover:translate-y-[2px]" />
    </svg>
  )
}

export function Logo() {
  return (
    <Link to="/" className="group flex items-center gap-2.5 rounded-xl" aria-label="RetinaVisionAI home">
      <LogoMark />
      <span className="leading-tight">
        <span className="block font-display text-[17px] font-extrabold tracking-tight text-ink">
          Retina<span className="text-brand">Vision</span>AI
        </span>
        <span className="block text-[11px] font-medium text-muted">Explainable eye AI · CPU vs GPU</span>
      </span>
    </Link>
  )
}

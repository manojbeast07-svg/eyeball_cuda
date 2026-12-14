import { LayoutGroup, motion, useReducedMotion } from 'framer-motion'
import { Cpu, Database, LoaderCircle, Microchip, Server, Zap } from 'lucide-react'
import { NavLink } from 'react-router'
import { useAnalysis } from '../../hooks/useAnalysis'
import { useDetails } from '../../hooks/useDetails'
import { DetailsSwitch } from '../ui/DetailsSwitch'
import { useSystemStatus } from '../../hooks/useSystemStatus'
import { StatusDot, type IndicatorStatus } from '../ui/StatusIndicator'
import { cn } from '../ui/cn'
import { Logo } from './Logo'
import { NAV_ITEMS } from './navItems'

function NavBadge({ to }: { to: string }) {
  const analysis = useAnalysis()
  const { status } = useSystemStatus()
  if (to === '/analyze') {
    if (analysis.running)
      return (
        <span className="ml-auto inline-flex items-center gap-1 rounded-full bg-lavender px-2 py-0.5 text-[11px] font-semibold text-brand">
          <LoaderCircle className="size-3 animate-spin" aria-hidden /> Running
        </span>
      )
    if (analysis.stages.results.status === 'completed')
      return <span className="ml-auto rounded-full bg-success-soft px-2 py-0.5 text-[11px] font-semibold text-success">Done</span>
  }
  if (to === '/gpu-lab' && status?.active_benchmark)
    return (
      <span className="ml-auto inline-flex items-center gap-1 rounded-full bg-lavender px-2 py-0.5 text-[11px] font-semibold text-brand">
        <LoaderCircle className="size-3 animate-spin" aria-hidden /> Measuring
      </span>
    )
  return null
}

export function NavList({ onNavigate }: { onNavigate?: () => void }) {
  const reduce = useReducedMotion()
  return (
    // The drawer and the sidebar each keep their own sliding highlight.
    <LayoutGroup id={onNavigate ? 'nav-drawer' : 'nav-sidebar'}>
      <ul className="space-y-1">
        {NAV_ITEMS.map((item) => (
          <li key={item.to}>
            <NavLink
              to={item.to}
              end={item.to === '/'}
              onClick={onNavigate}
              className={({ isActive }) =>
                cn(
                  'group relative flex items-center gap-3 rounded-xl px-3 py-2.5 text-sm font-semibold transition-colors',
                  isActive ? 'text-brand-deep' : 'text-[#4d4560] hover:bg-[#f6f3fb] hover:text-ink',
                )
              }
            >
              {({ isActive }) => (
                <>
                  {isActive && (
                    <motion.span
                      layoutId="nav-active"
                      aria-hidden
                      className="absolute inset-0 rounded-xl bg-lavender"
                      transition={reduce ? { duration: 0 } : { type: 'spring', stiffness: 420, damping: 34 }}
                    />
                  )}
                  <motion.span
                    className={cn(
                      'relative grid size-8 place-items-center rounded-lg transition-colors',
                      isActive ? 'bg-brand text-white shadow-[0_4px_12px_-4px_rgb(109_40_217/0.6)]' : 'bg-white text-muted ring-1 ring-line group-hover:text-brand',
                    )}
                    whileHover={reduce ? undefined : { rotate: -10, scale: 1.12 }}
                    whileTap={reduce ? undefined : { scale: 0.9 }}
                    transition={{ type: 'spring', stiffness: 500, damping: 15 }}
                  >
                    <item.icon className="size-[17px]" aria-hidden />
                  </motion.span>
                  <span className="relative min-w-0 flex-1 truncate">{item.label}</span>
                  <span className="relative ml-auto">
                    <NavBadge to={item.to} />
                  </span>
                </>
              )}
            </NavLink>
          </li>
        ))}
      </ul>
    </LayoutGroup>
  )
}

function Row({ icon: Icon, label, value, status }: { icon: typeof Cpu; label: string; value: string; status: IndicatorStatus }) {
  return (
    <div className="flex items-center gap-2.5 py-1.5">
      <Icon className="size-4 shrink-0 text-muted" aria-hidden />
      <div className="min-w-0 flex-1">
        <div className="text-[11px] font-medium uppercase tracking-wide text-muted">{label}</div>
        <div className="truncate text-[13px] font-semibold text-ink" title={value}>
          {value}
        </div>
      </div>
      <StatusDot status={status} />
    </div>
  )
}

export function SystemMiniStatus() {
  const { status, error } = useSystemStatus()
  const { technical } = useDetails()
  if (error && !status)
    return (
      <div className="rounded-xl border border-danger/25 bg-danger-soft p-3 text-xs leading-5 text-danger" role="status">
        <strong className="block font-semibold">API unreachable</strong>
        Start the backend to see live status.
      </div>
    )
  if (!status)
    return (
      <div className="flex items-center gap-2 p-3 text-xs text-muted">
        <LoaderCircle className="size-4 animate-spin text-brand" aria-hidden /> Connecting to API…
      </div>
    )
  const model = status.model
  const cuda = status.hardware.cuda
  const kernel = status.custom_kernel
  const modelStatus: IndicatorStatus =
    model.state === 'ready' ? 'completed' : model.state === 'failed' ? 'failed' : model.state === 'unavailable' ? 'unavailable' : 'in_progress'
  const kernelStatus: IndicatorStatus =
    kernel.state === 'ready' ? 'completed' : kernel.state === 'building' ? 'in_progress' : kernel.state === 'failed' ? 'failed' : 'unavailable'
  if (!technical)
    return (
      <div className="rounded-xl border border-line bg-white px-3 py-1.5" aria-label="Live system status">
        <Row icon={Server} label="AI model" value={model.state === 'ready' ? 'Ready' : model.state.replace('_', ' ')} status={modelStatus} />
        <Row icon={Microchip} label="Graphics card" value={cuda.available ? cuda.name : 'Not detected'} status={cuda.available ? 'completed' : 'unavailable'} />
        {error && <p className="pb-1 text-[11px] text-danger">Connection lost — retrying…</p>}
      </div>
    )
  return (
    <div className="rounded-xl border border-line bg-white px-3 py-1.5" aria-label="Live system status">
      <Row
        icon={Server}
        label="Model"
        value={model.state === 'ready' ? `EfficientNet-B0 v${model.version ?? '?'}` : model.state.replace('_', ' ')}
        status={modelStatus}
      />
      <Row icon={Microchip} label="GPU" value={cuda.available ? cuda.name : 'Not detected'} status={cuda.available ? 'completed' : 'unavailable'} />
      <Row
        icon={Zap}
        label="CUDA kernel"
        value={kernel.state === 'ready' ? 'Compiled' : kernel.state === 'building' ? 'Compiling…' : kernel.state.replace('_', ' ')}
        status={kernelStatus}
      />
      <Row
        icon={Database}
        label="Dataset"
        value={status.dataset.available ? 'IDRiD grading' : 'Not prepared'}
        status={status.dataset.available ? 'completed' : 'unavailable'}
      />
      {error && <p className="pb-1 text-[11px] text-danger">Connection lost — retrying…</p>}
    </div>
  )
}

export function SidebarNavigation() {
  return (
    <nav aria-label="Main" className="flex h-full w-full flex-col gap-6 border-r border-line bg-white/85 px-4 py-5 backdrop-blur">
      <div className="px-1">
        <Logo />
      </div>
      <NavList />
      <div className="mt-auto space-y-3">
        <DetailsSwitch />
        <SystemMiniStatus />
        <p className="px-1 text-[11px] leading-4 text-muted">
          Educational prototype. Not a medical device.
        </p>
      </div>
    </nav>
  )
}

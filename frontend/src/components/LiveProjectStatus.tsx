import { ArrowRight, Cpu, Database, HardDrive, Microchip, Server, Timer, Zap, type LucideIcon } from 'lucide-react'
import type { ReactNode } from 'react'
import { Link } from 'react-router'
import { useSystemStatus } from '../hooks/useSystemStatus'
import { Stagger, StaggerItem } from './motion/Reveal'
import { Tilt } from './motion/Tilt'
import { formatDateTime, formatMB, formatNumber, formatSpeedup, timeAgo } from '../lib/format'
import { StatusIndicator, type IndicatorStatus } from './ui/StatusIndicator'
import { ErrorState } from './ui/States'

function StatusCard({
  icon: Icon,
  title,
  status,
  statusLabel,
  value,
  children,
}: {
  icon: LucideIcon
  title: string
  status: IndicatorStatus
  statusLabel?: string
  value: ReactNode
  children?: ReactNode
}) {
  return (
    <StaggerItem className="h-full">
      <Tilt max={5} className="h-full rounded-2xl">
        <div className="group flex h-full flex-col rounded-2xl border border-line bg-white p-4 transition-shadow hover:shadow-[var(--shadow-card)]">
          <div className="flex items-center justify-between gap-2">
            <span className="inline-flex items-center gap-2 text-[13px] font-semibold text-muted">
              <Icon className="size-4 text-brand transition-transform duration-300 group-hover:scale-125 group-hover:-rotate-12 motion-reduce:transform-none" aria-hidden />{' '}
              {title}
            </span>
            <StatusIndicator status={status} label={statusLabel} size="sm" />
          </div>
          <div className="mt-2.5 break-words text-[15px] font-bold leading-6 text-ink">{value}</div>
          {children && <div className="mt-1 text-xs leading-5 text-muted">{children}</div>}
        </div>
      </Tilt>
    </StaggerItem>
  )
}

function Skeleton() {
  return (
    <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4" aria-busy>
      {Array.from({ length: 7 }).map((_, i) => (
        <div key={i} className="h-[118px] animate-pulse rounded-2xl border border-line bg-white" />
      ))}
    </div>
  )
}

/** Truthful hardware / model / data status, straight from GET /api/status. */
export function LiveProjectStatus() {
  const { status, error, refresh } = useSystemStatus()
  if (!status && error) return <ErrorState title="Live status unavailable" message={error} onRetry={() => void refresh()} />
  if (!status) return <Skeleton />

  const { model, hardware, custom_kernel: kernel, dataset, checkpoint, latest_benchmark: bench } = status
  const cuda = hardware.cuda
  const modelStatus: IndicatorStatus =
    model.state === 'ready'
      ? 'completed'
      : model.state === 'failed'
        ? 'failed'
        : model.state === 'unavailable'
          ? 'unavailable'
          : 'in_progress'
  const kernelStatus: IndicatorStatus =
    kernel.state === 'ready' ? 'completed' : kernel.state === 'building' ? 'in_progress' : kernel.state === 'failed' ? 'failed' : 'unavailable'

  return (
    <Stagger className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4" stagger={0.06}>
      <StatusCard
        icon={Server}
        title="Model"
        status={modelStatus}
        statusLabel={model.state === 'ready' ? 'Loaded' : model.state === 'warming_up' ? 'Warming up' : undefined}
        value={model.state === 'ready' ? `EfficientNet-B0 · v${model.version}` : 'Model not ready'}
      >
        {model.state === 'ready'
          ? `${formatNumber((model.num_parameters ?? 0) / 1e6, 1)} M parameters · ${model.input_size} px input · 5 grades`
          : model.detail}
      </StatusCard>
      <StatusCard icon={Cpu} title="CPU" status="completed" statusLabel="Available" value={hardware.cpu.name}>
        {hardware.cpu.logical_cores} logical cores · PyTorch uses {hardware.cpu.torch_threads} threads
      </StatusCard>
      <StatusCard
        icon={Microchip}
        title="CUDA GPU"
        status={cuda.available ? 'completed' : 'unavailable'}
        statusLabel={cuda.available ? 'Detected' : 'Not detected'}
        value={cuda.available ? cuda.name : 'No CUDA device'}
      >
        {cuda.available
          ? `${formatMB(cuda.total_memory_mb)} · compute ${cuda.compute_capability} · CUDA ${cuda.cuda_runtime}${cuda.driver_version ? ` · driver ${cuda.driver_version}` : ''}`
          : cuda.reason}
      </StatusCard>
      <StatusCard
        icon={Zap}
        title="CUDA kernel"
        status={kernelStatus}
        statusLabel={kernel.state === 'ready' ? 'Compiled' : kernel.state === 'building' ? 'Compiling' : undefined}
        value={kernel.state === 'ready' ? `Fused preprocessing · sm_${kernel.arch?.replace('.', '')}` : 'Fused preprocessing kernel'}
      >
        {kernel.detail}
      </StatusCard>
      <StatusCard
        icon={Database}
        title="Dataset"
        status={dataset.available ? 'completed' : 'unavailable'}
        statusLabel={dataset.available ? 'Prepared' : 'Missing'}
        value={dataset.available ? 'IDRiD disease grading' : 'Not prepared'}
      >
        {dataset.available && dataset.splits
          ? `${
              model.crossval || model.training_sources?.length
                ? `${dataset.splits.train.count + dataset.splits.val.count} train`
                : `${dataset.splits.train.count} train · ${dataset.splits.val.count} validation`
            } · ${dataset.splits.test.count} test · CC BY 4.0${
              model.training_sources?.length
                ? ` · trained together with ${model.training_sources
                    .filter((s) => !s.name.startsWith('IDRiD'))
                    .map((s) => `${s.name.split(' — ')[0].replace(' Blindness Detection', '')} (${formatNumber(s.images)})`)
                    .join(' and ')}, non-commercial`
                : model.pretraining
                ? ` · pretrained on ${model.pretraining.dataset?.split(' — ')[0] ?? 'external data'} (${formatNumber(model.pretraining.images ?? 0)} images, ${model.pretraining.license?.split(' (')[0] ?? 'see licence'})`
                : ''
            }`
          : dataset.detail}
      </StatusCard>
      <StatusCard
        icon={HardDrive}
        title="Checkpoint"
        status={checkpoint.available ? 'completed' : 'unavailable'}
        statusLabel={checkpoint.available ? 'Found' : 'Missing'}
        value={checkpoint.available ? checkpoint.file : 'No checkpoint'}
      >
        {checkpoint.available
          ? `${checkpoint.size_mb} MB · trained ${formatDateTime(model.trained_at)}${model.best_epoch ? ` · best epoch ${model.best_epoch}` : ''}`
          : 'Train a model with python -m scripts.train'}
      </StatusCard>
      <StatusCard
        icon={Timer}
        title="Benchmark"
        status={bench ? 'completed' : status.active_benchmark ? 'in_progress' : 'waiting'}
        statusLabel={bench ? 'Measured' : status.active_benchmark ? 'Running' : 'Pending'}
        value={
          bench?.best_speedup
            ? `${formatSpeedup(bench.best_speedup.speedup)} GPU speedup`
            : bench
              ? `${bench.result_count} measurements`
              : 'No benchmark run yet'
        }
      >
        {bench ? (
          <>
            {bench.best_speedup ? `${bench.best_speedup.config}, batch ${bench.best_speedup.batch_size} · ` : ''}
            {timeAgo(bench.finished_at)}
          </>
        ) : (
          <Link to="/gpu-lab" className="inline-flex items-center gap-1 font-semibold text-brand hover:underline">
            Run your first benchmark <ArrowRight className="size-3" aria-hidden />
          </Link>
        )}
      </StatusCard>
    </Stagger>
  )
}

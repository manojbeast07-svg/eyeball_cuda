import { Binary, CircleCheck, Combine, Microchip, Repeat, type LucideIcon } from 'lucide-react'
import type { ReactNode } from 'react'
import { api } from '../../api/client'
import type { BenchmarkRun, ModelConfigId } from '../../api/types'
import { useAsync } from '../../hooks/useAsync'
import { compareResults } from '../../lib/benchmarkAnalysis'
import { formatSpeedup } from '../../lib/format'
import { Card } from '../ui/Card'
import { Stagger, StaggerItem } from '../motion/Reveal'
import { Fp16Demo } from './inside/Fp16Demo'
import { FusionDemo } from './inside/FusionDemo'
import { GraphsDemo } from './inside/GraphsDemo'
import { KernelDemo } from './inside/KernelDemo'
import { SpeedupRace } from './inside/SpeedupRace'

/** One speed-up: what it is in a sentence, a hands-on demo, and the number measured on this server. */
function OptimizationCard({
  icon: Icon,
  title,
  text,
  demo,
  value,
  caption,
  check,
}: {
  icon: LucideIcon
  title: string
  text: ReactNode
  demo: ReactNode
  value: string
  caption: string
  check?: string | null
}) {
  return (
    <StaggerItem className="h-full">
    <Card className="group flex h-full flex-col p-5 transition-shadow duration-300 hover:shadow-[var(--shadow-float)]">
      <div className="flex items-start gap-3">
        <span className="grid size-10 shrink-0 place-items-center rounded-xl bg-lavender text-brand transition-[transform,background-color,color] duration-300 group-hover:-rotate-12 group-hover:bg-brand group-hover:text-white motion-reduce:transform-none">
          <Icon className="size-5" aria-hidden />
        </span>
        <div className="min-w-0">
          <h3 className="text-[15px] font-bold text-ink">{title}</h3>
          <p className="mt-1 text-sm leading-6 text-muted">{text}</p>
        </div>
      </div>
      <div className="mt-4 flex-1 rounded-xl border border-dashed border-line-strong p-3.5">
        <p className="mb-2.5 text-[11px] font-bold uppercase tracking-wider text-brand">Try it</p>
        {demo}
      </div>
      <div className="mt-3 rounded-xl bg-canvas px-3.5 py-3">
        <p className="text-[11px] font-bold uppercase tracking-wider text-muted">Measured on this server</p>
        <p className="mt-1 text-xl font-extrabold tracking-tight text-ink">{value}</p>
        <p className="mt-0.5 text-xs leading-5 text-muted">{caption}</p>
        {check && (
          <p className="mt-2 flex items-start gap-1.5 text-xs leading-5 text-[#14532d]">
            <CircleCheck className="mt-0.5 size-3.5 shrink-0 text-success" aria-hidden /> {check}
          </p>
        )}
      </div>
    </Card>
    </StaggerItem>
  )
}

/** "Inside the GPU": a race to switch the speed-ups on, then each speed-up explained with a demo and its measured effect. */
export function OptimizationCards({ run, batch }: { run: BenchmarkRun | null; batch: number | null }) {
  const evaluation = useAsync(() => api.evaluation(), [])
  const pc = evaluation.data?.precision_comparison
  const at = (id: ModelConfigId) => (batch == null ? undefined : run?.results.find((r) => r.config === id && r.batch_size === batch))
  // Noise-aware, like every other comparison in the lab: no gain is claimed inside the measurement noise.
  const gain = (slow: ModelConfigId, fast: ModelConfigId) => {
    const a = at(slow)
    const b = at(fast)
    const c = a && b ? compareResults(a, b) : null
    if (!c || c.speedup == null) return null
    if (c.verdict === 'within_noise') return { headline: '≈ same', noise: true }
    return { headline: c.verdict === 'faster' ? `${formatSpeedup(c.speedup)} faster` : `${formatSpeedup(1 / c.speedup)} slower`, noise: false }
  }
  const where = batch != null ? `at batch ${batch} in the results above` : 'run a benchmark to measure this'
  const fp32Missing = run?.steps.some((s) => s.config === 'cuda_fp32' && s.batch_size === batch && s.out_of_memory)
  const fp16Gain = gain('cuda_fp32', 'cuda_fp16')
  const graphsGain = gain('cuda_fp16', 'cuda_graphs_fp16')
  // Fusion alone when it was measured; otherwise the stacked mode (fusion + CUDA graphs) from older runs.
  const fusionMode: ModelConfigId = at('cuda_fusion_fp16') ? 'cuda_fusion_fp16' : 'cuda_compile_fp16'
  const compileGain = gain('cuda_fp16', fusionMode)
  const programs = run?.graph_kernel_count?.kernels_per_forward ?? null
  const fusion = run?.fusion_kernel_count ?? null
  const methods = run?.preprocessing?.methods ?? []
  const cpuPrep = methods.find((m) => m.id === 'cpu_reference')
  const gpuPrep = methods.find((m) => m.id === 'custom_cuda')
  const same = (agreement: number | undefined | null) => (pc && agreement != null ? `Same grade as 32-bit on ${Math.round(agreement * pc.n)} of ${pc.n} test images.` : null)

  return (
    <div className="space-y-4">
      <SpeedupRace />
      <Stagger className="grid gap-4 lg:grid-cols-2" stagger={0.1}>
        <OptimizationCard
          icon={Binary}
          title="16-bit numbers (FP16)"
          text="Every number in the AI uses 16 bits instead of 32. Half the space, and the graphics card's tensor cores calculate it much faster."
          demo={<Fp16Demo />}
          value={fp16Gain ? fp16Gain.headline : fp32Missing ? 'Fits; 32-bit does not' : '—'}
          caption={
            fp16Gain
              ? `${fp16Gain.noise ? 'as 32-bit (within measurement noise)' : 'than 32-bit'} on the GPU, ${where}`
              : fp32Missing
                ? `32-bit runs out of GPU memory at batch ${batch}`
                : where
          }
          check={same(pc?.prediction_agreement)}
        />
        <OptimizationCard
          icon={Repeat}
          title="Recorded once, replayed (CUDA Graphs)"
          text="The CPU normally sends the GPU every small program separately. A CUDA graph records the whole sequence once and sends it as one."
          demo={<GraphsDemo programs={programs} />}
          value={graphsGain ? graphsGain.headline : '—'}
          caption={
            graphsGain
              ? `vs 16-bit alone, ${where}. It helps most with small batches; with big ones the GPU is busy calculating and the sending time hardly matters.`
              : where
          }
        />
        <OptimizationCard
          icon={Combine}
          title="Merged steps (torch.compile)"
          text="torch.compile merges small steps into bigger ones, so the data makes fewer trips to the card's memory."
          demo={<FusionDemo real={fusion ? { eager: fusion.eager, compiled: fusion.compiled } : null} />}
          value={compileGain ? compileGain.headline : '—'}
          caption={compileGain ? `${compileGain.noise ? 'as 16-bit alone (within measurement noise)' : 'than 16-bit alone'}, ${where}` : where}
          check={same(pc?.compiled_prediction_agreement)}
        />
        <OptimizationCard
          icon={Microchip}
          title="Custom GPU program"
          text="A hand-written CUDA program finds the eye, then cuts it out, resizes and normalizes it in a single pass."
          demo={<KernelDemo cpuMs={cpuPrep?.compute_ms ?? null} gpuMs={gpuPrep?.compute_ms ?? null} />}
          value={gpuPrep?.speedup_vs_reference_compute ? `${formatSpeedup(gpuPrep.speedup_vs_reference_compute)} faster` : '—'}
          caption={
            gpuPrep?.speedup_vs_reference_compute
              ? 'than the same preparation on the CPU (opening the file not included), in the selected run'
              : 'run a benchmark with Custom CUDA preprocessing to measure this'
          }
        />
      </Stagger>
    </div>
  )
}

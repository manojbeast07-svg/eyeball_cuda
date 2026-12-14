import { CircleCheck, MemoryStick, ShieldCheck, TriangleAlert } from 'lucide-react'
import type { BenchmarkRun, ModelConfigId } from '../../api/types'
import { isModelConfig } from '../../lib/benchmarkAnalysis'
import { CONFIG_COLORS, CONFIG_ORDER, CONFIG_SHORT } from '../../lib/colors'
import { formatMB, formatPercent, formatScientific } from '../../lib/format'
import { ChartCard } from '../ui/ChartCard'
import { Card, CardHeader } from '../ui/Card'
import { DataTable } from '../ui/DataTable'
import type { Scale } from './BenchmarkCharts'
import { PipelineThroughput } from './PipelineThroughput'
import { PreprocessingResults } from './PreprocessingResults'

function ResultsHeading({ id, title, description }: { id: string; title: string; description: string }) {
  return (
    <div>
      <h3 id={id} className="text-lg font-bold tracking-tight text-ink">
        {title}
      </h3>
      <p className="mt-0.5 max-w-3xl text-sm leading-6 text-muted">{description}</p>
    </div>
  )
}

export function OutputChecks({ run }: { run: BenchmarkRun }) {
  // One row per optimized configuration: the worst case over every batch size that was checked.
  const byConfig = CONFIG_ORDER.map((config) => run.results.filter((r) => r.config === config && r.output_check))
    .filter((group) => group.length > 0)
    .map((group) => {
      const logits = group.map((r) => r.output_check!.max_abs_logit_diff).filter((v): v is number => v != null)
      const rel = group.map((r) => r.output_check!.max_rel_logit_diff).filter((v): v is number => v != null)
      return {
        label: CONFIG_SHORT[group[0].config],
        batches: group.map((r) => r.batch_size).sort((a, b) => a - b),
        worstDiff: Math.max(...group.map((r) => r.output_check!.max_abs_prob_diff)),
        worstLogit: logits.length ? Math.max(...logits) : null,
        worstRel: rel.length ? Math.max(...rel) : null,
        tolerance: group.find((r) => r.output_check!.tolerance != null)?.output_check!.tolerance ?? null,
        overTolerance: group.some((r) => r.output_check!.within_tolerance === false),
        minAgreement: Math.min(...group.map((r) => r.output_check!.argmax_agreement)),
      }
    })
  const allAgree = byConfig.every((g) => g.minAgreement === 1)
  const tolerance = byConfig.find((g) => g.tolerance != null)?.tolerance
  return (
    <Card className="p-5">
      <CardHeader
        icon={ShieldCheck}
        title="Do the optimizations change the answer?"
        description={`Each optimized mode is compared with strict GPU FP32 on the same benchmark batch${tolerance != null ? `; tolerance: max |Δ probability| ≤ ${tolerance}` : ''}. A numerical check, not accuracy.`}
      />
      {byConfig.length ? (
        <>
          <DataTable
            className="mt-4"
            data={{
              caption: 'Output differences versus GPU FP32 (worst case over the batch sizes checked)',
              columns: ['Mode', 'Batch sizes', 'Max |Δ probability|', 'Max |Δ logit| (relative)', 'Same predicted class'],
              rows: byConfig.map((g) => [
                g.label,
                g.batches.join(', '),
                `${formatScientific(g.worstDiff)}${g.tolerance != null ? (g.overTolerance ? ' — over tolerance' : ' ✓') : ''}`,
                g.worstLogit != null ? `${formatScientific(g.worstLogit)}${g.worstRel != null ? ` (${formatPercent(g.worstRel, 2)})` : ''}` : '—',
                formatPercent(g.minAgreement, 0),
              ]),
            }}
          />
          <p className="mt-3 flex items-start gap-2 text-[13px] leading-5 text-muted">
            {allAgree ? (
              <CircleCheck className="mt-0.5 size-3.5 shrink-0 text-success" aria-hidden />
            ) : (
              <TriangleAlert className="mt-0.5 size-3.5 shrink-0 text-warning" aria-hidden />
            )}
            {allAgree
              ? 'Every optimized configuration predicted the same grade as FP32 for every image in these batches. Probabilities differ only by FP16 rounding.'
              : 'Some predictions changed under an optimization — compare the answers in “Inside the GPU” before trusting the faster configuration.'}
          </p>
        </>
      ) : (
        <p className="mt-4 rounded-xl bg-canvas px-4 py-6 text-center text-sm text-muted">
          No optimized configurations in this run. Include GPU FP16, CUDA Graphs or torch.compile to compare outputs.
        </p>
      )}
    </Card>
  )
}

const capacityMb = (run: BenchmarkRun) => (run.environment.cuda.available ? run.environment.cuda.total_memory_mb : null)

/** Configurations that could not run at this batch size because the GPU ran out of memory. */
export function OutOfMemoryNotice({ run, batch }: { run: BenchmarkRun; batch: number }) {
  const failed = run.steps.filter((s) => s.out_of_memory && s.batch_size === batch)
  if (!failed.length) return null
  const fits = run.results.filter((r) => r.batch_size === batch && r.peak_memory_mb != null).map((r) => r.peak_memory_mb!)
  const cap = capacityMb(run)
  const names = failed.map((s) => (isModelConfig(s.config) ? CONFIG_SHORT[s.config] : s.label.split(' · ')[0])).join(' and ')
  return (
    <div role="note" className="flex items-start gap-3 rounded-2xl border border-warning/30 bg-warning-soft px-4 py-3.5 text-sm leading-6 text-[#7c3a06]">
      <TriangleAlert className="mt-1 size-4 shrink-0 text-warning" aria-hidden />
      <p>
        <strong className="font-semibold">
          {names} does not fit at batch {batch}.
        </strong>{' '}
        It needs more than the card&apos;s {cap ? formatMB(cap) : 'available'} of memory, so it could not run and is missing from the charts below.
        {failed.some((s) => s.config === 'cuda_fp32') && fits.length
          ? ` 16-bit numbers take half the space: the 16-bit configurations peaked at ${formatMB(Math.min(...fits))}–${formatMB(Math.max(...fits))}.`
          : ''}
      </p>
    </div>
  )
}

/** Peak GPU memory per configuration at one batch size, against the card's capacity. */
export function MemoryAtBatch({ run, batch }: { run: BenchmarkRun; batch: number }) {
  const cap = capacityMb(run)
  type Row = { config: ModelConfigId; label: string; mb: number | null }
  const rows = CONFIG_ORDER.filter((c) => c !== 'cpu_fp32').flatMap((config: ModelConfigId): Row[] => {
    const r = run.results.find((x) => x.config === config && x.batch_size === batch)
    const step = run.steps.find((s) => s.config === config && s.batch_size === batch)
    if (r?.peak_memory_mb != null) return [{ config, label: CONFIG_SHORT[config], mb: r.peak_memory_mb }]
    if (step?.out_of_memory) return [{ config, label: CONFIG_SHORT[config], mb: null }]
    return []
  })
  const max = cap ?? Math.max(...rows.map((r) => r.mb ?? 0), 1)
  return (
    <ChartCard
      title={`GPU memory at batch size ${batch}`}
      icon={MemoryStick}
      description={`Peak memory held by PyTorch during each measurement${cap ? `, out of the card's ${formatMB(cap)}` : ''}.`}
      table={{
        caption: `Peak GPU memory at batch size ${batch}`,
        columns: ['Configuration', 'Peak memory', 'Share of the card'],
        rows: rows.map((r) => [r.label, r.mb != null ? formatMB(r.mb) : 'does not fit', r.mb != null && cap ? formatPercent(r.mb / cap, 0) : '—']),
      }}
      howToRead={
        <p>
          Each bar is the most memory the configuration needed at once, including the model weights. The full width of a bar is the card&apos;s
          capacity. A configuration that would need more than that cannot run at this batch size.
        </p>
      }
    >
      <ul className="space-y-3.5">
        {rows.map((r) => (
          <li key={r.config} className="grid grid-cols-[7.5rem_minmax(0,1fr)] items-center gap-3">
            <span className="text-sm font-semibold text-ink">{r.label}</span>
            <span className="min-w-0">
              <span className="relative block h-5 rounded-r-[4px] bg-canvas" aria-hidden>
                {r.mb != null ? (
                  <span className="absolute inset-y-0 left-0 rounded-r-[4px]" style={{ width: `${Math.min((r.mb / max) * 100, 100)}%`, background: CONFIG_COLORS[r.config] }} />
                ) : (
                  <span className="absolute inset-0 rounded-r-[4px] border border-dashed border-warning/60 bg-warning-soft" />
                )}
              </span>
              <span className="mt-1 block text-[13px] text-muted">
                {r.mb != null ? `${formatMB(r.mb)}${cap ? ` · ${formatPercent(r.mb / cap, 0)} of the card` : ''}` : 'does not fit in the card'}
              </span>
            </span>
          </li>
        ))}
      </ul>
      <p className="mt-4 text-[13px] text-muted">Full bar = {cap ? `the card's ${formatMB(cap)}` : 'the card'}</p>
    </ChartCard>
  )
}

/** End-to-end throughput and preprocessing results (measured when selected under "Also measure"). */
export function ExtraResults({ run, scale }: { run: BenchmarkRun; scale: Scale }) {
  if (!run.pipeline && !run.preprocessing) return null
  return (
    <div className="space-y-4">
      {run.pipeline && (
        <section aria-labelledby="pipeline-results" className="space-y-4 pt-4">
          <ResultsHeading
            id="pipeline-results"
            title="From JPEG file to grade"
            description="The charts above time the network alone. Here every step the server takes for an image — decoding, transfer, preprocessing and inference — is measured together."
          />
          <PipelineThroughput data={run.pipeline} scale={scale} />
        </section>
      )}
      {run.preprocessing && (
        <section aria-labelledby="preprocessing-results" className="space-y-4 pt-4">
          <ResultsHeading
            id="preprocessing-results"
            title="Inside preprocessing"
            description="One full-resolution image through each preprocessing implementation, with its numerical error against the CPU reference."
          />
          <PreprocessingResults data={run.preprocessing} />
        </section>
      )}
    </div>
  )
}

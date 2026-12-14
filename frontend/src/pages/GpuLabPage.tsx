import { ArrowDown, ChartColumn, FlaskConical, History, Microchip } from 'lucide-react'
import { motion } from 'framer-motion'
import { useEffect, useMemo, useState, type ReactNode } from 'react'
import type { LatencyUnit, Scale } from '../components/gpu/BenchmarkCharts'
import { ExtraResults, MemoryAtBatch, OutOfMemoryNotice, OutputChecks } from '../components/gpu/BenchmarkChartsGrid'
import { OptimizationCards } from '../components/gpu/OptimizationCards'
import { OptimizationShowcase } from '../components/gpu/lab/OptimizationShowcase'
import { ResultsMatrix } from '../components/gpu/lab/ResultsMatrix'
import { ResultsTable } from '../components/gpu/lab/ResultsTable'
import { LatencyByBatchChart, SpeedupPanels, ThroughputByBatchChart } from '../components/gpu/lab/ScalingCharts'
import { TelemetryCard } from '../components/gpu/lab/TelemetryCard'
import { TpbHeatmap } from '../components/gpu/lab/TpbHeatmap'
import { PageHeader, SectionHeading } from '../components/layout/PageHeader'
import { SimpleSpeedTest } from '../components/simple/SimpleSpeedTest'
import { Badge } from '../components/ui/Badge'
import { Button } from '../components/ui/Button'
import { Card } from '../components/ui/Card'
import { Segmented } from '../components/ui/Segmented'
import { Spinner } from '../components/ui/Spinner'
import { EmptyState, ErrorState } from '../components/ui/States'
import { useBenchmarkLab } from '../hooks/useBenchmarkLab'
import { useSystemStatus } from '../hooks/useSystemStatus'
import { DEFAULT_NOISE_RULE, mergedRun, mergePool, sweepCells } from '../lib/benchmarkAnalysis'
import { formatDateTime } from '../lib/format'
import type { ModelConfigId } from '../api/types'

/** Results slide in as they scroll into view (framer's global reduced-motion setting turns this into a plain fade). */
function Reveal({ children, className }: { children: ReactNode; className?: string }) {
  return (
    <motion.div
      className={className}
      initial={{ opacity: 0, y: 18 }}
      whileInView={{ opacity: 1, y: 0 }}
      viewport={{ once: true, margin: '-40px' }}
      transition={{ duration: 0.45, ease: 'easeOut' }}
    >
      {children}
    </motion.div>
  )
}

function TechnicalLab() {
  const lab = useBenchmarkLab()
  const { status } = useSystemStatus()
  const { options } = lab
  // One batch size for the showcase and the results.
  const [batch, setBatch] = useState(32)
  const [unit, setUnit] = useState<LatencyUnit>('batch')
  const [scale, setScale] = useState<Scale>('linear')

  const rule = options?.noise_rule ?? DEFAULT_NOISE_RULE
  const pool = useMemo(() => mergePool(lab.viewRuns), [lab.viewRuns])
  const merged = useMemo(() => mergedRun(lab.viewRuns), [lab.viewRuns])
  const sweep = useMemo(() => sweepCells(lab.viewRuns), [lab.viewRuns])
  const sweepMeta = [...lab.viewRuns].reverse().find((r) => r.kernel_sweep)?.kernel_sweep ?? null
  const scope = lab.view.kind === 'session' ? 'this session' : 'this run'

  // A saved run picked from the history shows one of its own batch sizes first (the run shown automatically on arrival
  // does not move the showcase off its batch size).
  const viewKey = lab.view.kind === 'session' ? 'session' : lab.view.id
  const [shownView, setShownView] = useState<string | null>(null)
  const [followRun, setFollowRun] = useState(false)
  useEffect(() => {
    if (!followRun || lab.view.kind !== 'run' || shownView === viewKey || !pool.batches.length) return
    setShownView(viewKey)
    if (!pool.batches.includes(batch)) setBatch(pool.batches[pool.batches.length - 1])
  }, [followRun, lab.view.kind, viewKey, shownView, pool.batches, batch])

  const disabledReason = lab.active
    ? lab.live
      ? 'A benchmark is already running.'
      : 'The server is busy with another benchmark (for example the quick speed test). The lab can start when it finishes.'
    : status && status.model.state !== 'ready'
      ? `Model not ready: ${status.model.detail}`
      : null

  const selectBatch = (b: number) => setBatch(b)

  const latest = lab.latest
  const anything = pool.results.length > 0 || pool.batches.length > 0 || sweep.length > 0 || Boolean(merged?.pipeline || merged?.preprocessing)
  const presetModes = (options?.configs ?? []).filter((c) => c.kind === 'model' && c.preset !== false).map((c) => c.id as ModelConfigId)
  const modelModes = [...new Set([...presetModes, ...pool.configs])]

  return (
    <div>
      <SectionHeading
        id="technical"
        step="Benchmark lab"
        title="CPU versus CUDA, measured in depth"
        description="Measure the CPU, the basic graphics card and an enhanced graphics card on this server's real hardware, one optimization at a time. Nothing here is precomputed: an empty cell means it has not been measured yet."
        actions={
          <Button variant="secondary" icon={ArrowDown} onClick={() => document.getElementById('inside-the-gpu')?.scrollIntoView({ block: 'start' })}>
            Inside the GPU
          </Button>
        }
      />

      <div className="mt-10 space-y-16">
        <section aria-labelledby="showcase" className="space-y-4">
          <SectionHeading
            id="showcase"
            step="Showcase"
            title="CPU vs GPU vs enhanced GPU, one optimization at a time"
            description="Measure the CPU and the basic graphics card, then add optimizations to a third, enhanced GPU and watch how far ahead it pulls."
          />
          {options ? (
            <OptimizationShowcase
              lab={lab}
              options={options}
              disabledReason={disabledReason}
              batch={batch}
              onBatch={setBatch}
            />
          ) : (
            <Card className="grid min-h-[200px] place-items-center p-5">
              <Spinner label="Loading benchmark options…" />
            </Card>
          )}
        </section>

        <section aria-labelledby="results">
          <SectionHeading
            id="results"
            step="Results"
            title="Measured performance"
            description={
              lab.view.kind === 'session'
                ? `Runs started on this page: ${lab.sessionRuns.length}. Each mode and batch size shows its newest measurement.`
                : latest
                  ? `Saved run ${latest.id} · ${latest.status} · ${formatDateTime(latest.finished_at ?? latest.created_at)}`
                  : undefined
            }
          />
          <div className="mb-5 flex flex-wrap items-end gap-3 rounded-2xl border border-line bg-white p-3">
            <label className="flex min-w-[220px] flex-col gap-1 text-[13px] font-semibold text-muted">
              <span className="inline-flex items-center gap-1">
                <History className="size-3.5" aria-hidden /> Showing
              </span>
              <select
                value={lab.view.kind === 'session' ? 'session' : lab.view.id}
                onChange={(e) => {
                  if (e.target.value === 'session') lab.viewSession()
                  else {
                    setFollowRun(true)
                    lab.viewRun(e.target.value)
                  }
                }}
                className="h-9 rounded-lg border border-line-strong bg-white px-2.5 text-sm font-semibold text-ink outline-none focus:border-brand focus:ring-2 focus:ring-brand/20"
              >
                <option value="session">This session · {lab.sessionRuns.length} run{lab.sessionRuns.length === 1 ? '' : 's'}</option>
                {lab.runs.map((r) => (
                  <option key={r.id} value={r.id}>
                    Saved: {formatDateTime(r.created_at)} · {r.status} · batch {r.batch_sizes.join(', ') || '—'} · {r.result_count} results
                    {r.has_kernel_sweep ? ' + sweep' : ''}
                    {r.has_preprocessing ? ' + preprocessing' : ''}
                    {r.has_pipeline ? ' + throughput' : ''}
                  </option>
                ))}
              </select>
            </label>
            <div className="flex flex-col gap-1 text-[13px] font-semibold text-muted">
              <span>Latency unit</span>
              <Segmented
                size="sm"
                label="Latency unit"
                value={unit}
                onChange={setUnit}
                options={[
                  { value: 'batch', label: 'Per batch' },
                  { value: 'image', label: 'Per image' },
                ]}
              />
            </div>
            <div className="flex flex-col gap-1 text-[13px] font-semibold text-muted">
              <span>Scale</span>
              <Segmented
                size="sm"
                label="Axis scale"
                value={scale}
                onChange={setScale}
                options={[
                  { value: 'linear', label: 'Linear' },
                  { value: 'log', label: 'Log' },
                ]}
              />
            </div>
            {latest && (
              <div className="ml-auto flex flex-wrap gap-1.5 self-center">
                {latest.environment.cuda.available && (
                  <Badge tone="brand" icon={Microchip}>
                    {latest.environment.cuda.name}
                  </Badge>
                )}
                <Badge tone="neutral">PyTorch {latest.environment.software.torch}</Badge>
                <Badge tone="neutral">
                  {latest.environment.model.name ?? 'Model'} · {latest.environment.model.input_size} px
                </Badge>
              </div>
            )}
          </div>
          {lab.runError && !lab.live && <ErrorState compact className="mb-4" message={lab.runError} />}
          {lab.loading ? (
            <Spinner label="Loading benchmark history…" />
          ) : !anything ? (
            <EmptyState
              icon={ChartColumn}
              title={lab.view.kind === 'session' ? 'Nothing measured in this session yet' : 'This run produced no results'}
              description={
                lab.view.kind === 'session'
                  ? 'Run the showcase above, or open a saved run from the list. Charts appear only from real measurements on this server.'
                  : (latest?.error ?? 'Every step was skipped or failed, or the run was cancelled before measuring anything.')
              }
              action={
                <Button icon={FlaskConical} onClick={() => document.getElementById('showcase')?.scrollIntoView({ block: 'start' })}>
                  Go to the showcase
                </Button>
              }
            />
          ) : (
            <div className="space-y-4">
              <Reveal>
                <ResultsMatrix pool={pool} batch={batch} modes={modelModes} onSelectBatch={selectBatch} rule={rule} scope={scope} />
              </Reveal>
              {merged && <OutOfMemoryNotice run={merged} batch={batch} />}
              {pool.results.length > 0 && (
                <>
                  <Reveal className="grid gap-4 xl:grid-cols-2">
                    <LatencyByBatchChart pool={pool} batch={batch} unit={unit} scale={scale} />
                    <ThroughputByBatchChart pool={pool} batch={batch} scale={scale} />
                  </Reveal>
                  <Reveal className="grid gap-4 xl:grid-cols-2">
                    <SpeedupPanels pool={pool} batch={batch} rule={rule} />
                    {merged && <MemoryAtBatch run={merged} batch={batch} />}
                  </Reveal>
                </>
              )}
              {sweep.length > 0 && (
                <Reveal>
                  <TpbHeatmap cells={sweep} meta={sweepMeta} batch={batch} rule={rule} selectedTpb={null} />
                </Reveal>
              )}
              {pool.results.length > 0 && merged && (
                <>
                  <Reveal>
                    <TelemetryCard pool={pool} batch={batch} />
                  </Reveal>
                  <Reveal>
                    <OutputChecks run={merged} />
                  </Reveal>
                </>
              )}
              <Reveal>
                <ResultsTable runs={lab.viewRuns} pool={pool} batch={batch} rule={rule} scope={lab.view.kind === 'session' ? 'session' : 'run'} />
              </Reveal>
              {merged && (
                <Reveal>
                  <ExtraResults run={merged} scale={scale} />
                </Reveal>
              )}
            </div>
          )}
        </section>

        <section aria-labelledby="inside-the-gpu">
          <h2 id="inside-the-gpu" className="eyebrow mb-4">
            Inside the GPU
          </h2>
          <OptimizationCards run={merged} batch={pool.batches.includes(batch) ? batch : null} />
        </section>
      </div>
    </div>
  )
}

export function GpuLabPage() {
  return (
    <div>
      <PageHeader
        eyebrow="CPU vs GPU"
        title="How much faster is a graphics card?"
        description="Grading an eye image takes millions of calculations. The benchmark lab below runs the same AI on the computer's main processor (CPU) and on a graphics card (GPU) with the modes, optimizations, threads and batch size you choose. Further down, the quick speed test turns the speed-ups on one at a time."
        actions={
          <Button variant="secondary" icon={ArrowDown} onClick={() => document.getElementById('quick-speed-test')?.scrollIntoView({ block: 'start' })}>
            Quick speed test
          </Button>
        }
      />
      <TechnicalLab />
      <section aria-labelledby="quick-speed-test" className="mt-16 border-t border-line pt-12">
        <SectionHeading
          id="quick-speed-test"
          step="Quick speed test"
          title="One speed-up at a time"
          description="A guided test with fixed settings: the CPU, the basic GPU and every speed-up switched on in turn, on real eye images."
        />
        <SimpleSpeedTest />
      </section>
    </div>
  )
}

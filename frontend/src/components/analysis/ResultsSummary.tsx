import { ClipboardCheck, Download, ImageUp } from 'lucide-react'
import { motion, useReducedMotion } from 'framer-motion'
import { Burst, DrawCheck } from '../motion/Bits'
import { Stagger, StaggerItem } from '../motion/Reveal'
import { Tilt } from '../motion/Tilt'
import type { AnalysisState } from '../../hooks/useAnalysis'
import { formatDateTime, formatMs, formatPercent, formatSpeedup } from '../../lib/format'
import { Button } from '../ui/Button'
import { Card, CardHeader } from '../ui/Card'
import { Disclaimer } from '../ui/Disclaimer'
import { useDetails } from '../../hooks/useDetails'
import { plainDuration } from '../../lib/tiers'

function buildReport(state: AnalysisState) {
  const stripImages = <T extends { images?: unknown }>(value: T | null) => {
    if (!value) return null
    const { images: _images, ...rest } = value
    return rest
  }
  return {
    generator: 'RetinaVisionAI',
    generated_at: new Date().toISOString(),
    disclaimer: 'Educational prototype. Not a clinical diagnosis.',
    image: state.upload
      ? {
          filename: state.upload.filename,
          width: state.upload.width,
          height: state.upload.height,
          format: state.upload.format,
          size_bytes: state.upload.size_bytes,
          sha256: state.upload.sha256,
          validation: state.upload.checks,
        }
      : null,
    dataset_label: state.sample
      ? { grade: state.sample.ground_truth, name: state.sample.ground_truth_name, source: state.sample.title, used_in_training: state.sample.used_in_training ?? false }
      : null,
    device: state.device,
    preprocessing: stripImages(state.preprocess),
    classification: state.classification,
    gradcam: stripImages(state.gradcam),
    device_comparison: state.comparison,
    stage_round_trip_ms: Object.fromEntries(Object.entries(state.stages).map(([k, v]) => [k, v.ms])),
  }
}

export function ResultsSummary({ state, onAnalyzeAnother }: { state: AnalysisState; onAnalyzeAnother: () => void }) {
  const { technical } = useDetails()
  const reduce = useReducedMotion()
  const { classification: cls, gradcam, comparison, preprocess, sample } = state
  if (!cls || !gradcam || !preprocess) return null
  const gpu = comparison?.results.find((r) => r.id === 'cuda_fp32')
  const cpu = comparison?.results.find((r) => r.id === 'cpu_fp32')
  const enhanced = comparison?.results.find((r) => r.id === 'cuda_optimized')

  const download = () => {
    const blob = new Blob([JSON.stringify(buildReport(state), null, 2)], { type: 'application/json' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `retinavision-report-${(state.upload?.filename ?? 'image').replace(/\.[^.]+$/, '')}.json`
    a.click()
    window.setTimeout(() => URL.revokeObjectURL(url), 1000)
  }

  const simpleRows: [string, string][] = [
    ['The AI’s answer', `${cls.predicted_name} (grade ${cls.predicted_class} of 4), ${formatPercent(cls.confidence, 0)} sure`],
    ...(sample
      ? ([
          [
            'Eye doctors said',
            `${sample.ground_truth_name} (grade ${sample.ground_truth}): the AI ${sample.ground_truth === cls.predicted_class ? 'agrees' : 'disagrees'}`,
          ],
        ] as [string, string][])
      : []),
    ['Where it looked', `The bright areas of the heatmap on the left mattered most for “${gradcam.target_name}”`],
    [
      'Time for this image',
      cpu
        ? [`CPU ${plainDuration(cpu.total_ms)}`, gpu && `Basic GPU ${plainDuration(gpu.total_ms)}`, enhanced && `Enhanced GPU ${plainDuration(enhanced.total_ms)}`]
            .filter(Boolean)
            .join(' · ')
        : 'Not measured',
    ],
    ['Completed', formatDateTime(state.completedAt)],
  ]
  const rows: [string, string][] = !technical ? simpleRows : [
    ['Prediction', `${cls.predicted_name} (grade ${cls.predicted_class}) · ${formatPercent(cls.confidence)} confidence`],
    ...(sample ? ([['Dataset label', `${sample.ground_truth_name} (grade ${sample.ground_truth}) — ${sample.ground_truth === cls.predicted_class ? 'match' : 'mismatch'}`]] as [string, string][]) : []),
    ['Explanation', `Grad-CAM for ${gradcam.target_name}; ${formatPercent(gradcam.area_above_half)} of the image ≥ 50% of peak influence`],
    ['Preprocessing', `${preprocess.implementation_label} · ${formatMs(preprocess.compute_ms)} on ${preprocess.device.toUpperCase()}`],
    ['Inference', `${formatMs(cls.timing.inference_ms)} on ${cls.device === 'cuda' ? (cls.device_name ?? 'CUDA') : 'CPU'} (${cls.precision.toUpperCase()})`],
    [
      'CPU vs GPU',
      gpu && cpu ? `${formatSpeedup(gpu.speedup_vs_cpu_total)} faster end to end (${formatMs(cpu.total_ms)} → ${formatMs(gpu.total_ms)})` : 'CPU only (no CUDA device)',
    ],
    ['Model', `${cls.model.name} v${cls.model.version}`],
    ['Completed', formatDateTime(state.completedAt)],
  ]

  return (
    <Card className="overflow-hidden">
      <div className="grid md:grid-cols-[280px_1fr]">
        <div className="border-b border-line bg-canvas p-4 md:border-b-0 md:border-r">
          <Tilt max={7} className="rounded-xl">
            <div className="relative aspect-square overflow-hidden rounded-xl bg-ink">
              <img src={gradcam.images.model_input} alt="Analyzed retina" className="absolute inset-0 size-full object-cover" />
              <img src={gradcam.images.heatmap_rgba} alt="" aria-hidden className="absolute inset-0 size-full object-cover opacity-80" />
              <Burst key={state.completedAt ?? 'done'} count={22} radius={95} />
            </div>
          </Tilt>
          <p className="mt-2.5 text-xs leading-5 text-muted">
            {technical ? 'Model input with the Grad-CAM overlay for' : 'The image with the heatmap for'}{' '}
            <strong className="font-semibold text-ink">{gradcam.target_name}</strong>.
          </p>
        </div>
        <div className="p-5 sm:p-6">
          <CardHeader
            icon={ClipboardCheck}
            title="Analysis summary"
            description={technical ? 'Everything below came from the server responses for this image.' : 'Everything here was measured on the server for this image.'}
          />
          <motion.p
            className="mt-3 inline-flex items-center gap-1.5 rounded-full bg-success-soft px-2.5 py-1 text-xs font-semibold text-success"
            initial={reduce ? false : { scale: 0.6, opacity: 0 }}
            animate={{ scale: 1, opacity: 1 }}
            transition={{ type: 'spring', stiffness: 420, damping: 16, delay: 0.2 }}
          >
            <DrawCheck className="size-3.5" delay={0.45} /> Every stage completed on the server
          </motion.p>
          <Stagger as="dl" className="mt-3 divide-y divide-line" stagger={0.06}>
            {rows.map(([k, v]) => (
              <StaggerItem key={k} className="grid gap-1 py-2.5 sm:grid-cols-[140px_1fr]">
                <dt className="text-[13px] font-semibold text-muted">{k}</dt>
                <dd className="text-[13px] leading-5 text-ink">{v}</dd>
              </StaggerItem>
            ))}
          </Stagger>
          <div className="mt-4 flex flex-wrap gap-2">
            <Button icon={Download} onClick={download}>
              {technical ? 'Download report (JSON)' : 'Download the report'}
            </Button>
            <Button variant="secondary" icon={ImageUp} onClick={onAnalyzeAnother}>
              Analyze another image
            </Button>
          </div>
          <Disclaimer compact className="mt-4" />
        </div>
      </div>
    </Card>
  )
}

import { Cpu, Info, LoaderCircle, Microchip, Play, RotateCcw } from 'lucide-react'
import type { DeviceKind } from '../../api/types'
import { useAnalysis } from '../../hooks/useAnalysis'
import { useDetails } from '../../hooks/useDetails'
import { useSystemStatus } from '../../hooks/useSystemStatus'
import { STAGES } from '../../lib/pipeline'
import { Magnetic } from '../motion/Magnetic'
import { Button } from '../ui/Button'
import { Card } from '../ui/Card'
import { Segmented } from '../ui/Segmented'
import { Term } from '../ui/Term'

export function RunPanel() {
  const analysis = useAnalysis()
  const { status } = useSystemStatus()
  const { technical } = useDetails()
  const cuda = status?.hardware.cuda
  const modelReady = status?.model.state === 'ready'
  const validated = analysis.stages.validation.status === 'completed'
  const activeStage = STAGES.find((s) => analysis.stages[s.id].status === 'in_progress')
  const finished = analysis.stages.results.status === 'completed'

  let blocker: string | null = null
  if (!status) blocker = 'Connecting to the API…'
  else if (!modelReady) blocker = `Model not ready: ${status.model.detail}`
  else if (!analysis.file) blocker = 'Choose an image to begin.'
  else if (analysis.stages.validation.status === 'in_progress') blocker = 'Waiting for server validation…'
  else if (!validated) blocker = 'The image must pass validation first.'

  return (
    <Card className="p-4 sm:p-5">
      {!technical ? (
        <>
          <h3 className="text-sm font-bold text-ink">Ready when you are</h3>
          <p className="mt-1 text-xs leading-5 text-muted">
            The AI runs on the {analysis.device === 'cuda' ? 'graphics card' : 'CPU'}. Step 5 then times the same image on the CPU and on the
            graphics card.
          </p>
        </>
      ) : (
      <>
      <h3 className="text-sm font-bold text-ink">Execution device</h3>
      <p className="mt-1 text-xs leading-5 text-muted">
        Preprocessing, classification and <Term term="Grad-CAM" /> run on the device you pick. The CPU/GPU comparison step always
        measures every available device.
      </p>
      <Segmented<DeviceKind>
        className="mt-3 w-full [&>button]:flex-1 [&>button]:justify-center"
        label="Execution device"
        value={analysis.device}
        onChange={analysis.setDevice}
        options={[
          {
            value: 'cuda',
            label: (
              <>
                <Microchip className="size-4" aria-hidden /> CUDA GPU
              </>
            ),
            disabled: !cuda?.available || analysis.running || analysis.gradcamPending !== null,
            title: cuda?.available ? cuda.name : cuda?.reason,
          },
          {
            value: 'cpu',
            label: (
              <>
                <Cpu className="size-4" aria-hidden /> CPU
              </>
            ),
            disabled: analysis.running || analysis.gradcamPending !== null,
          },
        ]}
      />
      <p className="mt-2 truncate text-xs text-muted" title={analysis.device === 'cuda' && cuda?.available ? cuda.name : status?.hardware.cpu.name}>
        {!status
          ? 'Waiting for the API to report its hardware…'
          : analysis.device === 'cuda'
            ? cuda?.available
              ? `${cuda.name} · strict FP32`
              : `Unavailable: ${cuda?.reason ?? 'no CUDA device'}`
            : `${status.hardware.cpu.name} · FP32`}
      </p>
      </>
      )}

      <Magnetic className="mt-4 flex w-full" strength={0.12} limit={5}>
        <Button
          size="lg"
          className="w-full"
          icon={finished ? RotateCcw : Play}
          loading={analysis.running}
          disabled={Boolean(blocker) || analysis.running}
          onClick={analysis.runAnalysis}
        >
          {analysis.running ? `${activeStage?.title ?? 'Working'}…` : finished ? 'Run analysis again' : 'Run analysis'}
        </Button>
      </Magnetic>
      {blocker && !analysis.running && (
        <p className="mt-2 flex items-start gap-1.5 text-xs leading-5 text-muted">
          <Info className="mt-0.5 size-3.5 shrink-0" aria-hidden /> {blocker}
        </p>
      )}
      {status?.active_benchmark && (
        <p className="mt-2 flex items-start gap-1.5 rounded-lg bg-lavender px-2.5 py-2 text-xs leading-5 text-brand-deep">
          <LoaderCircle className="mt-0.5 size-3.5 shrink-0 animate-spin" aria-hidden />
          {technical
            ? 'A GPU benchmark is running. Requests share one compute queue, so your analysis will wait until the current measurement step finishes.'
            : 'A speed test is running on the server. Your analysis will start as soon as its current step finishes.'}
        </p>
      )}
    </Card>
  )
}

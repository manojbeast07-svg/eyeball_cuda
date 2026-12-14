import { RotateCcw } from 'lucide-react'
import { DeviceComparison } from '../components/analysis/DeviceComparison'
import { SimpleDeviceComparison } from '../components/simple/SimpleDeviceComparison'
import { Technical, useDetails } from '../hooks/useDetails'
import { TechnicalHint } from '../components/ui/DetailsSwitch'
import { GradCAMViewer } from '../components/analysis/GradCAMViewer'
import { ImagePreview } from '../components/analysis/ImagePreview'
import { ImageUploadDropzone } from '../components/analysis/ImageUploadDropzone'
import { PredictionSummary } from '../components/analysis/PredictionSummary'
import { PreprocessingComparison } from '../components/analysis/PreprocessingComparison'
import { ResultsSummary } from '../components/analysis/ResultsSummary'
import { RunPanel } from '../components/analysis/RunPanel'
import { StagePlaceholder } from '../components/analysis/StagePlaceholder'
import { PageHeader, SectionHeading } from '../components/layout/PageHeader'
import { WorkflowPipeline } from '../components/WorkflowPipeline'
import { Button } from '../components/ui/Button'
import { Card } from '../components/ui/Card'
import { ErrorState } from '../components/ui/States'
import { Term } from '../components/ui/Term'
import { useAnalysis } from '../hooks/useAnalysis'
import { useSystemStatus } from '../hooks/useSystemStatus'

export function AnalyzePage() {
  const a = useAnalysis()
  const { technical } = useDetails()

  const { status, error: statusError, refresh } = useSystemStatus()
  const dims = a.upload ? { width: a.upload.width, height: a.upload.height } : a.localSize

  const analyzeAnother = () => {
    a.reset()
    document.getElementById('upload')?.scrollIntoView({ block: 'start' })
  }

  return (
    <div>
      <PageHeader
        eyebrow="Image analysis studio"
        title={technical ? 'Analyze a retinal image' : 'Analyze an eye image'}
        description={
          technical
            ? 'Upload a fundus image and follow it through validation, preprocessing, classification, Grad-CAM and a CPU/GPU timing run. Every stage below is a real request to the backend; nothing is pre-recorded.'
            : 'Upload an image of the back of the eye. The AI grades it, shows where it looked, and times itself on the CPU and on the graphics card.'
        }
        actions={
          a.file ? (
            <Button variant="secondary" icon={RotateCcw} onClick={analyzeAnother} disabled={a.running}>
              Start over
            </Button>
          ) : undefined
        }
      />

      {statusError && !status && (
        <ErrorState className="mb-6" title="The analysis API is unreachable" message={statusError} onRetry={() => void refresh()} />
      )}

      <div className="z-20 mb-10 md:sticky md:top-3">
        <Card className="bg-white/95 p-2.5 backdrop-blur sm:px-3 sm:py-2.5">
          <WorkflowPipeline variant="compact" stages={a.stages} linkFor={(s) => `#${s.anchor}`} onRetry={a.retryStage} retryDisabled={a.running} />
        </Card>
      </div>

      <div className="below-sticky-tracker space-y-16">
        <section aria-labelledby="upload">
          <h2 id="upload" className="eyebrow mb-4">
            Step 1 · Upload an image
          </h2>
          <div className="grid gap-6 lg:grid-cols-[minmax(0,1.35fr)_minmax(0,1fr)]">
            <div className="space-y-4">
              {a.file ? (
                <ImagePreview
                  state={a}
                  onReplace={(file) => a.selectFile(file)}
                  onRemove={a.reset}
                  onRetryValidation={() => a.retryStage('validation')}
                />
              ) : (
                <ImageUploadDropzone onFile={(file) => a.selectFile(file)} disabled={a.running} />
              )}
              {a.stages.image.status === 'failed' && <ErrorState compact message={a.stages.image.error} />}
            </div>
            <div className="space-y-4">
              <RunPanel />
            </div>
          </div>
        </section>

        <section aria-labelledby="preprocessing">
          <SectionHeading
            id="preprocessing"
            step={technical ? 'Step 2 · Preprocessing' : 'Step 2 · Preparing the image'}
            title={technical ? 'Prepare the image for the network' : 'Get the image ready for the AI'}
            description={
              !technical ? (
                'The eye area is cut out and resized, so the AI always sees the same kind of picture.'
              ) : (
              <>
                Original image → field-of-view crop → resize → <Term term="normalization">normalize</Term> → tensor. On the GPU this runs as a custom
                CUDA kernel.
              </>
              )
            }
          />
          {a.stages.preprocessing.status === 'failed' ? (
            <StagePlaceholder stage="preprocessing" state={a.stages.preprocessing} waitingText="" onRetry={() => a.retryStage('preprocessing')} />
          ) : (
            <PreprocessingComparison pre={a.preprocess} previewUrl={a.previewUrl} originalSize={dims} status={a.stages.preprocessing.status} />
          )}
        </section>

        <section aria-labelledby="prediction">
          <SectionHeading
            id="prediction"
            step="Step 3 · AI classification"
            title={technical ? 'What grade does the model predict?' : 'What grade does the AI give?'}
            description={
              technical
                ? 'EfficientNet-B0 outputs a probability for each of the five diabetic-retinopathy grades.'
                : 'The AI rates the eye from 0 (healthy) to 4 (most severe) and says how sure it is.'
            }
          />
          {a.classification ? (
            <PredictionSummary result={a.classification} sample={a.sample} />
          ) : (
            <StagePlaceholder
              stage="classification"
              state={a.stages.classification}
              waitingText="The predicted grade, its confidence and the probabilities for all five grades will appear here after preprocessing."
              runningText="Running the network on the preprocessed tensor…"
              onRetry={() => a.retryStage('classification')}
            />
          )}
        </section>

        <section aria-labelledby="explanation">
          <SectionHeading
            id="explanation"
            step="Step 4 · Explanation"
            title={technical ? 'Which regions influenced the decision?' : 'Where did the AI look?'}
            description={
              technical
                ? "Grad-CAM uses the model's own gradients. Switch the target grade to see what pushed the score for any class."
                : 'A heatmap shows which parts of the image mattered most for the answer.'
            }
          />
          {a.gradcam ? (
            <GradCAMViewer
              gradcam={a.gradcam}
              classification={a.classification}
              pending={a.gradcamPending}
              error={a.gradcamError}
              onTarget={a.explainClass}
              disabled={a.running}
            />
          ) : (
            <StagePlaceholder
              stage="gradcam"
              state={a.stages.gradcam}
              waitingText="The original image, the Grad-CAM heatmap and their overlay will appear here side by side, with zoom, opacity and a comparison slider."
              runningText="Back-propagating the predicted grade's score to the last convolutional layer…"
              onRetry={() => a.retryStage('gradcam')}
            />
          )}
        </section>

        <section aria-labelledby="performance">
          <SectionHeading
            id="performance"
            step="Step 5 · CPU vs GPU"
            title={technical ? 'How long did this image take on each device?' : 'How long did it take?'}
            description={
              technical
                ? 'The server repeats the full per-image path on every available device — the CPU, and the CUDA GPU when present — and reports medians.'
                : 'The same image, timed on the CPU, on a graphics card with basic settings and on the same card with every speed-up on.'
            }
          />
          {a.comparison ? (
            <div className="space-y-4">
              <SimpleDeviceComparison data={a.comparison} />
              <Technical>
                <DeviceComparison data={a.comparison} />
              </Technical>
            </div>
          ) : (
            <StagePlaceholder
              stage="performance"
              state={a.stages.performance}
              waitingText={
                technical
                  ? 'A side-by-side timing of transfer, preprocessing and inference on CPU FP32, CUDA FP32 and CUDA FP16 will appear here.'
                  : 'The time this image takes on the CPU, a basic GPU and an enhanced GPU will appear here.'
              }
              runningText="Timing the image repeatedly on the CPU and the GPU (takes a few seconds)…"
              onRetry={() => a.retryStage('performance')}
            />
          )}
        </section>

        <section aria-labelledby="results">
          <SectionHeading
            id="results"
            step="Step 6 · Results"
            title="Summary"
            description={technical ? 'Prediction, explanation and measured performance in one place.' : 'The answer, the heatmap and the timing in one place.'}
          />
          {a.stages.results.status === 'completed' ? (
            <ResultsSummary state={a} onAnalyzeAnother={analyzeAnother} />
          ) : (
            <StagePlaceholder
              stage="results"
              state={a.stages.results}
              waitingText="Once every stage has completed, a downloadable summary of this analysis appears here."
            />
          )}
        </section>
        <TechnicalHint>
          The technical view adds the exact numbers the AI receives, step-by-step timings, the heatmap for any grade and where every millisecond
          goes.
        </TechnicalHint>
      </div>
    </div>
  )
}

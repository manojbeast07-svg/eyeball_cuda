import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { ApiError, api, errorMessage, isAbort } from '../api/client'
import type {
  ClassificationResponse,
  DeviceComparisonResponse,
  DeviceKind,
  GradCamResponse,
  PreprocessResponse,
  Sample,
  UploadResponse,
  ValidationCheck,
} from '../api/types'
import { formatMs } from '../lib/format'
import { STAGES, type StageId, type StageStatus } from '../lib/pipeline'
import { useAnnounce } from './useAnnouncer'
import { useSystemStatus } from './useSystemStatus'

export interface StageState {
  status: StageStatus
  error: string | null
  errorCode: string | null
  ms: number | null
}

export type Stages = Record<StageId, StageState>

export interface AnalysisState {
  file: File | null
  previewUrl: string | null
  sample: Sample | null
  localSize: { width: number; height: number } | null
  upload: UploadResponse | null
  uploadProgress: number | null
  checks: ValidationCheck[] | null
  device: DeviceKind
  preprocess: PreprocessResponse | null
  classification: ClassificationResponse | null
  gradcam: GradCamResponse | null
  gradcamPending: number | null
  gradcamError: string | null
  comparison: DeviceComparisonResponse | null
  stages: Stages
  running: boolean
  completedAt: string | null
}

interface AnalysisActions {
  selectFile: (file: File, sample?: Sample | null) => void
  selectSample: (sample: Sample) => Promise<void>
  runAnalysis: () => void
  retryStage: (stage: StageId) => void
  setDevice: (device: DeviceKind) => void
  explainClass: (target: number) => void
  reset: () => void
}

type AnalysisContextValue = AnalysisState & AnalysisActions

const RUN_ORDER: StageId[] = ['preprocessing', 'classification', 'gradcam', 'performance', 'results']
const ACCEPTED_TYPES = ['image/jpeg', 'image/png']
const MAX_BYTES = 20 * 1024 * 1024

function freshStages(): Stages {
  return Object.fromEntries(
    STAGES.map((s) => [s.id, { status: 'waiting', error: null, errorCode: null, ms: null }]),
  ) as Stages
}

function emptyState(device: DeviceKind): AnalysisState {
  return {
    file: null,
    previewUrl: null,
    sample: null,
    localSize: null,
    upload: null,
    uploadProgress: null,
    checks: null,
    device,
    preprocess: null,
    classification: null,
    gradcam: null,
    gradcamPending: null,
    gradcamError: null,
    comparison: null,
    stages: freshStages(),
    running: false,
    completedAt: null,
  }
}

const STAGE_TITLE = Object.fromEntries(STAGES.map((s) => [s.id, s.title])) as Record<StageId, string>

const AnalysisContext = createContext<AnalysisContextValue | null>(null)

export function AnalysisProvider({ children }: { children: ReactNode }) {
  const announce = useAnnounce()
  const { status } = useSystemStatus()
  const cudaAvailable = status?.hardware.cuda.available ?? false
  const [state, setState] = useState<AnalysisState>(() => emptyState('cuda'))
  const stateRef = useRef(state)
  stateRef.current = state
  const session = useRef(0)
  const controller = useRef<AbortController | null>(null)
  const deviceTouched = useRef(false)

  // Default to CUDA when the server has a GPU, otherwise CPU — until the user chooses.
  useEffect(() => {
    if (!status || deviceTouched.current) return
    const preferred: DeviceKind = cudaAvailable ? 'cuda' : 'cpu'
    setState((s) => (s.device === preferred || s.running || s.preprocess ? s : { ...s, device: preferred }))
  }, [status, cudaAvailable])

  const patchStage = useCallback((id: StageId, patch: Partial<StageState>) => {
    setState((s) => ({ ...s, stages: { ...s.stages, [id]: { ...s.stages[id], ...patch } } }))
  }, [])

  const upload = useCallback(
    async (file: File, mySession: number, signal: AbortSignal): Promise<UploadResponse | null> => {
      patchStage('validation', { status: 'in_progress', error: null, errorCode: null, ms: null })
      setState((s) => ({ ...s, uploadProgress: 0, checks: null }))
      const started = performance.now()
      try {
        const response = await api.uploadImage(
          file,
          file.name,
          (fraction) => {
            if (session.current === mySession) setState((s) => ({ ...s, uploadProgress: fraction }))
          },
          signal,
        )
        if (session.current !== mySession) return null
        setState((s) => ({
          ...s,
          upload: response,
          checks: response.checks,
          uploadProgress: 1,
          stages: {
            ...s.stages,
            validation: { status: 'completed', error: null, errorCode: null, ms: performance.now() - started },
          },
        }))
        const warnings = response.checks.filter((c) => c.status === 'warning').length
        announce(
          `Image validated: ${response.width} by ${response.height} pixels${warnings ? `, ${warnings} warning${warnings > 1 ? 's' : ''}` : ''}.`,
        )
        return response
      } catch (err) {
        if (isAbort(err) || session.current !== mySession) return null
        const checks = err instanceof ApiError ? err.checks : null
        const code = err instanceof ApiError ? err.code : 'unknown'
        setState((s) => ({
          ...s,
          upload: null,
          checks,
          uploadProgress: null,
          stages: {
            ...s.stages,
            validation: { status: 'failed', error: errorMessage(err), errorCode: code, ms: null },
          },
        }))
        announce(`Image validation failed: ${errorMessage(err)}`)
        return null
      }
    },
    [announce, patchStage],
  )

  const selectFile = useCallback(
    (file: File, sample: Sample | null = null) => {
      controller.current?.abort()
      const ctrl = new AbortController()
      controller.current = ctrl
      const mySession = ++session.current
      const previous = stateRef.current
      if (previous.previewUrl) URL.revokeObjectURL(previous.previewUrl)
      if (previous.upload) void api.deleteImage(previous.upload.image_id).catch(() => undefined)

      const previewUrl = URL.createObjectURL(file)
      const base = emptyState(previous.device)
      base.stages.image = { status: 'completed', error: null, errorCode: null, ms: null }
      setState({ ...base, file, previewUrl, sample })

      const probe = new Image()
      probe.onload = () => {
        if (session.current === mySession)
          setState((s) => ({ ...s, localSize: { width: probe.naturalWidth, height: probe.naturalHeight } }))
      }
      probe.src = previewUrl

      const ext = file.name.split('.').pop()?.toLowerCase() ?? ''
      const typeOk = ACCEPTED_TYPES.includes(file.type) || ['jpg', 'jpeg', 'png'].includes(ext)
      if (!typeOk || file.size > MAX_BYTES) {
        const message = !typeOk
          ? `“${file.name}” is not a JPEG or PNG image.`
          : `The file is ${(file.size / 2 ** 20).toFixed(1)} MB; the limit is 20 MB.`
        patchStage('validation', { status: 'failed', error: message, errorCode: 'client_validation', ms: null })
        announce(`Image rejected: ${message}`)
        return
      }
      announce(`Selected ${file.name}. Uploading for validation.`)
      void upload(file, mySession, ctrl.signal)
    },
    [announce, patchStage, upload],
  )

  const selectSample = useCallback(
    async (sample: Sample) => {
      const mySession = ++session.current
      controller.current?.abort()
      patchStage('image', { status: 'in_progress', error: null, errorCode: null })
      try {
        const res = await fetch(sample.url)
        if (!res.ok) throw new Error(`Could not load the sample image (HTTP ${res.status}).`)
        const blob = await res.blob()
        if (session.current !== mySession) return
        selectFile(new File([blob], sample.file, { type: 'image/jpeg' }), sample)
      } catch (err) {
        if (session.current !== mySession) return
        patchStage('image', { status: 'failed', error: errorMessage(err), errorCode: 'sample_fetch' })
        announce(`Could not load the sample: ${errorMessage(err)}`)
      }
    },
    [announce, patchStage, selectFile],
  )

  const runFrom = useCallback(
    async (start: StageId) => {
      const current = stateRef.current
      if (current.running || !current.file) return
      const mySession = session.current
      const ctrl = new AbortController()
      controller.current = ctrl
      const device = current.device
      const startIndex = RUN_ORDER.indexOf(start)
      const todo = RUN_ORDER.slice(startIndex)

      setState((s) => {
        const stages = { ...s.stages }
        for (const id of todo) stages[id] = { status: 'waiting', error: null, errorCode: null, ms: null }
        return {
          ...s,
          running: true,
          completedAt: null,
          stages,
          ...(startIndex <= 0 ? { preprocess: null } : {}),
          ...(startIndex <= 1 ? { classification: null } : {}),
          ...(startIndex <= 2 ? { gradcam: null, gradcamError: null } : {}),
          ...(startIndex <= 3 ? { comparison: null } : {}),
        }
      })

      let imageId = current.upload?.image_id
      if (!imageId) {
        const uploaded = await upload(current.file, mySession, ctrl.signal)
        if (!uploaded) {
          setState((s) => ({ ...s, running: false }))
          return
        }
        imageId = uploaded.image_id
      }

      for (const stage of todo) {
        if (session.current !== mySession) return
        patchStage(stage, { status: 'in_progress', error: null, errorCode: null })
        announce(`${STAGE_TITLE[stage]} in progress.`)
        const started = performance.now()
        try {
          let summary = ''
          if (stage === 'preprocessing') {
            const res = await api.preprocess(imageId, device, ctrl.signal)
            if (session.current !== mySession) return
            setState((s) => ({ ...s, preprocess: res }))
            summary = `tensor ${res.tensor.shape.join(' × ')} ready`
          } else if (stage === 'classification') {
            const res = await api.classify(imageId, device, 'fp32', ctrl.signal)
            if (session.current !== mySession) return
            setState((s) => ({ ...s, classification: res }))
            summary = `${res.predicted_name}, ${(res.confidence * 100).toFixed(1)}% confidence`
          } else if (stage === 'gradcam') {
            const res = await api.gradcam(imageId, device, null, ctrl.signal)
            if (session.current !== mySession) return
            setState((s) => ({ ...s, gradcam: res, gradcamError: null }))
            summary = `heatmap for ${res.target_name}`
          } else if (stage === 'performance') {
            const res = await api.compareDevices(imageId, ctrl.signal)
            if (session.current !== mySession) return
            setState((s) => ({ ...s, comparison: res }))
            const gpu = res.results.find((r) => r.id === 'cuda_fp32')
            summary = gpu ? `CUDA ${gpu.speedup_vs_cpu_total}× faster end to end` : 'CPU measured; CUDA not available'
          } else {
            setState((s) => ({ ...s, completedAt: new Date().toISOString() }))
            summary = 'summary ready'
          }
          // The results stage is assembled in the browser, so it has no server round-trip time.
          const ms = stage === 'results' ? null : performance.now() - started
          patchStage(stage, { status: 'completed', ms })
          announce(`${STAGE_TITLE[stage]} completed${ms === null ? '' : ` in ${formatMs(ms)}`}: ${summary}.`)
        } catch (err) {
          if (isAbort(err) || session.current !== mySession) return
          const code = err instanceof ApiError ? err.code : 'unknown'
          patchStage(stage, { status: 'failed', error: errorMessage(err), errorCode: code, ms: null })
          announce(`${STAGE_TITLE[stage]} failed: ${errorMessage(err)}`)
          if (code === 'image_not_found') setState((s) => ({ ...s, upload: null }))
          break
        }
      }
      if (session.current === mySession) setState((s) => ({ ...s, running: false }))
    },
    [announce, patchStage, upload],
  )

  const runAnalysis = useCallback(() => {
    const s = stateRef.current
    if (s.running || s.stages.validation.status !== 'completed') return
    void runFrom('preprocessing')
  }, [runFrom])

  const retryStage = useCallback(
    (stage: StageId) => {
      const s = stateRef.current
      if (s.running || !s.file) return
      if (stage === 'validation' || stage === 'image') {
        if (s.sample) void selectSample(s.sample)
        else selectFile(s.file, null)
        return
      }
      void runFrom(stage)
    },
    [runFrom, selectFile, selectSample],
  )

  const setDevice = useCallback(
    (device: DeviceKind) => {
      deviceTouched.current = true
      setState((s) => {
        if (s.running || s.device === device || s.gradcamPending !== null) return s
        const hadResults = s.preprocess || s.classification
        if (!hadResults) return { ...s, device }
        const stages = { ...s.stages }
        for (const id of RUN_ORDER) stages[id] = { status: 'waiting', error: null, errorCode: null, ms: null }
        return {
          ...s,
          device,
          stages,
          preprocess: null,
          classification: null,
          gradcam: null,
          comparison: null,
          completedAt: null,
        }
      })
      announce(`Execution device set to ${device === 'cuda' ? 'CUDA GPU' : 'CPU'}.`)
    },
    [announce],
  )

  const explainClass = useCallback(
    (target: number) => {
      const s = stateRef.current
      if (!s.upload || s.gradcamPending !== null || s.running) return
      const mySession = session.current
      setState((prev) => ({ ...prev, gradcamPending: target, gradcamError: null }))
      api
        .gradcam(s.upload.image_id, s.device, target)
        .then((res) => {
          if (session.current !== mySession) return
          setState((prev) => ({ ...prev, gradcam: res, gradcamPending: null }))
          announce(`Grad-CAM updated for ${res.target_name}.`)
        })
        .catch((err: unknown) => {
          if (session.current !== mySession) return
          setState((prev) => ({ ...prev, gradcamPending: null, gradcamError: errorMessage(err) }))
          announce(`Grad-CAM failed: ${errorMessage(err)}`)
        })
    },
    [announce],
  )

  const reset = useCallback(() => {
    controller.current?.abort()
    session.current += 1
    const s = stateRef.current
    if (s.previewUrl) URL.revokeObjectURL(s.previewUrl)
    if (s.upload) void api.deleteImage(s.upload.image_id).catch(() => undefined)
    setState(emptyState(s.device))
    announce('Analysis cleared.')
  }, [announce])

  const value = useMemo<AnalysisContextValue>(
    () => ({ ...state, selectFile, selectSample, runAnalysis, retryStage, setDevice, explainClass, reset }),
    [state, selectFile, selectSample, runAnalysis, retryStage, setDevice, explainClass, reset],
  )
  return <AnalysisContext.Provider value={value}>{children}</AnalysisContext.Provider>
}

export function useAnalysis(): AnalysisContextValue {
  const ctx = useContext(AnalysisContext)
  if (!ctx) throw new Error('useAnalysis must be used inside AnalysisProvider')
  return ctx
}

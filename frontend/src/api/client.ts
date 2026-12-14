import type {
  ApiErrorBody,
  BenchmarkOptions,
  BenchmarkRequest,
  BenchmarkRun,
  BenchmarkRunSummary,
  ClassificationResponse,
  DeviceComparisonResponse,
  DeviceRequest,
  EvaluationReport,
  GradCamResponse,
  HealthResponse,
  KernelSourceFile,
  Precision,
  PreprocessResponse,
  SamplesResponse,
  LibraryResponse,
  Showcase,
  SystemStatus,
  UploadResponse,
  ValidationCheck,
} from './types'

const BASE = '/api'

export class ApiError extends Error {
  readonly status: number
  readonly code: string
  readonly detail: unknown

  constructor(status: number, code: string, message: string, detail?: unknown) {
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.code = code
    this.detail = detail
  }

  /** Validation checks attached to a rejected upload, when present. */
  get checks(): ValidationCheck[] | null {
    const d = this.detail as { checks?: ValidationCheck[] } | undefined
    return d && Array.isArray(d.checks) ? d.checks : null
  }
}

const NETWORK_MESSAGE =
  'Cannot reach the RetinaVisionAI API. Make sure the backend is running (uvicorn on port 8000).'

async function parseError(res: Response): Promise<ApiError> {
  try {
    const body = (await res.json()) as Partial<ApiErrorBody>
    if (body.error) return new ApiError(res.status, body.error.code, body.error.message, body.error.detail)
  } catch {
    /* not a RetinaVisionAI error body */
  }
  // A non-JSON 5xx usually means a proxy could not reach the backend at all.
  if (res.status >= 500)
    return new ApiError(res.status, 'server_unreachable', `${NETWORK_MESSAGE} (HTTP ${res.status} from the proxy or server.)`)
  return new ApiError(res.status, `http_${res.status}`, res.statusText || 'Request failed')
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response
  try {
    res = await fetch(`${BASE}${path}`, init)
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') throw err
    throw new ApiError(0, 'network_error', NETWORK_MESSAGE)
  }
  if (!res.ok) throw await parseError(res)
  if (res.status === 204) return undefined as T
  return (await res.json()) as T
}

function postJson<T>(path: string, body: unknown, signal?: AbortSignal): Promise<T> {
  return request<T>(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    signal,
  })
}

/** Uploads with XMLHttpRequest so real upload progress events can be shown. */
function uploadImage(
  file: Blob,
  filename: string,
  onProgress?: (fraction: number) => void,
  signal?: AbortSignal,
): Promise<UploadResponse> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest()
    xhr.open('POST', `${BASE}/images`)
    xhr.responseType = 'json'
    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable && onProgress) onProgress(event.loaded / event.total)
    }
    xhr.onload = () => {
      const body = xhr.response as UploadResponse | ApiErrorBody | null
      if (xhr.status >= 200 && xhr.status < 300 && body) {
        resolve(body as UploadResponse)
      } else if (body && 'error' in body) {
        reject(new ApiError(xhr.status, body.error.code, body.error.message, body.error.detail))
      } else {
        reject(new ApiError(xhr.status, `http_${xhr.status}`, xhr.statusText || 'Upload failed'))
      }
    }
    xhr.onerror = () => reject(new ApiError(0, 'network_error', NETWORK_MESSAGE))
    xhr.onabort = () => reject(new DOMException('Upload aborted', 'AbortError'))
    if (signal) {
      if (signal.aborted) {
        reject(new DOMException('Upload aborted', 'AbortError'))
        return
      }
      signal.addEventListener('abort', () => xhr.abort(), { once: true })
    }
    const form = new FormData()
    form.append('file', file, filename)
    xhr.send(form)
  })
}

async function orNull<T>(promise: Promise<T>): Promise<T | null> {
  try {
    return await promise
  } catch (err) {
    if (err instanceof ApiError && err.status === 404) return null
    throw err
  }
}

export const api = {
  health: () => request<HealthResponse>('/health'),
  status: (signal?: AbortSignal) => request<SystemStatus>('/status', { signal }),
  samples: () => request<SamplesResponse>('/samples'),
  library: () => request<LibraryResponse>('/library'),
  showcase: () => request<Showcase>('/showcase'),

  uploadImage,
  deleteImage: (id: string) => request<void>(`/images/${id}`, { method: 'DELETE' }),
  preprocess: (id: string, device: DeviceRequest, signal?: AbortSignal) =>
    postJson<PreprocessResponse>(`/images/${id}/preprocess`, { device }, signal),
  classify: (id: string, device: DeviceRequest, precision: Precision = 'fp32', signal?: AbortSignal) =>
    postJson<ClassificationResponse>(`/images/${id}/classify`, { device, precision }, signal),
  gradcam: (id: string, device: DeviceRequest, targetClass: number | null, signal?: AbortSignal) =>
    postJson<GradCamResponse>(`/images/${id}/gradcam`, { device, target_class: targetClass }, signal),
  compareDevices: (id: string, signal?: AbortSignal) =>
    postJson<DeviceComparisonResponse>(`/images/${id}/device-comparison`, {}, signal),

  benchmarkOptions: () => request<BenchmarkOptions>('/benchmarks/options'),
  benchmarkRuns: () => request<{ runs: BenchmarkRunSummary[] }>('/benchmarks/runs'),
  benchmarkRun: (id: string, signal?: AbortSignal) => request<BenchmarkRun>(`/benchmarks/runs/${id}`, { signal }),
  latestBenchmark: () => orNull(request<BenchmarkRun>('/benchmarks/runs/latest')),
  startBenchmark: (body: BenchmarkRequest) => postJson<BenchmarkRun>('/benchmarks/runs', body),
  cancelBenchmark: (id: string) => postJson<BenchmarkRun>(`/benchmarks/runs/${id}/cancel`, {}),

  evaluation: () => orNull(request<EvaluationReport>('/evaluation')),
  kernelSource: () => request<{ files: KernelSourceFile[] }>('/kernel-source'),
}

export function errorMessage(err: unknown): string {
  if (err instanceof ApiError) return err.message
  if (err instanceof Error) return err.message
  return 'Something went wrong.'
}

export function isAbort(err: unknown): boolean {
  return err instanceof DOMException && err.name === 'AbortError'
}

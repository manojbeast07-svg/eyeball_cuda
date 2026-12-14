import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { api, errorMessage } from '../api/client'
import type { BenchmarkOptions, BenchmarkRequest, BenchmarkRun, BenchmarkRunSummary } from '../api/types'
import { isModelConfig } from '../lib/benchmarkAnalysis'
import { CONFIG_SHORT } from '../lib/colors'
import { useAnnounce } from './useAnnouncer'
import { useSystemStatus } from './useSystemStatus'

const TERMINAL = new Set(['completed', 'failed', 'cancelled', 'interrupted'])
export const isLive = (run: BenchmarkRun | null | undefined) => Boolean(run && !TERMINAL.has(run.status))

// The quick speed test (ladder / photo sizes) has its own section; the lab neither shows nor follows those runs.
const SPEED_TEST = new Set(['ladder', 'sizes'])
const isLabRun = (r: BenchmarkRunSummary) => r.configs.some((c) => !SPEED_TEST.has(c))

// Runs started from this browser tab. Kept for as long as the page is loaded (navigating inside the app keeps it;
// a reload starts a new session). Select Best only ever looks at these runs.
let sessionStore: string[] = []

export type LabView = { kind: 'session' } | { kind: 'run'; id: string }

export interface BenchmarkLab {
  options: BenchmarkOptions | null
  optionsError: string | null
  runs: BenchmarkRunSummary[]
  loading: boolean
  /** What the results show: this session's runs, or one run from the history. */
  view: LabView
  viewSession: () => void
  viewRun: (id: string) => void
  /** Runs shown in the results, oldest first. */
  viewRuns: BenchmarkRun[]
  sessionRuns: BenchmarkRun[]
  /** The run executing right now, if it is one this page knows about. */
  live: BenchmarkRun | null
  /** Newest run of the current view (for its terminal status and error). */
  latest: BenchmarkRun | null
  runError: string | null
  start: (request: BenchmarkRequest) => Promise<boolean>
  starting: boolean
  startError: string | null
  cancel: () => Promise<void>
  cancelling: boolean
  /** A benchmark is running on the server (from this page or elsewhere). */
  active: boolean
}

export function useBenchmarkLab(): BenchmarkLab {
  const announce = useAnnounce()
  const { status, refresh } = useSystemStatus()
  const [options, setOptions] = useState<BenchmarkOptions | null>(null)
  const [optionsError, setOptionsError] = useState<string | null>(null)
  const [runs, setRuns] = useState<BenchmarkRunSummary[]>([])
  const [cache, setCache] = useState<Record<string, BenchmarkRun>>({})
  const [session, setSession] = useState<string[]>(sessionStore)
  const [view, setView] = useState<LabView | null>(sessionStore.length ? { kind: 'session' } : null)
  const [pollId, setPollId] = useState<string | null>(null)
  const [runError, setRunError] = useState<string | null>(null)
  const [loading, setLoading] = useState(true)
  const [starting, setStarting] = useState(false)
  const [startError, setStartError] = useState<string | null>(null)
  const [cancelling, setCancelling] = useState(false)
  const submitting = useRef(false)
  const reported = useRef(new Set<string>())

  const kernelState = status?.custom_kernel.state
  const modelState = status?.model.state
  useEffect(() => {
    api
      .benchmarkOptions()
      .then((o) => {
        setOptions(o)
        setOptionsError(null)
      })
      .catch((err: unknown) => setOptionsError(errorMessage(err)))
  }, [kernelState, modelState])

  const loadRuns = useCallback(async () => {
    const { runs: all } = await api.benchmarkRuns()
    const list = all.filter(isLabRun)
    setRuns(list)
    return list
  }, [])

  const fetchRun = useCallback(async (id: string, signal?: AbortSignal) => {
    const run = await api.benchmarkRun(id, signal)
    setCache((c) => ({ ...c, [id]: run }))
    return run
  }, [])

  // Session runs are fetched again when the page is revisited within the tab.
  useEffect(() => {
    sessionStore.forEach((id) => void fetchRun(id).catch(() => undefined))
  }, [fetchRun])

  // First view: a run in progress (followed live), else this session, else the newest completed run with model results.
  useEffect(() => {
    let cancelled = false
    loadRuns()
      .then((list) => {
        if (cancelled) return
        const active = list.find((r) => r.status === 'queued' || r.status === 'running')
        const full = list.find((r) => r.status === 'completed' && r.result_count > 0)
        const latest = list.find((r) => r.status === 'completed' && (r.result_count > 0 || r.has_preprocessing || r.has_pipeline))
        if (active) setPollId(active.id)
        setView((current) => current ?? (active ? { kind: 'run', id: active.id } : full || latest ? { kind: 'run', id: (full ?? latest)!.id } : { kind: 'session' }))
      })
      .catch((err: unknown) => !cancelled && setRunError(errorMessage(err)))
      .finally(() => !cancelled && setLoading(false))
    return () => {
      cancelled = true
    }
  }, [loadRuns])

  // A history run being viewed is fetched once (and followed if it is still running).
  const viewId = view?.kind === 'run' ? view.id : null
  useEffect(() => {
    if (!viewId || cache[viewId]) return
    fetchRun(viewId)
      .then((run) => isLive(run) && setPollId(run.id))
      .catch((err: unknown) => setRunError(errorMessage(err)))
  }, [viewId, cache, fetchRun])

  // Follow the live run until the server reports a terminal status.
  useEffect(() => {
    if (!pollId) return
    let timer: number | undefined
    let cancelled = false
    const controller = new AbortController()
    const tick = async () => {
      try {
        const next = await fetchRun(pollId, controller.signal)
        if (cancelled) return
        setRunError(null)
        for (const s of next.steps) {
          const id = `${next.id}:${s.id}`
          if ((s.status === 'skipped' || s.status === 'failed') && !reported.current.has(id) && s.skip_reason !== 'cancelled') {
            reported.current.add(id)
            const what = isModelConfig(s.config) ? `${CONFIG_SHORT[s.config]} at batch ${s.batch_size}` : s.label
            announce(`${what}: ${s.skip_reason === 'oom' ? 'skipped, out of GPU memory' : s.status}.`)
          }
        }
        if (!TERMINAL.has(next.status)) {
          timer = window.setTimeout(tick, 700)
        } else {
          announce(`Benchmark ${next.status}. ${next.results.length} measurement${next.results.length === 1 ? '' : 's'} available.`)
          setPollId(null)
          void loadRuns()
          void refresh()
        }
      } catch (err) {
        if (cancelled || controller.signal.aborted) return
        // The run keeps going on the server; keep trying, and say that the results shown may be incomplete.
        setRunError(`Lost contact with the server (${errorMessage(err)}). Retrying — results shown so far are partial.`)
        timer = window.setTimeout(tick, 2000)
      }
    }
    void tick()
    return () => {
      cancelled = true
      controller.abort()
      window.clearTimeout(timer)
    }
  }, [pollId, fetchRun, announce, loadRuns, refresh])

  const start = useCallback(
    async (request: BenchmarkRequest) => {
      if (submitting.current) return false // one submission at a time
      submitting.current = true
      setStarting(true)
      setStartError(null)
      try {
        const created = await api.startBenchmark(request)
        sessionStore = [...sessionStore, created.id]
        setSession(sessionStore)
        setCache((c) => ({ ...c, [created.id]: created }))
        setView({ kind: 'session' })
        setPollId(created.id)
        announce('Benchmark started.')
        void loadRuns()
        void refresh()
        return true
      } catch (err) {
        setStartError(errorMessage(err))
        announce(`Benchmark could not start: ${errorMessage(err)}`)
        return false
      } finally {
        submitting.current = false
        setStarting(false)
      }
    },
    [announce, loadRuns, refresh],
  )

  const live = pollId ? (cache[pollId] ?? null) : null

  const cancel = useCallback(async () => {
    if (!live) return
    setCancelling(true)
    try {
      await api.cancelBenchmark(live.id)
      announce('Cancelling: the current timed run finishes first.')
    } catch (err) {
      setRunError(errorMessage(err))
    } finally {
      setCancelling(false)
    }
  }, [live, announce])

  const sessionRuns = useMemo(() => session.map((id) => cache[id]).filter((r): r is BenchmarkRun => Boolean(r)), [session, cache])
  const current = view ?? { kind: 'session' as const }
  const viewRuns = useMemo(
    () => (current.kind === 'session' ? sessionRuns : cache[current.id] ? [cache[current.id]] : []),
    [current, sessionRuns, cache],
  )

  return {
    options,
    optionsError,
    runs,
    loading,
    view: current,
    viewSession: () => setView({ kind: 'session' }),
    viewRun: (id: string) => setView({ kind: 'run', id }),
    viewRuns,
    sessionRuns,
    live: isLive(live) ? live : null,
    latest: viewRuns[viewRuns.length - 1] ?? null,
    runError,
    start,
    starting,
    startError,
    cancel,
    cancelling,
    active: isLive(live) || Boolean(status?.active_benchmark),
  }
}

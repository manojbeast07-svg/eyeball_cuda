import { useCallback, useEffect, useState } from 'react'
import { api, errorMessage } from '../api/client'
import type { BenchmarkRun } from '../api/types'
import { useAnnounce } from './useAnnouncer'
import { useSystemStatus } from './useSystemStatus'

const TERMINAL = new Set(['completed', 'failed', 'cancelled', 'interrupted'])
const isSpeedRun = (run: BenchmarkRun) => run.steps.some((s) => s.config === 'ladder' || s.config === 'sizes')

/** The simple speed test: one speed-up at a time, then three ways across photo sizes (about 2–3 minutes). */
export function useSpeedTest() {
  const announce = useAnnounce()
  const { status, refresh } = useSystemStatus()
  const [latest, setLatest] = useState<BenchmarkRun | null>(null)
  const [live, setLive] = useState<BenchmarkRun | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [starting, setStarting] = useState(false)

  // Newest completed speed test, and a speed test already running (e.g. after a page reload).
  const statusLoaded = Boolean(status)
  const activeId = status?.active_benchmark ?? null
  useEffect(() => {
    if (!statusLoaded) return
    let cancelled = false
    ;(async () => {
      try {
        const { runs } = await api.benchmarkRuns()
        const done = runs.find((r) => r.status === 'completed' && r.has_speed)
        if (done && !cancelled) setLatest(await api.benchmarkRun(done.id))
        if (activeId) {
          const running = await api.benchmarkRun(activeId)
          if (!cancelled && isSpeedRun(running) && !TERMINAL.has(running.status)) setLive(running)
        }
      } catch (err) {
        if (!cancelled) setError(errorMessage(err))
      } finally {
        if (!cancelled) setLoading(false)
      }
    })()
    return () => {
      cancelled = true
    }
  }, [statusLoaded, activeId])

  const liveId = live?.id
  useEffect(() => {
    if (!liveId) return
    let timer: number | undefined
    let cancelled = false
    const tick = async () => {
      try {
        const next = await api.benchmarkRun(liveId)
        if (cancelled) return
        if (!TERMINAL.has(next.status)) {
          setLive(next)
          timer = window.setTimeout(tick, 1000)
          return
        }
        if (next.status === 'completed') {
          setLatest(next)
          announce('Speed test finished.')
        } else {
          setError(next.error ?? `The speed test was ${next.status}.`)
        }
        setLive(null)
        void refresh()
      } catch (err) {
        if (cancelled) return
        setError(errorMessage(err))
        timer = window.setTimeout(tick, 2000)
      }
    }
    timer = window.setTimeout(tick, 1000)
    return () => {
      cancelled = true
      window.clearTimeout(timer)
    }
  }, [liveId, announce, refresh])

  const start = useCallback(async () => {
    setStarting(true)
    setError(null)
    try {
      const created = await api.startBenchmark({ configs: ['ladder', 'sizes'], batch_sizes: [], iterations: 30, warmup: 5 })
      setLive(created)
      announce('Speed test started. It takes about 2 to 3 minutes.')
      void refresh()
    } catch (err) {
      setError(errorMessage(err))
    } finally {
      setStarting(false)
    }
  }, [announce, refresh])

  const blockedReason = !status
    ? 'Connecting to the server…'
    : status.model.state !== 'ready'
      ? 'The AI model is still loading.'
      : !status.hardware.cuda.available
        ? 'No graphics card was found on this server, so there is nothing to compare.'
        : status.active_benchmark && !live
          ? 'Another measurement is running on the server. Try again in a minute.'
          : null

  // While a test runs, its partial results replace the previous ones.
  return { run: live ?? latest, live, loading, error, starting, start, blockedReason }
}

import { createContext, useCallback, useContext, useEffect, useRef, useState, type ReactNode } from 'react'
import { api, errorMessage } from '../api/client'
import type { SystemStatus } from '../api/types'

interface SystemStatusContextValue {
  status: SystemStatus | null
  error: string | null
  loading: boolean
  lastUpdated: number | null
  refresh: () => Promise<void>
}

const SystemStatusContext = createContext<SystemStatusContextValue | null>(null)

function busy(status: SystemStatus | null): boolean {
  if (!status) return true
  return (
    ['loading', 'warming_up', 'not_loaded'].includes(status.model.state) ||
    status.custom_kernel.state === 'building' ||
    status.active_benchmark !== null
  )
}

export function SystemStatusProvider({ children }: { children: ReactNode }) {
  const [status, setStatus] = useState<SystemStatus | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(true)
  const [lastUpdated, setLastUpdated] = useState<number | null>(null)
  const statusRef = useRef<SystemStatus | null>(null)

  const refresh = useCallback(async () => {
    try {
      const next = await api.status()
      statusRef.current = next
      setStatus(next)
      setError(null)
      setLastUpdated(Date.now())
    } catch (err) {
      setError(errorMessage(err))
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    let timer: number | undefined
    let cancelled = false
    const loop = async () => {
      if (cancelled) return
      if (document.visibilityState === 'visible') await refresh()
      if (cancelled) return
      timer = window.setTimeout(loop, busy(statusRef.current) ? 1500 : 5000)
    }
    void loop()
    const onVisible = () => {
      if (document.visibilityState === 'visible') void refresh()
    }
    document.addEventListener('visibilitychange', onVisible)
    return () => {
      cancelled = true
      window.clearTimeout(timer)
      document.removeEventListener('visibilitychange', onVisible)
    }
  }, [refresh])

  return (
    <SystemStatusContext.Provider value={{ status, error, loading, lastUpdated, refresh }}>
      {children}
    </SystemStatusContext.Provider>
  )
}

export function useSystemStatus(): SystemStatusContextValue {
  const ctx = useContext(SystemStatusContext)
  if (!ctx) throw new Error('useSystemStatus must be used inside SystemStatusProvider')
  return ctx
}

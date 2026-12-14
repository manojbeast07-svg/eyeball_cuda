import { createContext, useCallback, useContext, useMemo, useState, type ReactNode } from 'react'

const STORAGE_KEY = 'retinavision.technical'

interface DetailsState {
  /** Off by default: the interface shows a simple CPU vs basic GPU vs enhanced GPU story. */
  technical: boolean
  setTechnical: (on: boolean) => void
}

const DetailsContext = createContext<DetailsState>({ technical: false, setTechnical: () => {} })

function readStored(): boolean {
  try {
    return window.localStorage.getItem(STORAGE_KEY) === '1'
  } catch {
    return false
  }
}

export function DetailsProvider({ children }: { children: ReactNode }) {
  const [technical, setState] = useState(readStored)
  const setTechnical = useCallback((on: boolean) => {
    setState(on)
    try {
      window.localStorage.setItem(STORAGE_KEY, on ? '1' : '0')
    } catch {
      // Storage blocked (private window): the choice still holds for this visit.
    }
  }, [])
  const value = useMemo(() => ({ technical, setTechnical }), [technical, setTechnical])
  return <DetailsContext.Provider value={value}>{children}</DetailsContext.Provider>
}

export function useDetails(): DetailsState {
  return useContext(DetailsContext)
}

/** Renders its children only while "Technical details" is switched on. */
export function Technical({ children }: { children: ReactNode }) {
  return useDetails().technical ? <>{children}</> : null
}

/** Renders its children only in the simple view. */
export function Simple({ children }: { children: ReactNode }) {
  return useDetails().technical ? null : <>{children}</>
}

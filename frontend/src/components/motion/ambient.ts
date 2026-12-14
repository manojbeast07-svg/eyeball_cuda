import { useInView, useReducedMotion } from 'framer-motion'
import { useEffect, useState, type RefObject } from 'react'
import { useSystemStatus } from '../../hooks/useSystemStatus'

function usePageVisible(): boolean {
  const [visible, setVisible] = useState(() => typeof document === 'undefined' || document.visibilityState !== 'hidden')
  useEffect(() => {
    const onChange = () => setVisible(document.visibilityState !== 'hidden')
    document.addEventListener('visibilitychange', onChange)
    return () => document.removeEventListener('visibilitychange', onChange)
  }, [])
  return visible
}

/**
 * Whether decorative, looping motion may run: never with reduced motion or in a hidden tab, and paused while the
 * server is benchmarking, because the browser on this machine would compete with the CPU being measured. Illustrations
 * of a measurement in progress (ScanSweep, Wavefront) are not decorative and do not use this.
 */
export function useAmbientMotion(): boolean {
  const reduce = useReducedMotion()
  const visible = usePageVisible()
  const { status } = useSystemStatus()
  return !reduce && visible && !status?.active_benchmark
}

/** Ambient motion for one element: only while it is on screen. */
export function useAmbientLoop(ref: RefObject<Element | null>): boolean {
  const inView = useInView(ref, { margin: '0px 0px -5% 0px' })
  return useAmbientMotion() && inView
}

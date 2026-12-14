import { AnimatePresence, motion, useReducedMotion } from 'framer-motion'
import { Menu, X } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { Outlet, useLocation } from 'react-router'
import { useAnnounce } from '../../hooks/useAnnouncer'
import { Logo } from './Logo'
import { NAV_ITEMS } from './navItems'
import { DetailsSwitch } from '../ui/DetailsSwitch'
import { NavList, SidebarNavigation, SystemMiniStatus } from './SidebarNavigation'

function RouteAnnouncer() {
  const { pathname } = useLocation()
  const announce = useAnnounce()
  const first = useRef(true)
  useEffect(() => {
    const item = NAV_ITEMS.find((n) => (n.to === '/' ? pathname === '/' : pathname.startsWith(n.to)))
    const label = item?.label ?? 'Page not found'
    document.title = item?.to === '/' ? 'RetinaVisionAI — explainable DR grading & CUDA lab' : `${label} · RetinaVisionAI`
    if (first.current) {
      first.current = false
      return
    }
    announce(`${label} page`)
  }, [pathname, announce])
  return null
}

function ScrollManager() {
  const { pathname, hash } = useLocation()
  useEffect(() => {
    if (hash) {
      const id = decodeURIComponent(hash.slice(1))
      const t = window.setTimeout(() => document.getElementById(id)?.scrollIntoView({ block: 'start' }), 80)
      return () => window.clearTimeout(t)
    }
    window.scrollTo({ top: 0 })
  }, [pathname, hash])
  return null
}

function MobileNav() {
  const [open, setOpen] = useState(false)
  const button = useRef<HTMLButtonElement>(null)
  const panel = useRef<HTMLDivElement>(null)
  const { pathname } = useLocation()

  useEffect(() => setOpen(false), [pathname])
  useEffect(() => {
    if (!open) return
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpen(false)
      if (e.key === 'Tab' && panel.current) {
        const focusable = panel.current.querySelectorAll<HTMLElement>('a, button')
        const first = focusable[0]
        const last = focusable[focusable.length - 1]
        if (e.shiftKey && document.activeElement === first) {
          e.preventDefault()
          last.focus()
        } else if (!e.shiftKey && document.activeElement === last) {
          e.preventDefault()
          first.focus()
        }
      }
    }
    document.addEventListener('keydown', onKey)
    document.body.style.overflow = 'hidden'
    const t = window.setTimeout(() => panel.current?.querySelector<HTMLElement>('a')?.focus(), 50)
    return () => {
      document.removeEventListener('keydown', onKey)
      document.body.style.overflow = ''
      window.clearTimeout(t)
      button.current?.focus()
    }
  }, [open])

  return (
    <>
      <header className="sticky top-0 z-40 flex items-center justify-between border-b border-line bg-white/90 px-4 py-3 backdrop-blur lg:hidden">
        <Logo />
        <button
          ref={button}
          type="button"
          onClick={() => setOpen(true)}
          aria-expanded={open}
          aria-controls="mobile-nav"
          className="grid size-10 place-items-center rounded-xl border border-line bg-white text-ink"
        >
          <Menu className="size-5" aria-hidden />
          <span className="sr-only">Open navigation</span>
        </button>
      </header>
      <AnimatePresence>
        {open && (
          <div className="fixed inset-0 z-50 lg:hidden">
            <motion.div
              className="absolute inset-0 bg-ink/40 backdrop-blur-[2px]"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              onClick={() => setOpen(false)}
            />
            <motion.div
              ref={panel}
              id="mobile-nav"
              role="dialog"
              aria-modal="true"
              aria-label="Navigation"
              className="absolute inset-y-0 left-0 flex w-[min(88vw,320px)] flex-col gap-5 overflow-y-auto bg-white px-4 py-4 shadow-[var(--shadow-float)]"
              initial={{ x: '-100%' }}
              animate={{ x: 0 }}
              exit={{ x: '-100%' }}
              transition={{ type: 'tween', duration: 0.22, ease: 'easeOut' }}
            >
              <div className="flex items-center justify-between">
                <Logo />
                <button
                  type="button"
                  onClick={() => setOpen(false)}
                  className="grid size-9 place-items-center rounded-xl text-muted hover:bg-lavender hover:text-ink"
                >
                  <X className="size-5" aria-hidden />
                  <span className="sr-only">Close navigation</span>
                </button>
              </div>
              <nav aria-label="Main">
                <NavList onNavigate={() => setOpen(false)} />
              </nav>
              <div className="mt-auto space-y-3">
                <DetailsSwitch />
                <SystemMiniStatus />
              </div>
            </motion.div>
          </div>
        )}
      </AnimatePresence>
    </>
  )
}

export function AppShell() {
  const { pathname } = useLocation()
  const reduce = useReducedMotion()
  return (
    <div className="min-h-dvh lg:pl-[272px]">
      <a
        href="#main"
        className="sr-only z-[70] rounded-xl bg-brand px-4 py-2 font-semibold text-white focus:not-sr-only focus:fixed focus:left-4 focus:top-4"
      >
        Skip to content
      </a>
      <aside className="fixed inset-y-0 left-0 z-30 hidden w-[272px] lg:flex">
        <SidebarNavigation />
      </aside>
      <MobileNav />
      <ScrollManager />
      <RouteAnnouncer />
      <main id="main" tabIndex={-1} className="mx-auto w-full max-w-[1280px] overflow-x-clip px-4 py-6 outline-none sm:px-6 lg:px-10 lg:py-10">
        {/* Each page arrives out of a soft blur; the filter is removed afterwards so it never affects fixed or sticky children. */}
        <motion.div
          key={pathname}
          initial={reduce ? { opacity: 0 } : { opacity: 0, y: 16, filter: 'blur(6px)' }}
          animate={reduce ? { opacity: 1 } : { opacity: 1, y: 0, filter: 'blur(0px)', transitionEnd: { filter: 'none' } }}
          transition={{ duration: 0.45, ease: [0.22, 1, 0.36, 1] }}
        >
          <Outlet />
        </motion.div>
      </main>
    </div>
  )
}

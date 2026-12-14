import { MotionConfig } from 'framer-motion'
import { createBrowserRouter, RouterProvider, useRouteError } from 'react-router'
import { AppShell } from './components/layout/AppShell'
import { ErrorState } from './components/ui/States'
import { Spinner } from './components/ui/Spinner'
import { AnalysisProvider } from './hooks/useAnalysis'
import { AnnouncerProvider } from './hooks/useAnnouncer'
import { DetailsProvider } from './hooks/useDetails'
import { SystemStatusProvider } from './hooks/useSystemStatus'
import { OverviewPage } from './pages/OverviewPage'

function Root() {
  return (
    <AnnouncerProvider>
      <SystemStatusProvider>
        <AnalysisProvider>
          <DetailsProvider>
            <AppShell />
          </DetailsProvider>
        </AnalysisProvider>
      </SystemStatusProvider>
    </AnnouncerProvider>
  )
}

function RouteError() {
  const error = useRouteError()
  return (
    <div className="mx-auto max-w-xl p-8">
      <ErrorState
        title="This page failed to load"
        message={error instanceof Error ? error.message : 'Unexpected error'}
        onRetry={() => window.location.reload()}
        retryLabel="Reload"
      />
    </div>
  )
}

const router = createBrowserRouter([
  {
    path: '/',
    element: <Root />,
    errorElement: <RouteError />,
    hydrateFallbackElement: <Spinner />,
    children: [
      { index: true, element: <OverviewPage /> },
      { path: 'analyze', lazy: async () => ({ Component: (await import('./pages/AnalyzePage')).AnalyzePage }) },
      { path: 'gpu-lab', lazy: async () => ({ Component: (await import('./pages/GpuLabPage')).GpuLabPage }) },
      { path: 'about', lazy: async () => ({ Component: (await import('./pages/AboutPage')).AboutPage }) },
      { path: '*', lazy: async () => ({ Component: (await import('./pages/NotFoundPage')).NotFoundPage }) },
    ],
  },
])

export function App() {
  return (
    <MotionConfig reducedMotion="user">
      <RouterProvider router={router} />
    </MotionConfig>
  )
}

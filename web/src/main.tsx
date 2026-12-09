import { StrictMode, lazy, Suspense } from 'react'
import { createRoot } from 'react-dom/client'
import { createBrowserRouter, RouterProvider } from 'react-router-dom'
import './index.css'
import Layout from './components/Layout'
import { Loading } from './components/ui'
const Overview = lazy(() => import('./pages/Overview'))

const Explorer = lazy(() => import('./pages/Explorer'))
const TryData = lazy(() => import('./pages/TryData'))
const Assistant = lazy(() => import('./pages/Assistant'))
const Methods = lazy(() => import('./pages/Methods'))

const wrap = (el: React.ReactNode) => <Suspense fallback={<Loading />}>{el}</Suspense>

const router = createBrowserRouter([
  {
    path: '/',
    element: <Layout />,
    children: [
      { index: true, element: wrap(<Overview />) },
      { path: 'explorer', element: wrap(<Explorer />) },
      { path: 'try', element: wrap(<TryData />) },
      { path: 'assistant', element: wrap(<Assistant />) },
      { path: 'methods', element: wrap(<Methods />) },
      { path: '*', element: <p className="py-16 text-ink">Page not found.</p> },
    ],
  },
])

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <RouterProvider router={router} />
  </StrictMode>,
)

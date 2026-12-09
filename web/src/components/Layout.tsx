import { NavLink, Outlet } from 'react-router-dom'
import { useApi } from '../useApi'

const NAV = [
  { to: '/', label: 'Overview' },
  { to: '/explorer', label: 'Forecast explorer' },
  { to: '/try', label: 'Try your data' },
  { to: '/assistant', label: 'Assistant' },
  { to: '/methods', label: 'Methods' },
]

export default function Layout() {
  const health = useApi<{ git_commit: string }>('/api/health')
  return (
    <div className="min-h-screen font-sans">
      <a href="#main" className="sr-only focus:not-sr-only focus:absolute focus:left-4 focus:top-4 focus:z-10 focus:bg-white focus:px-3 focus:py-2">
        Skip to content
      </a>
      <header className="bg-navy text-white">
        <div className="mx-auto flex max-w-[1280px] flex-wrap items-center gap-x-6 gap-y-2 px-5 py-4 md:px-8">
          <NavLink to="/" className="flex flex-1 basis-64 items-center gap-3 text-white hover:text-white">
            <svg width="28" height="28" viewBox="0 0 28 28" aria-hidden="true">
              <rect x="2" y="14" width="5" height="12" fill="#FFFFFF" />
              <rect x="11" y="8" width="5" height="18" fill="#FFFFFF" />
              <rect x="20" y="2" width="5" height="24" fill="#5B8CFF" />
            </svg>
            <span className="font-serif text-[22px] font-medium">Promo-aware Demand</span>
          </NavLink>
          <nav aria-label="Main" className="-mx-3 flex flex-wrap">
            {NAV.map((n) => (
              <NavLink
                key={n.to}
                to={n.to}
                end={n.to === '/'}
                className={({ isActive }) =>
                  `border-b-2 px-3 py-3 text-sm md:px-4 ${isActive ? 'border-accent-soft font-semibold text-white' : 'border-transparent font-medium text-[#C9D3E0] hover:text-white'}`
                }
              >
                {n.label}
              </NavLink>
            ))}
          </nav>
        </div>
      </header>
      <main id="main" className="mx-auto flex max-w-[1280px] flex-col gap-6 px-5 pt-10 pb-16 md:px-8">
        <Outlet />
      </main>
      <footer className="border-t border-line bg-white">
        <div className="mx-auto flex max-w-[1280px] flex-wrap justify-between gap-3 px-5 py-6 text-[13px] text-muted md:px-8">
          <span>
            Data: Corporación Favorita, via the Kaggle “Store Sales – Time Series Forecasting” competition. Shown here: forecasts, test results and the last 8 weeks of daily sales per series.
          </span>
          <span>
            Built by Shaon Biswas{health.data ? ` · code ${health.data.git_commit.slice(0, 7)}` : ''}
          </span>
        </div>
      </footer>
    </div>
  )
}

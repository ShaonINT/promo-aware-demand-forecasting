import { render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import { afterEach, describe, expect, it, vi } from 'vitest'
import Overview from '../pages/Overview'

const overview = {
  meta: { forecast_start: '2017-08-16', forecast_end: '2017-08-31' },
  kpis: {
    forecast_units: 12_661_572, n_series: 1782, n_stores: 54, n_families: 33, holdout_wape: 0.1285,
    baseline_wape: 0.1971, promo_lift: 0.1479, buffer_pooled: 485_784, buffer_aware: 332_366,
    service_pooled: 0.9066, service_aware: 0.9153,
  },
  daily: { history: [{ ds: '2017-08-15', units: 800000 }], forecast: [{ ds: '2017-08-16', units: 820000 }] },
  lift: [{ family: 'BEVERAGES', lift: 0.16, extra_units: 1, promo_share: 0.5 }],
  evidence: { n_models: 15, dm_p_vs_runner_up: 0.58, pooled_cov_normal: 0.75, pooled_cov_promo: 0.9 },
}
const inventory = { money: { buffer_units_freed: 153_418, capital_released: 306_836, holding_cost_saved_per_year: 76_709 } }

afterEach(() => vi.unstubAllGlobals())

describe('Overview', () => {
  it('shows numbers from the API, including the association caveat and money estimate', async () => {
    vi.stubGlobal('ResizeObserver', class { observe() {} unobserve() {} disconnect() {} })
    vi.stubGlobal('fetch', vi.fn(async (url: string) => ({
      ok: true,
      json: async () => (url.startsWith('/api/inventory') ? inventory : overview),
    })))
    render(<MemoryRouter><Overview /></MemoryRouter>)
    expect(await screen.findByText('12.8% WAPE')).toBeInTheDocument()
    expect(screen.getByText('35% lower than repeating last week')).toBeInTheDocument()
    expect(screen.getByText(/association not a cause/)).toBeInTheDocument()
    expect(screen.getByText('32%')).toBeInTheDocument()
    expect(await screen.findByText('$307k')).toBeInTheDocument()
  })
})

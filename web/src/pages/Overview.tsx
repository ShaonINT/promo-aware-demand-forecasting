import { useState } from 'react'
import { Link } from 'react-router-dom'
import type { Inventory, Overview as OverviewData } from '../api'
import { BandChart, LiftBars } from '../components/charts'
import { Card, ErrorNote, Eyebrow, H1, H2, Kpi, Loading } from '../components/ui'
import { int, money, pct, shortDate, signedPct, units } from '../format'
import { useApi } from '../useApi'

export default function Overview() {
  const { data, error } = useApi<OverviewData>('/api/overview')
  if (error) return <ErrorNote message={`Could not load the results: ${error}`} />
  if (!data) return <Loading />
  const k = data.kpis
  const ev = data.evidence
  const errCut = 1 - k.holdout_wape / k.baseline_wape
  const bufferCut = 1 - k.buffer_aware / k.buffer_pooled
  const chart = [
    ...data.daily.history.slice(-28).map((d) => ({ ds: d.ds, actual: d.units })),
    ...data.daily.forecast.map((d) => ({ ds: d.ds, forecast: d.units })),
  ]
  return (
    <>
      <div className="max-w-[880px]">
        <Eyebrow>Favorita, Ecuador · {k.n_stores} stores · {k.n_families} product families</Eyebrow>
        <H1>Promotions make demand more predictable. Stock should reflect it.</H1>
        <p className="mt-3 text-[17px] leading-relaxed text-ink">
          A 16-day forecast for {int(k.n_series)} store-product series, tested on weeks the model never saw. Ranges that
          know which days are on promotion hold the same service level with {pct(bufferCut, 0)} less buffer stock.
        </p>
      </div>

      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <Kpi label={`Units forecast, ${shortDate(data.meta.forecast_start)} to ${shortDate(data.meta.forecast_end)}`} value={units(k.forecast_units)} note="all stores and families" />
        <Kpi label="Forecast error on unseen weeks" value={`${pct(k.holdout_wape)} WAPE`} note={`${pct(errCut, 0)} lower than repeating last week`} tone="good" />
        <Kpi label="Sales linked to promotions" value={signedPct(k.promo_lift, 1)} note="model-implied, an association not a cause" />
        <Kpi label="Buffer stock released" value={pct(bufferCut, 0)} note={`service ${pct(k.service_aware)} vs ${pct(k.service_pooled)} before`} tone="good" />
      </div>

      <Card>
        <H2 sub="Last four weeks of actual sales, then the forecast. All stores and families combined.">Daily units, all stores</H2>
        <div className="mt-5">
          <BandChart data={chart} label="All-store daily units: history and forecast" />
        </div>
      </Card>

      <div className="grid gap-6 lg:grid-cols-2">
        <Card>
          <H2 sub="Forecast with the planned promotions vs the same days with none, for families with at least 5% of days on promotion.">
            Where promotions move demand
          </H2>
          <div className="mt-4">
            <LiftBars rows={data.lift} />
          </div>
          <p className="mt-3 text-[13px] leading-relaxed text-muted">
            These are what-ifs from the model, learned from history where promotions were not randomised. They show
            association, not proven cause: school supplies, for example, overlaps with back-to-school season.
          </p>
        </Card>
        <MoneyCard bufferPooled={k.buffer_pooled} bufferAware={k.buffer_aware} />
      </div>

      <section className="rounded-lg bg-navy p-7 text-white">
        <div className="grid gap-6 md:grid-cols-4">
          <Fact title="Honest test" text={`Eight walk-forward folds. The model was chosen on folds 1 to 6 by a rule fixed in advance; folds 7 and 8 were opened once, afterwards.`} />
          <Fact title={`${ev.n_models} models compared`} text={`Baselines, statistical, gradient boosting, deep learning and a zero-shot foundation model. The ensemble ties the best single model (p = ${Number(ev.dm_p_vs_runner_up).toFixed(2)}).`} />
          <Fact title="Calibrated ranges" text={`Conformal ranges calibrated separately for promotion and normal days. A single range covered ${pct(Number(ev.pooled_cov_normal), 0)} of normal days and ${pct(Number(ev.pooled_cov_promo), 0)} of promotion days at 80%.`} />
          <Fact title="No leakage" text="Oil prices and store traffic enter only up to each cutoff; automated tests fail if a later value leaks in." />
        </div>
        <Link to="/methods" className="mt-6 inline-block text-sm font-semibold text-[#9FB8FF] hover:text-white">
          Methods, model card and full results →
        </Link>
      </section>
    </>
  )
}

function Fact({ title, text }: { title: string; text: string }) {
  return (
    <div>
      <div className="font-serif text-xl">{title}</div>
      <p className="mt-2 text-sm leading-relaxed text-[#C9D3E0]">{text}</p>
    </div>
  )
}

function MoneyCard({ bufferPooled, bufferAware }: { bufferPooled: number; bufferAware: number }) {
  const [cost, setCost] = useState(2)
  const [rate, setRate] = useState(25)
  const { data } = useApi<Inventory>(`/api/inventory?unit_cost=${cost}&holding_rate=${rate / 100}`)
  const m = data?.money
  return (
    <Card>
      <H2 sub="Average buffer held above the forecast, at the top of the 80% range, on the holdout weeks.">What the better ranges are worth</H2>
      <div className="mt-5 grid grid-cols-2 gap-4">
        <div className="rounded-md bg-page p-4">
          <div className="text-[13px] text-muted">One range for all days</div>
          <div className="num mt-1 font-serif text-3xl">{units(bufferPooled)}</div>
          <div className="text-[13px] text-ink">buffer units</div>
        </div>
        <div className="rounded-md bg-[#EAF0FF] p-4">
          <div className="text-[13px] text-muted">Promotion-aware ranges</div>
          <div className="num mt-1 font-serif text-3xl text-accent">{units(bufferAware)}</div>
          <div className="text-[13px] text-ink">buffer units</div>
        </div>
      </div>
      <fieldset className="mt-5 grid grid-cols-2 gap-4">
        <legend className="mb-2 text-sm font-semibold">Your assumptions</legend>
        <label className="text-sm text-ink">
          Average unit cost ($)
          <input type="number" min={0.1} step={0.1} value={cost} onChange={(e) => setCost(Math.max(0.1, Number(e.target.value) || 0.1))} className="num mt-1 block h-11 w-full rounded border border-[#C9D3E0] px-3 text-navy" />
        </label>
        <label className="text-sm text-ink">
          Holding cost (% of value per year)
          <input type="number" min={1} max={100} step={1} value={rate} onChange={(e) => setRate(Math.min(100, Math.max(1, Number(e.target.value) || 1)))} className="num mt-1 block h-11 w-full rounded border border-[#C9D3E0] px-3 text-navy" />
        </label>
      </fieldset>
      {m && (
        <p className="mt-4 text-[15px] leading-relaxed" aria-live="polite">
          Releasing <strong className="num">{int(m.buffer_units_freed)}</strong> units frees about{' '}
          <strong className="num text-good">{money(m.capital_released)}</strong> of working capital and saves about{' '}
          <strong className="num text-good">{money(m.holding_cost_saved_per_year)}</strong> a year in holding cost.
        </p>
      )}
      <p className="mt-2 text-[13px] text-muted">The data has no prices. Unit counts are measured; money depends on your assumptions.</p>
    </Card>
  )
}

import { useSearchParams } from 'react-router-dom'
import type { Catalog, Series } from '../api'
import { BandChart } from '../components/charts'
import { Card, ErrorNote, Eyebrow, H1, H2, Kpi, Loading } from '../components/ui'
import { dayDate, int, pct, titleCase, units } from '../format'
import { useApi } from '../useApi'

const QUICK = ['GROCERY I', 'BEVERAGES', 'PRODUCE', 'CLEANING', 'DAIRY', 'POULTRY', 'MEATS', 'BREAD/BAKERY']

export default function Explorer() {
  const [params, setParams] = useSearchParams()
  const store = Number(params.get('store') ?? 44)
  const family = params.get('family') ?? 'POULTRY'
  const cat = useApi<Catalog>('/api/catalog')
  const s = useApi<Series>(`/api/series?store=${store}&family=${encodeURIComponent(family)}`)
  const set = (k: string, v: string) => setParams((p) => ({ ...Object.fromEntries(p), [k]: v }), { replace: true })
  const info = cat.data?.stores.find((x) => x.id === store)

  return (
    <>
      <div>
        <Eyebrow>Forecast explorer</Eyebrow>
        <H1>
          Store {store}
          {info ? ` · ${titleCase(info.city)}` : ''} · {titleCase(family)}
        </H1>
      </div>

      <Card className="flex flex-col gap-4">
        <div className="flex flex-wrap items-end gap-4">
          <label className="text-sm font-semibold">
            Store
            <select value={store} onChange={(e) => set('store', e.target.value)} className="mt-1 block h-11 min-w-56 rounded border border-[#C9D3E0] bg-white px-3 font-normal">
              {cat.data?.stores.map((x) => (
                <option key={x.id} value={x.id}>
                  {x.id} · {titleCase(x.city)} (type {x.type})
                </option>
              ))}
            </select>
          </label>
          <label className="text-sm font-semibold">
            Product family
            <select value={family} onChange={(e) => set('family', e.target.value)} className="mt-1 block h-11 min-w-56 rounded border border-[#C9D3E0] bg-white px-3 font-normal">
              {cat.data?.families.map((f) => (
                <option key={f} value={f}>
                  {titleCase(f)}
                </option>
              ))}
            </select>
          </label>
        </div>
        <div role="group" aria-label="Common families" className="flex flex-wrap gap-2">
          {QUICK.map((f) => (
            <button
              key={f}
              type="button"
              aria-pressed={f === family}
              onClick={() => set('family', f)}
              className={`min-h-10 cursor-pointer rounded-full px-4 text-sm ${f === family ? 'bg-navy font-semibold text-white' : 'border border-[#C9D3E0] bg-white hover:border-navy'}`}
            >
              {titleCase(f)}
            </button>
          ))}
        </div>
      </Card>

      {s.error && <ErrorNote message={s.error} />}
      {!s.data && !s.error && <Loading />}
      {s.data && <SeriesView s={s.data} />}
    </>
  )
}

function SeriesView({ s }: { s: Series }) {
  const chart = [
    ...s.history.slice(-28).map((h) => ({ ds: h.ds, actual: h.y, promo: h.onpromotion > 0 })),
    ...s.forecast.map((f) => ({
      ds: f.ds,
      forecast: f.yhat,
      band80: [f.lo80, f.hi80] as [number, number],
      band95: [f.lo95, f.hi95] as [number, number],
      promo: f.onpromotion > 0,
    })),
  ]
  const change = s.summary.forecast_units / Math.max(s.summary.previous_16_units, 1) - 1
  const cov = s.coverage['0.80']
  return (
    <>
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <Kpi label="Forecast, next 16 days" value={units(s.summary.forecast_units)} note="units" />
        <Kpi label="Previous 16 days, actual" value={units(s.summary.previous_16_units)} note={`forecast is ${change >= 0 ? '+' : ''}${pct(change)} vs this`} />
        <Kpi label="Promotion days ahead" value={`${s.summary.promo_days_ahead} of 16`} note="known in advance" />
        <Kpi label="80% range held on unseen weeks" value={`${pct(cov.normal)} / ${pct(cov.promo)}`} note="normal / promotion days, all series" />
      </div>
      <Card>
        <H2 sub="Four weeks of actual sales, then the 16-day forecast with its 80% and 95% ranges. Closed days are left out.">Daily units</H2>
        <div className="mt-5">
          <BandChart data={chart} height={360} label={`Store ${s.store} ${s.family}: history and forecast`} />
        </div>
      </Card>
      <Card>
        <H2 sub="Stocking to the top of the 80% range covers demand on about 4 days in 5.">Stocking plan</H2>
        <div className="mt-4 overflow-x-auto">
          <table className="num w-full min-w-[560px] border-collapse text-[15px]">
            <thead>
              <tr className="border-b border-line text-left text-[13px] text-muted">
                <th className="py-3 font-semibold">Day</th>
                <th className="py-3 text-right font-semibold">Forecast</th>
                <th className="py-3 text-right font-semibold">80% range</th>
                <th className="py-3 text-right font-semibold">Stock to</th>
                <th className="py-3 pl-6 font-semibold">Promotion</th>
              </tr>
            </thead>
            <tbody>
              {s.forecast.map((f) => (
                <tr key={f.ds} className="border-b border-[#F0F2F5]">
                  <td className="py-2.5">{dayDate(f.ds)}</td>
                  <td className="py-2.5 text-right">{int(f.yhat)}</td>
                  <td className="py-2.5 text-right text-ink">
                    {int(f.lo80)} – {int(f.hi80)}
                  </td>
                  <td className="py-2.5 text-right font-semibold">{int(f.hi80)}</td>
                  <td className="py-2.5 pl-6">
                    {f.onpromotion > 0 ? <span className="rounded bg-promo/10 px-2 py-1 text-[13px] font-semibold text-[#9A3A05]">{f.onpromotion} {f.onpromotion === 1 ? 'item' : 'items'}</span> : <span className="text-muted">–</span>}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
    </>
  )
}

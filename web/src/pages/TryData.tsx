import { useEffect, useMemo, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { ApiError, href, upload, type UploadResult } from '../api'
import { BandChart } from '../components/charts'
import { Button, Card, Eyebrow, H1, H2, Kpi } from '../components/ui'
import { int, pct, shortDate, units } from '../format'
import { setUpload, useUpload } from '../uploadStore'
import { useApi } from '../useApi'

type Phase = 'idle' | 'running' | 'done'

export default function TryData() {
  const saved = useUpload()
  const [phase, setPhase] = useState<Phase>(saved ? 'done' : 'idle')
  const [error, setError] = useState<{ msg: string; issues: string[] } | null>(null)
  const [drag, setDrag] = useState(false)
  const health = useApi<{ max_series: number }>('/api/health')
  const maxSeries = health.data?.max_series ?? 500
  const input = useRef<HTMLInputElement>(null)

  async function run(file: File) {
    setError(null)
    setPhase('running')
    try {
      const result = await upload<UploadResult>('/api/forecast', file)
      setUpload({ name: file.name, result })
      setPhase('done')
    } catch (e) {
      const err = e as ApiError
      setError({ msg: err.message, issues: err.issues ?? [] })
      setPhase('idle')
    }
  }
  async function useSample() {
    const r = await fetch(href('/api/sample.csv'))
    const blob = await r.blob()
    run(new File([blob], 'sample_sales.csv', { type: 'text/csv' }))
  }
  const steps = ['Upload', 'Check', 'Forecast']
  const at = phase === 'idle' ? 0 : phase === 'running' ? 1 : 2

  return (
    <>
      <div className="flex flex-wrap items-end justify-between gap-6">
        <div className="max-w-[760px]">
          <Eyebrow>Try your data</Eyebrow>
          <H1>Forecast your own sales in under a minute</H1>
          <p className="mt-3 text-base leading-relaxed text-ink">
            Upload daily sales. The file is checked, a model is trained on it and tested on your last 16 days, and you get a
            16-day forecast with ranges. Your file is used only to make this forecast and is deleted straight after; it is not saved or logged.
          </p>
        </div>
        <ol aria-label="Progress" className="flex gap-2">
          {steps.map((l, i) => (
            <li
              key={l}
              aria-current={i === at ? 'step' : undefined}
              className={`rounded-full px-4 py-2.5 text-[13px] font-semibold ${i === at ? 'bg-navy text-white' : i < at ? 'bg-[#DCE6FF]' : 'border border-line bg-white text-muted'}`}
            >
              {i + 1} {l}
            </li>
          ))}
        </ol>
      </div>

      {error && (
        <div role="alert" className="rounded-md border border-[#F3C7B0] bg-[#FDF1EA] px-5 py-4 text-[#7A2E04]">
          <div className="font-semibold">{error.msg}</div>
          {error.issues.length > 0 && (
            <ul className="mt-2 list-disc pl-5 text-[15px]">
              {error.issues.map((i) => (
                <li key={i}>{i}</li>
              ))}
            </ul>
          )}
        </div>
      )}

      {phase !== 'done' && (
        <div className="grid gap-4 lg:grid-cols-5">
          <div
            onDragOver={(e) => {
              e.preventDefault()
              setDrag(true)
            }}
            onDragLeave={() => setDrag(false)}
            onDrop={(e) => {
              e.preventDefault()
              setDrag(false)
              const f = e.dataTransfer.files[0]
              if (f) run(f)
            }}
            className={`flex flex-col items-center justify-center gap-4 rounded-lg border-2 border-dashed px-8 py-14 text-center lg:col-span-3 ${drag ? 'border-accent bg-[#EEF3FF]' : 'border-[#9FB3CE] bg-white'}`}
          >
            {phase === 'running' ? (
              <div role="status" className="flex flex-col items-center gap-3">
                <span className="h-8 w-8 animate-spin rounded-full border-[3px] border-line border-t-accent" />
                <div className="font-serif text-2xl">Checking the file and training the model…</div>
                <div className="text-sm text-ink">Usually under a minute on the free server, depending on the number of series. The first request after a quiet spell also wakes the server (about 50 seconds).</div>
              </div>
            ) : (
              <>
                <svg width="44" height="44" viewBox="0 0 24 24" fill="none" stroke="#2251FF" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                  <path d="M12 16V4" />
                  <path d="M7 9l5-5 5 5" />
                  <path d="M4 16v3a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-3" />
                </svg>
                <div className="font-serif text-[26px]">Drop a CSV here</div>
                <div className="flex flex-wrap justify-center gap-3">
                  <Button variant="secondary" onClick={() => input.current?.click()}>
                    Choose file
                  </Button>
                  <Button onClick={useSample}>Use the sample file</Button>
                </div>
                <input
                  ref={input}
                  type="file"
                  accept=".csv,text/csv"
                  className="sr-only"
                  aria-label="Choose a CSV file"
                  onChange={(e) => {
                    const f = e.target.files?.[0]
                    if (f) run(f)
                    e.target.value = ''
                  }}
                />
                <div className="text-[13px] text-muted">Up to 20 MB · {maxSeries} series · at least 120 days of history</div>
              </>
            )}
          </div>
          <Card className="lg:col-span-2">
            <H2>File format</H2>
            <table className="mt-4 w-full border-collapse text-sm">
              <tbody>
                {[
                  ['date', 'YYYY-MM-DD, one row per day', 'required'],
                  ['series_id', 'store, product or both', 'required'],
                  ['sales', 'units sold; leave empty on future rows', 'required'],
                  ['on_promotion', 'items on promotion, incl. the next 16 days', 'optional'],
                ].map(([c, d, r]) => (
                  <tr key={c} className="border-b border-[#F0F2F5] last:border-0">
                    <td className="py-2.5 pr-3 font-mono text-[13px]">{c}</td>
                    <td className="py-2.5 text-ink">{d}</td>
                    <td className="py-2.5 text-right text-xs text-muted">{r}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <div className="mt-5 flex flex-wrap gap-5 text-sm font-semibold">
              <a href={href('/api/template.csv')} className="text-accent hover:underline">Download template</a>
              <a href={href('/api/sample.csv')} className="text-accent hover:underline">Download sample file</a>
            </div>
            <p className="mt-3 text-[13px] text-muted">The sample is synthetic: 12 store-product series over two years.</p>
          </Card>
        </div>
      )}

      {phase === 'done' && saved && (
        <Results name={saved.name} r={saved.result} onReset={() => { setUpload(null); setPhase('idle') }} />
      )}
    </>
  )
}

// RFC 4180 quoting, and a leading apostrophe on text a spreadsheet would run as a formula.
function csvCell(v: string): string {
  const safe = /^[=+\-@\t\r]/.test(v) ? `'${v}` : v
  return `"${safe.replace(/"/g, '""')}"`
}

function toCsv(r: UploadResult): string {
  const head = 'series_id,date,on_promotion,forecast,lo80,hi80,lo95,hi95'
  const rows = r.forecast.map((f) => [csvCell(f.unique_id), f.ds, f.on_promotion, f.yhat, f.lo80, f.hi80, f.lo95, f.hi95].join(','))
  return [head, ...rows].join('\n')
}

function Results({ name, r, onReset }: { name: string; r: UploadResult; onReset: () => void }) {
  const [sel, setSel] = useState(r.series[0]?.unique_id)
  const b = r.backtest
  const better = b.model.wape != null && b.baseline.wape ? 1 - b.model.wape / b.baseline.wape : 0
  const wapeText = (w: number | null, d?: number) => (w == null ? 'n/a (no sales)' : `${pct(w, d)} WAPE`)
  const chart = [
    ...r.history.filter((h) => h.unique_id === sel).slice(-28).map((h) => ({ ds: h.ds, actual: h.y, promo: h.on_promotion > 0 })),
    ...r.forecast.filter((f) => f.unique_id === sel).map((f) => ({
      ds: f.ds,
      forecast: f.yhat,
      band80: [f.lo80, f.hi80] as [number, number],
      band95: [f.lo95, f.hi95] as [number, number],
      promo: f.on_promotion > 0,
    })),
  ]
  const csvUrl = useMemo(() => URL.createObjectURL(new Blob([toCsv(r)], { type: 'text/csv' })), [r])
  useEffect(() => () => URL.revokeObjectURL(csvUrl), [csvUrl])
  return (
    <>
      <Card>
        <div className="flex flex-wrap items-baseline justify-between gap-3">
          <H2>{name} passed the checks</H2>
          <span className="text-sm text-ink">
            {r.summary.n_series} series · {r.summary.history_start} to {r.summary.history_end} · {int(r.summary.n_rows)} rows · {r.summary.seconds}s
          </span>
        </div>
        <ul className="mt-5 grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
          {r.checks.map((c) => (
            <li key={c.title} className="flex items-start gap-3 rounded-md bg-[#F7F9FB] px-4 py-3.5 text-sm">
              <span aria-hidden="true" className={`flex h-6 w-6 flex-none items-center justify-center rounded-full font-bold ${c.status === 'ok' ? 'bg-[#DFF3E8] text-good' : 'bg-[#FDEBDD] text-[#9A3A05]'}`}>
                {c.status === 'ok' ? '✓' : '!'}
              </span>
              <span>
                <span className="font-semibold">
                  <span className="sr-only">{c.status === 'ok' ? 'Passed: ' : 'Note: '}</span>
                  {c.title}
                </span>
                <br />
                <span className="text-ink">{c.detail}</span>
              </span>
            </li>
          ))}
        </ul>
      </Card>

      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <Kpi label={`Model error, your last 16 days`} value={wapeText(b.model.wape)} note={`trained without ${shortDate(b.window[0])} to ${shortDate(b.window[1])}`} />
        <Kpi label="Baseline: repeat last week" value={wapeText(b.baseline.wape)} note={better > 0 ? `model is ${pct(better, 0)} more accurate` : 'baseline is as good or better here'} tone={better > 0 ? 'good' : undefined} />
        <Kpi label="80% range held, last 16 days" value={pct(b.coverage['80'])} note={`95% range: ${pct(b.coverage['95'])} · ${int(r.summary.n_series * 16)} series-days checked`} />
        <Kpi label="Forecast, next 16 days" value={units(r.summary.forecast_units)} note={`${r.summary.ranges} ranges`} />
      </div>

      <Card>
        <div className="flex flex-wrap items-end justify-between gap-4">
          <H2 sub={`${shortDate(r.summary.forecast_start)} to ${shortDate(r.summary.forecast_end)}, with 80% and 95% ranges.`}>Your forecast</H2>
          <label className="text-sm font-semibold">
            Series
            <select value={sel} onChange={(e) => setSel(e.target.value)} className="mt-1 block h-11 min-w-64 rounded border border-[#C9D3E0] bg-white px-3 font-normal">
              {r.series.map((s) => (
                <option key={s.unique_id} value={s.unique_id}>
                  {s.unique_id} · {s.wape == null ? 'no recent sales' : `error ${pct(s.wape, 0)}`}
                </option>
              ))}
            </select>
          </label>
        </div>
        <div className="mt-5">
          <BandChart data={chart} label={`Forecast for ${sel}`} />
        </div>
        <div className="mt-6 flex flex-wrap gap-3">
          <a href={csvUrl} download="forecast.csv" className="inline-flex min-h-11 items-center rounded bg-accent px-5 text-[15px] font-semibold text-white hover:bg-[#1A3FD1]">
            Download forecast (CSV)
          </a>
          <Link to="/assistant" className="inline-flex min-h-11 items-center rounded border border-[#C9D3E0] bg-white px-5 text-[15px] font-semibold hover:border-navy">
            Ask the assistant about it
          </Link>
          <Button variant="secondary" onClick={onReset}>
            Start again
          </Button>
        </div>
        <p className="mt-4 text-[13px] leading-relaxed text-muted">
          How it works: LightGBM on lags, rolling means, calendar and promotions. Ranges are calibrated on its errors over{' '}
          {int(b.calibration_points)} earlier series-days ({shortDate(b.calibration_window[0])} to {shortDate(b.calibration_window[1])}), then
          checked on the last 16 days, which neither the model nor the calibration saw.
        </p>
      </Card>
    </>
  )
}


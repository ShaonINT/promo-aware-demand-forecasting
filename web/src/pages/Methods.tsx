import type { Evidence, Overview } from '../api'
import { Card, ErrorNote, Eyebrow, H1, H2, Loading } from '../components/ui'
import { pct, pval } from '../format'
import { useApi } from '../useApi'

export default function Methods() {
  const ev = useApi<Evidence>('/api/evidence')
  const ov = useApi<Overview>('/api/overview')
  if (ev.error || ov.error) return <ErrorNote message={ev.error ?? ov.error ?? ''} />
  if (!ev.data || !ov.data) return <Loading />
  const e = ev.data
  const m = ov.data.meta
  const q = m.intervals.quantiles
  const cov = (method: string, level: number, day: string) =>
    e.coverage.find((c) => c.method === method && Math.abs(c.level - level) < 1e-9 && c.day === day)?.coverage
  return (
    <>
      <div className="max-w-[860px]">
        <Eyebrow>Methods and model card</Eyebrow>
        <H1>How the numbers were made, and where they stop</H1>
      </div>

      <div className="grid gap-6 lg:grid-cols-2">
        <Card>
          <H2>Model card</H2>
          <dl className="mt-4 grid grid-cols-[150px_1fr] gap-x-4 gap-y-3 text-[15px]">
            <dt className="text-muted">Model</dt>
            <dd>{m.chosen_label}, each member refitted on all data to {m.cutoff}</dd>
            <dt className="text-muted">Task</dt>
            <dd>Daily unit sales, 16 days ahead, per store and product family ({m.n_series.toLocaleString()} series)</dd>
            <dt className="text-muted">Inputs</dt>
            <dd>Past sales (lags, rolling means), calendar, holidays, store data, items on promotion (known ahead), oil price and store traffic up to the cutoff only</dd>
            <dt className="text-muted">Selection rule</dt>
            <dd>{e.selection_rule}</dd>
            <dt className="text-muted">Ranges</dt>
            <dd>
              Split conformal on the log scale, promotion-aware. 80% half-widths {q.normal['0.80'].toFixed(3)} (normal) and {q.promo['0.80'].toFixed(3)} (promotion)
            </dd>
            <dt className="text-muted">Intended use</dt>
            <dd>Method demonstration: planning stock and judging promotions on store-family totals</dd>
            <dt className="text-muted">Not for</dt>
            <dd>Causal promotion ROI, new stores or products, item-level ordering, or dates after August 2017</dd>
            <dt className="text-muted">Version</dt>
            <dd className="font-mono text-sm">{m.git_commit.slice(0, 7)} · exported {m.created_at.slice(0, 10)}</dd>
          </dl>
        </Card>
        <Card>
          <H2>Limits</H2>
          <ul className="mt-4 list-disc space-y-2.5 pl-5 text-[15px] leading-relaxed text-ink">
            <li>Promotion lift is a model-implied what-if from history where promotions were not randomised. It is an association, not a causal effect.</li>
            <li>Coverage assumes future errors resemble past ones. A shock outside the history, like the April 2016 earthquake, would break it.</li>
            <li>Ranges are per store, family and day; they do not add up to a range for totals.</li>
            <li>The data has units only, no prices or margins. Money figures rest on stated assumptions.</li>
            <li>Uploaded files get a simpler, single-model version of the method (LightGBM with the same features), tested on the file's own last 16 days.</li>
          </ul>
        </Card>
      </div>

      <div className="grid gap-6 lg:grid-cols-2">
        <Card>
          <H2 sub="Folds 1 to 6. Lower RMSLE is better (the competition metric).">Model selection</H2>
          <Table
            head={['Model', 'RMSLE', 'WAPE']}
            rows={e.leaderboard.map((r) => [r.label, r.mean_rmsle.toFixed(4), pct(r.mean_wape)])}
            highlight={e.leaderboard.findIndex((r) => r.model === e.chosen)}
          />
        </Card>
        <div className="flex flex-col gap-6">
          <Card>
            <H2 sub="Folds 7 and 8, opened once after the choice was saved.">Holdout</H2>
            <Table
              head={['Model', 'RMSLE', 'WAPE']}
              rows={e.holdout.map((r) => [r.label, r.mean_rmsle.toFixed(4), pct(r.mean_wape)])}
              highlight={e.holdout.findIndex((r) => r.model === e.chosen)}
            />
          </Card>
          <Card>
            <H2 sub="Share of unseen days whose actual sales fell inside the range.">Range coverage on the holdout</H2>
            <Table
              head={['Range', 'Normal days', 'Promotion days']}
              rows={[0.8, 0.95].flatMap((lv) => [
                [`${lv * 100}% promotion-aware`, pct(cov('promo_aware', lv, 'normal') ?? NaN), pct(cov('promo_aware', lv, 'promo') ?? NaN)],
                [`${lv * 100}% single range`, pct(cov('pooled', lv, 'normal') ?? NaN), pct(cov('pooled', lv, 'promo') ?? NaN)],
              ])}
            />
          </Card>
        </div>
      </div>

      <Card>
        <H2 sub="Diebold-Mariano tests of the chosen model against each other model on folds 1 to 6, Holm-corrected.">Is the difference real?</H2>
        <Table
          head={['Chosen vs', 'p-value', 'Holm p', 'Chosen significantly better']}
          rows={e.diebold_mariano.map((r) => [r.label, pval(r.p_value), pval(r.p_holm), r.significant ? 'Yes' : 'No'])}
        />
      </Card>

      <p className="text-[13px] text-muted">{m.attribution}</p>
    </>
  )
}

function Table({ head, rows, highlight = -1 }: { head: string[]; rows: (string | number)[][]; highlight?: number }) {
  return (
    <div className="mt-4 overflow-x-auto">
      <table className="num w-full border-collapse text-[15px]">
        <thead>
          <tr className="border-b border-line text-left text-[13px] text-muted">
            {head.map((h, i) => (
              <th key={h} className={`py-2.5 font-semibold ${i > 0 ? 'text-right' : ''}`}>{h}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i} className={`border-b border-[#F0F2F5] ${i === highlight ? 'bg-[#EEF3FF] font-semibold' : ''}`}>
              {r.map((c, j) => (
                <td key={j} className={`py-2.5 ${j > 0 ? 'text-right' : 'pr-3'}`}>{c}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

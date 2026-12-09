/** Typed client for the FastAPI backend. */
const BASE = (import.meta.env.VITE_API_BASE as string | undefined) ?? ''

export class ApiError extends Error {
  status: number
  issues: string[]
  constructor(status: number, message: string, issues: string[] = []) {
    super(message)
    this.status = status
    this.issues = issues
  }
}

async function handle<T>(r: Response): Promise<T> {
  if (r.ok) return r.json() as Promise<T>
  let msg = `Request failed (${r.status})`
  let issues: string[] = []
  try {
    const body = await r.json()
    if (typeof body.detail === 'string') msg = body.detail
    else if (body.detail?.issues) {
      issues = body.detail.issues
      msg = 'The file has problems to fix.'
    }
  } catch {
    /* not JSON */
  }
  throw new ApiError(r.status, msg, issues)
}

export const get = <T,>(path: string) => fetch(`${BASE}${path}`).then((r) => handle<T>(r))
export const post = <T,>(path: string, body: unknown) =>
  fetch(`${BASE}${path}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  }).then((r) => handle<T>(r))
export const upload = <T,>(path: string, file: File) => {
  const fd = new FormData()
  fd.append('file', file)
  return fetch(`${BASE}${path}`, { method: 'POST', body: fd }).then((r) => handle<T>(r))
}
export const href = (path: string) => `${BASE}${path}`

// ---- response shapes --------------------------------------------------------
export interface Meta {
  chosen_model: string
  chosen_label: string
  members: string[]
  selection_rule: string
  runner_up: string
  cutoff: string
  forecast_start: string
  forecast_end: string
  n_series: number
  git_commit: string
  created_at: string
  attribution: string
  intervals: { quantiles: Record<string, Record<string, number>> }
}
export interface Overview {
  meta: Meta
  kpis: Record<string, number>
  daily: { history: { ds: string; units: number }[]; forecast: { ds: string; units: number }[] }
  lift: { family: string; lift: number; extra_units: number; promo_share: number }[]
  evidence: Record<string, number | string>
}
export interface Catalog {
  stores: { id: number; city: string; state: string; type: string }[]
  families: string[]
}
export interface SeriesRow {
  ds: string
  onpromotion: number
  is_holiday: number
  yhat: number
  lo80: number
  hi80: number
  lo95: number
  hi95: number
}
export interface Series {
  store: number
  family: string
  summary: { forecast_units: number; previous_16_units: number; promo_days_ahead: number }
  coverage: Record<string, Record<string, number>>
  history: { ds: string; y: number; onpromotion: number }[]
  forecast: SeriesRow[]
}
export interface Stock {
  service_level: number
  fill_rate: number
  buffer_units_per_day: number
}
export interface Inventory {
  level: string
  holdout: Record<string, Record<string, Stock>>
  money: {
    assumptions: { unit_cost: number; holding_rate_per_year: number }
    buffer_units_freed: number
    capital_released: number
    holding_cost_saved_per_year: number
    note: string
  }
  family: string
  plan: { ds: string; forecast: number; stock_aware: number; stock_pooled: number; stores_on_promo: number }[]
}
export interface Evidence {
  selection_rule: string
  chosen: string
  leaderboard: { model: string; label: string; mean_rmsle: number; mean_wape: number }[]
  diebold_mariano: { other: string; label: string; p_value: number; p_holm: number; significant: boolean }[]
  holdout: { model: string; label: string; mean_rmsle: number; mean_wape: number }[]
  coverage: { method: string; level: number; day: string; coverage: number }[]
}
export interface UploadResult {
  summary: {
    n_series: number
    history_start: string
    history_end: string
    n_rows: number
    forecast_start: string
    forecast_end: string
    forecast_units: number
    ranges: string
    seconds: number
  }
  checks: { status: 'ok' | 'warn'; title: string; detail: string }[]
  backtest: {
    window: [string, string]
    model: { wape: number | null; rmsle: number }
    baseline: { wape: number | null; rmsle: number; name: string }
    coverage: Record<string, number>
    calibration_window: [string, string]
    calibration_points: number
  }
  series: { unique_id: string; wape: number | null; actual: number; forecast: number; promo_days: number }[]
  history: { unique_id: string; ds: string; y: number; on_promotion: number }[]
  forecast: { unique_id: string; ds: string; on_promotion: number; yhat: number; lo80: number; hi80: number; lo95: number; hi95: number }[]
}
export interface ChatReply {
  text: string
  tools: { name: string; args: Record<string, unknown>; ok: boolean }[]
  model: string
}

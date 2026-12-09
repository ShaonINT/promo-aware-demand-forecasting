import {
  Area,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ComposedChart,
  LabelList,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { int, shortDate, signedPct, titleCase, units } from '../format'

const AXIS = { fontSize: 12, fill: '#5B6675' }

export interface BandPoint {
  ds: string
  actual?: number
  forecast?: number
  band80?: [number, number]
  band95?: [number, number]
  promo?: boolean
}

/** History line, forecast line, 80%/95% bands, shaded promotion days. */
export function BandChart({ data, height = 340, label }: { data: BandPoint[]; height?: number; label: string }) {
  const firstForecast = data.find((d) => d.forecast !== undefined)?.ds
  const promoDays = data.filter((d) => d.promo).map((d) => d.ds)
  const rows = data.map((d) => ({ ...d, promoBar: d.promo ? 1 : 0 }))
  return (
    <figure aria-label={label} className="m-0">
      <ResponsiveContainer width="100%" height={height}>
        <ComposedChart data={rows} barCategoryGap={0} margin={{ top: 10, right: 12, bottom: 0, left: 0 }}>
          <CartesianGrid stroke="#EEF1F5" vertical={false} />
          <XAxis dataKey="ds" tickFormatter={shortDate} tick={AXIS} tickLine={false} axisLine={{ stroke: '#C9D3E0' }} minTickGap={24} />
          <YAxis tickFormatter={units} tick={AXIS} tickLine={false} axisLine={false} width={52} />
          <YAxis yAxisId="promo" hide domain={[0, 1]} />
          <Bar yAxisId="promo" dataKey="promoBar" name="Promotion day" fill="#E8590C" fillOpacity={0.12} isAnimationActive={false} legendType="none" tooltipType="none" />
          <Tooltip
            labelFormatter={(l) => shortDate(String(l))}
            formatter={(v, name) =>
              Array.isArray(v) ? [`${int(Number(v[0]))} to ${int(Number(v[1]))}`, name] : [int(Number(v)), name]
            }
            contentStyle={{ borderRadius: 6, borderColor: '#E1E6ED', fontSize: 13 }}
          />
          <Area dataKey="band95" name="95% range" stroke="none" fill="#2251FF" fillOpacity={0.08} isAnimationActive={false} />
          <Area dataKey="band80" name="80% range" stroke="none" fill="#2251FF" fillOpacity={0.16} isAnimationActive={false} />
          <Line dataKey="actual" name="Actual" stroke="#0A1F33" strokeWidth={2} dot={false} isAnimationActive={false} />
          <Line dataKey="forecast" name="Forecast" stroke="#2251FF" strokeWidth={2.5} strokeDasharray="6 4" dot={false} isAnimationActive={false} />
          {firstForecast && <ReferenceLine x={firstForecast} stroke="#5B6675" strokeDasharray="2 3" label={{ value: 'Forecast →', position: 'insideTopLeft', fontSize: 12, fill: '#5B6675' }} />}
        </ComposedChart>
      </ResponsiveContainer>
      <figcaption className="mt-3 flex flex-wrap gap-x-5 gap-y-1 text-[13px] text-ink">
        <span className="flex items-center gap-2"><span className="h-0.5 w-5 bg-navy" />Actual</span>
        <span className="flex items-center gap-2"><span className="h-0.5 w-5 border-t-2 border-dashed border-accent" />Forecast</span>
        {data.some((d) => d.band80) && <span className="flex items-center gap-2"><span className="h-3 w-5 bg-accent/20" />80% / 95% range</span>}
        {promoDays.length > 0 && <span className="flex items-center gap-2"><span className="h-3 w-5 bg-promo/15" />Promotion day</span>}
      </figcaption>
    </figure>
  )
}

/** Horizontal bars of promotion lift by family. */
export function LiftBars({ rows }: { rows: { family: string; lift: number }[] }) {
  return (
    <ResponsiveContainer width="100%" height={rows.length * 38 + 10}>
      <BarChart data={rows.map((r) => ({ ...r, name: titleCase(r.family) }))} layout="vertical" margin={{ left: 0, right: 56, top: 0, bottom: 0 }}>
        <XAxis type="number" hide domain={[0, 'dataMax']} />
        <YAxis type="category" dataKey="name" width={170} tick={{ fontSize: 13, fill: '#0A1F33' }} tickLine={false} axisLine={false} />
        <Bar dataKey="lift" barSize={20} isAnimationActive={false}>
          {rows.map((r) => (
            <Cell key={r.family} fill="#E8590C" />
          ))}
          <LabelList dataKey="lift" position="right" formatter={(v) => signedPct(Number(v))} style={{ fontSize: 13, fill: '#0A1F33', fontWeight: 600 }} />
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  )
}

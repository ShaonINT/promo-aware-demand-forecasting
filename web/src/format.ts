export const pct = (x: number, digits = 1) => `${(x * 100).toFixed(digits)}%`
export const signedPct = (x: number, digits = 0) => `${x >= 0 ? '+' : ''}${(x * 100).toFixed(digits)}%`
export function units(x: number): string {
  const a = Math.abs(x)
  if (a >= 1e6) return `${(x / 1e6).toFixed(2)}M`
  if (a >= 1e5) return `${(x / 1e3).toFixed(0)}k`
  if (a >= 1e3) return `${(x / 1e3).toFixed(1)}k`
  return x.toFixed(0)
}
export const int = (x: number) => Math.round(x).toLocaleString('en-US')
export const money = (x: number) =>
  x >= 1e6 ? `$${(x / 1e6).toFixed(2)}M` : x >= 1e3 ? `$${(x / 1e3).toFixed(0)}k` : `$${x.toFixed(0)}`
const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
const DAYS = ['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat']
export function shortDate(iso: string): string {
  const d = new Date(`${iso}T00:00:00Z`)
  return `${d.getUTCDate()} ${MONTHS[d.getUTCMonth()]}`
}
export function dayDate(iso: string): string {
  const d = new Date(`${iso}T00:00:00Z`)
  return `${DAYS[d.getUTCDay()]} ${d.getUTCDate()} ${MONTHS[d.getUTCMonth()]}`
}
const SMALL = new Set(['and', 'of', 'or'])
/** "LIQUOR,WINE,BEER" -> "Liquor, Wine, Beer"; "HOME AND KITCHEN II" -> "Home and Kitchen II". */
export function titleCase(s: string): string {
  return s
    .toLowerCase()
    .replace(/,(?=\S)/g, ', ')
    .split(' ')
    .map((w, i) => {
      if (/^i+$/.test(w)) return w.toUpperCase()
      if (i > 0 && SMALL.has(w)) return w
      return w.replace(/(^|\/)([a-z])/g, (_, p, c: string) => p + c.toUpperCase())
    })
    .join(' ')
}
export const pval = (p: number) => (p < 0.001 ? '<0.001' : p.toFixed(3))

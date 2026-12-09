import type { ReactNode } from 'react'

export function Card({ children, className = '' }: { children: ReactNode; className?: string }) {
  return <section className={`rounded-lg border border-line bg-white p-6 md:p-7 ${className}`}>{children}</section>
}

export function Eyebrow({ children }: { children: ReactNode }) {
  return <div className="text-[13px] font-semibold uppercase tracking-[0.08em] text-accent">{children}</div>
}

export function H1({ children }: { children: ReactNode }) {
  return <h1 className="mt-2 font-serif text-[34px] leading-tight font-medium tracking-tight md:text-[42px]">{children}</h1>
}

export function H2({ children, sub }: { children: ReactNode; sub?: ReactNode }) {
  return (
    <div>
      <h2 className="font-serif text-2xl font-medium">{children}</h2>
      {sub && <p className="mt-1 text-sm text-ink">{sub}</p>}
    </div>
  )
}

export function Kpi({ label, value, note, tone }: { label: string; value: string; note?: ReactNode; tone?: 'good' }) {
  return (
    <div className="rounded-md border border-line bg-white px-6 py-5">
      <div className="text-[13px] text-muted">{label}</div>
      <div className="num mt-1.5 font-serif text-[36px] leading-none">{value}</div>
      {note && <div className={`mt-2 text-[13px] ${tone === 'good' ? 'font-semibold text-good' : 'text-ink'}`}>{note}</div>}
    </div>
  )
}

export function Loading({ label = 'Loading' }: { label?: string }) {
  return (
    <div role="status" className="flex items-center gap-3 py-16 text-ink">
      <span className="h-4 w-4 animate-spin rounded-full border-2 border-line border-t-accent" />
      {label}…
    </div>
  )
}

export function ErrorNote({ message }: { message: string }) {
  return (
    <div role="alert" className="rounded-md border border-[#F3C7B0] bg-[#FDF1EA] px-5 py-4 text-[15px] text-[#7A2E04]">
      {message}
    </div>
  )
}

export function Button({
  children,
  onClick,
  variant = 'primary',
  type = 'button',
  disabled,
}: {
  children: ReactNode
  onClick?: () => void
  variant?: 'primary' | 'secondary'
  type?: 'button' | 'submit'
  disabled?: boolean
}) {
  const base = 'min-h-11 rounded px-5 text-[15px] font-semibold transition-colors disabled:opacity-50 cursor-pointer disabled:cursor-not-allowed'
  const look =
    variant === 'primary'
      ? 'bg-accent text-white hover:bg-[#1A3FD1]'
      : 'border border-[#C9D3E0] bg-white text-navy hover:border-navy'
  return (
    <button type={type} onClick={onClick} disabled={disabled} className={`${base} ${look}`}>
      {children}
    </button>
  )
}

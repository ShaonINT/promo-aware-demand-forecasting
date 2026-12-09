import { useEffect, useRef, useState } from 'react'
import { ApiError, post, type ChatReply } from '../api'
import { Card } from '../components/ui'
import { useUpload } from '../uploadStore'

interface Msg {
  role: 'user' | 'assistant'
  text: string
  tools?: ChatReply['tools']
  error?: boolean
}

const BASE_QUESTIONS = [
  'Why was the ensemble chosen over XGBoost?',
  'How much should store 44 stock of poultry on 19 August?',
  'Which families gain most from promotions?',
  'How were the forecast ranges calibrated?',
]

// Browser speech recognition (Chrome, Edge, Safari); not in every browser.
type Recognition = {
  lang: string
  interimResults: boolean
  onresult: (e: { results: ArrayLike<ArrayLike<{ transcript: string }>> }) => void
  onend: () => void
  onerror: () => void
  start: () => void
  stop: () => void
}
const SpeechRec: (new () => Recognition) | undefined =
  typeof window !== 'undefined'
    ? ((window as unknown as Record<string, unknown>).SpeechRecognition as never) ??
      ((window as unknown as Record<string, unknown>).webkitSpeechRecognition as never)
    : undefined

export default function Assistant() {
  const upload = useUpload()
  const [msgs, setMsgs] = useState<Msg[]>([])
  const [text, setText] = useState('')
  const [busy, setBusy] = useState(false)
  const [listening, setListening] = useState(false)
  const [speak, setSpeak] = useState(false)
  const rec = useRef<Recognition | null>(null)
  const end = useRef<HTMLDivElement>(null)
  const questions = upload ? ['How accurate was the forecast on my file?', ...BASE_QUESTIONS.slice(0, 3)] : BASE_QUESTIONS

  useEffect(() => {
    end.current?.scrollIntoView({ behavior: 'smooth', block: 'nearest' })
  }, [msgs, busy])

  async function ask(q: string) {
    const question = q.trim()
    if (!question || busy) return
    const history = msgs.filter((m) => !m.error).slice(-6).map((m) => ({ role: m.role, text: m.text }))
    setMsgs((m) => [...m, { role: 'user', text: question }])
    setText('')
    setBusy(true)
    try {
      const body = {
        question,
        history,
        upload: upload ? { summary: upload.result.summary, backtest: upload.result.backtest, series: upload.result.series.slice(0, 10) } : null,
      }
      const r = await post<ChatReply>('/api/chat', body)
      setMsgs((m) => [...m, { role: 'assistant', text: r.text, tools: r.tools }])
      if (speak && 'speechSynthesis' in window) {
        window.speechSynthesis.cancel()
        window.speechSynthesis.speak(new SpeechSynthesisUtterance(r.text))
      }
    } catch (e) {
      const err = e as ApiError
      setMsgs((m) => [...m, { role: 'assistant', text: err.message, error: true }])
    } finally {
      setBusy(false)
    }
  }

  function toggleMic() {
    if (!SpeechRec) return
    if (listening) {
      rec.current?.stop()
      return
    }
    const r = new SpeechRec()
    r.lang = 'en-US'
    r.interimResults = false
    r.onresult = (e) => ask(e.results[0][0].transcript)
    r.onend = () => setListening(false)
    r.onerror = () => setListening(false)
    rec.current = r
    setListening(true)
    r.start()
  }

  return (
    <div className="flex flex-wrap items-start gap-6">
      <section aria-label="Conversation" className="flex min-w-0 flex-[999_1_600px] flex-col rounded-lg border border-line bg-white">
        <div className="border-b border-line px-7 py-6">
          <h1 className="font-serif text-[32px] font-medium tracking-tight">Ask the forecast</h1>
          <p className="mt-1.5 text-sm text-ink">
            Answers come only from this app's forecasts, tests and documentation{upload ? ', and your upload' : ''}, and show which sources they used.
          </p>
        </div>
        <div className="flex min-h-[420px] flex-col gap-5 px-7 py-6" aria-live="polite">
          {msgs.length === 0 && <p className="text-[15px] text-ink">Pick a question to start, type your own, or use the microphone.</p>}
          {msgs.map((m, i) => (
            <div key={i} className={`flex ${m.role === 'user' ? 'justify-end' : 'justify-start'}`}>
              <div
                className={
                  m.role === 'user'
                    ? 'max-w-[75%] rounded-2xl rounded-br-sm bg-navy px-4 py-3 text-[15px] leading-normal text-white'
                    : `max-w-[85%] rounded-2xl rounded-bl-sm px-4.5 py-3.5 text-[15px] leading-relaxed ${m.error ? 'bg-[#FDF1EA] text-[#7A2E04]' : 'bg-page'}`
                }
              >
                <div className="whitespace-pre-line">{m.text}</div>
                {m.tools && m.tools.length > 0 && (
                  <div className="mt-3 flex flex-wrap gap-1.5" aria-label="Data used">
                    {m.tools.map((t, j) => (
                      <span key={j} className="rounded bg-[#E6ECF5] px-2 py-1 font-mono text-xs text-[#24364D]">
                        {t.name}({Object.entries(t.args).map(([k, v]) => `${k}=${JSON.stringify(v)}`).join(', ')})
                      </span>
                    ))}
                  </div>
                )}
              </div>
            </div>
          ))}
          {busy && (
            <div role="status" className="flex items-center gap-2 text-sm text-ink">
              <span className="h-3.5 w-3.5 animate-spin rounded-full border-2 border-line border-t-accent" />
              Looking it up…
            </div>
          )}
          {listening && (
            <div className="flex items-center gap-2.5 self-end rounded-full bg-[#FDEBDD] px-4 py-2.5 text-sm font-semibold text-[#7A2E04]">
              <span className="h-2.5 w-2.5 animate-pulse rounded-full bg-promo" />
              Listening… speak your question
            </div>
          )}
          <div ref={end} />
        </div>
        <div className="flex flex-wrap gap-2 border-t border-line px-7 py-4">
          {questions.map((q) => (
            <button key={q} type="button" disabled={busy} onClick={() => ask(q)} className="min-h-11 cursor-pointer rounded-full border border-[#C9D3E0] bg-white px-4 text-sm hover:border-navy disabled:opacity-50">
              {q}
            </button>
          ))}
        </div>
        <form
          className="flex items-center gap-3 px-7 pt-2 pb-6"
          onSubmit={(e) => {
            e.preventDefault()
            ask(text)
          }}
        >
          <label htmlFor="ask" className="sr-only">Your question</label>
          <input
            id="ask"
            value={text}
            maxLength={500}
            onChange={(e) => setText(e.target.value)}
            placeholder="Ask about forecasts, promotions or stock levels"
            className="h-12 min-w-0 flex-1 rounded-full border border-[#C9D3E0] px-4 text-[15px]"
          />
          {SpeechRec && (
            <button
              type="button"
              onClick={toggleMic}
              aria-label={listening ? 'Stop listening' : 'Ask by voice'}
              aria-pressed={listening}
              className={`flex h-12 w-12 flex-none cursor-pointer items-center justify-center rounded-full ${listening ? 'bg-promo text-white' : 'border border-[#C9D3E0] bg-white'}`}
            >
              <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                <rect x="9" y="3" width="6" height="11" rx="3" />
                <path d="M5 11a7 7 0 0 0 14 0" />
                <path d="M12 18v3" />
              </svg>
            </button>
          )}
          <button type="submit" aria-label="Send" disabled={busy || !text.trim()} className="flex h-12 w-12 flex-none cursor-pointer items-center justify-center rounded-full bg-accent text-white disabled:opacity-50">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
              <path d="M5 12h14" />
              <path d="M13 6l6 6-6 6" />
            </svg>
          </button>
        </form>
      </section>

      <aside className="flex min-w-0 flex-[1_1_300px] flex-col gap-4">
        <div className="rounded-lg bg-navy p-6 text-white">
          <div className="text-[13px] font-semibold uppercase tracking-[0.08em] text-[#9FB8FF]">How it answers</div>
          <ol className="mt-3 list-decimal pl-5 text-sm leading-relaxed text-[#E3E9F2]">
            <li>Reads your question</li>
            <li>Calls the app's own data tools, or searches its model card, README and data notes</li>
            <li>Answers only with what they return, citing the document section</li>
            <li>Says so when neither covers the question</li>
          </ol>
        </div>
        <Card className="!p-6">
          <label className="flex cursor-pointer items-center justify-between gap-4 text-sm font-semibold">
            Read answers aloud
            <input type="checkbox" checked={speak} onChange={(e) => setSpeak(e.target.checked)} className="h-5 w-5 accent-accent" />
          </label>
          <p className="mt-3 text-[13px] leading-relaxed text-muted">
            Voice input uses your browser's speech recognition, which in Chrome sends audio to Google. Questions, and a summary of
            any upload, are sent to Google's Gemini API (free tier), which Google may use to improve its products. This app
            saves nothing.
          </p>
        </Card>
      </aside>
    </div>
  )
}

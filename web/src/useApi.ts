import { useEffect, useState } from 'react'
import { get } from './api'

/** Fetch a GET endpoint; refetches when ``path`` changes. */
export function useApi<T>(path: string | null) {
  const [state, setState] = useState<{ data?: T; error?: string; loading: boolean }>({ loading: true })
  useEffect(() => {
    if (!path) return
    let live = true
    setState((s) => ({ data: s.data, loading: true }))
    get<T>(path)
      .then((data) => live && setState({ data, loading: false }))
      .catch((e: Error) => live && setState({ error: e.message, loading: false }))
    return () => {
      live = false
    }
  }, [path])
  return state
}

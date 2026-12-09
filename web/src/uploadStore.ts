import { useSyncExternalStore } from 'react'
import type { UploadResult } from './api'

/** The latest upload result, held in memory only (lost on reload, never stored). */
let current: { name: string; result: UploadResult } | null = null
const subs = new Set<() => void>()

export function setUpload(v: typeof current) {
  current = v
  subs.forEach((f) => f())
}
export function useUpload() {
  return useSyncExternalStore(
    (f) => {
      subs.add(f)
      return () => {
        subs.delete(f)
      }
    },
    () => current,
  )
}

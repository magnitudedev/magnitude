import { DEFAULT_UI_ZOOM, snapUiZoom, type UiZoom } from "@magnitudedev/sdk/desktop-host"
import { useSyncExternalStore } from "react"

const listeners = new Set<() => void>()
let zoom: UiZoom = DEFAULT_UI_ZOOM

const applyUiZoom = (): void => {
  if (typeof document !== "undefined") {
    document.documentElement.style.setProperty("--ui-zoom", String(zoom))
  }
}

const publish = (): void => {
  applyUiZoom()
  listeners.forEach((listener) => listener())
}

export const initializeUiZoom = (initial: UiZoom = DEFAULT_UI_ZOOM): void => {
  zoom = snapUiZoom(initial)
  publish()
}

export const setUiZoom = (next: UiZoom): void => {
  const snapped = snapUiZoom(next)
  if (zoom === snapped) return
  zoom = snapped
  publish()
}

export const getUiZoom = (): UiZoom => zoom

export const subscribeUiZoom = (listener: () => void): (() => void) => {
  listeners.add(listener)
  return () => listeners.delete(listener)
}

export const useUiZoom = (): UiZoom =>
  useSyncExternalStore(
    subscribeUiZoom,
    getUiZoom,
    () => DEFAULT_UI_ZOOM,
  )

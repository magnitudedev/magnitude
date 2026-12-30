import { AppearancePreference as AppearancePreferenceSchema, type AccentPreference } from "@magnitudedev/sdk/desktop-host"
export { AppearancePreferenceSchema }
import { useSyncExternalStore } from "react"
import { injectPaletteCssVars } from "../styles/palette-css-vars"

export type AppearancePreference = typeof AppearancePreferenceSchema.Type
export type ResolvedAppearance = Exclude<AppearancePreference, "system">

const listeners = new Set<() => void>()
let preference: AppearancePreference = "system"
let accent: AccentPreference = null
let initialized = false
let mediaQuery: MediaQueryList | null = null

export const getResolvedAppearance = (): ResolvedAppearance => {
  if (preference !== "system") return preference
  const prefersDark =
    mediaQuery?.matches ??
    (typeof matchMedia === "function" &&
      matchMedia("(prefers-color-scheme: dark)").matches)
  return prefersDark ? "dark" : "light"
}

const applyAppearance = (): void => {
  const resolved = getResolvedAppearance()
  document.documentElement.dataset.theme = resolved
  document.documentElement.style.colorScheme = resolved
}

const publish = (): void => {
  applyAppearance()
  listeners.forEach((listener) => listener())
}

export const initializeAppearance = (initial: AppearancePreference = "system", initialAccent: AccentPreference = null): void => {
  if (initialized) return
  initialized = true
  preference = initial
  accent = initialAccent
  injectPaletteCssVars(accent)
  mediaQuery = matchMedia("(prefers-color-scheme: dark)")
  mediaQuery.addEventListener("change", () => {
    if (preference === "system") publish()
  })
  applyAppearance()
}

export const setAppearancePreference = (next: AppearancePreference): void => {
  if (preference === next) return
  preference = next
  publish()
}

/** Recolors the window at once; saving the choice is the caller's. */
export const setAccentPreference = (next: AccentPreference): void => {
  if (accent === next) return
  accent = next
  injectPaletteCssVars(accent)
  listeners.forEach((listener) => listener())
}

export const getAccentPreference = (): AccentPreference => accent

export const getAppearancePreference = (): AppearancePreference => preference

export const subscribeAppearance = (listener: () => void): (() => void) => {
  listeners.add(listener)
  return () => listeners.delete(listener)
}

export const useAppearancePreference = (): AppearancePreference =>
  useSyncExternalStore(
    subscribeAppearance,
    getAppearancePreference,
    () => "system"
  )

export const useAccentPreference = (): AccentPreference =>
  useSyncExternalStore(subscribeAppearance, getAccentPreference, () => null)

export const useResolvedAppearance = (): ResolvedAppearance =>
  useSyncExternalStore(
    subscribeAppearance,
    getResolvedAppearance,
    () => "light",
  )

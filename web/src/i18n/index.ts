import { useMemo, useSyncExternalStore } from "react"
import { en, interpolate, placeholdersOf, type MessageKey, type MessageParams, type Messages } from "./messages/en"
import { ko } from "./messages/ko"

export { en, ko, placeholdersOf }
export type { MessageKey, MessageParams, Messages }

export const locales = ["en", "ko"] as const
export type Locale = (typeof locales)[number]

/** Each language in its own language, as a language picker shows them. */
export const localeNames: Record<Locale, string> = { en: "English", ko: "한국어" }

const catalogues: Record<Locale, Messages> = { en, ko }
export const messagesFor = (locale: Locale): Messages => catalogues[locale]

/** The base language of a BCP 47 tag, when Magnitude has a catalogue for it. */
export const normalizeLocale = (tag: string | null | undefined): Locale | null => {
  const base = tag?.trim().toLowerCase().split(/[-_]/)[0]
  return locales.find(locale => locale === base) ?? null
}

/** An explicit choice wins over the saved one, which wins over the first system language we support. */
export const resolveLocale = (choice: { explicit?: string | null; stored?: string | null; system?: readonly string[] }): Locale =>
  normalizeLocale(choice.explicit)
  ?? normalizeLocale(choice.stored)
  ?? choice.system?.map(normalizeLocale).find((locale): locale is Locale => locale !== null)
  ?? "en"

const storageKey = "magnitude:locale"

const readStored = (): string | null => {
  try { return globalThis.localStorage?.getItem(storageKey) ?? null } catch { return null }
}

const writeStored = (locale: Locale): void => {
  try { globalThis.localStorage?.setItem(storageKey, locale) } catch { /* Blocked storage only forgets the choice. */ }
}

const explicitFromUrl = (): string | null =>
  typeof location === "undefined" ? null : new URLSearchParams(location.search).get("lang")

const applyDocumentLanguage = (locale: Locale): void => {
  if (typeof document !== "undefined") document.documentElement.lang = locale
}

const listeners = new Set<() => void>()
let locale: Locale = "en"
let initialized = false

/** Reads the choice once: `?lang=`, then the saved preference, then the system's languages. */
export const initializeLocale = (): Locale => {
  if (!initialized) {
    initialized = true
    locale = resolveLocale({
      explicit: explicitFromUrl(),
      stored: readStored(),
      system: typeof navigator === "undefined" ? [] : navigator.languages,
    })
    applyDocumentLanguage(locale)
  }
  return locale
}

export const getLocale = (): Locale => locale

export const setLocale = (next: Locale): void => {
  initialized = true
  if (locale === next) return
  locale = next
  writeStored(next)
  applyDocumentLanguage(next)
  listeners.forEach(listener => listener())
}

export const subscribeLocale = (listener: () => void): (() => void) => {
  listeners.add(listener)
  return () => { listeners.delete(listener) }
}

export const useLocale = (): Locale =>
  useSyncExternalStore(subscribeLocale, getLocale, () => "en" as const)

/** A catalogue lookup that falls back to the source message, and finally to the key itself. */
export const translateMessage = (catalogue: Partial<Messages>, source: Messages, key: MessageKey, params?: MessageParams): string =>
  interpolate(catalogue[key] ?? source[key] ?? key, params)

export const translate = (target: Locale, key: MessageKey, params?: MessageParams): string =>
  translateMessage(messagesFor(target), en, key, params)

export type Translate = (key: MessageKey, params?: MessageParams) => string

export const translator = (target: Locale): Translate => (key, params) => translate(target, key, params)

export const useTranslate = (): Translate => {
  const active = useLocale()
  return useMemo(() => translator(active), [active])
}

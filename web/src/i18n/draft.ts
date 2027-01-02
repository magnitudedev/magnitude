import { useCallback, useSyncExternalStore } from "react"
import { resolveUiLocale, type UiLocale } from "@magnitudedev/client-common/application/contracts"
import uiKo from "./ui-ko.json"

export const en = {
  settings: "Settings", general: "General", language: "Language", system: "System",
  chat: "Chat", newChat: "New Chat", models: "Models", connections: "Connections",
  back: "Back", english: "English", korean: "Korean", workspace: "Workspace",
  dismissNavigation: "Dismiss navigation", expandSidebar: "Expand sidebar",
  expandSidebarUpdate: "Expand sidebar, update available", collapseSidebar: "Collapse sidebar",
  settingsSection: "Settings section", settingsSections: "Settings sections",
  appearance: "Appearance", skills: "Skills", storage: "Storage", network: "Network",
  usage: "Usage", about: "About",
} as const
export type MessageKey = keyof typeof en
export type Messages = Record<MessageKey, string>
export type MessageParams = Record<string, string | number>
export type Locale = UiLocale
export type LanguagePreference = "system" | Locale
export const ko: Messages = {
  settings: "설정", general: "일반", language: "언어", system: "시스템",
  chat: "채팅", newChat: "새 채팅", models: "모델", connections: "연결",
  back: "뒤로", english: "영어", korean: "한국어", workspace: "작업 공간",
  dismissNavigation: "탐색 닫기", expandSidebar: "사이드바 펼치기",
  expandSidebarUpdate: "사이드바 펼치기, 업데이트 사용 가능", collapseSidebar: "사이드바 접기",
  settingsSection: "설정 항목", settingsSections: "설정 항목",
  appearance: "모양", skills: "스킬", storage: "저장 공간", network: "네트워크",
  usage: "사용량", about: "정보",
}
export const resolveLocale = resolveUiLocale
export function translate(locale: Locale, key: MessageKey, params?: MessageParams): string {
  const message = locale === "ko" ? ko[key] || en[key] : en[key]
  return message.replace(/\{(\w+)\}/g, (placeholder, name: string) => params?.[name] === undefined ? placeholder : String(params[name]))
}
const storageKey = "magnitude.language"
const validPreference = (value: string | null): LanguagePreference => value === "ko" || value === "en" ? value : "system"
const readPreference = (): LanguagePreference => {
  try {
    return typeof window === "undefined" ? "system" : validPreference(window.localStorage.getItem(storageKey))
  } catch {
    return "system"
  }
}
let preference = readPreference()
const listeners = new Set<() => void>()
const notify = () => { for (const listener of listeners) listener() }
const subscribe = (listener: () => void) => {
  listeners.add(listener)
  return () => { listeners.delete(listener) }
}
const language = (): Locale => preference === "system"
  ? resolveLocale(typeof navigator === "undefined" ? [] : navigator.languages?.length ? navigator.languages : navigator.language ? [navigator.language] : [])
  : preference
const updateDocument = () => {
  if (typeof document !== "undefined") document.documentElement.lang = language()
}
export function setLanguagePreference(next: LanguagePreference): void {
  preference = validPreference(next)
  try {
    if (preference === "system") window.localStorage.removeItem(storageKey)
    else window.localStorage.setItem(storageKey, preference)
  } catch { /* The in-memory preference remains available if storage is blocked. */ }
  updateDocument()
  notify()
}
export function useLanguagePreference(): LanguagePreference {
  return useSyncExternalStore(subscribe, () => preference, () => "system" as const)
}
export const getUiLocale = language
export const subscribeUiLocale = subscribe

export function useLocale(): Locale {
  return useSyncExternalStore(subscribe, language, () => "en" as const)
}
if (typeof window !== "undefined") {
  window.addEventListener("languagechange", () => {
    if (preference === "system") { updateDocument(); notify() }
  })
  window.addEventListener("storage", event => {
    if (event.key === storageKey || event.key === null) { preference = readPreference(); updateDocument(); notify() }
  })
  updateDocument()
}

export type UiMessage = keyof typeof uiKo

/** Presentation-only text. Never use localized strings as protocol values, CSS selectors, or IDs. */
export function translateUi(locale: Locale, source: UiMessage, params?: MessageParams): string {
  const text = locale === "ko" ? uiKo[source] : source
  return text.replace(/\{(\w+)\}/g, (placeholder, name: string) => params?.[name] === undefined ? placeholder : String(params[name]))
}

export type UiTranslator = (source: UiMessage, params?: MessageParams) => string

export function useUiText(): UiTranslator {
  const locale = useLocale()
  return useCallback((source, params) => translateUi(locale, source, params), [locale])
}

/** Text-only component for pure JSX-producing helpers and class boundaries. */
export function UiText({ source, params }: { source: UiMessage; params?: MessageParams }): string {
  return useUiText()(source, params)
}

/** Adapt trusted first-party shared presentation templates; unknown text stays unchanged. */
export const sharedUiText = (trUi: UiTranslator) => (source: string, params?: MessageParams): string =>
  Object.hasOwn(uiKo, source) ? trUi(source as UiMessage, params) : source.replace(/\{(\w+)\}/g, (placeholder, name: string) => params?.[name] === undefined ? placeholder : String(params[name]))

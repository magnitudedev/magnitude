import { resolveUiLocale, type UiLocale } from "@magnitudedev/client-common/application/contracts"
import ko from "./native-ko.json"

export type NativeMessage = keyof typeof ko
export const nativeText = (locale: UiLocale, message: NativeMessage): string => locale === "ko" ? ko[message] : message

/** Only presentation labels, not model names, command strings, or permission state. */
export const knownNativeText = (locale: UiLocale, message: string): string => Object.hasOwn(ko, message) ? nativeText(locale, message as NativeMessage) : message

/** Retain an explicit renderer choice for the lifetime of the main process, including after runtime teardown. */
export const makeNativeLocale = (systemLanguages: () => readonly string[]) => {
  let selected: UiLocale | undefined
  const get = (): UiLocale => selected ?? resolveUiLocale(systemLanguages())
  return {
    get,
    set: (locale: UiLocale) => { selected = locale },
    showErrorBox: (show: (title: string, content: string) => void, title: string, content: string) => {
      const locale = get()
      show(knownNativeText(locale, title), knownNativeText(locale, content))
    },
  }
}

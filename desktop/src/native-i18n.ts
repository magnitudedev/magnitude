import type { UiLocale } from "@magnitudedev/client-common/application/contracts"
import ko from "./native-ko.json"

export type NativeMessage = keyof typeof ko
export const nativeText = (locale: UiLocale, message: NativeMessage): string => locale === "ko" ? ko[message] : message

/** Only presentation labels, not model names, command strings, or permission state. */
export const knownNativeText = (locale: UiLocale, message: string): string => Object.hasOwn(ko, message) ? nativeText(locale, message as NativeMessage) : message

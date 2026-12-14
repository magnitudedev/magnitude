import { afterEach, describe, expect, it } from "vitest"
import {
  en, getLocale, normalizeLocale, resolveLocale, setLocale, subscribeLocale, translate, translateMessage,
  type Locale, type MessageKey,
} from "./index"

afterEach(() => setLocale("en"))

describe("locale selection", () => {
  it("matches a regional or underscored tag to its base language", () => {
    expect(normalizeLocale("ko-KR")).toBe("ko")
    expect(normalizeLocale("KO_kr")).toBe("ko")
    expect(normalizeLocale("en-US")).toBe("en")
    expect(normalizeLocale("fr-FR")).toBeNull()
    expect(normalizeLocale(null)).toBeNull()
  })

  it("prefers an explicit choice, then the saved one, then the first supported system language", () => {
    expect(resolveLocale({ explicit: "ko", stored: "en", system: ["en-US"] })).toBe("ko")
    expect(resolveLocale({ stored: "ko", system: ["en-US"] })).toBe("ko")
    expect(resolveLocale({ system: ["fr-FR", "ko-KR", "en-US"] })).toBe("ko")
    expect(resolveLocale({ explicit: "fr", stored: "fr", system: ["fr-FR"] })).toBe("en")
  })

  it("translates, interpolates, and falls back to the source message", () => {
    expect(translate("en", "settings.theme")).toBe("Theme")
    expect(translate("ko", "settings.theme")).toBe("테마")
    expect(translate("ko", "settings.signOut.hint", { host: "example.test" })).toBe("이 브라우저는 example.test의 Magnitude를 제어합니다.")
    expect(translateMessage({}, en, "settings.theme")).toBe("Theme")
    expect(translateMessage({}, en, "missing.key" as MessageKey)).toBe("missing.key")
  })

  it("selects a locale at runtime and tells subscribers", () => {
    const seen: Locale[] = []
    const unsubscribe = subscribeLocale(() => seen.push(getLocale()))
    setLocale("ko")
    setLocale("ko")
    unsubscribe()
    setLocale("en")
    expect(seen).toEqual(["ko"])
    expect(getLocale()).toBe("en")
  })
})

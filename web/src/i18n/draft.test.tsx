import { afterEach, describe, expect, it, vi } from "vitest"
import { act, create } from "react-test-renderer"

const key = "magnitude.language"

afterEach(() => {
  vi.unstubAllGlobals()
  vi.resetModules()
})

async function setup(languages?: string[], language?: string, saved?: string) {
  const values = new Map<string, string>()
  if (saved) values.set(key, saved)
  const storage = {
    getItem: (name: string) => values.get(name) ?? null,
    setItem: (name: string, value: string) => values.set(name, value),
    removeItem: (name: string) => values.delete(name),
  }
  const window = Object.assign(new EventTarget(), { localStorage: storage })
  const document = { documentElement: { lang: "" } }
  const navigator = { languages, language }
  vi.stubGlobal("window", window)
  vi.stubGlobal("document", document)
  vi.stubGlobal("navigator", navigator)
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true)
  const i18n = await import("./draft")
  return { i18n, values, window, document, navigator }
}

describe("language preferences", () => {
  it("loads with missing browser languages and falls back to English", async () => {
    const { i18n, document } = await setup()
    expect(document.documentElement.lang).toBe("en")
    expect(i18n.resolveLocale([])).toBe("en")
  })

  it("detects supported languages in order and falls back to English", async () => {
    const { i18n } = await setup(["fr-FR", " KO_kr "])
    expect(i18n.resolveLocale(["fr-FR", " KO_kr "])).toBe("ko")
    expect(i18n.resolveLocale(["en-US", "ko-KR"])).toBe("en")
    expect(i18n.resolveLocale(["fr-FR"])).toBe("en")
    expect(i18n.translate("en", "language")).toBeTruthy()
  })

  it("persists explicit choices, follows system changes and updates hooks", async () => {
    const { i18n, values, window, document, navigator } = await setup(["ko-KR"])
    expect(document.documentElement.lang).toBe("ko")
    function Probe() {
      return <span>{i18n.useLanguagePreference()}:{i18n.useLocale()}</span>
    }
    let root: ReturnType<typeof create>
    await act(async () => { root = create(<Probe />) })
    expect(root!.toJSON()).toMatchObject({ children: ["system", ":", "ko"] })
    await act(async () => { i18n.setLanguagePreference("en") })
    expect(values.get(key)).toBe("en")
    expect(document.documentElement.lang).toBe("en")
    expect(root!.toJSON()).toMatchObject({ children: ["en", ":", "en"] })
    navigator.languages = ["ko-KR"]
    await act(async () => { window.dispatchEvent(new Event("languagechange")) })
    expect(document.documentElement.lang).toBe("en")
    await act(async () => { i18n.setLanguagePreference("system") })
    expect(values.has(key)).toBe(false)
    expect(root!.toJSON()).toMatchObject({ children: ["system", ":", "ko"] })
    navigator.languages = ["fr-FR"]
    await act(async () => { window.dispatchEvent(new Event("languagechange")) })
    expect(document.documentElement.lang).toBe("en")
    expect(root!.toJSON()).toMatchObject({ children: ["system", ":", "en"] })
    await act(async () => { root!.unmount() })
  })

  it("restores a stored preference over system language", async () => {
    const { document, i18n } = await setup(["ko-KR"], undefined, "en")
    expect(document.documentElement.lang).toBe("en")
    i18n.setLanguagePreference("ko")
    expect(document.documentElement.lang).toBe("ko")
  })
})

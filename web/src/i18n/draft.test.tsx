import uiKo from "./ui-ko.json"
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

  // Cold-loading the real component's dependency graph can take over 5s on busy CI workers.
  // Keep a separate, bounded budget for this integration test; all assertions still run.
  it("updates a real composer alert in place without changing the raw service message or its action", async () => {
    const { i18n } = await setup(["en-US"])
    const { ComposerAlert } = await import("../components/chat/composer-alert")
    const onDismiss = vi.fn()
    const raw = "Access denied: C:\\test\\model.gguf"
    let root: ReturnType<typeof create>
    await act(async () => { root = create(<ComposerAlert text={raw} onDismiss={onDismiss} />) })
    expect(root!.root.findByType("button").props["aria-label"]).toBe("Dismiss notice")
    await act(async () => { i18n.setLanguagePreference("ko") })
    expect(root!.root.findByType("button").props["aria-label"]).toBe("알림 닫기")
    expect(root!.root.findByType("span").children).toEqual([raw])
    root!.root.findByType("button").props.onClick()
    expect(onDismiss).toHaveBeenCalledTimes(1)
    await act(async () => { i18n.setLanguagePreference("en") })
    expect(root!.root.findByType("button").props["aria-label"]).toBe("Dismiss notice")
    await act(async () => { root!.unmount() })
  }, 15_000)

})

describe("Korean presentation catalog", () => {
  it("keeps every placeholder and rejects empty or corrupted translations", async () => {
    const { i18n } = await setup(["ko-KR"])
    const fields = (text: string) => [...text.matchAll(/\{(\w+)\}/g)].map(match => match[1]).sort()
    for (const [source, translation] of Object.entries(uiKo)) {
      expect(translation.trim(), source).not.toBe("")
      expect(translation, source).not.toContain("\uFFFD")
      expect(fields(translation), source).toEqual(fields(source))
      const params = Object.fromEntries(fields(source).map(field => [field, "VALUE_" + field]))
      const en = i18n.translateUi("en", source as keyof typeof uiKo, params)
      const ko = i18n.translateUi("ko", source as keyof typeof uiKo, params)
      for (const field of fields(source)) {
        expect(en, source).toContain(params[field])
        expect(ko, source).toContain(params[field])
      }
    }
  })
})

it("localizes upload limits without changing user filenames or acceptance rules", async () => {
  const { i18n } = await setup(["ko-KR"])
  const { uploadProblem } = await import("@magnitudedev/client-common")
  const { Option } = await import("effect")
  const tr = i18n.sharedUiText((source, params) => i18n.translateUi("ko", source, params))
  const name = "huge {literal}.png"
  expect(uploadProblem([], { name, size: 9 * 1024 * 1024, image: true }, tr))
    .toEqual(Option.some(name + "의 크기가 이미지 최대 용량인 8 MB를 초과하여 첨부하지 않았습니다."))
  expect(uploadProblem([], { name, size: 10, image: true }, tr)).toEqual(Option.none())
})
it("localizes structured tool activity and keeps command and diagnostic data unmodified", async () => {
  const { i18n } = await setup(["ko-KR"])
  const { toolLine, thoughtLabel } = await import("@magnitudedev/client-common")
  const { Option } = await import("effect")
  const tr = i18n.sharedUiText((source, params) => i18n.translateUi("ko", source, params))
  const command = "echo {literal}"
  const line = toolLine({ id: "test" as never, name: "shell", input: JSON.stringify({ command }), started: Option.some(0), end: Option.none() }, tr)
  expect(line.label).toBe("실행 중")
  expect(Option.getOrThrow(line.target)).toBe(command)
  expect(line.kind).toBe("shell")
  expect(thoughtLabel(500, false, tr)).toBe("1초 미만 추론함")
  const path = "/synthetic/{name}.txt"
  const read = toolLine({ id: "test-read" as never, name: "read", input: JSON.stringify({ path }), started: Option.some(0), end: Option.none() }, tr)
  expect(read.label).toBe("읽는 중")
  expect(Option.getOrThrow(read.path)).toBe(path)
})
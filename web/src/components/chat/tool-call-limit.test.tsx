import { translateUi, type UiTranslator } from "../../i18n/draft"
import { renderToStaticMarkup } from "react-dom/server"
import { act, create } from "react-test-renderer"
import { afterEach, describe, expect, it, vi } from "vitest"
import { Result } from "@effect-atom/atom-react"
import { ServerSettingsFailed, type MaxToolCallsPerTurnSettings } from "@magnitudedev/sdk"
import {
  buildToolCallLimitOptions,
  parseToolCallLimitValue,
  ToolCallLimitRow,
  ToolCallLimitRowView,
  toolCallLimitValue,
  UNLIMITED_TOOL_CALLS_VALUE,
} from "./tool-call-limit"

const fake = vi.hoisted(() => {
  const atoms = { get: { atom: "getMaxToolCalls" }, set: { atom: "setMaxToolCalls" } }
  return {
    atoms,
    settings: { current: undefined as unknown },
    setResult: { current: undefined as unknown },
    setSpy: vi.fn(),
    client: {
      Configuration: {
        GetMaxToolCallsPerTurn: () => atoms.get,
        SetMaxToolCallsPerTurn: atoms.set,
      },
    },
  }
})

vi.mock("@magnitudedev/client-common", async importOriginal => ({
  ...await importOriginal<typeof import("@magnitudedev/client-common")>(),
  useAgentClient: () => fake.client,
}))

vi.mock("@effect-atom/atom-react", async importOriginal => {
  const original = await importOriginal<typeof import("@effect-atom/atom-react")>()
  return {
    ...original,
    useAtomValue: (atom: unknown) =>
      atom === fake.atoms.get
        ? { result: fake.settings.current }
        : atom === fake.atoms.set
        ? (fake.setResult.current ?? original.Result.initial())
        : original.Result.initial(),
    useAtomSet: () => fake.setSpy,
  }
})

const renderView = (
  settings: Result.Result<MaxToolCallsPerTurnSettings, unknown>,
  options: { saving?: boolean; errorMessage?: string } = {},
) => renderToStaticMarkup(
  <ToolCallLimitRowView
    settings={settings}
    saving={options.saving ?? false}
    errorMessage={options.errorMessage}
    onChange={() => {}}
  />,
)

afterEach(() => {
  fake.settings.current = undefined
  fake.setResult.current = undefined
  fake.setSpy.mockReset()
})

describe("tool-call limit options", () => {
  it("lists presets and Unlimited in order and preserves custom hand-edited limits", () => {
    expect(buildToolCallLimitOptions(100)).toEqual([
      { value: "25", label: "25 calls" },
      { value: "50", label: "50 calls" },
      { value: "100", label: "100 (default)" },
      { value: "250", label: "250 calls" },
      { value: "500", label: "500 calls" },
      { value: "1000", label: "1,000 calls" },
      { value: UNLIMITED_TOOL_CALLS_VALUE, label: "Unlimited" },
    ])
    expect(buildToolCallLimitOptions(5)[0]).toEqual({ value: "5", label: "5 calls" })
    expect(buildToolCallLimitOptions(1)[0]).toEqual({ value: "1", label: "1 call" })
  })

  it("round-trips preset, custom, and Unlimited values", () => {
    expect(toolCallLimitValue(100)).toBe("100")
    expect(toolCallLimitValue(null)).toBe("unlimited")
    expect(parseToolCallLimitValue("250")).toBe(250)
    expect(parseToolCallLimitValue("unlimited")).toBeNull()
    expect(parseToolCallLimitValue("0")).toBeUndefined()
    expect(parseToolCallLimitValue("100001")).toBeUndefined()
    expect(parseToolCallLimitValue("abc")).toBeUndefined()
  })
})

describe("ToolCallLimitRow", () => {
  it("renders default, custom, and Unlimited selections", () => {
    const defaultHtml = renderView(Result.success({ maxToolCallsPerTurn: 100 }))
    expect(defaultHtml).toContain("Tool calls per turn")
    expect(defaultHtml).toContain("100 (default)")

    const unlimitedHtml = renderView(Result.success({ maxToolCallsPerTurn: null }))
    expect(unlimitedHtml).toContain("Unlimited")

    const customHtml = renderView(Result.success({ maxToolCallsPerTurn: 75 }))
    expect(customHtml).toContain("75 calls")
  })

  it("wires ToolCallLimitRow to SetMaxToolCallsPerTurn and ServerSettingsFailed messages", async () => {
    fake.settings.current = Result.success({ maxToolCallsPerTurn: 100 })
    fake.setResult.current = Result.fail(new ServerSettingsFailed({ message: "Config is read-only" }))
    vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true)
    let rendered: ReturnType<typeof create> | undefined
    try {
      await act(async () => { rendered = create(<ToolCallLimitRow />) })
      const row = rendered!.root.findByType(ToolCallLimitRowView)
      expect(row.props.errorMessage).toBe("Config is read-only")
      row.props.onChange(250)
      expect(fake.setSpy).toHaveBeenCalledWith({ maxToolCallsPerTurn: 250 })
      row.props.onChange(null)
      expect(fake.setSpy).toHaveBeenCalledWith({ maxToolCallsPerTurn: null })
    } finally {
      if (rendered) await act(async () => rendered!.unmount())
      vi.unstubAllGlobals()
    }
  })
})

it("renders Korean tool-call labels without altering any selectable value", () => {
  const ko: UiTranslator = (source, params) => translateUi("ko", source, params)
  const en = buildToolCallLimitOptions(75)
  const localized = buildToolCallLimitOptions(75, ko)
  expect(localized.map(x => x.value)).toEqual(en.map(x => x.value))
  expect(localized.find(x => x.value === "75")?.label).toBe("75회 호출")
  expect(localized.find(x => x.value === "100")?.label).toBe("100 (기본값)")
  expect(localized.at(-1)?.label).toBe("제한 없음")
})

import { renderToStaticMarkup } from "react-dom/server"
import { act, create } from "react-test-renderer"
import { afterEach, describe, expect, it, vi } from "vitest"
import { Result } from "@effect-atom/atom-react"
import { ServerSettingsFailed, type ModelIdleTimeoutMinutes, type ModelIdleTimeoutSettings } from "@magnitudedev/sdk"
import {
  buildIdleTimeoutOptions,
  idleTimeoutValue,
  ModelIdleTimeoutRow,
  ModelIdleTimeoutRowView,
  NEVER_VALUE,
  parseIdleTimeoutValue,
} from "./model-idle-timeout"

const fake = vi.hoisted(() => {
  const atoms = { get: { atom: "getIdleTimeout" }, set: { atom: "setIdleTimeout" } }
  return {
    atoms,
    settings: { current: undefined as unknown },
    setResult: { current: undefined as unknown },
    setSpy: vi.fn(),
    client: {
      Configuration: {
        GetModelIdleTimeout: () => atoms.get,
        SetModelIdleTimeout: atoms.set,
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
  settings: Result.Result<ModelIdleTimeoutSettings, unknown>,
  options: { saving?: boolean; errorMessage?: string } = {},
) => renderToStaticMarkup(
  <ModelIdleTimeoutRowView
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

describe("model idle timeout options", () => {
  it("lists the standard presets and Never in order", () => {
    expect(buildIdleTimeoutOptions(60)).toEqual([
      { value: "15", label: "15 minutes" },
      { value: "30", label: "30 minutes" },
      { value: "60", label: "1 hour" },
      { value: "120", label: "2 hours" },
      { value: "240", label: "4 hours" },
      { value: NEVER_VALUE, label: "Never" },
    ])
    expect(buildIdleTimeoutOptions(null)).toEqual(buildIdleTimeoutOptions(60))
  })

  it("preserves hand-edited custom minute values in numeric order", () => {
    expect(buildIdleTimeoutOptions(90)).toEqual([
      { value: "15", label: "15 minutes" },
      { value: "30", label: "30 minutes" },
      { value: "60", label: "1 hour" },
      { value: "90", label: "90 minutes" },
      { value: "120", label: "2 hours" },
      { value: "240", label: "4 hours" },
      { value: NEVER_VALUE, label: "Never" },
    ])
    expect(buildIdleTimeoutOptions(1)[0]).toEqual({ value: "1", label: "1 minute" })
  })

  it("round-trips preset and Never select values", () => {
    expect(idleTimeoutValue(60)).toBe("60")
    expect(idleTimeoutValue(null)).toBe("never")
    expect(parseIdleTimeoutValue("60")).toBe(60)
    expect(parseIdleTimeoutValue("90")).toBe(90)
    expect(parseIdleTimeoutValue("never")).toBeNull()
    expect(parseIdleTimeoutValue("0")).toBeUndefined()
    expect(parseIdleTimeoutValue("65536")).toBeUndefined()
    expect(parseIdleTimeoutValue("abc")).toBeUndefined()
  })
})

describe("ModelIdleTimeoutRow", () => {
  it("renders the default 1 hour selection, Never, and custom hand-edited minutes", () => {
    const hourHtml = renderView(Result.success({ minutes: 60 }))
    expect(hourHtml).toContain("Unload idle models")
    expect(hourHtml).toContain("Frees memory after a model sits unused.")
    expect(hourHtml).toContain("1 hour")

    const neverHtml = renderView(Result.success({ minutes: null }))
    expect(neverHtml).toContain("Never")

    const customHtml = renderView(Result.success({ minutes: 90 }))
    expect(customHtml).toContain("90 minutes")
  })

  it("disables the select while saving and surfaces read or save errors", () => {
    const savingHtml = renderView(Result.success({ minutes: 30 }), { saving: true })
    expect(savingHtml).toContain("disabled")

    const readErrHtml = renderView(Result.fail(new Error("boom")))
    expect(readErrHtml).toContain("Couldn’t read the idle unload setting")

    const saveErrHtml = renderView(Result.success({ minutes: 60 }), { errorMessage: "Engine refused timeout" })
    expect(saveErrHtml).toContain("The idle unload setting wasn’t saved")
    expect(saveErrHtml).toContain("Engine refused timeout")
  })

  it("wires ModelIdleTimeoutRow to SetModelIdleTimeout and ServerSettingsFailed messages", async () => {
    fake.settings.current = Result.success({ minutes: 60 })
    fake.setResult.current = Result.fail(new ServerSettingsFailed({ message: "Disk read-only" }))
    vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true)
    let rendered: ReturnType<typeof create> | undefined
    try {
      await act(async () => { rendered = create(<ModelIdleTimeoutRow />) })
      const row = rendered!.root.findByType(ModelIdleTimeoutRowView)
      expect(row.props.errorMessage).toBe("Disk read-only")
      row.props.onChange(null)
      expect(fake.setSpy).toHaveBeenCalledWith({ minutes: null })
      row.props.onChange(15)
      expect(fake.setSpy).toHaveBeenCalledWith({ minutes: 15 })
    } finally {
      if (rendered) await act(async () => rendered!.unmount())
      vi.unstubAllGlobals()
    }
  })
})

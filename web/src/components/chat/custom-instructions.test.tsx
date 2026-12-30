import { renderToStaticMarkup } from "react-dom/server"
import { act, create, type ReactTestRenderer } from "react-test-renderer"
import { Option } from "effect"
import { afterEach, describe, expect, it, vi } from "vitest"
import { Result } from "@effect-atom/atom-react"
import {
  MAX_CHAT_PROMPT_LENGTH,
  ServerSettingsFailed,
  type ChatInstructionsSettings,
} from "@magnitudedev/sdk"
import { CustomInstructionsRow, CustomInstructionsRowView } from "./custom-instructions"

const fake = vi.hoisted(() => {
  const atoms = { get: { atom: "getChatInstructions" }, set: { atom: "setChatInstructions" } }
  return {
    atoms,
    settings: { current: undefined as unknown },
    setResult: { current: undefined as unknown },
    setSpy: vi.fn(),
    client: {
      Configuration: {
        GetChatInstructions: () => atoms.get,
        SetChatInstructions: atoms.set,
      },
    },
  }
})

vi.mock("@magnitudedev/client-common", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@magnitudedev/client-common")>()),
  useAgentClient: () => fake.client,
}))

vi.mock("@effect-atom/atom-react", async (importOriginal) => {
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
  settings: Result.Result<ChatInstructionsSettings, unknown>,
  options: { saving?: boolean; errorMessage?: string } = {},
) =>
  renderToStaticMarkup(
    <CustomInstructionsRowView
      settings={settings}
      saving={options.saving ?? false}
      errorMessage={options.errorMessage}
      onSave={() => {}}
    />,
  )

afterEach(() => {
  fake.settings.current = undefined
  fake.setResult.current = undefined
  fake.setSpy.mockReset()
})

describe("CustomInstructionsRow", () => {
  it("renders empty default state without Clear button or base-override note", () => {
    const html = renderView(
      Result.success({ instructions: Option.none(), hasSystemPromptOverride: false }),
    )
    expect(html).toContain("Custom instructions")
    expect(html).toContain("Saves automatically")
    expect(html).toContain(`maxLength="${MAX_CHAT_PROMPT_LENGTH}"`)
    expect(html).not.toContain(">Clear<")
    expect(html).not.toContain("chatSystemPrompt")
  })

  it("renders saved instructions with Saved status and Clear button", () => {
    const html = renderView(
      Result.success({
        instructions: Option.some("Always respond concisely."),
        hasSystemPromptOverride: false,
      }),
    )
    expect(html).toContain("Always respond concisely.")
    expect(html).toContain("Saved")
    expect(html).toContain(">Clear<")
    expect(html).not.toContain("chatSystemPrompt")
  })

  it("shows a subtle note when chatSystemPrompt override is active in config.json", () => {
    const html = renderView(
      Result.success({
        instructions: Option.none(),
        hasSystemPromptOverride: true,
      }),
    )
    expect(html).toContain("chatSystemPrompt")
    expect(html).toContain("config.json")
    expect(html).toContain("appended to it")
  })

  it("shows error notice when saving fails or reading fails", () => {
    const saveErrorHtml = renderView(
      Result.success({ instructions: Option.none(), hasSystemPromptOverride: false }),
      { errorMessage: "Config is read-only" },
    )
    expect(saveErrorHtml).toContain("Not saved")
    expect(saveErrorHtml).toContain("Config is read-only")

    const readErrorHtml = renderView(Result.fail(new Error("boom")))
    expect(readErrorHtml).toContain("Couldn’t read custom instructions")
  })

  it("wires CustomInstructionsRow to SetChatInstructions and ServerSettingsFailed messages", async () => {
    fake.settings.current = Result.success({
      instructions: Option.some("Be brief."),
      hasSystemPromptOverride: true,
    })
    fake.setResult.current = Result.fail(new ServerSettingsFailed({ message: "Disk full" }))
    vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true)
    let rendered: ReturnType<typeof create> | undefined
    try {
      await act(async () => { rendered = create(<CustomInstructionsRow />) })
      const row = rendered!.root.findByType(CustomInstructionsRowView)
      expect(row.props.errorMessage).toBe("Disk full")
      row.props.onSave(Option.some("Prefer TypeScript."))
      expect(fake.setSpy).toHaveBeenCalledWith({ instructions: Option.some("Prefer TypeScript.") })
      row.props.onSave(Option.none())
      expect(fake.setSpy).toHaveBeenCalledWith({ instructions: Option.none() })
    } finally {
      if (rendered) await act(async () => rendered!.unmount())
      vi.unstubAllGlobals()
    }
  })

  it("keeps a trailing space while typing goes on after an autosave", async () => {
    vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true)
    vi.useFakeTimers()
    const onSave = vi.fn()
    const view = (instructions: Option.Option<string>, saving = false) => (
      <CustomInstructionsRowView
        settings={Result.success({ instructions, hasSystemPromptOverride: false })}
        saving={saving}
        errorMessage={undefined}
        onSave={onSave}
      />
    )
    let renderer!: ReactTestRenderer
    const box = () => renderer.root.findByType("textarea")
    try {
      await act(async () => { renderer = create(view(Option.none())) })
      await act(async () => box().props.onChange({ target: { value: "Always " } }))
      await act(async () => { vi.runAllTimers() })
      expect(onSave).toHaveBeenLastCalledWith(Option.some("Always"))
      // The save settles first; the reread of the trimmed text arrives after it.
      await act(async () => renderer.update(view(Option.none(), true)))
      await act(async () => renderer.update(view(Option.none())))
      await act(async () => renderer.update(view(Option.some("Always"))))
      expect(box().props.value).toBe("Always ")
      // Instructions changed elsewhere still replace what is shown.
      await act(async () => renderer.update(view(Option.some("Be brief."))))
      expect(box().props.value).toBe("Be brief.")
    } finally {
      await act(async () => renderer.unmount())
      vi.useRealTimers()
      vi.unstubAllGlobals()
    }
  })
})

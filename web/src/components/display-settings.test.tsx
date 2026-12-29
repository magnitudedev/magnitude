import { readFileSync } from "node:fs"
import { fileURLToPath } from "node:url"
import { renderToStaticMarkup } from "react-dom/server"
import { act, create } from "react-test-renderer"
import { Option } from "effect"
import { afterEach, describe, expect, it, vi } from "vitest"
import { Result } from "@effect-atom/atom-react"
import { ServerSettingsFailed, type ChatFontSize, type ChatFontSizeSettings } from "@magnitudedev/sdk"
import { DEFAULT_UI_ZOOM, MAX_UI_ZOOM, MIN_UI_ZOOM } from "@magnitudedev/sdk/desktop-host"
import {
  ChatFontSizeRow,
  ChatFontSizeRowView,
  UiZoomRow,
  UiZoomRowView,
} from "./display-settings"
import { SessionProvider } from "../session"
import { getUiZoom, initializeUiZoom, setUiZoom, subscribeUiZoom } from "../stores/ui-zoom-store"

const fake = vi.hoisted(() => {
  const atoms = { get: { atom: "getChatFontSize" }, set: { atom: "setChatFontSize" } }
  return {
    atoms,
    settings: { current: undefined as unknown },
    setResult: { current: undefined as unknown },
    setSpy: vi.fn(),
    session: {
      zoom: undefined as unknown,
      clientWindow: undefined as unknown,
    },
    client: {
      Configuration: {
        GetChatFontSize: () => atoms.get,
        SetChatFontSize: atoms.set,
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

afterEach(() => {
  fake.settings.current = undefined
  fake.setResult.current = undefined
  fake.setSpy.mockReset()
  fake.session.zoom = Option.none()
  fake.session.clientWindow = Option.none()
  initializeUiZoom(DEFAULT_UI_ZOOM)
})

describe("UiZoomRow", () => {
  it("hides itself when host.zoom is None (browser) and renders when host.zoom is Some (desktop)", () => {
    const browserHtml = renderToStaticMarkup(
      <SessionProvider session={{ zoom: Option.none(), clientWindow: Option.none() } as never}>
        <UiZoomRow />
      </SessionProvider>,
    )
    expect(browserHtml).toBe("")

    const desktopHtml = renderToStaticMarkup(
      <SessionProvider session={{
        zoom: Option.some({ read: undefined, save: () => undefined, changes: undefined }),
        clientWindow: Option.some({ platform: "darwin" }),
      } as never}>
        <UiZoomRow />
      </SessionProvider>,
    )
    expect(desktopHtml).toContain("Interface zoom")
    expect(desktopHtml).toContain("100%")
  })

  it("renders zoom controls with Reset hidden at 100% and shown when zoomed", () => {
    const atDefault = renderToStaticMarkup(
      <UiZoomRowView zoom={1} platform="darwin" saving={false} saveError={undefined} readError={null} onSave={() => {}} />,
    )
    expect(atDefault).toContain("Interface zoom")
    expect(atDefault).toContain("100%")
    expect(atDefault).toContain("⌘+, ⌘-, ⌘0")
    expect(atDefault).not.toContain(">Reset<")

    const zoomed = renderToStaticMarkup(
      <UiZoomRowView zoom={1.2} platform="win32" saving={false} saveError={undefined} readError={null} onSave={() => {}} />,
    )
    expect(zoomed).toContain("120%")
    expect(zoomed).toContain("Ctrl++, Ctrl+-, Ctrl+0")
    expect(zoomed).toContain(">Reset<")
  })

  it("disables Zoom out at MIN_UI_ZOOM and Zoom in at MAX_UI_ZOOM, and shows errors", () => {
    const atMin = renderToStaticMarkup(
      <UiZoomRowView zoom={MIN_UI_ZOOM} saving={false} saveError={undefined} readError={null} onSave={() => {}} />,
    )
    expect(atMin).toMatch(/<button[^>]*disabled=""[^>]*aria-label="Zoom out"/)
    expect(atMin).not.toMatch(/<button[^>]*disabled=""[^>]*aria-label="Zoom in"/)

    const atMax = renderToStaticMarkup(
      <UiZoomRowView zoom={MAX_UI_ZOOM} saving={false} saveError={undefined} readError={null} onSave={() => {}} />,
    )
    expect(atMax).toMatch(/<button[^>]*disabled=""[^>]*aria-label="Zoom in"/)
    expect(atMax).not.toMatch(/<button[^>]*disabled=""[^>]*aria-label="Zoom out"/)

    const withSaveError = renderToStaticMarkup(
      <UiZoomRowView zoom={1} saving={false} saveError="Disk read-only" readError={null} onSave={() => {}} />,
    )
    expect(withSaveError).toContain("Your interface zoom wasn’t saved")
    expect(withSaveError).toContain("Disk read-only")

    const withReadError = renderToStaticMarkup(
      <UiZoomRowView zoom={1} saving={false} saveError={undefined} readError="Invalid zoom" onSave={() => {}} />,
    )
    expect(withReadError).toContain("Couldn’t read your saved interface zoom")
  })

  it("syncs --ui-zoom CSS custom property and subscribers in ui-zoom-store", () => {
    const props = new Map<string, string>()
    vi.stubGlobal("document", {
      documentElement: {
        style: {
          setProperty: (k: string, v: string) => { props.set(k, v) },
        },
      },
    })
    try {
      const listener = vi.fn()
      const unsubscribe = subscribeUiZoom(listener)
      initializeUiZoom(1.1)
      expect(getUiZoom()).toBe(1.1)
      expect(props.get("--ui-zoom")).toBe("1.1")
      setUiZoom(1.3)
      expect(getUiZoom()).toBe(1.3)
      expect(props.get("--ui-zoom")).toBe("1.3")
      expect(listener).toHaveBeenCalledTimes(2)
      unsubscribe()
    } finally {
      vi.unstubAllGlobals()
    }
  })
})

describe("ChatFontSizeRow", () => {
  const renderView = (
    settings: Result.Result<ChatFontSizeSettings, unknown>,
    options: { saving?: boolean; errorMessage?: string } = {},
  ) =>
    renderToStaticMarkup(
      <ChatFontSizeRowView
        settings={settings}
        saving={options.saving ?? false}
        errorMessage={options.errorMessage}
        onChange={() => {}}
      />,
    )

  it("renders all four size buttons with the active preset pressed", () => {
    const html = renderView(Result.success({ chatFontSize: "large" }))
    expect(html).toContain("Text size")
    expect(html).toContain(">Small<")
    expect(html).toContain(">Default<")
    expect(html).toContain(">Large<")
    expect(html).toContain(">Extra Large<")
    expect(html).toMatch(/aria-pressed="true"[^>]*>Large</)
    expect(html).toMatch(/aria-pressed="false"[^>]*>Default</)
  })

  it("shows error notices on save or read failure", () => {
    const saveError = renderView(Result.success({ chatFontSize: "default" }), { errorMessage: "Config locked" })
    expect(saveError).toContain("Your text size wasn’t saved")
    expect(saveError).toContain("Config locked")

    const readError = renderView(Result.fail(new Error("boom")))
    expect(readError).toContain("Couldn’t read your saved text size")
  })

  it("wires ChatFontSizeRow to SetChatFontSize and ServerSettingsFailed messages", async () => {
    fake.settings.current = Result.success({ chatFontSize: "default" })
    fake.setResult.current = Result.fail(new ServerSettingsFailed({ message: "Permission denied" }))
    vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true)
    let rendered: ReturnType<typeof create> | undefined
    try {
      await act(async () => { rendered = create(<ChatFontSizeRow />) })
      const row = rendered!.root.findByType(ChatFontSizeRowView)
      expect(row.props.errorMessage).toBe("Permission denied")
      row.props.onChange("xlarge")
      expect(fake.setSpy).toHaveBeenCalledWith({ chatFontSize: "xlarge" })
    } finally {
      if (rendered) await act(async () => rendered!.unmount())
      vi.unstubAllGlobals()
    }
  })
})

describe("chat font size and desktop zoom CSS rules", () => {
  const css = readFileSync(fileURLToPath(new URL("../styles/tailwind.css", import.meta.url)), "utf8")

  it("defines all four chat font size tokens and keeps default identical to responsive clamp", () => {
    expect(css).toContain('[data-chat-font-size="small"] { --chat-font-size: 13px; --chat-font-scale: 0.9; }')
    expect(css).toContain('[data-chat-font-size="default"] { --chat-font-size: clamp(14px, calc(12px + .5cqw), 15px); --chat-font-scale: 1; }')
    expect(css).toContain('[data-chat-font-size="large"] { --chat-font-size: 16px; --chat-font-scale: 1.1; }')
    expect(css).toContain('[data-chat-font-size="xlarge"] { --chat-font-size: 18px; --chat-font-scale: 1.22; }')
  })

  it("keeps composer textarea and mention backdrop on one shared metric rule", () => {
    expect(css).toContain(".chat-composer :is(.chat-input,.chat-input-backdrop) {font-size:var(--chat-font-size,clamp(14px,calc(12px + .5cqw),15px));line-height:1.6}")
  })

  it("compensates macOS traffic-light and Windows caption clearances by --ui-zoom", () => {
    expect(css).toContain("--toggle-x:calc(82px / var(--ui-zoom, 1))")
    expect(css).toContain("--caption:calc(144px / var(--ui-zoom, 1))")
  })
})

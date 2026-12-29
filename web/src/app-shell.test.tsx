import { renderToStaticMarkup } from "react-dom/server"
import { afterAll, describe, expect, it, vi } from "vitest"

const target = new EventTarget()
vi.stubGlobal("window", target)
vi.stubGlobal("document", Object.assign(new EventTarget(), { visibilityState: "visible", documentElement: { lang: "" } }))

const { AppShell } = await import("./app")

afterAll(() => {
  vi.unstubAllGlobals()
})

describe("AppShell", () => {
  it("places the toggle after the draggable headers and New Chat above navigation on every page", () => {
    for (const page of ["models", "chat", "connections"] as const) {
      const html = renderToStaticMarkup(<AppShell page={page} platform="darwin"><div /></AppShell>)
      expect(html.indexOf('aria-label="Collapse sidebar"')).toBeGreaterThan(html.indexOf("</main>"))
      expect(html).toMatch(/<nav [^>]+>.*<svg.*<\/svg>New Chat<\/button>.*aria-label="Chat".*<\/nav>/)
      expect(html).toContain('aria-controls="workspace-sidebar"')
      expect(html).toContain('id="workspace-sidebar"')
      expect(html).toContain('</nav><div class="flex min-h-0 min-w-0 flex-1 flex-col"')
      expect(html).toContain('aria-label="Resize sidebar"')
      expect(html.indexOf('aria-label="Resize sidebar"')).toBeGreaterThan(html.indexOf("</main>"))
      expect(html).toContain("--chat-max-width:760px")
      expect(html).toContain('data-chat-font-size="default"')
      for (const label of ["Chat", "Models", "Connections", "Settings"]) expect(html).toContain('aria-label="' + label + '"')
      expect(html).not.toContain(">Docs<")
    }
    for (const size of ["small", "default", "large", "xlarge"] as const) {
      const html = renderToStaticMarkup(<AppShell page="chat" chatFontSize={size} platform="darwin"><div /></AppShell>)
      expect(html).toContain(`data-chat-font-size="${size}"`)
    }
  })
})

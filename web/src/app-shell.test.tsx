import { renderToStaticMarkup } from "react-dom/server"
import { afterAll, describe, expect, it, vi } from "vitest"

const target = new EventTarget()
vi.stubGlobal("window", target)
vi.stubGlobal("document", Object.assign(new EventTarget(), { visibilityState: "visible" }))

const { AppShell } = await import("./app")

afterAll(() => {
  vi.unstubAllGlobals()
})

describe("AppShell", () => {
  it("keeps the sidebar toggle outside the sliding navigation on every page", () => {
    for (const page of ["models", "chat", "connections"] as const) {
      const html = renderToStaticMarkup(<AppShell page={page} platform="darwin"><div /></AppShell>)
      expect(html.indexOf('aria-label="Collapse sidebar"')).toBeLessThan(html.indexOf("<nav"))
      expect(html).toContain('aria-controls="workspace-sidebar"')
      expect(html).toContain('id="workspace-sidebar"')
      for (const label of ["New Chat", "Chat", "Models", "Connections", "Settings"]) expect(html).toContain('aria-label="' + label + '"')
      expect(html).not.toContain(">Docs<")
    }
  })
})

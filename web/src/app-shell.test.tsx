import { renderToStaticMarkup } from "react-dom/server"
import { afterAll, describe, expect, it, vi } from "vitest"

const target = new EventTarget()
vi.stubGlobal("window", target)
vi.stubGlobal("document", Object.assign(new EventTarget(), { visibilityState: "visible", documentElement: { lang: "" } }))

const { AppShell, NetworkEndpointRow } = await import("./app")
const { translateUi } = await import("./i18n/draft")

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

describe("network endpoint instructions", () => {
  const authenticated = "Use this as the OpenAI-compatible base URL on other devices, with the API key above. Anthropic-compatible apps use /inference/anthropic on the same address."
  const keyless = "Use this as the OpenAI-compatible base URL on other devices. Anthropic-compatible apps use /inference/anthropic on the same address."

  for (const locale of ["en", "ko"] as const) {
    it(`renders the correct authentication hint and endpoint in ${locale}`, () => {
      const trUi = (source: Parameters<typeof translateUi>[1], params?: Parameters<typeof translateUi>[2]) => translateUi(locale, source, params)
      for (const requireApiKey of [true, false]) {
        const html = renderToStaticMarkup(<NetworkEndpointRow address="192.0.2.31" settings={{ requireApiKey, port: 10100, tls: false }} trUi={trUi} />)
        expect(html).toContain(trUi(requireApiKey ? authenticated : keyless))
        expect(html).not.toContain(trUi(requireApiKey ? keyless : authenticated))
        expect(html).not.toContain(trUi("All interfaces"))
        expect(html).toContain("/inference/anthropic")
        expect(html).toContain("http://192.0.2.31:10100/inference/v1")
      }
    })
  }

  it("preserves HTTPS and IPv6 formatting independently of the key requirement", () => {
    const trUi = (source: Parameters<typeof translateUi>[1], params?: Parameters<typeof translateUi>[2]) => translateUi("en", source, params)
    for (const requireApiKey of [true, false]) {
      const html = renderToStaticMarkup(<NetworkEndpointRow address="2001:db8::2" settings={{ requireApiKey, port: 10443, tls: true }} trUi={trUi} />)
      expect(html).toContain("https://[2001:db8::2]:10443/inference/v1")
    }
  })
})

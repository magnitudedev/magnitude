import { Effect } from "effect"
import { describe, expect, it, vi } from "vitest"
import {
  configureElectronProxy,
  electronProxyConfigFromEnvironment,
  makeElectronProxyAuthHandler,
  type ElectronLoginHandler,
} from "./proxy"

describe("desktop proxy integration", () => {
  it("strips credentials from Chromium proxyRules while preserving loopback bypass rules", () => {
    const config = electronProxyConfigFromEnvironment({
      HTTP_PROXY: "http://alice:s%40cret@proxy.corp:8080",
      HTTPS_PROXY: "http://alice:s%40cret@secure.corp:8443",
      NO_PROXY: ".internal",
    })
    expect(config).toEqual({
      proxyRules: "http=proxy.corp:8080;https=secure.corp:8443",
      proxyBypassRules: ".internal,127.0.0.1,localhost,::1",
    })
    expect(config?.proxyRules).not.toContain("alice")
    expect(config?.proxyRules).not.toContain("cret")
  })

  it("answers proxy login challenges once per request and cancels repeated failures", () => {
    let clock = 1_000
    const handler = makeElectronProxyAuthHandler(
      [{ host: "proxy.corp", port: 8080, username: "alice", password: "secret" }],
      () => clock,
    )

    // Non-proxy login challenge is ignored
    const nonProxyPrevent = vi.fn()
    const nonProxyCb = vi.fn()
    handler({ preventDefault: nonProxyPrevent }, {}, { url: "https://example.com" }, { isProxy: false, host: "proxy.corp", port: 8080 }, nonProxyCb)
    expect(nonProxyPrevent).not.toHaveBeenCalled()
    expect(nonProxyCb).not.toHaveBeenCalled()

    // First matching proxy challenge supplies credentials
    const prevent1 = vi.fn()
    const cb1 = vi.fn()
    handler({ preventDefault: prevent1 }, {}, { url: "https://magnitude.dev/api/update" }, { isProxy: true, host: "PROXY.CORP", port: 8080 }, cb1)
    expect(prevent1).toHaveBeenCalledOnce()
    expect(cb1).toHaveBeenCalledWith("alice", "secret")

    // Immediate retry for the same URL+proxy cancels instead of looping infinitely
    clock += 500
    const prevent2 = vi.fn()
    const cb2 = vi.fn()
    handler({ preventDefault: prevent2 }, {}, { url: "https://magnitude.dev/api/update" }, { isProxy: true, host: "proxy.corp", port: 8080 }, cb2)
    expect(prevent2).toHaveBeenCalledOnce()
    expect(cb2).toHaveBeenCalledWith()
  })

  it("applies session.setProxy for env proxies and registers/cleans up login listener", async () => {
    const setProxy = vi.fn(async () => {})
    const listeners: ElectronLoginHandler[] = []
    const app = {
      on: (_event: "login", listener: ElectronLoginHandler) => { listeners.push(listener) },
      removeListener: (_event: "login", listener: ElectronLoginHandler) => {
        const index = listeners.indexOf(listener)
        if (index >= 0) listeners.splice(index, 1)
      },
    }

    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      yield* configureElectronProxy({
        session: { setProxy },
        app,
        resolution: {
          source: "environment",
          environment: { HTTPS_PROXY: "http://alice:pass@proxy.corp:8080", NO_PROXY: "127.0.0.1,localhost,::1" },
        },
      })
      expect(setProxy).toHaveBeenCalledWith({
        proxyRules: "https=proxy.corp:8080",
        proxyBypassRules: "127.0.0.1,localhost,::1",
      })
      expect(listeners).toHaveLength(1)
    })))
    expect(listeners).toHaveLength(0)

    // macOS System Settings leaves Chromium on native OS proxy discovery (does not call setProxy)
    setProxy.mockClear()
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      yield* configureElectronProxy({
        session: { setProxy },
        app,
        resolution: {
          source: "macos-system",
          environment: { HTTPS_PROXY: "http://alice:pass@proxy.corp:8080", NO_PROXY: "127.0.0.1,localhost,::1" },
        },
      })
      expect(setProxy).not.toHaveBeenCalled()
      expect(listeners).toHaveLength(1)
    })))
    expect(listeners).toHaveLength(0)
  })
})

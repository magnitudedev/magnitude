import { EventEmitter } from "node:events"
import { Effect } from "effect"
import { describe, expect, it, vi } from "vitest"
import {
  configureElectronProxy,
  electronNetFetch,
  electronProxyConfigFromEnvironment,
  makeElectronProxyAuthHandler,
  type ElectronClientRequest,
  type ElectronIncomingMessage,
  type ElectronLoginHandler,
  type ElectronNetModule,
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

    // Case-insensitive Windows env keys and socks5h normalization
    expect(electronProxyConfigFromEnvironment({
      All_Proxy: "socks5h://socks.corp:1080",
      No_Proxy: ".corp",
    })).toEqual({
      proxyRules: "socks5://socks.corp:1080",
      proxyBypassRules: ".corp,127.0.0.1,localhost,::1",
    })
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

    // Windows System Settings also leaves Chromium on native OS proxy discovery (WinINET/PAC/SSPI)
    setProxy.mockClear()
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      yield* configureElectronProxy({
        session: { setProxy },
        app,
        resolution: {
          source: "windows-system",
          environment: { HTTPS_PROXY: "http://proxy.corp:8080", NO_PROXY: "127.0.0.1,localhost,::1" },
        },
      })
      expect(setProxy).not.toHaveBeenCalled()
      expect(listeners).toHaveLength(0)
    })))
  })

  it("returns 302 Response with Location header for redirect: manual instead of throwing via net.fetch", async () => {
    const netFetch = vi.fn(async () => {
      throw new Error("net.fetch must not be called for redirect: manual")
    })
    const capturedHeaders: Record<string, string> = {}
    let capturedOptions: Record<string, unknown> | undefined
    const netModule: ElectronNetModule = {
      fetch: netFetch,
      request: (options) => {
        capturedOptions = options
        const emitter = new EventEmitter()
        const req: ElectronClientRequest = {
          setHeader: (name, value) => { capturedHeaders[name.toLowerCase()] = value },
          write: () => {},
          abort: () => { emitter.emit("abort") },
          end: () => {
            queueMicrotask(() => {
              emitter.emit(
                "redirect",
                302,
                "GET",
                "https://github.com/magnitudedev/magnitude/releases/download/%40magnitudedev/cli%400.3.22/magnitude-desktop-darwin-arm64.zip",
                { location: ["https://github.com/magnitudedev/magnitude/releases/download/%40magnitudedev/cli%400.3.22/magnitude-desktop-darwin-arm64.zip"] },
              )
              // Electron emits "Redirect was cancelled" after redirect when followRedirect() is not invoked.
              emitter.emit("error", new Error("Redirect was cancelled"))
            })
          },
          on: (event, listener) => emitter.on(event, listener as (...args: unknown[]) => void),
        }
        return req
      },
    }

    const wrappedFetch = electronNetFetch(netModule)
    const response = await wrappedFetch("https://magnitude.dev/api/download?release=0.3.22", {
      redirect: "manual",
      credentials: "omit",
      headers: { authorization: "test-auth", range: "bytes=0-1023" },
    })
    expect(netFetch).not.toHaveBeenCalled()
    expect(capturedOptions).toEqual({
      method: "GET",
      url: "https://magnitude.dev/api/download?release=0.3.22",
      redirect: "manual",
      credentials: "omit",
    })
    expect(capturedHeaders.authorization).toBe("test-auth")
    expect(capturedHeaders.range).toBe("bytes=0-1023")
    expect(response.status).toBe(302)
    expect(response.headers.get("location")).toBe(
      "https://github.com/magnitudedev/magnitude/releases/download/%40magnitudedev/cli%400.3.22/magnitude-desktop-darwin-arm64.zip",
    )
  })

  it("streams non-redirect 200 and handles 204 responses under redirect: manual, and delegates follow requests to net.fetch", async () => {
    const netFetch = vi.fn(async () => new Response("via-net-fetch", { status: 200 }))
    let mode: "200" | "204" = "200"
    const netModule: ElectronNetModule = {
      fetch: netFetch,
      request: () => {
        const emitter = new EventEmitter()
        const req: ElectronClientRequest = {
          setHeader: () => {},
          write: () => {},
          abort: () => { emitter.emit("abort") },
          end: () => {
            queueMicrotask(() => {
              const incoming = new EventEmitter() as EventEmitter & ElectronIncomingMessage
              Object.assign(incoming, {
                statusCode: mode === "200" ? 200 : 204,
                statusMessage: mode === "200" ? "OK" : "No Content",
                headers: mode === "200" ? { "content-type": "application/json" } : {},
              })
              emitter.emit("response", incoming)
              if (mode === "200") {
                incoming.emit("data", Buffer.from("{\"version\":"))
                incoming.emit("data", Buffer.from("\"0.3.23\"}"))
                incoming.emit("end")
              }
            })
          },
          on: (event, listener) => emitter.on(event, listener as (...args: unknown[]) => void),
        }
        return req
      },
    }

    const wrappedFetch = electronNetFetch(netModule)
    const r200 = await wrappedFetch("https://magnitude.dev/api/update", { redirect: "manual" })
    expect(r200.status).toBe(200)
    expect(await r200.text()).toBe("{\"version\":\"0.3.23\"}")

    mode = "204"
    const r204 = await wrappedFetch("https://magnitude.dev/api/update", { redirect: "manual" })
    expect(r204.status).toBe(204)

    const rFollow = await wrappedFetch("https://magnitude.dev/normal")
    expect(netFetch).toHaveBeenCalledOnce()
    expect(await rFollow.text()).toBe("via-net-fetch")
  })
})

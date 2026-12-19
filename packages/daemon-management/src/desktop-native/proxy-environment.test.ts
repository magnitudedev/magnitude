import { Effect } from "effect"
import { describe, expect, it } from "vitest"
import {
  decodeSecurityBlob,
  ensureLoopbackNoProxy,
  extractProxyCredentials,
  formatProxyUrl,
  macOpenProxyEnvArguments,
  mergeNoProxy,
  mergeProxyEnvironment,
  normalizeNoProxyEntry,
  parseScutilProxy,
  parseSecurityInternetPassword,
  parseWinHttpPacProxyList,
  parseWindowsProxyBypass,
  parseWindowsProxyServer,
  redactProxyUrl,
  resolveServiceProxyEnvironment,
  selectProxyForUrl,
  type ProxyCommandRunner,
} from "./proxy-environment"

describe("proxy environment resolution", () => {
  it("parses macOS scutil --proxy dictionaries and ExceptionsList", () => {
    const parsed = parseScutilProxy(`
<dictionary> {
  ExceptionsList : <array> {
    0 : *.local
    1 : 169.254/16
    2 : internal.corp
  }
  FTPPassive : 1
  HTTPEnable : 1
  HTTPPort : 8080
  HTTPProxy : proxy.corp.example
  HTTPUser : corp\\alice
  HTTPSEnable : 1
  HTTPSPort : 8443
  HTTPSProxy : secure-proxy.corp.example
  SOCKSEnable : 0
  SOCKSPort : 1080
  SOCKSProxy : socks.corp.example
}
`)
    expect(parsed).toEqual({
      http: { host: "proxy.corp.example", port: 8080, user: "corp\\alice" },
      https: { host: "secure-proxy.corp.example", port: 8443 },
      exceptions: ["*.local", "169.254/16", "internal.corp"],
    })
  })

  it("ignores disabled proxies and invalid host/port entries from scutil", () => {
    const parsed = parseScutilProxy(`
<dictionary> {
  HTTPEnable : 0
  HTTPPort : 8080
  HTTPProxy : proxy.corp.example
  HTTPSEnable : 1
  HTTPSPort : 99999
  HTTPSProxy : proxy.corp.example
}
`)
    expect(parsed).toEqual({ exceptions: [] })
  })

  it("decodes Apple security CLI ASCII and hex blobs losslessly", () => {
    expect(decodeSecurityBlob('"p@ss:w/rd#1% "')).toBe("p@ss:w/rd#1% ")
    expect(decodeSecurityBlob('0x636F72705C616C696365  "corp\\134alice"')).toBe("corp\\alice")
    expect(decodeSecurityBlob('0x73C3AB637265742271756F7465  "s\\303\\253cret"quote"')).toBe('sëcret"quote')
    expect(decodeSecurityBlob("<NULL>")).toBeUndefined()

    const parsed = parseSecurityInternetPassword(
      `keychain: "/Users/alice/Library/Keychains/login.keychain-db"\n    "acct"<blob>=0xC3BC73657240636F7270  "\\303\\274ser@corp"\n`,
      `password: 0x71756F746522616E645C736C617368  "quote"and\\134slash"\n`,
    )
    expect(parsed).toEqual({
      account: "üser@corp",
      password: 'quote"and\\slash',
    })
  })

  it("percent-encodes proxy credentials, brackets IPv6 hosts, and redacts secrets", () => {
    const url = formatProxyUrl({
      host: "proxy.corp.example",
      port: 8080,
      username: "corp\\alice@corp",
      password: "p@ss:w/rd#1% ",
    })
    expect(url).toBe("http://corp%5Calice%40corp:p%40ss%3Aw%2Frd%231%25%20@proxy.corp.example:8080")
    expect(redactProxyUrl(url)).toBe("http://***@proxy.corp.example:8080")
    expect(redactProxyUrl(url)).not.toContain("alice")
    expect(redactProxyUrl(url)).not.toContain("rd")

    expect(formatProxyUrl({ host: "::1", port: 3128 })).toBe("http://[::1]:3128")
    expect(extractProxyCredentials({ HTTPS_PROXY: url })).toEqual([
      {
        host: "proxy.corp.example",
        port: 8080,
        username: "corp\\alice@corp",
        password: "p@ss:w/rd#1% ",
      },
    ])
  })

  it("normalizes macOS ExceptionsList entries and always preserves loopback in NO_PROXY", () => {
    expect(normalizeNoProxyEntry("*.local")).toBe(".local")
    expect(normalizeNoProxyEntry("169.254/16")).toBe("169.254.0.0/16")
    expect(normalizeNoProxyEntry("10/8")).toBe("10.0.0.0/8")
    expect(normalizeNoProxyEntry("<local>")).toBeUndefined()

    expect(mergeNoProxy(["corp.internal,LOCALHOST"], ["*.local", "169.254/16"])).toBe(
      "corp.internal,LOCALHOST,.local,169.254.0.0/16,127.0.0.1,::1",
    )

    // No proxy active -> environment untouched
    const plain = { PATH: "/usr/bin" }
    expect(ensureLoopbackNoProxy(plain)).toBe(plain)

    // On Unix, lowercase no_proxy is kept synchronized so libraries reading lowercase never bypass loopback
    const withLower = ensureLoopbackNoProxy({
      https_proxy: "http://proxy.corp:8080",
      no_proxy: "corp.internal",
    }, "darwin")
    expect(withLower.NO_PROXY).toBe("corp.internal,127.0.0.1,localhost,::1")
    expect(withLower.no_proxy).toBe("corp.internal,127.0.0.1,localhost,::1")

    // On Windows, collapse all NO_PROXY case variants into a single canonical NO_PROXY key
    // and never get tripped by Windows process.env's case-insensitive Proxy getter.
    const winLower = ensureLoopbackNoProxy({
      http_proxy: "http://127.0.0.1:7890",
      no_proxy: "corp.internal",
    }, "win32")
    expect(winLower.NO_PROXY).toBe("corp.internal,127.0.0.1,localhost,::1")
    expect(Object.keys(winLower).filter(key => key.toUpperCase() === "NO_PROXY")).toEqual(["NO_PROXY"])

    const winProcessEnvProxy = new Proxy(
      { HTTP_PROXY: "http://127.0.0.1:7890", NO_PROXY: "corp.internal" } as Record<string, string>,
      {
        get(target, prop) {
          if (typeof prop === "string") {
            const match = Object.keys(target).find(k => k.toUpperCase() === prop.toUpperCase())
            return match ? target[match] : undefined
          }
          return Reflect.get(target, prop)
        },
      },
    )
    const winFromProxy = ensureLoopbackNoProxy(winProcessEnvProxy, "win32")
    expect(winFromProxy.NO_PROXY).toBe("corp.internal,127.0.0.1,localhost,::1")
    expect(Object.keys(winFromProxy).filter(key => key.toUpperCase() === "NO_PROXY")).toEqual(["NO_PROXY"])
  })

  it("merges login-shell fallback without overriding explicit env vars", () => {
    const merged = mergeProxyEnvironment(
      { https_proxy: "http://explicit:8443", PATH: "/usr/bin" },
      { HTTPS_PROXY: "http://shell:8443", HTTP_PROXY: "http://shell:8080", NO_PROXY: ".corp" },
      "darwin",
    )
    expect(merged.https_proxy).toBe("http://explicit:8443")
    expect(merged.HTTPS_PROXY).toBeUndefined()
    expect(merged.HTTP_PROXY).toBe("http://shell:8080")
    expect(merged.NO_PROXY).toBe(".corp")

    // On Windows, fallback with both uppercase and lowercase proxy vars must never emit duplicates
    const winMerged = mergeProxyEnvironment(
      { Path: "C:\\Windows", no_proxy: "" },
      { HTTP_PROXY: "http://127.0.0.1:7890", http_proxy: "http://127.0.0.1:7890", NO_PROXY: ".corp", no_proxy: ".corp" },
      "win32",
    )
    expect(Object.keys(winMerged).filter(key => key.toUpperCase() === "HTTP_PROXY")).toEqual(["HTTP_PROXY"])
    expect(Object.keys(winMerged).filter(key => key.toUpperCase() === "NO_PROXY")).toEqual(["NO_PROXY"])
    expect(winMerged.HTTP_PROXY).toBe("http://127.0.0.1:7890")
    expect(winMerged.NO_PROXY).toBe(".corp")
  })

  it("selects proxy per URL while honoring NO_PROXY rules", () => {
    const env = {
      HTTP_PROXY: "http://http-proxy:8080",
      HTTPS_PROXY: "http://https-proxy:8443",
      NO_PROXY: ".internal,127.0.0.1,localhost,::1",
    }
    expect(selectProxyForUrl("https://huggingface.co/api/models", env)).toBe("http://https-proxy:8443")
    expect(selectProxyForUrl("http://example.com/file", env)).toBe("http://http-proxy:8080")
    expect(selectProxyForUrl("http://127.0.0.1:10100/health", env)).toBeUndefined()
    expect(selectProxyForUrl("https://api.internal/v1", env)).toBeUndefined()
  })

  it("formats macOS open --env arguments only for defined proxy variables", () => {
    expect(macOpenProxyEnvArguments({
      HTTPS_PROXY: "http://proxy:8080",
      NO_PROXY: "127.0.0.1",
      UNRELATED: "ignored",
      HTTP_PROXY: "   ",
    })).toEqual([
      "--env", "HTTPS_PROXY=http://proxy:8080",
      "--env", "NO_PROXY=127.0.0.1",
    ])
  })

  it("resolves macOS System Settings and Keychain credentials into HTTP_PROXY/HTTPS_PROXY/NO_PROXY", async () => {
    const calls: string[] = []
    const runner: ProxyCommandRunner = (executable, args) => {
      calls.push(`${executable} ${args.join(" ")}`)
      if (executable === "/usr/sbin/scutil") {
        return Effect.succeed({
          code: 0,
          stdout: `
<dictionary> {
  ExceptionsList : <array> {
    0 : *.local
    1 : 169.254/16
  }
  HTTPEnable : 1
  HTTPPort : 8080
  HTTPProxy : corp-proxy.local
  HTTPSEnable : 1
  HTTPSPort : 8443
  HTTPSProxy : corp-proxy.local
}
`,
          stderr: "",
        })
      }
      if (executable === "/usr/bin/security" && args.includes("htpx")) {
        return Effect.succeed({
          code: 0,
          stdout: '    "acct"<blob>="alice"\n',
          stderr: 'password: "p@ss:1"\n',
        })
      }
      if (executable === "/usr/bin/security" && args.includes("htsx")) {
        return Effect.succeed({
          code: 0,
          stdout: '    "acct"<blob>=0x636F72705C626F62  "corp\\134bob"\n',
          stderr: 'password: 0x732F6563726574  "s/ecret"\n',
        })
      }
      return Effect.succeed({ code: 44, stdout: "", stderr: "not found" })
    }

    const resolved = await Effect.runPromise(resolveServiceProxyEnvironment({
      environment: { HOME: "/Users/alice" },
      platform: "darwin",
      runCommand: runner,
    }))

    expect(resolved.source).toBe("macos-system")
    expect(resolved.environment.HTTP_PROXY).toBe("http://alice:p%40ss%3A1@corp-proxy.local:8080")
    expect(resolved.environment.HTTPS_PROXY).toBe("http://corp%5Cbob:s%2Fecret@corp-proxy.local:8443")
    expect(resolved.environment.NO_PROXY).toBe(".local,169.254.0.0/16,127.0.0.1,localhost,::1")
    expect(calls).toHaveLength(3)
  })

  it("degrades gracefully when macOS Keychain denies access or has no entry", async () => {
    const runner: ProxyCommandRunner = executable => {
      if (executable === "/usr/sbin/scutil") {
        return Effect.succeed({
          code: 0,
          stdout: "<dictionary> {\n  HTTPSEnable : 1\n  HTTPSPort : 3128\n  HTTPSProxy : open-proxy.local\n}\n",
          stderr: "",
        })
      }
      return Effect.succeed({ code: 36, stdout: "", stderr: "User interaction is not allowed." })
    }

    const resolved = await Effect.runPromise(resolveServiceProxyEnvironment({
      environment: {},
      platform: "darwin",
      runCommand: runner,
    }))

    expect(resolved.source).toBe("macos-system")
    expect(resolved.environment.HTTPS_PROXY).toBe("http://open-proxy.local:3128")
    expect(resolved.environment.NO_PROXY).toBe("127.0.0.1,localhost,::1")
  })

  it("never queries macOS scutil or Keychain when env or shell already supplies HTTP and HTTPS proxies", async () => {
    let called = false
    const runner: ProxyCommandRunner = () => {
      called = true
      return Effect.succeed(undefined)
    }

    const resolved = await Effect.runPromise(resolveServiceProxyEnvironment({
      environment: {},
      fallbackEnvironment: {
        HTTP_PROXY: "http://shell:8080",
        HTTPS_PROXY: "http://shell:8443",
      },
      platform: "darwin",
      runCommand: runner,
    }))

    expect(called).toBe(false)
    expect(resolved.source).toBe("environment")
    expect(resolved.environment.HTTP_PROXY).toBe("http://shell:8080")
    expect(resolved.environment.HTTPS_PROXY).toBe("http://shell:8443")
    expect(resolved.environment.NO_PROXY).toBe("127.0.0.1,localhost,::1")
  })

  it("parses Windows ProxyServer static, per-scheme, PAC, and ProxyOverride formats", () => {
    expect(parseWindowsProxyServer("proxy.corp:8080")).toEqual({
      http: "http://proxy.corp:8080",
      https: "http://proxy.corp:8080",
    })
    expect(parseWindowsProxyServer("http=http-proxy.corp:8080;https=https-proxy.corp:8443;ftp=ftp.corp:21")).toEqual({
      http: "http://http-proxy.corp:8080",
      https: "http://https-proxy.corp:8443",
    })
    expect(parseWindowsProxyServer("socks=socks.corp:1080")).toEqual({
      all: "socks5://socks.corp:1080",
    })
    expect(parseWinHttpPacProxyList("PROXY pac1.corp:8080; PROXY pac2.corp:8080; DIRECT")).toBe("http://pac1.corp:8080")
    expect(parseWinHttpPacProxyList("HTTPS secure-pac.corp:8443; DIRECT")).toBe("https://secure-pac.corp:8443")
    expect(parseWinHttpPacProxyList("pac-bare.corp:3128;fallback.corp:3128")).toBe("http://pac-bare.corp:3128")
    expect(parseWinHttpPacProxyList("DIRECT; PROXY fallback.corp:8080")).toBeUndefined()

    expect(parseWindowsProxyBypass("*.corp.internal;10.*;192.168.*;<local>")).toEqual([
      "*.corp.internal",
      "10.*",
      "192.168.*",
      "<local>",
    ])
    expect(normalizeNoProxyEntry("10.*")).toBe("10.0.0.0/8")
    expect(normalizeNoProxyEntry("192.168.*")).toBe("192.168.0.0/16")
    expect(normalizeNoProxyEntry("192.168.1.*")).toBe("192.168.1.0/24")
  })

  it("resolves Windows WinINET/WinHTTP static and PAC proxies into canonical env vars with loopback NO_PROXY", async () => {
    const staticResolved = await Effect.runPromise(resolveServiceProxyEnvironment({
      environment: { Path: "C:\\Windows\\System32", no_proxy: "already.internal" },
      platform: "win32",
      resolveWindowsSystemProxy: () => Effect.succeed({
        kind: "static",
        proxy: "http=proxy-http.corp:8080;https=proxy-https.corp:8443",
        proxyBypass: "*.corp.local;10.*;<local>",
      }),
    }))
    expect(staticResolved.source).toBe("windows-system")
    expect(staticResolved.environment.HTTP_PROXY).toBe("http://proxy-http.corp:8080")
    expect(staticResolved.environment.HTTPS_PROXY).toBe("http://proxy-https.corp:8443")
    expect(staticResolved.environment.NO_PROXY).toBe("already.internal,.corp.local,10.0.0.0/8,127.0.0.1,localhost,::1")
    expect(Object.keys(staticResolved.environment).filter(k => k.toUpperCase() === "NO_PROXY")).toEqual(["NO_PROXY"])

    const pacResolved = await Effect.runPromise(resolveServiceProxyEnvironment({
      environment: { Path: "C:\\Windows\\System32" },
      platform: "win32",
      resolveWindowsSystemProxy: () => Effect.succeed({
        kind: "pac",
        httpProxy: "PROXY pac-http.corp:8080; DIRECT",
        httpsProxy: "PROXY pac-https.corp:8443; DIRECT",
        proxyBypass: "*.intranet;<local>",
      }),
    }))
    expect(pacResolved.source).toBe("windows-system")
    expect(pacResolved.environment.HTTP_PROXY).toBe("http://pac-http.corp:8080")
    expect(pacResolved.environment.HTTPS_PROXY).toBe("http://pac-https.corp:8443")
    expect(pacResolved.environment.NO_PROXY).toBe(".intranet,127.0.0.1,localhost,::1")

    // Mixed-case Windows env credentials are extracted case-insensitively
    expect(extractProxyCredentials({
      Https_Proxy: "http://corp%5Calice:s%40cret@proxy.corp:8080",
    })).toEqual([
      { host: "proxy.corp", port: 8080, username: "corp\\alice", password: "s@cret" },
    ])
  })
})

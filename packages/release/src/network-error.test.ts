import { describe, expect, it } from "vitest"
import { classifyNetworkError } from "./network-error"

describe("classifyNetworkError", () => {
  it("identifies corporate/self-signed TLS certificate errors and disables fast inner retry", () => {
    const wrapped = {
      _tag: "RequestError",
      message: "Transport error",
      cause: Object.assign(new TypeError("unable to verify the first certificate"), {
        code: "UNABLE_TO_GET_ISSUER_CERT_LOCALLY",
      }),
    }
    expect(classifyNetworkError(wrapped)).toEqual({
      category: "tls",
      detail: "TLS certificate error (UNABLE_TO_GET_ISSUER_CERT_LOCALLY)",
      retryImmediately: false,
    })

    const selfSigned = Object.assign(new TypeError("self signed certificate"), {
      code: "DEPTH_ZERO_SELF_SIGNED_CERT",
    })
    expect(classifyNetworkError(selfSigned)).toEqual({
      category: "tls",
      detail: "TLS certificate error (DEPTH_ZERO_SELF_SIGNED_CERT)",
      retryImmediately: false,
    })
  })

  it("identifies HTTP 407 proxy authentication errors and disables fast inner retry", () => {
    const error = {
      cause: new Error("tunnel error: 407 Proxy Authentication Required"),
    }
    expect(classifyNetworkError(error)).toEqual({
      category: "proxy-auth",
      detail: "proxy authentication required (HTTP 407)",
      retryImmediately: false,
    })
  })

  it("identifies proxy connection, DNS, and socket connection failures", () => {
    expect(classifyNetworkError(Object.assign(new Error("proxy refused"), { code: "ProxyConnectionRefused" }))).toEqual({
      category: "proxy",
      detail: "proxy connection failed (ProxyConnectionRefused)",
      retryImmediately: true,
    })

    expect(classifyNetworkError(Object.assign(new TypeError("getaddrinfo ENOTFOUND github.com"), { code: "ENOTFOUND" }))).toEqual({
      category: "dns",
      detail: "DNS lookup failed (ENOTFOUND)",
      retryImmediately: true,
    })

    expect(classifyNetworkError(Object.assign(new TypeError("Unable to connect"), { code: "ConnectionRefused" }))).toEqual({
      category: "network",
      detail: "connection failed (ConnectionRefused)",
      retryImmediately: true,
    })
  })

  it.each([
    ["ERR_CERT_AUTHORITY_INVALID", "tls"], ["ERR_CERT_DATE_INVALID", "tls"],
    ["ERR_PROXY_AUTH_UNSUPPORTED", "proxy-auth"], ["ERR_UNEXPECTED_PROXY_AUTH", "proxy-auth"],
    ["ERR_PROXY_CONNECTION_FAILED", "proxy"], ["ERR_TUNNEL_CONNECTION_FAILED", "proxy"], ["ERR_PROXY_CERTIFICATE_INVALID", "proxy"],
    ["ERR_NAME_NOT_RESOLVED", "dns"], ["ERR_DNS_TIMED_OUT", "dns"],
    ["ERR_INTERNET_DISCONNECTED", "network"], ["ERR_CONNECTION_RESET", "network"],
  ])("classifies Electron's net::%s as %s", (code, category) => {
    const classified = classifyNetworkError({ message: "Transport error", cause: new Error(`net::${code}`) })
    expect(classified.category).toBe(category)
    expect(classified.retryImmediately).toBe(category !== "tls" && category !== "proxy-auth")
  })

  it("leaves URL queries out of fallback error messages", () => {
    expect(classifyNetworkError(new Error("Transport error (GET https://example.com/file?signature=abc&expires=1)")).detail)
      .toBe("request failed (Transport error (GET https://example.com/file))")
  })

  it("redacts embedded credentials in fallback error messages", () => {
    const error = new Error("failed connecting via http://alice:s3cr3t@proxy.corp:8080")
    const classified = classifyNetworkError(error)
    expect(classified.detail).toContain("http://***@proxy.corp:8080")
    expect(classified.detail).not.toContain("alice")
    expect(classified.detail).not.toContain("s3cr3t")
  })
})

import { Schema } from "effect"

export const NetworkErrorCategory = Schema.Literal("tls", "proxy-auth", "proxy", "dns", "network")
export type NetworkErrorCategory = typeof NetworkErrorCategory.Type

export interface ClassifiedNetworkError {
  readonly category: NetworkErrorCategory
  readonly detail: string
  readonly retryImmediately: boolean
}

const TLS_ERROR_CODES = new Set([
  "UNABLE_TO_GET_ISSUER_CERT",
  "UNABLE_TO_GET_ISSUER_CERT_LOCALLY",
  "UNABLE_TO_VERIFY_LEAF_SIGNATURE",
  "DEPTH_ZERO_SELF_SIGNED_CERT",
  "SELF_SIGNED_CERT_IN_CHAIN",
  "CERT_HAS_EXPIRED",
  "CERT_NOT_YET_VALID",
  "CERT_UNTRUSTED",
  "CERT_REJECTED",
  "CERT_REVOKED",
  "ERR_TLS_CERT_ALTNAME_INVALID",
  "ERR_TLS_HANDSHAKE_TIMEOUT",
  "HOSTNAME_MISMATCH",
])

const DNS_ERROR_CODES = new Set([
  "ENOTFOUND",
  "EAI_AGAIN",
  "EAI_NONAME",
  "EAI_NODATA",
  "EAI_FAIL",
])

const CONNECTION_ERROR_CODES = new Set([
  "ConnectionRefused",
  "ECONNREFUSED",
  "ECONNRESET",
  "ETIMEDOUT",
  "EHOSTUNREACH",
  "ENETUNREACH",
  "EPIPE",
  "ECONNABORTED",
])

/** Electron's `net` reports Chromium's error only as the message `net::ERR_…`. */
const CHROMIUM_ERROR_MESSAGE = /^net::(ERR_[A-Z0-9_]+)$/

/** Redacts embedded `user:pass@` credentials and URL queries before formatting transport diagnostics. */
const sanitizeDiagnostic = (raw: string): string =>
  raw
    .replace(/(\/\/)[^/@\s]+@/g, "$1***@")
    .replace(/(https?:\/\/[^\s?#)]+)[?#][^\s)]*/g, "$1")
    .replace(/\s+/g, " ")
    .trim()
    .slice(0, 160)

interface ErrorNode {
  readonly code?: string
  readonly message?: string
}

const collectErrorChain = (error: unknown): readonly ErrorNode[] => {
  const nodes: ErrorNode[] = []
  const seen = new Set<unknown>()
  let current: unknown = error
  while (current !== undefined && current !== null && !seen.has(current) && nodes.length < 8) {
    seen.add(current)
    if (typeof current === "object") {
      const record = current as {
        readonly code?: unknown
        readonly message?: unknown
        readonly description?: unknown
        readonly cause?: unknown
        readonly error?: unknown
      }
      const message = typeof record.message === "string" && record.message.trim().length > 0
        ? record.message.trim()
        : typeof record.description === "string" && record.description.trim().length > 0
          ? record.description.trim()
          : undefined
      const code = typeof record.code === "string" && record.code.trim().length > 0
        ? record.code.trim()
        : message?.match(CHROMIUM_ERROR_MESSAGE)?.[1]
      if (code || message) nodes.push({ ...(code ? { code } : {}), ...(message ? { message } : {}) })
      current = record.cause ?? record.error
    } else if (typeof current === "string" && current.trim().length > 0) {
      nodes.push({ message: current.trim() })
      break
    } else {
      break
    }
  }
  return nodes
}

/**
 * Classifies a transport/HTTP error from Bun/Node `fetch` or `@effect/platform` `HttpClient` into
 * a user-safe, credential-free diagnostic category so TLS, proxy auth (407), proxy connect, and DNS
 * failures are never collapsed into an opaque `"request failed"`.
 */
export const classifyNetworkError = (error: unknown): ClassifiedNetworkError => {
  const chain = collectErrorChain(error)
  // Inspect innermost causes first because wrappers (e.g. HttpClientError.RequestError) hold generic messages.
  const ordered = [...chain].reverse()

  for (const node of ordered) {
    const code = node.code
    const lower = (node.message ?? "").toLowerCase()
    if (
      (code && (TLS_ERROR_CODES.has(code) || /^(ERR_TLS_|CERT_|ERR_CERT_)/.test(code))) ||
      /\b(self[- ]signed certificate|unable to verify the first certificate|unable to get local issuer certificate|certificate has expired|certificate is not yet valid|tls handshake|ssl certificate|unknown ca|untrusted root)\b/.test(lower)
    ) {
      const reason = code ?? (node.message ? sanitizeDiagnostic(node.message) : "untrusted certificate")
      return {
        category: "tls",
        detail: `TLS certificate error (${reason})`,
        retryImmediately: false,
      }
    }
  }

  for (const node of ordered) {
    const lower = (node.message ?? "").toLowerCase()
    if (
      (node.code && /^ERR_(UNEXPECTED_)?PROXY_AUTH/.test(node.code)) ||
      lower.includes("proxy authentication required") ||
      lower.includes("proxy authorization required") ||
      /\b407\b.*proxy|proxy.*\b407\b/.test(lower)
    ) {
      return {
        category: "proxy-auth",
        detail: "proxy authentication required (HTTP 407)",
        retryImmediately: false,
      }
    }
  }

  for (const node of ordered) {
    const code = node.code
    const lower = (node.message ?? "").toLowerCase()
    if (
      code === "ProxyConnectionRefused" ||
      (code && /^ERR_(PROXY|MANDATORY_PROXY|TUNNEL|SOCKS)_/.test(code)) ||
      lower.includes("proxy connection") ||
      lower.includes("failed to connect to proxy") ||
      lower.includes("tunneling socket") ||
      lower.includes("tunnel error")
    ) {
      const reason = code ?? (node.message ? sanitizeDiagnostic(node.message) : "connection failed")
      return {
        category: "proxy",
        detail: `proxy connection failed (${reason})`,
        retryImmediately: true,
      }
    }
  }

  for (const node of ordered) {
    const code = node.code
    const lower = (node.message ?? "").toLowerCase()
    if ((code && (DNS_ERROR_CODES.has(code) || /^ERR_(NAME|DNS)_/.test(code))) || lower.includes("getaddrinfo")) {
      return {
        category: "dns",
        detail: `DNS lookup failed (${code ?? "ENOTFOUND"})`,
        retryImmediately: true,
      }
    }
  }

  for (const node of ordered) {
    const code = node.code
    if (code && CONNECTION_ERROR_CODES.has(code)) {
      return {
        category: "network",
        detail: `connection failed (${code})`,
        retryImmediately: true,
      }
    }
  }

  const best = ordered.find(node => node.code) ?? ordered.find(node => node.message)
  if (best?.code) {
    return {
      category: "network",
      detail: `request failed (${best.code})`,
      retryImmediately: true,
    }
  }
  if (best?.message) {
    const clean = sanitizeDiagnostic(best.message)
    if (clean.length > 0 && clean.toLowerCase() !== "fetch failed") {
      return {
        category: "network",
        detail: `request failed (${clean})`,
        retryImmediately: true,
      }
    }
  }
  return {
    category: "network",
    detail: "request failed",
    retryImmediately: true,
  }
}

const NETWORK_ERROR_ADVICE: Readonly<Record<NetworkErrorCategory, string>> = {
  tls: "If you're on a corporate network, ensure your organization's root CA is trusted by the system or set NODE_EXTRA_CA_CERTS.",
  "proxy-auth": "Your network proxy requires authentication. Check your system proxy credentials or HTTPS_PROXY settings.",
  proxy: "Check your system proxy or HTTPS_PROXY settings.",
  dns: "Check your internet connection, VPN, or proxy settings.",
  network: "Check your internet connection.",
}

export interface RequestFailure {
  readonly message: string
  readonly transient: boolean
  readonly category?: NetworkErrorCategory
}

/**
 * Finishes a sentence about what could not be fetched with what went wrong, at which host, and
 * what to do about that cause.
 */
export const explainRequestFailure = (
  failure: RequestFailure,
  url: string,
  advice: string = failure.category !== undefined ? NETWORK_ERROR_ADVICE[failure.category]
    : failure.transient ? NETWORK_ERROR_ADVICE.network
    : "The release host refused the download. Try again later.",
): string => {
  const detail = failure.message.replace(/^(release|artifact|range \d+) (endpoint )?(returned (?=HTTP))?/, "")
  const host = URL.canParse(url) ? ` from ${new URL(url).host}` : ""
  return `(${detail}${host}). ${advice}`
}

export const explainNetworkError = (error: unknown, url: string): string => {
  const { category, detail } = classifyNetworkError(error)
  return explainRequestFailure({ message: detail, transient: true, category }, url)
}

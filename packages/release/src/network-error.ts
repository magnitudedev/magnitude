export type NetworkErrorCategory = "tls" | "proxy-auth" | "proxy" | "dns" | "network"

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

/** Redacts any embedded `user:pass@` credentials before formatting transport diagnostics. */
const sanitizeDiagnostic = (raw: string): string =>
  raw
    .replace(/(\/\/)[^/@\s]+@/g, "$1***@")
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
      const code = typeof record.code === "string" && record.code.trim().length > 0
        ? record.code.trim()
        : undefined
      const message = typeof record.message === "string" && record.message.trim().length > 0
        ? record.message.trim()
        : typeof record.description === "string" && record.description.trim().length > 0
          ? record.description.trim()
          : undefined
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
      (code && (TLS_ERROR_CODES.has(code) || code.startsWith("ERR_TLS_") || code.startsWith("CERT_"))) ||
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
    if ((code && DNS_ERROR_CODES.has(code)) || lower.includes("getaddrinfo")) {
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

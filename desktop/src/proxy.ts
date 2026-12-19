import {
  envValuesCaseInsensitive,
  extractProxyCredentials,
  firstNonEmptyCaseInsensitive,
  mergeNoProxy,
  type ProcessEnvironment,
  type ProxyCredentialEntry,
  type ProxyEnvironmentResolution,
} from "@magnitudedev/daemon-management/desktop-native"
import { Effect } from "effect"

export interface ElectronProxyConfig {
  readonly proxyRules: string
  readonly proxyBypassRules: string
}

const formatChromiumProxyEndpoint = (raw: string): string | undefined => {
  try {
    const parsed = new URL(raw.includes("://") ? raw : `http://${raw}`)
    if (!parsed.hostname) return undefined
    const host = parsed.hostname
    const port = parsed.port ? `:${parsed.port}` : ""
    const rawScheme = parsed.protocol.replace(/:$/, "").toLowerCase()
    const scheme = rawScheme === "socks5h" ? "socks5" : rawScheme === "socks4a" ? "socks4" : rawScheme
    if (scheme === "http") return `${host}${port}`
    return `${scheme}://${host}${port}`
  } catch {
    return undefined
  }
}

/**
 * Converts resolved `HTTP_PROXY` / `HTTPS_PROXY` / `ALL_PROXY` / `NO_PROXY` environment variables
 * into Chromium's `session.setProxy` configuration, stripping embedded credentials so passwords
 * never enter Chromium proxy rules (credentials are supplied via `app.on("login")`).
 */
export const electronProxyConfigFromEnvironment = (
  env: ProcessEnvironment,
): ElectronProxyConfig | undefined => {
  const httpRaw = firstNonEmptyCaseInsensitive(env, "HTTP_PROXY")
  const httpsRaw = firstNonEmptyCaseInsensitive(env, "HTTPS_PROXY")
  const allRaw = firstNonEmptyCaseInsensitive(env, "ALL_PROXY")

  const rules: string[] = []
  const httpEndpoint = httpRaw ? formatChromiumProxyEndpoint(httpRaw) : undefined
  const httpsEndpoint = httpsRaw ? formatChromiumProxyEndpoint(httpsRaw) : undefined
  const allEndpoint = allRaw ? formatChromiumProxyEndpoint(allRaw) : undefined

  if (httpEndpoint) rules.push(`http=${httpEndpoint}`)
  if (httpsEndpoint) rules.push(`https=${httpsEndpoint}`)
  if (rules.length === 0 && allEndpoint) rules.push(allEndpoint)
  if (rules.length === 0) return undefined

  const bypass = mergeNoProxy(envValuesCaseInsensitive(env, "NO_PROXY"))
  return {
    proxyRules: rules.join(";"),
    proxyBypassRules: bypass,
  }
}

export interface ElectronLoginAuthInfo {
  readonly isProxy: boolean
  readonly host: string
  readonly port: number
}

export interface ElectronLoginDetails {
  readonly url: string
}

export type ElectronLoginEvent = {
  preventDefault(): void
}

export type ElectronLoginCallback = (username?: string, password?: string) => void

export type ElectronLoginHandler = (
  event: ElectronLoginEvent,
  webContents: unknown,
  details: ElectronLoginDetails,
  authInfo: ElectronLoginAuthInfo,
  callback: ElectronLoginCallback,
) => void

const PROXY_AUTH_RETRY_WINDOW_MS = 30_000

/**
 * Builds an Electron `app.on("login")` handler that answers proxy authentication challenges for
 * hosts with configured credentials, while refusing repeated identical challenges within a short
 * window so invalid credentials fail fast instead of looping indefinitely.
 */
export const makeElectronProxyAuthHandler = (
  credentials: readonly ProxyCredentialEntry[],
  now: () => number = Date.now,
): ElectronLoginHandler => {
  const byHostPort = new Map<string, ProxyCredentialEntry>()
  for (const entry of credentials) {
    byHostPort.set(`${entry.host.toLowerCase()}:${entry.port}`, entry)
  }
  const recentAttempts = new Map<string, number>()

  return (event, _webContents, details, authInfo, callback) => {
    if (!authInfo.isProxy) return
    const key = `${authInfo.host.replace(/^\[|\]$/g, "").toLowerCase()}:${authInfo.port}`
    const match = byHostPort.get(key)
    if (!match) return

    event.preventDefault()
    const current = now()
    for (const [attemptKey, timestamp] of recentAttempts) {
      if (current - timestamp > PROXY_AUTH_RETRY_WINDOW_MS) recentAttempts.delete(attemptKey)
    }
    const attemptKey = `${details.url}|${key}`
    const previous = recentAttempts.get(attemptKey)
    if (previous !== undefined && current - previous <= PROXY_AUTH_RETRY_WINDOW_MS) {
      callback()
      return
    }
    recentAttempts.set(attemptKey, current)
    callback(match.username, match.password)
  }
}

export interface ElectronProxySession {
  setProxy(config: ElectronProxyConfig): Promise<void>
}

export interface ElectronProxyApp {
  on(event: "login", listener: ElectronLoginHandler): unknown
  removeListener(event: "login", listener: ElectronLoginHandler): unknown
}

/**
 * Configures Electron's default session and proxy login handler for the lifetime of the desktop scope.
 * - When proxy settings came from `environment` (explicit env or login shell), applies Chromium proxy rules.
 * - When proxy settings came from OS system settings (`macos-system` or `windows-system`), leaves Chromium
 *   on native OS proxy discovery (preserving native per-URL PAC evaluation and Windows SSPI Negotiate/NTLM/Kerberos)
 *   while still registering the `login` handler if credentials were resolved.
 */
export const configureElectronProxy = (options: {
  readonly session: ElectronProxySession
  readonly app: ElectronProxyApp
  readonly resolution: ProxyEnvironmentResolution
}) => Effect.gen(function* () {
  if (options.resolution.source === "environment") {
    const config = electronProxyConfigFromEnvironment(options.resolution.environment)
    if (config) {
      yield* Effect.tryPromise(() => options.session.setProxy(config)).pipe(
        Effect.catchAll(error => Effect.logWarning("Could not apply proxy environment to desktop network session", error)),
      )
    }
  }
  const credentials = extractProxyCredentials(options.resolution.environment)
  if (credentials.length > 0) {
    const handler = makeElectronProxyAuthHandler(credentials)
    options.app.on("login", handler)
    yield* Effect.addFinalizer(() => Effect.sync(() => { options.app.removeListener("login", handler) }))
  }
})

export interface ElectronIncomingMessage {
  readonly statusCode: number
  readonly statusMessage: string
  readonly headers: Record<string, string | string[]>
  on(event: "data", listener: (chunk: Buffer) => void): unknown
  on(event: "end", listener: () => void): unknown
  on(event: "error", listener: (error: Error) => void): unknown
  on(event: "aborted", listener: () => void): unknown
}

export interface ElectronClientRequest {
  setHeader(name: string, value: string): void
  write(chunk: string | Buffer): void
  end(chunk?: string | Buffer): void
  abort(): void
  on(
    event: "redirect",
    listener: (statusCode: number, method: string, redirectUrl: string, responseHeaders: Record<string, string | string[]>) => void,
  ): unknown
  on(event: "response", listener: (response: ElectronIncomingMessage) => void): unknown
  on(event: "error", listener: (error: Error) => void): unknown
  on(event: "abort", listener: () => void): unknown
}

export interface ElectronNetModule {
  readonly fetch: (input: string | Request, init?: RequestInit) => Promise<Response>
  readonly request: (options: {
    readonly method?: string
    readonly url: string
    readonly redirect?: "follow" | "error" | "manual"
    readonly credentials?: "include" | "omit" | "same-origin"
  }) => ElectronClientRequest
}

const NULL_BODY_STATUSES = new Set([101, 204, 205, 304])

const toHeaders = (raw: Record<string, string | string[]>): Headers => {
  const headers = new Headers()
  for (const [name, value] of Object.entries(raw)) {
    if (Array.isArray(value)) {
      for (const item of value) headers.append(name, item)
    } else {
      headers.append(name, value)
    }
  }
  return headers
}

const abortError = (signal?: AbortSignal | null): Error => {
  if (signal?.reason instanceof Error) return signal.reason
  const error = new Error(typeof signal?.reason === "string" ? signal.reason : "The operation was aborted.")
  error.name = "AbortError"
  return error
}

const manualRedirectRequest = (
  netModule: ElectronNetModule,
  input: RequestInfo | URL,
  init?: RequestInit,
): Promise<Response> => {
  const url = input instanceof URL ? input.href : typeof input === "string" ? input : input.url
  const method = (init?.method ?? (input instanceof Request ? input.method : "GET")).toUpperCase()
  const signal = init?.signal ?? (input instanceof Request ? input.signal : undefined)
  const credentials = init?.credentials ?? (input instanceof Request ? input.credentials : undefined)
  const headers = new Headers(input instanceof Request ? input.headers : undefined)
  if (init?.headers) {
    new Headers(init.headers).forEach((value, key) => { headers.set(key, value) })
  }

  return new Promise<Response>((resolve, reject) => {
    if (signal?.aborted) {
      reject(abortError(signal))
      return
    }

    const request = netModule.request({
      method,
      url,
      redirect: "manual",
      ...(credentials ? { credentials } : {}),
    })
    headers.forEach((value, key) => { request.setHeader(key, value) })

    let settled = false
    const onAbort = () => {
      request.abort()
      if (!settled) {
        settled = true
        reject(abortError(signal))
      }
    }
    const cleanupAbort = () => {
      signal?.removeEventListener("abort", onAbort)
    }
    signal?.addEventListener("abort", onAbort, { once: true })

    request.on("redirect", (statusCode, _method, redirectUrl, responseHeaders) => {
      if (settled) return
      settled = true
      cleanupAbort()
      const responseHeadersObj = toHeaders(responseHeaders)
      if (!responseHeadersObj.has("location")) {
        responseHeadersObj.set("location", redirectUrl)
      }
      resolve(new Response(null, { status: statusCode, headers: responseHeadersObj }))
    })

    request.on("response", (incoming) => {
      if (settled) return
      settled = true
      const status = incoming.statusCode
      const responseHeadersObj = toHeaders(incoming.headers)
      if (method === "HEAD" || NULL_BODY_STATUSES.has(status)) {
        cleanupAbort()
        resolve(new Response(null, { status, statusText: incoming.statusMessage, headers: responseHeadersObj }))
        return
      }
      const body = new ReadableStream<Uint8Array>({
        start(controller) {
          let closed = false
          const finish = () => {
            if (closed) return
            closed = true
            cleanupAbort()
            controller.close()
          }
          const fail = (error: Error) => {
            if (closed) return
            closed = true
            cleanupAbort()
            controller.error(error)
          }
          incoming.on("data", chunk => {
            if (!closed) controller.enqueue(new Uint8Array(chunk.buffer, chunk.byteOffset, chunk.byteLength))
          })
          incoming.on("end", finish)
          incoming.on("error", fail)
          incoming.on("aborted", () => fail(abortError(signal)))
        },
        cancel() {
          cleanupAbort()
          request.abort()
        },
      })
      resolve(new Response(body, { status, statusText: incoming.statusMessage, headers: responseHeadersObj }))
    })

    request.on("error", (error) => {
      if (settled) return
      settled = true
      cleanupAbort()
      reject(error)
    })

    request.on("abort", () => {
      if (settled) return
      settled = true
      cleanupAbort()
      reject(abortError(signal))
    })

    const rawBody = init?.body
    if (typeof rawBody === "string") {
      request.end(rawBody)
    } else if (rawBody instanceof ArrayBuffer) {
      request.end(Buffer.from(rawBody))
    } else if (ArrayBuffer.isView(rawBody)) {
      request.end(Buffer.from(rawBody.buffer, rawBody.byteOffset, rawBody.byteLength))
    } else {
      request.end()
    }
  })
}

/**
 * Wraps Electron's `net` module as a standard Fetch implementation for `@effect/platform`'s
 * `FetchHttpClient.Fetch`.
 *
 * Electron's `net.fetch` rejects `redirect: "manual"` responses with `Error: Redirect was cancelled`
 * instead of returning the `3xx` `Response` and `Location` header, so manual-redirect requests
 * (used by hosted update resolution and GitHub release asset hop validation) are executed via
 * `net.request({ redirect: "manual" })`, preserving Electron's proxy and `login` auth stack.
 */
export const electronNetFetch = (
  netModule: ElectronNetModule,
): typeof globalThis.fetch =>
  ((input: RequestInfo | URL, init?: RequestInit) => {
    const redirect = init?.redirect ?? (input instanceof Request ? input.redirect : undefined)
    if (redirect === "manual") {
      return manualRedirectRequest(netModule, input, init)
    }
    return netModule.fetch(input instanceof URL ? input.href : input, init)
  }) as typeof globalThis.fetch

import {
  extractProxyCredentials,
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

const nonEmpty = (value: string | undefined): string | undefined => {
  if (value === undefined) return undefined
  const trimmed = value.trim()
  return trimmed.length > 0 ? trimmed : undefined
}

const formatChromiumProxyEndpoint = (raw: string): string | undefined => {
  try {
    const parsed = new URL(raw.includes("://") ? raw : `http://${raw}`)
    if (!parsed.hostname) return undefined
    const host = parsed.hostname
    const port = parsed.port ? `:${parsed.port}` : ""
    const scheme = parsed.protocol.replace(/:$/, "").toLowerCase()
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
  const httpRaw = nonEmpty(env.HTTP_PROXY) ?? nonEmpty(env.http_proxy)
  const httpsRaw = nonEmpty(env.HTTPS_PROXY) ?? nonEmpty(env.https_proxy)
  const allRaw = nonEmpty(env.ALL_PROXY) ?? nonEmpty(env.all_proxy)

  const rules: string[] = []
  const httpEndpoint = httpRaw ? formatChromiumProxyEndpoint(httpRaw) : undefined
  const httpsEndpoint = httpsRaw ? formatChromiumProxyEndpoint(httpsRaw) : undefined
  const allEndpoint = allRaw ? formatChromiumProxyEndpoint(allRaw) : undefined

  if (httpEndpoint) rules.push(`http=${httpEndpoint}`)
  if (httpsEndpoint) rules.push(`https=${httpsEndpoint}`)
  if (rules.length === 0 && allEndpoint) rules.push(allEndpoint)
  if (rules.length === 0) return undefined

  const bypass = mergeNoProxy([env.NO_PROXY, env.no_proxy])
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
 * - When proxy settings came from macOS System Settings, leaves Chromium on native OS proxy discovery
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

/** Wraps Electron's `net.fetch` as a standard Fetch implementation for `@effect/platform`'s `FetchHttpClient.Fetch`. */
export const electronNetFetch = (
  netModule: { readonly fetch: (input: string | Request, init?: RequestInit) => Promise<Response> },
): typeof globalThis.fetch =>
  ((input: RequestInfo | URL, init?: RequestInit) =>
    netModule.fetch(input instanceof URL ? input.href : input, init)) as typeof globalThis.fetch

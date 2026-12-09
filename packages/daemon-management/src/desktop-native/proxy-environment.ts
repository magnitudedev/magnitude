import { execFile } from "node:child_process"
import { Effect } from "effect"

export type ProcessEnvironment = Readonly<Record<string, string | undefined>>

export const PROXY_ENV_KEYS = [
  "HTTP_PROXY",
  "http_proxy",
  "HTTPS_PROXY",
  "https_proxy",
  "ALL_PROXY",
  "all_proxy",
  "NO_PROXY",
  "no_proxy",
] as const

export const LOOPBACK_NO_PROXY_ENTRIES = ["127.0.0.1", "localhost", "::1"] as const

export type ProxyResolutionSource = "none" | "environment" | "macos-system"

export interface ProxyEnvironmentResolution {
  readonly environment: ProcessEnvironment
  readonly source: ProxyResolutionSource
}

export interface MacSystemProxyEndpoint {
  readonly host: string
  readonly port: number
  readonly user?: string
}

export interface MacSystemProxyConfig {
  readonly http?: MacSystemProxyEndpoint
  readonly https?: MacSystemProxyEndpoint
  readonly exceptions: readonly string[]
}

export interface KeychainInternetPassword {
  readonly account?: string
  readonly password?: string
}

export interface ProxyCredentialEntry {
  readonly host: string
  readonly port: number
  readonly username: string
  readonly password: string
}

export interface ProxyCommandOutput {
  readonly code: number
  readonly stdout: string
  readonly stderr: string
}

export type ProxyCommandRunner = (
  executable: string,
  args: readonly string[],
  timeoutMilliseconds: number,
) => Effect.Effect<ProxyCommandOutput | undefined>

const nonEmpty = (value: string | undefined): string | undefined => {
  if (value === undefined) return undefined
  const trimmed = value.trim()
  return trimmed.length > 0 ? trimmed : undefined
}

const hasOwnKey = (env: ProcessEnvironment, key: string): boolean =>
  Object.prototype.hasOwnProperty.call(env, key)

/**
 * Inspects own enumerable entries rather than property lookups so Windows' case-insensitive
 * `process.env` Proxy never aliases uppercase keys onto lowercase lookups.
 */
const envValuesCaseInsensitive = (env: ProcessEnvironment, upperKey: string): readonly string[] => {
  const values: string[] = []
  for (const [key, value] of Object.entries(env)) {
    if (key.toUpperCase() === upperKey && value !== undefined) values.push(value)
  }
  return values
}

const firstNonEmptyCaseInsensitive = (env: ProcessEnvironment, upperKey: string): string | undefined => {
  let lower: string | undefined
  let fallback: string | undefined
  for (const [key, value] of Object.entries(env)) {
    if (key.toUpperCase() !== upperKey) continue
    const trimmed = nonEmpty(value)
    if (trimmed === undefined) continue
    if (key === upperKey) return trimmed
    if (key === upperKey.toLowerCase()) lower ??= trimmed
    else fallback ??= trimmed
  }
  return lower ?? fallback
}

const hasHttpProxy = (env: ProcessEnvironment): boolean =>
  firstNonEmptyCaseInsensitive(env, "HTTP_PROXY") !== undefined

const hasHttpsProxy = (env: ProcessEnvironment): boolean =>
  firstNonEmptyCaseInsensitive(env, "HTTPS_PROXY") !== undefined

const hasAllProxy = (env: ProcessEnvironment): boolean =>
  firstNonEmptyCaseInsensitive(env, "ALL_PROXY") !== undefined

export const hasProxyEnvironment = (env: ProcessEnvironment): boolean =>
  hasHttpProxy(env) || hasHttpsProxy(env) || hasAllProxy(env)

/**
 * Normalizes a single `NO_PROXY` or macOS `ExceptionsList` entry into standard `NO_PROXY` syntax
 * understood by reqwest/hyper-util, curl, Bun, and Chromium.
 */
export const normalizeNoProxyEntry = (raw: string): string | undefined => {
  const trimmed = raw.trim()
  if (trimmed.length === 0 || trimmed.toLowerCase() === "<local>") return undefined
  if (trimmed.startsWith("*.")) {
    const suffix = trimmed.slice(1)
    return suffix.length > 1 ? suffix : undefined
  }
  // macOS `ExceptionsList` uses abbreviated IPv4 prefixes such as `169.254/16` or `10/8`.
  const shortCidr = /^(\d{1,3}(?:\.\d{1,3}){0,2})\/(\d{1,2})$/.exec(trimmed)
  if (shortCidr) {
    const octets = shortCidr[1]!.split(".")
    const prefix = Number(shortCidr[2])
    if (octets.every(octet => Number(octet) >= 0 && Number(octet) <= 255) && prefix >= 0 && prefix <= 32) {
      while (octets.length < 4) octets.push("0")
      return `${octets.join(".")}/${prefix}`
    }
  }
  return trimmed
}

/**
 * Merges comma-separated `NO_PROXY` values and extra bypass rules, deduplicates case-insensitively,
 * and always guarantees loopback addresses (`127.0.0.1`, `localhost`, `::1`) are bypassed.
 */
export const mergeNoProxy = (
  existingValues: readonly (string | undefined)[],
  extras: readonly string[] = [],
): string => {
  const seen = new Set<string>()
  const entries: string[] = []
  const add = (raw: string) => {
    const normalized = normalizeNoProxyEntry(raw)
    if (!normalized) return
    const key = normalized.toLowerCase()
    if (seen.has(key)) return
    seen.add(key)
    entries.push(normalized)
  }
  for (const value of existingValues) {
    if (!value) continue
    for (const part of value.split(",")) add(part)
  }
  for (const extra of extras) add(extra)
  for (const loopback of LOOPBACK_NO_PROXY_ENTRIES) add(loopback)
  return entries.join(",")
}

/**
 * Ensures local ACN/ICN loopback RPC never routes through a proxy whenever any proxy variable is active.
 * Returns the original environment unchanged when no proxy variable is set.
 * On Windows, collapses any case variants of `NO_PROXY` into a single canonical `NO_PROXY` entry.
 */
export const ensureLoopbackNoProxy = (
  env: ProcessEnvironment,
  platform: string = process.platform,
): ProcessEnvironment => {
  if (!hasProxyEnvironment(env)) return env
  const merged = mergeNoProxy(envValuesCaseInsensitive(env, "NO_PROXY"))
  if (platform === "win32") {
    const cleaned = Object.fromEntries(
      Object.entries(env).filter(([key]) => key.toUpperCase() !== "NO_PROXY"),
    )
    return { ...cleaned, NO_PROXY: merged }
  }
  const hasLowerNoProxy = hasOwnKey(env, "no_proxy") && env.no_proxy !== undefined
  return {
    ...env,
    NO_PROXY: merged,
    ...(hasLowerNoProxy ? { no_proxy: merged } : {}),
  }
}

/**
 * Merges missing proxy variables from a fallback environment (such as a login shell) without
 * overriding explicit variables already present in `primary`.
 */
export const mergeProxyEnvironment = (
  primary: ProcessEnvironment,
  fallback?: ProcessEnvironment,
  platform: string = process.platform,
): ProcessEnvironment => {
  if (!fallback) return primary
  if (platform === "win32") {
    const additions: Record<string, string> = {}
    const replaced = new Set<string>()
    for (const key of ["HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY"] as const) {
      if (firstNonEmptyCaseInsensitive(primary, key) !== undefined) continue
      const value = firstNonEmptyCaseInsensitive(fallback, key)
      if (value !== undefined) {
        additions[key] = value
        replaced.add(key)
      }
    }
    if (replaced.size === 0) return primary
    const cleaned = Object.fromEntries(
      Object.entries(primary).filter(([key]) => !replaced.has(key.toUpperCase())),
    )
    return { ...cleaned, ...additions }
  }
  const additions: Record<string, string> = {}
  const ownNonEmpty = (env: ProcessEnvironment, key: string): string | undefined =>
    hasOwnKey(env, key) ? nonEmpty(env[key]) : undefined
  if (!hasHttpProxy(primary)) {
    const upper = ownNonEmpty(fallback, "HTTP_PROXY")
    const lower = ownNonEmpty(fallback, "http_proxy")
    if (upper !== undefined) additions.HTTP_PROXY = upper
    if (lower !== undefined) additions.http_proxy = lower
  }
  if (!hasHttpsProxy(primary)) {
    const upper = ownNonEmpty(fallback, "HTTPS_PROXY")
    const lower = ownNonEmpty(fallback, "https_proxy")
    if (upper !== undefined) additions.HTTPS_PROXY = upper
    if (lower !== undefined) additions.https_proxy = lower
  }
  if (!hasAllProxy(primary)) {
    const upper = ownNonEmpty(fallback, "ALL_PROXY")
    const lower = ownNonEmpty(fallback, "all_proxy")
    if (upper !== undefined) additions.ALL_PROXY = upper
    if (lower !== undefined) additions.all_proxy = lower
  }
  if (firstNonEmptyCaseInsensitive(primary, "NO_PROXY") === undefined) {
    const upper = ownNonEmpty(fallback, "NO_PROXY")
    const lower = ownNonEmpty(fallback, "no_proxy")
    if (upper !== undefined) additions.NO_PROXY = upper
    if (lower !== undefined) additions.no_proxy = lower
  }
  return Object.keys(additions).length === 0 ? primary : { ...primary, ...additions }
}

/** Formats an HTTP proxy URL with properly bracketed IPv6 hosts and percent-encoded credentials. */
export const formatProxyUrl = (options: {
  readonly host: string
  readonly port: number
  readonly username?: string
  readonly password?: string
}): string => {
  const host = options.host.includes(":") && !options.host.startsWith("[")
    ? `[${options.host}]`
    : options.host
  const authority = options.username !== undefined && options.username.length > 0
    ? options.password !== undefined
      ? `${encodeURIComponent(options.username)}:${encodeURIComponent(options.password)}@${host}:${options.port}`
      : `${encodeURIComponent(options.username)}@${host}:${options.port}`
    : `${host}:${options.port}`
  return `http://${authority}`
}

/** Strips any embedded proxy username/password before diagnostic logging or display. */
export const redactProxyUrl = (raw: string): string => {
  try {
    const parsed = new URL(raw.includes("://") ? raw : `http://${raw}`)
    if (parsed.username || parsed.password) {
      const port = parsed.port ? `:${parsed.port}` : ""
      return `${parsed.protocol}//***@${parsed.hostname}${port}${parsed.pathname === "/" ? "" : parsed.pathname}`
    }
    return raw
  } catch {
    return raw.replace(/(\/\/)[^/@\s]+@/, "$1***@")
  }
}

/**
 * Extracts per-(host, port) Basic credentials embedded in active proxy environment variables,
 * used by Electron's `app.on("login")` handler when Chromium challenges for proxy auth.
 */
export const extractProxyCredentials = (env: ProcessEnvironment): readonly ProxyCredentialEntry[] => {
  const seen = new Set<string>()
  const entries: ProxyCredentialEntry[] = []
  const keys = ["HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"] as const
  for (const key of keys) {
    const raw = nonEmpty(env[key])
    if (!raw) continue
    try {
      const parsed = new URL(raw.includes("://") ? raw : `http://${raw}`)
      if (!parsed.username && !parsed.password) continue
      const port = parsed.port ? Number(parsed.port) : parsed.protocol === "https:" ? 443 : 80
      if (!Number.isInteger(port) || port <= 0 || port > 65535) continue
      const host = parsed.hostname.replace(/^\[|\]$/g, "").toLowerCase()
      const id = `${host}:${port}`
      if (seen.has(id)) continue
      seen.add(id)
      entries.push({
        host,
        port,
        username: decodeURIComponent(parsed.username),
        password: decodeURIComponent(parsed.password),
      })
    } catch {
      // Ignore malformed URLs; downstream clients will handle or report them.
    }
  }
  return entries
}

/**
 * Selects the proxy URL for a target HTTP(S) URL according to `HTTP_PROXY` / `HTTPS_PROXY` /
 * `ALL_PROXY` and `NO_PROXY` rules. Returns `undefined` if the target should connect directly.
 */
export const selectProxyForUrl = (
  target: string | URL,
  env: ProcessEnvironment,
): string | undefined => {
  let url: URL
  try {
    url = target instanceof URL ? target : new URL(target)
  } catch {
    return undefined
  }
  if (url.protocol !== "http:" && url.protocol !== "https:") return undefined
  const host = url.hostname.replace(/^\[|\]$/g, "").toLowerCase()
  const port = url.port || (url.protocol === "https:" ? "443" : "80")
  const noProxyRaw = firstNonEmptyCaseInsensitive(env, "NO_PROXY")
  if (noProxyRaw) {
    for (const part of noProxyRaw.split(",")) {
      const rule = part.trim().toLowerCase()
      if (!rule) continue
      if (rule === "*") return undefined
      const ruleHostPort = /^\[([^\]]+)\]:(\d+)$/.exec(rule)
      if (ruleHostPort) {
        if (host === ruleHostPort[1] && port === ruleHostPort[2]) return undefined
        continue
      }
      const colonIdx = rule.lastIndexOf(":")
      const isBareIpv6 = rule.includes(":") && rule.indexOf(":") !== colonIdx
      if (!isBareIpv6 && colonIdx > 0 && /^\d+$/.test(rule.slice(colonIdx + 1))) {
        const ruleHost = rule.slice(0, colonIdx).replace(/^\*\./, ".")
        const rulePort = rule.slice(colonIdx + 1)
        if (port === rulePort && matchesNoProxyHost(host, ruleHost)) return undefined
        continue
      }
      if (matchesNoProxyHost(host, rule.replace(/^\[|\]$/g, ""))) return undefined
    }
  }
  if (url.protocol === "https:") {
    return firstNonEmptyCaseInsensitive(env, "HTTPS_PROXY") ?? firstNonEmptyCaseInsensitive(env, "ALL_PROXY")
  }
  return firstNonEmptyCaseInsensitive(env, "HTTP_PROXY") ?? firstNonEmptyCaseInsensitive(env, "ALL_PROXY")
}

const matchesNoProxyHost = (host: string, rule: string): boolean => {
  const normalized = rule.startsWith("*.") ? rule.slice(1) : rule
  if (normalized.startsWith(".")) {
    return host === normalized.slice(1) || host.endsWith(normalized)
  }
  return host === normalized || host.endsWith(`.${normalized}`)
}

/** Arguments for macOS `/usr/bin/open --env` to forward caller-set proxy variables into `Magnitude.app`. */
export const macOpenProxyEnvArguments = (env: ProcessEnvironment): readonly string[] => {
  const args: string[] = []
  for (const key of PROXY_ENV_KEYS) {
    const value = nonEmpty(env[key])
    if (value !== undefined) args.push("--env", `${key}=${value}`)
  }
  return args
}

const validProxyHost = (value: string | undefined): string | undefined => {
  const host = nonEmpty(value)
  if (!host || /[\s/@]/.test(host)) return undefined
  return host
}

const validProxyPort = (value: string | undefined): number | undefined => {
  const raw = nonEmpty(value)
  if (!raw || !/^\d+$/.test(raw)) return undefined
  const port = Number(raw)
  return Number.isInteger(port) && port >= 1 && port <= 65535 ? port : undefined
}

/** Parses `scutil --proxy` output on macOS. */
export const parseScutilProxy = (output: string): MacSystemProxyConfig => {
  const scalars = new Map<string, string>()
  const exceptions: string[] = []
  let inExceptions = false
  let arrayDepth = 0

  for (const line of output.split(/\r?\n/)) {
    if (inExceptions) {
      if (/^\s*\}/.test(line)) {
        inExceptions = false
        continue
      }
      const item = /^\s*\d+\s*:\s*(.+?)\s*$/.exec(line)
      if (item) exceptions.push(item[1]!)
      continue
    }
    if (arrayDepth > 0) {
      if (/\{\s*$/.test(line)) arrayDepth += 1
      if (/^\s*\}/.test(line)) arrayDepth -= 1
      continue
    }
    const arrayHeader = /^\s*([A-Za-z0-9_]+)\s*:\s*<array>\s*\{\s*$/.exec(line)
    if (arrayHeader) {
      if (arrayHeader[1] === "ExceptionsList") inExceptions = true
      else arrayDepth = 1
      continue
    }
    const dictHeader = /^\s*[A-Za-z0-9_]+\s*:\s*<dictionary>\s*\{\s*$/.exec(line)
    if (dictHeader) {
      arrayDepth = 1
      continue
    }
    const scalar = /^\s*([A-Za-z0-9_]+)\s*:\s*(.+?)\s*$/.exec(line)
    if (scalar) scalars.set(scalar[1]!, scalar[2]!)
  }

  const endpoint = (enableKey: string, hostKey: string, portKey: string, userKey: string): MacSystemProxyEndpoint | undefined => {
    if (scalars.get(enableKey) !== "1") return undefined
    const host = validProxyHost(scalars.get(hostKey))
    const port = validProxyPort(scalars.get(portKey))
    if (!host || port === undefined) return undefined
    const user = nonEmpty(scalars.get(userKey))
    return user !== undefined ? { host, port, user } : { host, port }
  }

  const http = endpoint("HTTPEnable", "HTTPProxy", "HTTPPort", "HTTPUser")
  const https = endpoint("HTTPSEnable", "HTTPSProxy", "HTTPSPort", "HTTPSUser")
  return {
    ...(http ? { http } : {}),
    ...(https ? { https } : {}),
    exceptions,
  }
}

/**
 * Decodes an Apple `security` CLI `print_buffer` value: either `"literal ASCII"` or `0x<HEX> "preview"`.
 */
export const decodeSecurityBlob = (raw: string): string | undefined => {
  const trimmed = raw.trim()
  if (trimmed === "" || trimmed === "<NULL>") return undefined
  const hex = /^0x([0-9A-Fa-f]+)(?:\s|$)/.exec(trimmed)
  if (hex) {
    if (hex[1]!.length % 2 !== 0) return undefined
    return Buffer.from(hex[1]!, "hex").toString("utf8")
  }
  if (trimmed.startsWith('"') && trimmed.endsWith('"') && trimmed.length >= 2) {
    return trimmed.slice(1, -1)
  }
  return undefined
}

/** Parses `security find-internet-password ... -g` stdout (attributes) and stderr (`password: ...`). */
export const parseSecurityInternetPassword = (stdout: string, stderr: string): KeychainInternetPassword => {
  let account: string | undefined
  let password: string | undefined
  for (const line of stdout.split(/\r?\n/)) {
    const match = /^\s*"acct"<blob>=(.+)$/.exec(line)
    if (match) {
      account = decodeSecurityBlob(match[1]!)
      break
    }
  }
  for (const line of `${stderr}\n${stdout}`.split(/\r?\n/)) {
    const match = /^password:\s*(.*)$/.exec(line)
    if (match) {
      password = decodeSecurityBlob(match[1]!)
      break
    }
  }
  return {
    ...(account !== undefined ? { account } : {}),
    ...(password !== undefined ? { password } : {}),
  }
}

const defaultCommandRunner: ProxyCommandRunner = (executable, args, timeoutMilliseconds) =>
  Effect.async<ProxyCommandOutput | undefined>(resume => {
    const child = execFile(
      executable,
      [...args],
      {
        timeout: timeoutMilliseconds,
        maxBuffer: 256 * 1024,
        encoding: "utf8",
      },
      (error, stdout, stderr) => {
        if (!error) {
          resume(Effect.succeed({ code: 0, stdout: String(stdout ?? ""), stderr: String(stderr ?? "") }))
          return
        }
        const exitCode = typeof (error as { code?: unknown }).code === "number"
          ? (error as { code: number }).code
          : undefined
        if (exitCode !== undefined) {
          resume(Effect.succeed({ code: exitCode, stdout: String(stdout ?? ""), stderr: String(stderr ?? "") }))
          return
        }
        resume(Effect.succeed<ProxyCommandOutput | undefined>(undefined))
      },
    )
    return Effect.sync(() => {
      if (child.exitCode === null && child.signalCode === null) child.kill("SIGKILL")
    })
  })

const lookupMacKeychainProxyPassword = (
  runCommand: ProxyCommandRunner,
  endpoint: MacSystemProxyEndpoint,
  protocol: "htpx" | "htsx",
  timeoutMilliseconds: number,
) => Effect.gen(function* () {
  const args = [
    "find-internet-password",
    "-s", endpoint.host,
    "-P", String(endpoint.port),
    "-r", protocol,
    ...(endpoint.user !== undefined ? ["-a", endpoint.user] : []),
    "-g",
  ]
  const result = yield* runCommand("/usr/bin/security", args, timeoutMilliseconds)
  if (!result || result.code !== 0) return undefined
  const parsed = parseSecurityInternetPassword(result.stdout, result.stderr)
  const username = parsed.account ?? endpoint.user
  if (!username || parsed.password === undefined) return undefined
  return { username, password: parsed.password } as const
})

/**
 * Single owner of outbound proxy environment resolution for Magnitude's service and update stack:
 * 1. Preserves explicit proxy environment variables from `environment`.
 * 2. Fills missing proxy variables from `fallbackEnvironment` (e.g., login-shell environment on GUI launch).
 * 3. On macOS, when HTTP/HTTPS proxy variables are still unset, resolves System Settings (`scutil --proxy`)
 *    and Keychain Internet Password credentials (`htpx` / `htsx`) into `HTTP_PROXY` / `HTTPS_PROXY` / `NO_PROXY`.
 * 4. Guarantees `127.0.0.1`, `localhost`, and `::1` remain in `NO_PROXY` whenever any proxy is active.
 */
export const resolveServiceProxyEnvironment = (options: {
  readonly environment: ProcessEnvironment
  readonly fallbackEnvironment?: ProcessEnvironment
  readonly platform?: NodeJS.Platform
  readonly allowKeychain?: boolean
  readonly timeoutMilliseconds?: number
  readonly runCommand?: ProxyCommandRunner
}): Effect.Effect<ProxyEnvironmentResolution> => Effect.gen(function* () {
  const platform = options.platform ?? process.platform
  const timeout = options.timeoutMilliseconds ?? 5_000
  const runCommand = options.runCommand ?? defaultCommandRunner
  const merged = mergeProxyEnvironment(options.environment, options.fallbackEnvironment, platform)
  const hadEnvProxy = hasProxyEnvironment(merged)

  if (platform !== "darwin" || hasAllProxy(merged) || (hasHttpProxy(merged) && hasHttpsProxy(merged))) {
    return {
      environment: ensureLoopbackNoProxy(merged, platform),
      source: hadEnvProxy ? "environment" : "none",
    }
  }

  const scutil = yield* runCommand("/usr/sbin/scutil", ["--proxy"], timeout)
  if (!scutil || scutil.code !== 0) {
    return {
      environment: ensureLoopbackNoProxy(merged, platform),
      source: hadEnvProxy ? "environment" : "none",
    }
  }

  const systemProxy = parseScutilProxy(scutil.stdout)
  const additions: Record<string, string> = {}
  let usedMacSystemProxy = false
  const allowKeychain = options.allowKeychain ?? true

  if (!hasHttpProxy(merged) && systemProxy.http) {
    const credentials = allowKeychain
      ? yield* lookupMacKeychainProxyPassword(runCommand, systemProxy.http, "htpx", timeout)
      : undefined
    additions.HTTP_PROXY = formatProxyUrl({
      host: systemProxy.http.host,
      port: systemProxy.http.port,
      ...(credentials ? { username: credentials.username, password: credentials.password } : {}),
    })
    usedMacSystemProxy = true
  }

  if (!hasHttpsProxy(merged) && systemProxy.https) {
    const credentials = allowKeychain
      ? yield* lookupMacKeychainProxyPassword(runCommand, systemProxy.https, "htsx", timeout)
      : undefined
    additions.HTTPS_PROXY = formatProxyUrl({
      host: systemProxy.https.host,
      port: systemProxy.https.port,
      ...(credentials ? { username: credentials.username, password: credentials.password } : {}),
    })
    usedMacSystemProxy = true
  }

  if (!usedMacSystemProxy) {
    return {
      environment: ensureLoopbackNoProxy(merged, platform),
      source: hadEnvProxy ? "environment" : "none",
    }
  }

  const noProxy = mergeNoProxy(envValuesCaseInsensitive(merged, "NO_PROXY"), systemProxy.exceptions)
  const hasLowerNoProxy = hasOwnKey(merged, "no_proxy") && merged.no_proxy !== undefined
  const resolved: ProcessEnvironment = {
    ...merged,
    ...additions,
    NO_PROXY: noProxy,
    ...(hasLowerNoProxy ? { no_proxy: noProxy } : {}),
  }

  return {
    environment: resolved,
    source: hadEnvProxy ? "environment" : "macos-system",
  }
})

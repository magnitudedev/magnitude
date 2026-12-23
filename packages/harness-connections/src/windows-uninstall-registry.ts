import { execFileSync } from "node:child_process"
import { basename, dirname, win32 } from "node:path"
import { envVar } from "./shell-env"

export const WINDOWS_UNINSTALL_REGISTRY_ROOTS = [
  "HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall",
  "HKLM\\Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall",
  "HKLM\\Software\\WOW6432Node\\Microsoft\\Windows\\CurrentVersion\\Uninstall",
] as const

export const WINDOWS_UNINSTALL_REGISTRY_TIMEOUT_MS = 500
export const WINDOWS_UNINSTALL_REGISTRY_TTL_MS = 15_000
const REG_QUERY_MAX_BUFFER_BYTES = 8 * 1024 * 1024

const UNINSTALLER_BASENAME_PATTERN = /^(?:unins|uninstall|setup|update|squirrel)/i

export type RegQueryRunner = (root: string, timeoutMs: number) => string | undefined

export interface WindowsUninstallEntry {
  readonly keyPath: string
  readonly subkeyName: string
  readonly displayName?: string
  readonly publisher?: string
  readonly installLocation?: string
  readonly displayIcon?: string
}

export interface WindowsUninstallQueryOptions {
  readonly platform?: NodeJS.Platform
  readonly environment?: Readonly<Record<string, string | undefined>>
  readonly runRegQuery?: RegQueryRunner
  readonly timeoutMs?: number
  readonly ttlMs?: number
  readonly now?: () => number
  readonly useCache?: boolean
}

export interface WindowsUninstallMatch {
  readonly installRoots: ReadonlyArray<string>
  readonly displayIconExecutables: ReadonlyArray<string>
}

interface CachedRegistrySnapshot {
  readonly entries: ReadonlyArray<WindowsUninstallEntry>
  readonly expiresAt: number
}

let cachedSnapshot: CachedRegistrySnapshot | undefined

export const resetWindowsUninstallRegistryCache = (): void => {
  cachedSnapshot = undefined
}

const defaultRegQueryRunner: RegQueryRunner = (root, timeoutMs) => {
  try {
    return execFileSync("reg.exe", ["query", root, "/s"], {
      encoding: "utf8",
      timeout: timeoutMs,
      windowsHide: true,
      maxBuffer: REG_QUERY_MAX_BUFFER_BYTES,
      stdio: ["ignore", "pipe", "ignore"],
    })
  } catch {
    return undefined
  }
}

interface MutableUninstallEntry {
  readonly keyPath: string
  readonly subkeyName: string
  displayName?: string
  publisher?: string
  installLocation?: string
  displayIcon?: string
}

/**
 * Parse `reg.exe query <UninstallRoot> /s` stdout into structured uninstall entries.
 */
export const parseWindowsUninstallOutput = (output: string): ReadonlyArray<WindowsUninstallEntry> => {
  const entries: Array<MutableUninstallEntry> = []
  let current: MutableUninstallEntry | undefined

  for (const rawLine of output.split(/\r?\n/)) {
    if (rawLine.trim() === "") continue

    if (!/^\s/.test(rawLine)) {
      const keyPath = rawLine.trim()
      if (/^(?:HKEY_|HK[A-Z]{2}\\)/i.test(keyPath)) {
        const lastSlash = keyPath.lastIndexOf("\\")
        const subkeyName = lastSlash >= 0 ? keyPath.slice(lastSlash + 1) : keyPath
        current = { keyPath, subkeyName }
        entries.push(current)
      } else {
        current = undefined
      }
      continue
    }

    if (current === undefined) continue
    const match = /^\s+(.+?)\s{2,}(REG_[A-Z0-9_]+)(?:\s{2,}(.*))?$/.exec(rawLine)
    if (!match) continue
    const valueName = match[1]!.trim().toLowerCase()
    const valueData = (match[3] ?? "").trim()
    if (!valueData) continue

    if (valueName === "displayname") current.displayName = valueData
    else if (valueName === "publisher") current.publisher = valueData
    else if (valueName === "installlocation") current.installLocation = valueData
    else if (valueName === "displayicon") current.displayIcon = valueData
  }

  return entries.filter((entry) =>
    entry.displayName !== undefined
    || entry.installLocation !== undefined
    || entry.displayIcon !== undefined,
  )
}

const expandWindowsEnvVars = (
  value: string,
  environment: Readonly<Record<string, string | undefined>>,
): string => value.replace(/%([^%]+)%/g, (match, name: string) => envVar(environment, name, "win32") ?? match)

const stripLeadingQuotes = (value: string): string => {
  const trimmed = value.trim()
  if (trimmed.startsWith("\"")) {
    const closing = trimmed.indexOf("\"", 1)
    return (closing > 1 ? trimmed.slice(1, closing) : trimmed.slice(1)).trim()
  }
  return trimmed
}

const trimTrailingSeparators = (value: string): string => {
  if (/^[A-Za-z]:[\\/]+$/.test(value)) return `${value.slice(0, 2)}\\`
  if (/^[\\/]+$/.test(value)) return value[0]!
  return value.replace(/[\\/]+$/, "")
}

const parentDirectory = (filePath: string): string | undefined => {
  const dir = filePath.includes("\\") ? win32.dirname(filePath) : dirname(filePath)
  if (!dir || dir === "." || dir === filePath) return undefined
  return trimTrailingSeparators(dir)
}

const baseFileName = (filePath: string): string =>
  filePath.includes("\\") ? win32.basename(filePath) : basename(filePath)

export const parseUninstallInstallLocation = (
  raw: string | undefined,
  environment: Readonly<Record<string, string | undefined>> = process.env,
): string | undefined => {
  if (!raw) return undefined
  const cleaned = trimTrailingSeparators(expandWindowsEnvVars(stripLeadingQuotes(raw), environment).trim())
  return cleaned.length > 0 ? cleaned : undefined
}

export const parseUninstallDisplayIconPath = (
  raw: string | undefined,
  environment: Readonly<Record<string, string | undefined>> = process.env,
): string | undefined => {
  if (!raw) return undefined
  const trimmed = raw.trim()
  const extracted = trimmed.startsWith("\"")
    ? stripLeadingQuotes(trimmed)
    : trimmed.replace(/,\s*-?\d+$/, "").trim()
  const expanded = expandWindowsEnvVars(extracted, environment).trim()
  return expanded.length > 0 ? expanded : undefined
}

/**
 * Query all Windows Uninstall Registry hives (HKCU, HKLM, and HKLM WOW6432Node).
 * Only executes on `win32`; production queries are cached for 15 s so polling never
 * repeatedly spawns `reg.exe`.
 */
export const queryWindowsUninstallEntries = (
  options?: WindowsUninstallQueryOptions,
): ReadonlyArray<WindowsUninstallEntry> => {
  const platform = options?.platform ?? process.platform
  if (platform !== "win32") return []

  const now = options?.now ?? Date.now
  const ttlMs = options?.ttlMs ?? WINDOWS_UNINSTALL_REGISTRY_TTL_MS
  const timeoutMs = options?.timeoutMs ?? WINDOWS_UNINSTALL_REGISTRY_TIMEOUT_MS
  const useCache = options?.useCache ?? (options?.runRegQuery === undefined)

  if (useCache && cachedSnapshot !== undefined && now() < cachedSnapshot.expiresAt) {
    return cachedSnapshot.entries
  }

  const run = options?.runRegQuery ?? defaultRegQueryRunner
  const entries: Array<WindowsUninstallEntry> = []
  for (const root of WINDOWS_UNINSTALL_REGISTRY_ROOTS) {
    const output = run(root, timeoutMs)
    if (output) entries.push(...parseWindowsUninstallOutput(output))
  }

  if (useCache) {
    cachedSnapshot = { entries, expiresAt: now() + ttlMs }
  }
  return entries
}

const pushUniquePath = (target: Array<string>, seen: Set<string>, candidate: string | undefined): void => {
  if (!candidate) return
  const key = candidate.toLowerCase()
  if (seen.has(key)) return
  seen.add(key)
  target.push(candidate)
}

/**
 * Resolve custom Windows install roots and fallback GUI executables from Uninstall Registry
 * entries matching `matcher`. Callers should invoke this ONLY after `PATH` and static roots miss.
 */
export const findWindowsUninstallInstallations = (
  matcher: (entry: WindowsUninstallEntry) => boolean,
  options?: WindowsUninstallQueryOptions,
): WindowsUninstallMatch => {
  const environment = options?.environment ?? process.env
  const entries = queryWindowsUninstallEntries(options)
  const installRoots: Array<string> = []
  const seenRoots = new Set<string>()
  const displayIconExecutables: Array<string> = []
  const seenIcons = new Set<string>()

  for (const entry of entries) {
    if (!matcher(entry)) continue
    pushUniquePath(installRoots, seenRoots, parseUninstallInstallLocation(entry.installLocation, environment))
    const iconPath = parseUninstallDisplayIconPath(entry.displayIcon, environment)
    if (iconPath !== undefined) {
      pushUniquePath(installRoots, seenRoots, parentDirectory(iconPath))
      const file = baseFileName(iconPath)
      if (/\.exe$/i.test(file) && !UNINSTALLER_BASENAME_PATTERN.test(file)) {
        pushUniquePath(displayIconExecutables, seenIcons, iconPath)
      }
    }
  }

  return { installRoots, displayIconExecutables }
}

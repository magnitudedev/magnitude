/** Single owner for folder display, equality, persistence, and sidebar grouping. */

const LAST_FOLDER_KEY = "magnitude.chat.lastFolder"
const COLLAPSED_FOLDERS_KEY = "magnitude.chat.collapsedFolders"

const isCaseInsensitivePlatform = (platform?: string) => platform === "darwin" || platform === "win32"

const trimSlashes = (path: string) => {
  if (/^[A-Za-z]:[\\/]?$/.test(path)) return `${path.slice(0, 2)}\\`
  const stripped = path.replace(/[\\/]+$/, "")
  return stripped.length > 0 ? stripped : "/"
}

/** Stable key for comparing two folder paths: case-folded only on macOS/Windows, case-sensitive on Linux. */
export const folderKey = (path: string, homeDirectory?: string, platform?: string): string => {
  const resolved = path === "~" && homeDirectory ? homeDirectory : path
  const normalized = trimSlashes(resolved).replace(/\\/g, "/")
  return isCaseInsensitivePlatform(platform) ? normalized.toLowerCase() : normalized
}

export const isHomeFolder = (path: string, homeDirectory?: string, platform?: string): boolean =>
  path === "~" || (homeDirectory !== undefined && folderKey(path, undefined, platform) === folderKey(homeDirectory, undefined, platform))

export const sameFolder = (left: string, right: string, homeDirectory?: string, platform?: string): boolean =>
  folderKey(left, homeDirectory, platform) === folderKey(right, homeDirectory, platform)

/** Friendly short name for a folder: `Home` for `~`, otherwise its leaf folder name. */
export const folderLabel = (path: string, homeDirectory?: string, platform?: string): string => {
  if (isHomeFolder(path, homeDirectory, platform)) return "Home"
  const trimmed = trimSlashes(path)
  if (trimmed === "/" || /^[A-Za-z]:\\$/.test(trimmed)) return trimmed
  const slash = Math.max(trimmed.lastIndexOf("/"), trimmed.lastIndexOf("\\"))
  return slash >= 0 ? trimmed.slice(slash + 1) : trimmed
}

/** Compact path with `~` substituted for `homeDirectory` when inside home. */
export const displayFolderPath = (path: string, homeDirectory?: string, platform?: string): string => {
  if (isHomeFolder(path, homeDirectory, platform)) return "~"
  if (!homeDirectory) return path
  // A filesystem root already ends in the separator added by the prefix check.
  const normalizedHome = trimSlashes(homeDirectory).replace(/\\/g, "/").replace(/\/$/, "")
  const normalized = trimSlashes(path).replace(/\\/g, "/")
  const matchesHomePrefix = isCaseInsensitivePlatform(platform)
    ? normalized.toLowerCase().startsWith(`${normalizedHome.toLowerCase()}/`)
    : normalized.startsWith(`${normalizedHome}/`)
  if (matchesHomePrefix) {
    return `~${normalized.slice(normalizedHome.length)}`
  }
  return path
}

export const readLastFolder = (): string | undefined => {
  try {
    const saved = localStorage.getItem(LAST_FOLDER_KEY)
    return saved && saved.trim().length > 0 ? saved : undefined
  } catch {
    return undefined
  }
}

export const saveLastFolder = (cwd: string): void => {
  try {
    localStorage.setItem(LAST_FOLDER_KEY, cwd)
  } catch {
    /* Private windows can still hold the folder in memory. */
  }
}

export const clearLastFolder = (): void => {
  try {
    localStorage.removeItem(LAST_FOLDER_KEY)
  } catch {
    /* Ignore storage errors in private windows. */
  }
}

export const readCollapsedFolders = (): ReadonlySet<string> => {
  try {
    const raw = localStorage.getItem(COLLAPSED_FOLDERS_KEY)
    if (!raw) return new Set()
    const parsed: unknown = JSON.parse(raw)
    return Array.isArray(parsed) ? new Set(parsed.filter((item): item is string => typeof item === "string")) : new Set()
  } catch {
    return new Set()
  }
}

export const saveCollapsedFolders = (keys: ReadonlySet<string>): void => {
  try {
    localStorage.setItem(COLLAPSED_FOLDERS_KEY, JSON.stringify([...keys]))
  } catch {
    /* Ignore storage errors in private windows. */
  }
}

export interface FolderGroup<T extends { readonly cwd: string }> {
  readonly key: string
  readonly cwd: string
  readonly label: string
  readonly sessions: ReadonlyArray<T>
}

/**
 * Groups sessions by folder, preserving newest-first order both across groups (by each group's most
 * recent chat) and within each group.
 */
export function groupSessionsByFolder<T extends { readonly cwd: string }>(
  sessions: ReadonlyArray<T>,
  homeDirectory?: string,
  platform?: string,
): ReadonlyArray<FolderGroup<T>> {
  const groups: Array<{ readonly key: string; readonly cwd: string; readonly label: string; readonly sessions: T[] }> = []
  const byKey = new Map<string, (typeof groups)[number]>()
  for (const session of sessions) {
    const key = folderKey(session.cwd, homeDirectory, platform)
    let group = byKey.get(key)
    if (!group) {
      group = { key, cwd: session.cwd, label: folderLabel(session.cwd, homeDirectory, platform), sessions: [] }
      byKey.set(key, group)
      groups.push(group)
    }
    group.sessions.push(session)
  }
  return groups
}

/** Distinct recent folders (current first if provided, then from sessions newest-first, plus Home). */
export function recentFoldersOf(
  sessions: ReadonlyArray<{ readonly cwd: string }>,
  current: string,
  homeDirectory?: string,
  platform?: string,
  limit = 8,
): ReadonlyArray<string> {
  const seen = new Set<string>()
  const result: string[] = []
  const add = (path: string) => {
    const key = folderKey(path, homeDirectory, platform)
    if (seen.has(key)) return
    seen.add(key)
    result.push(path)
  }
  add(current)
  for (const session of sessions) {
    if (result.length >= limit) break
    add(session.cwd)
  }
  const home = homeDirectory ?? "~"
  if (!seen.has(folderKey(home, homeDirectory, platform))) add(home)
  return result
}

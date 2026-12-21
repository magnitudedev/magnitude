/** Single owner for folder display, equality, persistence, and sidebar grouping. */

const LAST_FOLDER_KEY = "magnitude.chat.lastFolder"
const COLLAPSED_FOLDERS_KEY = "magnitude.chat.collapsedFolders"

const trimSlashes = (path: string) => {
  if (/^[A-Za-z]:[\\/]?$/.test(path)) return `${path.slice(0, 2)}\\`
  const stripped = path.replace(/[\\/]+$/, "")
  return stripped.length > 0 ? stripped : "/"
}

/** Stable key for comparing two folder paths (case-insensitive for Windows drive/macOS paths, normalized slashes). */
export const folderKey = (path: string, homeDirectory?: string): string => {
  const resolved = path === "~" && homeDirectory ? homeDirectory : path
  const normalized = trimSlashes(resolved).replace(/\\/g, "/")
  return normalized.toLowerCase()
}

export const isHomeFolder = (path: string, homeDirectory?: string): boolean =>
  path === "~" || (homeDirectory !== undefined && folderKey(path) === folderKey(homeDirectory))

export const sameFolder = (left: string, right: string, homeDirectory?: string): boolean =>
  folderKey(left, homeDirectory) === folderKey(right, homeDirectory)

/** Friendly short name for a folder: `Home` for `~`, otherwise its leaf folder name. */
export const folderLabel = (path: string, homeDirectory?: string): string => {
  if (isHomeFolder(path, homeDirectory)) return "Home"
  const trimmed = trimSlashes(path)
  if (trimmed === "/" || /^[A-Za-z]:\\$/.test(trimmed)) return trimmed
  const slash = Math.max(trimmed.lastIndexOf("/"), trimmed.lastIndexOf("\\"))
  return slash >= 0 ? trimmed.slice(slash + 1) : trimmed
}

/** Compact path with `~` substituted for `homeDirectory` when inside home. */
export const displayFolderPath = (path: string, homeDirectory?: string): string => {
  if (isHomeFolder(path, homeDirectory)) return "~"
  if (!homeDirectory) return path
  const normalizedHome = trimSlashes(homeDirectory).replace(/\\/g, "/")
  const normalized = trimSlashes(path).replace(/\\/g, "/")
  if (normalized.toLowerCase().startsWith(`${normalizedHome.toLowerCase()}/`)) {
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
): ReadonlyArray<FolderGroup<T>> {
  const groups: Array<{ readonly key: string; readonly cwd: string; readonly label: string; readonly sessions: T[] }> = []
  const byKey = new Map<string, (typeof groups)[number]>()
  for (const session of sessions) {
    const key = folderKey(session.cwd, homeDirectory)
    let group = byKey.get(key)
    if (!group) {
      group = { key, cwd: session.cwd, label: folderLabel(session.cwd, homeDirectory), sessions: [] }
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
  limit = 8,
): ReadonlyArray<string> {
  const seen = new Set<string>()
  const result: string[] = []
  const add = (path: string) => {
    const key = folderKey(path, homeDirectory)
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
  if (!seen.has(folderKey(home, homeDirectory))) add(home)
  return result
}

import { resolve, sep } from 'node:path'

/**
 * Returns `path` unchanged when it stays inside `root`, throws otherwise. Ids
 * from callers must never escape the store (`..` segments, absolute paths).
 */
export function insideRoot(root: string, path: string): string {
  const base = resolve(root)
  const resolved = resolve(path)
  if (resolved !== base && !resolved.startsWith(base + sep)) {
    throw new Error(`Path escapes storage root ${base}: ${path}`)
  }
  return path
}

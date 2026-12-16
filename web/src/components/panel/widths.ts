import { useCallback, useState } from "react"

/** What the panel shows, for its width: each gets its own default and remembers its own dragged width. */
export type WidthKind = "tree" | "files" | "files-tree"

export const MIN_CHAT_WIDTH = 360
export const MIN_PANEL_WIDTH = 320
export const DEFAULT_TREE_WIDTH = 240
export const MIN_TREE_WIDTH = 160
/** The narrowest a file is shown beside the tree; the tree gives way first. */
export const MIN_FILE_WIDTH = 160

const clamp = (value: number, min: number, max: number) => Math.min(Math.max(value, min), Math.max(min, max))

/**
 * The width a kind wants within `space`, the room right of the app sidebar: a share of it, kept between bounds that
 * come from the content (readable lines for files). The chat always keeps its minimum.
 */
export const panelWidth = (kind: WidthKind, space: number, preferred: Partial<Record<WidthKind, number>>, treeWidth: number): number => {
  const files = preferred.files ?? clamp(space * 0.5, 520, 900)
  const wanted = preferred[kind] ?? (
    kind === "tree" ? Math.max(360, treeWidth + 120)
      : kind === "files" ? files
      : files + treeWidth
  )
  return clamp(Math.round(wanted), MIN_PANEL_WIDTH, space - MIN_CHAT_WIDTH)
}

const WIDTHS_KEY = "magnitude.panelWidths"
const TREE_KEY = "magnitude.panelTreeWidth"

const read = <A>(key: string, fallback: A, valid: (value: unknown) => value is A): A => {
  try {
    const value: unknown = JSON.parse(localStorage.getItem(key) ?? "null")
    return valid(value) ? value : fallback
  } catch {
    return fallback
  }
}

const write = (key: string, value: unknown) => {
  try { localStorage.setItem(key, JSON.stringify(value)) } catch { /* unavailable storage only loses the preference */ }
}

const isWidths = (value: unknown): value is Partial<Record<WidthKind, number>> =>
  typeof value === "object" && value !== null && Object.values(value).every((width) => typeof width === "number" && width >= MIN_PANEL_WIDTH)

const isTreeWidth = (value: unknown): value is number => typeof value === "number" && value >= MIN_TREE_WIDTH

/** The widths the user dragged, per kind, remembered on this device. */
export const usePreferredWidths = () => {
  const [widths, setWidths] = useState(() => read(WIDTHS_KEY, {}, isWidths))
  const save = useCallback((kind: WidthKind, width: number) => setWidths((current) => {
    const next = { ...current, [kind]: Math.round(width) }
    write(WIDTHS_KEY, next)
    return next
  }), [])
  return [widths, save] as const
}

/** The tree column's width in Files tabs, remembered on this device. */
export const useTreeWidth = () => {
  const [width, setWidth] = useState(() => read(TREE_KEY, DEFAULT_TREE_WIDTH, isTreeWidth))
  const save = useCallback((next: number) => {
    const rounded = Math.round(Math.max(MIN_TREE_WIDTH, next))
    setWidth(rounded)
    write(TREE_KEY, rounded)
  }, [])
  return [width, save] as const
}

import { useCallback, useSyncExternalStore } from "react"

/** What the panel shows, for its width: each gets its own default and remembers its own dragged width. */
export type WidthKind = "files" | "files-tree"

export type ChatWidth = "standard" | "wide" | "full"

export const MIN_CHAT_WIDTH = 360
export const MIN_PANEL_WIDTH = 320
export const DEFAULT_TREE_WIDTH = 240
export const MIN_TREE_WIDTH = 160
/** The narrowest a file is shown beside the tree; the tree gives way first. */
export const MIN_FILE_WIDTH = 160

export const DEFAULT_SIDEBAR_WIDTH = 240
export const MIN_SIDEBAR_WIDTH = 200
export const MAX_SIDEBAR_WIDTH = 480
export const DEFAULT_CHAT_WIDTH: ChatWidth = "standard"

export const CHAT_WIDTH_CSS: Record<ChatWidth, string> = {
  standard: "760px",
  wide: "980px",
  full: "100%",
}

const clamp = (value: number, min: number, max: number) => Math.min(Math.max(value, min), Math.max(min, max))

/**
 * The width a kind wants within `space`, the room right of the app sidebar: a share of it, kept between bounds that
 * come from the content (readable lines for files). The chat always keeps its minimum.
 */
export const panelWidth = (kind: WidthKind, space: number, preferred: Partial<Record<WidthKind, number>>, treeWidth: number, min = MIN_PANEL_WIDTH): number => {
  const files = preferred.files ?? Math.min(560, space * 0.49 + (min === MIN_PANEL_WIDTH ? 0 : 56))
  const wanted = preferred[kind] ?? (kind === "files" ? files : files + treeWidth)
  return clamp(Math.round(wanted), min, space - MIN_CHAT_WIDTH)
}

/** Bounds for a user-dragged left sidebar inside `viewportWidth`, always leaving at least `MIN_CHAT_WIDTH` for chat. */
export const maxSidebarWidth = (viewportWidth: number): number =>
  Math.min(MAX_SIDEBAR_WIDTH, Math.max(MIN_SIDEBAR_WIDTH, Math.round(viewportWidth - MIN_CHAT_WIDTH)))

/** Effective left sidebar width: responsive default when untouched, or the dragged width clamped to the viewport. */
export const sidebarWidthFor = (preferred: number | null, viewportWidth: number): number => {
  if (preferred === null) {
    return viewportWidth <= 1000 ? 196 : clamp(Math.round(viewportWidth * 0.18), 214, 244)
  }
  return clamp(Math.round(preferred), MIN_SIDEBAR_WIDTH, maxSidebarWidth(viewportWidth))
}

const WIDTHS_KEY = "magnitude.panelWidths"
const TREE_KEY = "magnitude.panelTreeWidth"
const SIDEBAR_KEY = "magnitude.sidebarWidth"
const CHAT_WIDTH_KEY = "magnitude.chatWidth"

const read = <A>(key: string, fallback: A, valid: (value: unknown) => value is A): A => {
  try {
    if (typeof localStorage === "undefined") return fallback
    const value: unknown = JSON.parse(localStorage.getItem(key) ?? "null")
    return valid(value) ? value : fallback
  } catch {
    return fallback
  }
}

const write = (key: string, value: unknown) => {
  try {
    if (typeof localStorage === "undefined") return
    if (value === null) localStorage.removeItem(key)
    else localStorage.setItem(key, JSON.stringify(value))
  } catch { /* unavailable storage only loses the preference */ }
}

const isWidths = (value: unknown): value is Partial<Record<WidthKind, number>> =>
  typeof value === "object" && value !== null && !Array.isArray(value)
  && Object.values(value).every((width) => typeof width === "number" && Number.isFinite(width) && width >= MIN_PANEL_WIDTH)

const isTreeWidth = (value: unknown): value is number =>
  typeof value === "number" && Number.isFinite(value) && value >= MIN_TREE_WIDTH

const isSidebarWidth = (value: unknown): value is number =>
  typeof value === "number" && Number.isFinite(value) && value >= MIN_SIDEBAR_WIDTH && value <= MAX_SIDEBAR_WIDTH

const isChatWidth = (value: unknown): value is ChatWidth =>
  value === "standard" || value === "wide" || value === "full"

interface LayoutPreferences {
  readonly panelWidths: Partial<Record<WidthKind, number>>
  readonly treeWidth: number
  readonly sidebarWidth: number | null
  readonly chatWidth: ChatWidth
}

const DEFAULT_LAYOUT: LayoutPreferences = {
  panelWidths: {},
  treeWidth: DEFAULT_TREE_WIDTH,
  sidebarWidth: null,
  chatWidth: DEFAULT_CHAT_WIDTH,
}

const loadLayout = (): LayoutPreferences => ({
  panelWidths: read(WIDTHS_KEY, {}, isWidths),
  treeWidth: read(TREE_KEY, DEFAULT_TREE_WIDTH, isTreeWidth),
  sidebarWidth: read<number | null>(SIDEBAR_KEY, null, isSidebarWidth),
  chatWidth: read(CHAT_WIDTH_KEY, DEFAULT_CHAT_WIDTH, isChatWidth),
})

let currentLayout: LayoutPreferences | null = null
const listeners = new Set<() => void>()

const getLayout = (): LayoutPreferences => {
  if (currentLayout === null) currentLayout = loadLayout()
  return currentLayout
}

const updateLayout = (transform: (current: LayoutPreferences) => LayoutPreferences) => {
  currentLayout = transform(getLayout())
  for (const listener of listeners) listener()
}

const subscribeLayout = (listener: () => void) => {
  listeners.add(listener)
  return () => { listeners.delete(listener) }
}

const useLayoutPreferences = () =>
  useSyncExternalStore(subscribeLayout, getLayout, () => DEFAULT_LAYOUT)

export const isCustomLayout = (layout: LayoutPreferences): boolean =>
  layout.sidebarWidth !== null
  || Object.keys(layout.panelWidths).length > 0
  || layout.treeWidth !== DEFAULT_TREE_WIDTH
  || layout.chatWidth !== DEFAULT_CHAT_WIDTH

/** Resets every user-adjusted layout dimension and preset on this device back to its default. */
export const resetWorkspaceLayout = () => {
  write(WIDTHS_KEY, null)
  write(TREE_KEY, null)
  write(SIDEBAR_KEY, null)
  write(CHAT_WIDTH_KEY, null)
  updateLayout(() => DEFAULT_LAYOUT)
}

/** Reloads in-memory layout state from storage (used by tests after manipulating `localStorage`). */
export const reloadLayoutPreferencesForTest = () => {
  currentLayout = loadLayout()
  for (const listener of listeners) listener()
}

/** Current workspace layout preferences snapshot (single reactive source of truth). */
export const getLayoutPreferences = (): LayoutPreferences => getLayout()

/** Saves the dragged right-panel width for a given kind. */
export const setPreferredPanelWidth = (kind: WidthKind, width: number) => {
  updateLayout((current) => {
    const next = { ...current.panelWidths, [kind]: Math.round(width) }
    write(WIDTHS_KEY, next)
    return { ...current, panelWidths: next }
  })
}

/** Saves the tree column width in Files tabs. */
export const setTreeWidth = (next: number) => {
  const rounded = Math.round(Math.max(MIN_TREE_WIDTH, next))
  write(TREE_KEY, rounded)
  updateLayout((current) => ({ ...current, treeWidth: rounded }))
}

/** Saves the user-dragged left sidebar width (`null` returns to responsive default). */
export const setSidebarWidth = (next: number | null) => {
  const stored = next === null ? null : clamp(Math.round(next), MIN_SIDEBAR_WIDTH, MAX_SIDEBAR_WIDTH)
  write(SIDEBAR_KEY, stored)
  updateLayout((current) => ({ ...current, sidebarWidth: stored }))
}

/** Saves the chat column width preset. */
export const setChatWidth = (next: ChatWidth) => {
  write(CHAT_WIDTH_KEY, next)
  updateLayout((current) => ({ ...current, chatWidth: next }))
}

/** The widths the user dragged, per kind, remembered on this device. */
export const usePreferredWidths = () => {
  const { panelWidths } = useLayoutPreferences()
  const save = useCallback(setPreferredPanelWidth, [])
  return [panelWidths, save] as const
}

/** The tree column's width in Files tabs, remembered on this device. */
export const useTreeWidth = () => {
  const { treeWidth } = useLayoutPreferences()
  const save = useCallback(setTreeWidth, [])
  return [treeWidth, save] as const
}

/** The user-dragged left sidebar width (`null` when using the responsive default), remembered on this device. */
export const useSidebarWidth = () => {
  const { sidebarWidth } = useLayoutPreferences()
  const save = useCallback(setSidebarWidth, [])
  return [sidebarWidth, save] as const
}

/** The chat column's maximum reading/composing width preset, remembered on this device. */
export const useChatWidth = () => {
  const { chatWidth } = useLayoutPreferences()
  const save = useCallback(setChatWidth, [])
  return [chatWidth, save] as const
}

/** Whether any layout dimension or preset differs from the default, for enabling Reset layout. */
export const useHasCustomLayout = () => isCustomLayout(useLayoutPreferences())

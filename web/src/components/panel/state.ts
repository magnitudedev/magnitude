import { useCallback } from "react"
import { Atom, useAtomSet, useAtomValue } from "@effect-atom/atom-react"
import { Brand, Option } from "effect"
import { createId } from "@magnitudedev/generate-id"
import type { SessionId, StoredFile } from "@magnitudedev/sdk"

export type TabId = string & Brand.Brand<"PanelTabId">
export const TabId = Brand.nominal<TabId>()

/** What a Files tab shows: a file on this machine, or a session-owned blob attached to a chat. */
export type FileTarget =
  | { readonly _tag: "path"; readonly path: string; readonly tabLabel?: string }
  | { readonly _tag: "blob"; readonly sessionId: SessionId; readonly file: StoredFile }

/** A skill opens as an ordinary Markdown file, with its declared name in the tab. */
export const skillFile = (skill: { readonly path: string; readonly name: string }): FileTarget =>
  ({ _tag: "path", path: `${skill.path}/SKILL.md`, tabLabel: /\.md$/i.test(skill.name) ? skill.name : `${skill.name}.md` })

/** A file viewer with a tree beside it; the files it showed before are its history. */
export type FilesTab = {
  readonly _tag: "files"
  readonly id: TabId
  readonly root: string
  readonly target: Option.Option<FileTarget>
  readonly back: ReadonlyArray<FileTarget>
  readonly forward: ReadonlyArray<FileTarget>
  readonly tree: boolean
}

export type PanelTab = FilesTab

/** The side panel: whether it is open or fills the window, its tabs, and the one in front. */
export interface PanelState {
  readonly open: boolean
  readonly expanded: boolean
  readonly tabs: ReadonlyArray<PanelTab>
  readonly active: Option.Option<TabId>
}

export const HOME = "~"

export const emptyPanel: PanelState = { open: false, expanded: false, tabs: [], active: Option.none() }

const blankFilesTab = (id: TabId, root: string = HOME): FilesTab => ({
  _tag: "files",
  id,
  root,
  target: Option.none(),
  back: [],
  forward: [],
  tree: true,
})

const sameTarget = (left: FileTarget, right: FileTarget) =>
  left._tag === "path" && right._tag === "path" ? left.path === right.path
    : left._tag === "blob" && right._tag === "blob" ? left.sessionId === right.sessionId && left.file.id === right.file.id
    : false

const replaceTab = (state: PanelState, id: TabId, update: (tab: PanelTab) => PanelTab): PanelState =>
  ({ ...state, tabs: state.tabs.map((tab) => tab.id === id ? update(tab) : tab) })

export const activeTab = (state: PanelState): Option.Option<PanelTab> =>
  Option.flatMap(state.active, (id) => Option.fromNullable(state.tabs.find((tab) => tab.id === id)))

/** Opens the panel, with a new Files tab when it has none. */
export const openPanel = (state: PanelState, id: TabId, root: string = HOME): PanelState =>
  state.tabs.length > 0 ? { ...state, open: true } : { ...state, open: true, tabs: [blankFilesTab(id, root)], active: Option.some(id) }

/** Closes the panel, leaving full screen; its tabs stay for the next time it opens. */
export const closePanel = (state: PanelState): PanelState => ({ ...state, open: false, expanded: false })

export const addTab = (state: PanelState, id: TabId, root: string = HOME): PanelState =>
  ({ ...state, open: true, tabs: [...state.tabs, blankFilesTab(id, root)], active: Option.some(id) })

/** Closes a tab, moving to its neighbour; closing the last one closes the panel. */
export const closeTab = (state: PanelState, id: TabId): PanelState => {
  const index = state.tabs.findIndex((tab) => tab.id === id)
  if (index === -1) return state
  const tabs = state.tabs.filter((tab) => tab.id !== id)
  if (tabs.length === 0) return closePanel({ ...state, tabs, active: Option.none() })
  const active = Option.contains(state.active, id) ? Option.some(tabs[Math.min(index, tabs.length - 1)]!.id) : state.active
  return { ...state, tabs, active }
}

export const activate = (state: PanelState, id: TabId): PanelState => ({ ...state, active: Option.some(id) })

/**
 * Shows a file from the chat: its tab when one already shows it, else a new Files tab with the tree tucked away so
 * the file gets the width.
 */
export const openFile = (state: PanelState, target: FileTarget, id: TabId, root: string = HOME): PanelState => {
  const existing = state.tabs.find((tab) => Option.exists(tab.target, (shown) => sameTarget(shown, target)))
  if (existing) {
    const opened = { ...state, open: true, active: Option.some(existing.id) }
    // A file opened from the tree may not yet have its skill label.
    return target._tag === "path" && target.tabLabel !== undefined
      ? replaceTab(opened, existing.id, tab => ({ ...tab, target: Option.some(target) }))
      : opened
  }
  const tab: FilesTab = { _tag: "files", id, root, target: Option.some(target), back: [], forward: [], tree: false }
  return { ...state, open: true, tabs: [...state.tabs, tab], active: Option.some(id) }
}

/** Shows another file in a Files tab, keeping the one it showed in its history. */
export const navigate = (state: PanelState, id: TabId, target: FileTarget): PanelState =>
  replaceTab(state, id, (tab) => Option.exists(tab.target, (shown) => sameTarget(shown, target)) ? tab
    : { ...tab, target: Option.some(target), back: [...tab.back, ...Option.toArray(tab.target)], forward: [] })

export const goBack = (state: PanelState, id: TabId): PanelState =>
  replaceTab(state, id, (tab) => tab.back.length === 0 ? tab
    : { ...tab, target: Option.some(tab.back.at(-1)!), back: tab.back.slice(0, -1), forward: [...Option.toArray(tab.target), ...tab.forward] })

export const goForward = (state: PanelState, id: TabId): PanelState =>
  replaceTab(state, id, (tab) => tab.forward.length === 0 ? tab
    : { ...tab, target: Option.some(tab.forward[0]!), forward: tab.forward.slice(1), back: [...tab.back, ...Option.toArray(tab.target)] })

export const setTree = (state: PanelState, id: TabId, tree: boolean): PanelState =>
  replaceTab(state, id, (tab) => ({ ...tab, tree }))

export const setRoot = (state: PanelState, id: TabId, root: string): PanelState =>
  replaceTab(state, id, (tab) => ({ ...tab, root, tree: true }))

export const setExpanded = (state: PanelState, expanded: boolean): PanelState => ({ ...state, expanded: state.open && expanded })

/** Drops a chat's session blobs from the panel once another chat is open; files on disk stay. */
export const closeAttachmentsOf = (state: PanelState, sessionId: SessionId | null): PanelState =>
  state.tabs
    .filter((tab) => Option.exists(tab.target, (target) => target._tag === "blob" && target.sessionId !== sessionId))
    .reduce((current, tab) => closeTab(current, tab.id), state)

/** Updates any blank (no-file) Files tabs to follow the active session's working folder. */
export const syncBlankTabsRoot = (state: PanelState, root: string): PanelState => {
  let changed = false
  const tabs = state.tabs.map((tab) => {
    if (Option.isNone(tab.target) && tab.root !== root) {
      changed = true
      return { ...tab, root }
    }
    return tab
  })
  return changed ? { ...state, tabs } : state
}

/** The active chat's working folder, shared between Chat and the sibling SidePanel. */
export const activeSessionCwd = Atom.keepAlive(Atom.make<string>(HOME))

/** The panel for the window, kept while the user moves between chats. */
export const panelState = Atom.keepAlive(Atom.make<PanelState>(emptyPanel))

const newTabId = () => TabId(createId())

/** The panel's state and a way to change it; each change gets a fresh id for any tab it creates. */
export const usePanel = () => {
  const state = useAtomValue(panelState)
  const set = useAtomSet(panelState)
  const update = useCallback((change: (state: PanelState, id: TabId) => PanelState) => set((current) => change(current, newTabId())), [set])
  return [state, update] as const
}

/** Opens a file or session blob in the panel, rooted in the active session's working folder. */
export const useOpenInPanel = () => {
  const [, update] = usePanel()
  const cwd = useAtomValue(activeSessionCwd)
  return useCallback((target: FileTarget) => update((state, id) => openFile(state, target, id, cwd)), [update, cwd])
}

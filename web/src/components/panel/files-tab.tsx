import { useEffect, useRef, useState, type ReactNode } from "react"
import { Atom, Result, useAtom, useAtomSet, useAtomValue } from "@effect-atom/atom-react"
import { Cause, Effect, Exit, Option } from "effect"
import { useAgentClient, useFileRead } from "@magnitudedev/client-common"
import { Popover } from "@base-ui/react/popover"
import { CaretLeftIcon, CaretRightIcon, DotsThreeIcon, PencilSimpleIcon, TreeViewIcon } from "@phosphor-icons/react"
import { writeClipboardText } from "../../lib/clipboard"
import { FileBody, MARKDOWN, MAX_TEXT_BYTES, extension, isTextFile, type TextView } from "./file-body"
import { FileTree } from "./file-tree"
import { goBack, goForward, navigate, openFile, setRoot, setTree, usePanel, type FilesTab as FilesTabState } from "./state"
import { MIN_FILE_WIDTH, MIN_TREE_WIDTH, useTreeWidth } from "./widths"

type Editing = { readonly path: string; readonly session: string; readonly base: string; readonly draft: string }

/**
 * Each tab's edit in progress, kept apart from the tab's view so a tab can be switched away from (and unmounted)
 * without losing it; the editor's own undo history is kept by its edit-state key.
 */
export const fileEdits = Atom.keepAlive(Atom.make<Readonly<Record<string, Editing>>>({}))

/** The tabs with edits not yet saved, for the tab strip's mark and to ask before closing one. */
export const unsavedOf = (edits: Readonly<Record<string, Editing>>): ReadonlyArray<string> =>
  Object.entries(edits).filter(([, edit]) => edit.draft !== edit.base).map(([id]) => id)

const sha256 = async (text: string) => {
  const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(text))
  return [...new Uint8Array(digest)].map((byte) => byte.toString(16).padStart(2, "0")).join("")
}

const revealLabel = (platform: string | undefined) => platform === "darwin" ? "Show in Finder" : platform === "win32" ? "Show in Explorer" : "Show in folder"

type SaveProblem = { readonly _tag: "changed" } | { readonly _tag: "failed"; readonly message: string }

/** A Files tab: the toolbar, the tree beside (or over) the file, and the file itself, editable when it is text. */
export function FilesTab({ tab, width, platform }: { tab: FilesTabState; width: number; platform: string | undefined }) {
  const client = useAgentClient()
  const [, update] = usePanel()
  const [edits, setEdits] = useAtom(fileEdits)
  const [treeWidth, setTreeWidth] = useTreeWidth()
  const [source, setSource] = useState(false)
  const [problem, setProblem] = useState<SaveProblem | null>(null)
  const [saving, setSaving] = useState(false)
  const write = useAtomSet(client.Files.WriteFile, { mode: "promiseExit" })
  const home = useAtomValue(client.Files.ListDirectory({ cwd: "~", path: "~" })).result
  const root = useAtomValue(client.Files.ListDirectory({ cwd: "~", path: tab.root })).result
  const path = Option.flatMap(tab.target, (target) => target._tag === "path" ? Option.some(target.path) : Option.none())
  const editable = Option.exists(path, isTextFile)
  const [loaded, setLoaded] = useState<Option.Option<string>>(Option.none())
  const stored = edits[tab.id]
  // An edit belongs to the file it was started on; once the tab shows another file it no longer applies.
  const editing = stored !== undefined && Option.contains(path, stored.path) ? stored : null
  const dirty = editing !== null && editing.draft !== editing.base
  const setEditing = (next: ((current: Editing | null) => Editing | null) | Editing | null) => setEdits((current) => {
    const own = current[tab.id] ?? null
    const value = typeof next === "function" ? next(own) : next
    const { [tab.id]: _, ...rest } = current
    return value === null ? rest : { ...rest, [tab.id]: value }
  })
  // With no file chosen yet, the tree fills the panel; otherwise it sits beside the file.
  const treeFills = Option.isNone(tab.target)

  useEffect(() => { setProblem(null); setSource(false) }, [Option.getOrUndefined(path)])

  // A file chosen while this tab has unsaved edits opens in a tab of its own, so the edits are never dropped.
  const open = (target: string) => {
    if (dirty) {
      update((state, id) => openFile(state, { _tag: "path", path: target }, id))
      return
    }
    update((state) => navigate(state, tab.id, { _tag: "path", path: target }))
  }

  const save = async (base: string) => {
    if (!editing || Option.isNone(path)) return
    setSaving(true)
    const exit = await write({ cwd: "~", path: path.value, content: editing.draft, baseSha256: await sha256(base) })
    setSaving(false)
    if (Exit.isSuccess(exit)) {
      setEditing({ ...editing, base: editing.draft })
      setProblem(null)
      return
    }
    const failure = Option.getOrUndefined(Cause.failureOption(exit.cause))
    setProblem(failure?._tag === "FileChangedOnDisk" ? { _tag: "changed" }
      : { _tag: "failed", message: failure?._tag === "FileNotEditable" ? "This file isn’t UTF-8 text, so it can’t be saved from here." : failure?._tag === "FileAccessDenied" ? "Magnitude doesn’t have permission to save this file." : "This file couldn’t be saved." })
  }

  const onKeyDown = (event: React.KeyboardEvent) => {
    if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "s" && editing) {
      event.preventDefault()
      if (dirty && !saving) void save(editing.base)
    }
  }

  const rootPath = Result.isSuccess(root) ? root.value.path : undefined
  const homePath = Result.isSuccess(home) ? home.value.path : undefined
  const ext = Option.match(path, { onNone: () => "", onSome: extension })
  const view: TextView = { source: source || editing !== null, edit: editing !== null }

  return (
    <div className="panel-tab-body" onKeyDown={onKeyDown}>
      {editable && Option.isSome(path) && <LoadedText key={path.value} path={path.value} onText={setLoaded} />}
      <div className="panel-toolbar">
        <ToolbarButton label="Back" disabled={tab.back.length === 0} onClick={() => update((state) => goBack(state, tab.id))}><CaretLeftIcon /></ToolbarButton>
        <ToolbarButton label="Forward" disabled={tab.forward.length === 0} onClick={() => update((state) => goForward(state, tab.id))}><CaretRightIcon /></ToolbarButton>
        {Option.match(tab.target, {
          onNone: () => <span className="panel-crumbs" />,
          onSome: (target) => target._tag === "attachment"
            ? <span className="panel-crumbs"><span className="panel-crumb-note">Attached to this chat</span></span>
            : <Breadcrumbs path={target.path} homePath={homePath} onFolder={(folder) => update((state) => setRoot(state, tab.id, folder))} />,
        })}
        {editable && Option.isSome(loaded) && (editing
          ? <>
            <button type="button" className="panel-text-button" disabled={!dirty || saving} onClick={() => void save(editing.base)}>{saving ? "Saving…" : "Save"}</button>
            <button type="button" className="panel-text-button panel-text-button-quiet" onClick={() => { setEditing(null); setProblem(null) }}>{dirty ? "Discard" : "Done"}</button>
          </>
          : <ToolbarButton label="Edit" onClick={() => Option.map(path, (file) => setEditing({ path: file, session: crypto.randomUUID(), base: loaded.value, draft: loaded.value }))}><PencilSimpleIcon /></ToolbarButton>)}
        {Option.isSome(path) && (
          <MoreMenu
            path={path.value}
            platform={platform}
            sourceToggle={(MARKDOWN.has(ext) || ext === "csv") && editing === null ? { source, set: setSource } : undefined}
          />
        )}
        {!tab.tree && <ToolbarButton label="Show file tree" onClick={() => update((state) => setTree(state, tab.id, true))}><TreeViewIcon /></ToolbarButton>}
      </div>
      {problem && (
        <div role="alert" className="panel-banner">
          {problem._tag === "changed"
            ? <>
              <span>This file changed on disk since you started editing.</span>
              <button type="button" onClick={() => { setEditing(null); setProblem(null) }}>Reload</button>
              <button type="button" onClick={() => Option.match(loaded, { onNone: () => {}, onSome: (latest) => void save(latest) })}>Overwrite</button>
            </>
            : <span>{problem.message}</span>}
        </div>
      )}
      <div className="panel-files">
        <div className="panel-file" hidden={tab.tree && treeFills}>
          {Option.match(tab.target, {
            onNone: () => <p className="panel-empty">Choose a file from the tree.</p>,
            onSome: (target) => (
              <FileBody
                target={target}
                view={view}
                editText={editing?.base}
                editKey={editing ? `${tab.id}:${editing.session}` : undefined}
                onOpen={(linked) => update((state) => navigate(state, tab.id, { _tag: "path", path: linked }))}
                onEdit={(draft) => setEditing((current) => current && { ...current, draft })}
              />
            ),
          })}
        </div>
        {tab.tree && rootPath !== undefined && (
          <div className="panel-tree-column" data-fill={treeFills ? "" : undefined} style={treeFills ? undefined : { width: Math.min(treeWidth, width - MIN_FILE_WIDTH) }}>
            <FileTree
              key={rootPath}
              root={tab.root}
              rootPath={rootPath}
              selected={path}
              onOpen={open}
              onRoot={(folder) => update((state) => setRoot(state, tab.id, folder))}
              onClose={() => update((state) => setTree(state, tab.id, false))}
            />
            {!treeFills && <ColumnResizeHandle width={treeWidth} onResize={setTreeWidth} max={width - MIN_FILE_WIDTH} />}
          </div>
        )}
      </div>
    </div>
  )
}

/** Reads a text file whole, for editing; a file larger than the editor takes is not offered for editing. */
function LoadedText({ path, onText }: { path: string; onText: (text: Option.Option<string>) => void }) {
  const read = useFileRead({ cwd: "~", path, format: "text", offset: 0, limit: Option.some(MAX_TEXT_BYTES) })
  const text = Result.isSuccess(read) && Option.isNone(read.value.next) ? read.value.content : undefined
  useEffect(() => { onText(Option.fromNullable(text)) }, [text])
  useEffect(() => () => onText(Option.none()), [])
  return null
}

export function ToolbarButton({ label, onClick, disabled, pressed, children }: { label: string; onClick: () => void; disabled?: boolean; pressed?: boolean; children: ReactNode }) {
  return (
    <button type="button" className="panel-icon-button" aria-label={label} title={label} aria-pressed={pressed} disabled={disabled} onClick={onClick}>
      {children}
    </button>
  )
}

/** The file's folder, home shown as `~`, truncating from the left; a segment shows that folder in the tree. */
function Breadcrumbs({ path, homePath, onFolder }: { path: string; homePath: string | undefined; onFolder: (folder: string) => void }) {
  const separator = path.includes("\\") && !path.includes("/") ? "\\" : "/"
  const parts = path.split(/[\\/]/).slice(0, -1)
  const folders = parts.map((_, index) => parts.slice(0, index + 1).join(separator) || separator)
  const homeDepth = homePath !== undefined ? folders.findIndex((folder) => folder === homePath.replace(/[\\/]+$/, "")) : -1
  const shown = homeDepth >= 0 ? folders.slice(homeDepth) : folders.slice(1)
  return (
    <nav className="panel-crumbs" aria-label="File location">
      {shown.map((folder, index) => (
        <span key={folder} className="panel-crumb">
          {index > 0 && <span aria-hidden="true" className="panel-crumb-separator">›</span>}
          <button type="button" title={folder} onClick={() => onFolder(folder)}>{index === 0 && homeDepth >= 0 ? "~" : folder.split(/[\\/]/).pop()}</button>
        </span>
      ))}
    </nav>
  )
}

function MoreMenu({ path, platform, sourceToggle }: { path: string; platform: string | undefined; sourceToggle?: { readonly source: boolean; readonly set: (source: boolean) => void } }) {
  const client = useAgentClient()
  const revealPath = useAtomSet(client.Files.RevealPath)
  const openPath = useAtomSet(client.Files.OpenPath)
  const [open, setOpen] = useState(false)
  const run = (action: () => void) => () => { setOpen(false); action() }
  return (
    <Popover.Root open={open} onOpenChange={setOpen}>
      <Popover.Trigger className="panel-icon-button" aria-label="More" title="More"><DotsThreeIcon weight="bold" /></Popover.Trigger>
      <Popover.Portal>
        <Popover.Positioner side="bottom" align="end" sideOffset={4} className="isolate z-50">
          <Popover.Popup className="chat-popover w-48" data-side-panel-overlay="">
            <div className="chat-popover-list">
              <button type="button" onClick={run(() => openPath({ path }))}>Open in default app</button>
              {sourceToggle && <button type="button" onClick={run(() => sourceToggle.set(!sourceToggle.source))}>{sourceToggle.source ? "View formatted" : "View source"}</button>}
              <button type="button" onClick={run(() => revealPath({ path }))}>{revealLabel(platform)}</button>
              <button type="button" onClick={run(() => Effect.runFork(Effect.ignore(writeClipboardText(path))))}>Copy path</button>
            </div>
          </Popover.Popup>
        </Popover.Positioner>
      </Popover.Portal>
    </Popover.Root>
  )
}

/** The tree column's left edge: drag it to make the tree wider or narrower. */
function ColumnResizeHandle({ width, onResize, max }: { width: number; onResize: (width: number) => void; max: number }) {
  const start = useRef<{ x: number; width: number } | null>(null)
  return (
    <div
      className="panel-column-resize"
      role="separator"
      aria-orientation="vertical"
      aria-label="Resize file tree"
      aria-valuenow={width}
      tabIndex={0}
      onPointerDown={(event) => {
        event.preventDefault()
        start.current = { x: event.clientX, width }
        const move = (moved: PointerEvent) => start.current && onResize(Math.min(max, Math.max(MIN_TREE_WIDTH, start.current.width - (moved.clientX - start.current.x))))
        const up = () => { start.current = null; window.removeEventListener("pointermove", move); window.removeEventListener("pointerup", up) }
        window.addEventListener("pointermove", move)
        window.addEventListener("pointerup", up)
      }}
      onKeyDown={(event) => {
        if (event.key === "ArrowRight") { event.preventDefault(); onResize(Math.max(MIN_TREE_WIDTH, width - 16)) }
        if (event.key === "ArrowLeft") { event.preventDefault(); onResize(Math.min(max, width + 16)) }
      }}
    />
  )
}

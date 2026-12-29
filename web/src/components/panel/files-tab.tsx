import { useUiText, type UiMessage } from "../../i18n/draft"
import { useEffect, useRef, useState, type ReactNode } from "react"
import { Atom, Result, useAtom, useAtomSet, useAtomValue } from "@effect-atom/atom-react"
import { Cause, Effect, Exit, Option } from "effect"
import { useAgentClient, useFileRead } from "@magnitudedev/client-common"
import { createId } from "@magnitudedev/generate-id"
import { Menu } from "@base-ui/react/menu"
import { Dialog, DialogContent, DialogTitle, DialogDescription } from "../ui/dialog"
import { ActionTooltip } from "../ui/tooltip"
import { ArrowsInSimpleIcon, ArrowsOutSimpleIcon, ArrowCounterClockwiseIcon, CheckIcon, CodeIcon, EyeIcon, PlusIcon, CopyIcon, ArrowSquareOutIcon, FolderOpenIcon, CaretLeftIcon, CaretRightIcon, DotsThreeIcon, PencilSimpleIcon, TreeViewIcon } from "@phosphor-icons/react"
import { writeClipboardText } from "../../lib/clipboard"
import { sha256 } from "../../lib/sha256"
import { FolderPicker, choosePath, useNativeOpenPath } from "../folder-picker"
import { FileBody, MARKDOWN, MAX_TEXT_BYTES, extension, isTextFile, type TextView } from "./file-body"
import { FileTree } from "./file-tree"
import { activeSessionCwd, addTab, setExpanded, goBack, goForward, navigate, openFile, setRoot, setTree, usePanel, type FilesTab as FilesTabState } from "./state"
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

const revealLabel = (platform: string | undefined): UiMessage => platform === "darwin" ? "Show in Finder" : platform === "win32" ? "Show in Explorer" : "Show in folder"

type SaveProblem = { readonly _tag: "changed" } | { readonly _tag: "failed"; readonly message: UiMessage }

/** A file shares the tab strip with the other tabs. Only its edit action floats over the document. */
export function FilesTab({ tab, width, platform, tabs, canDock, closing, cancelClose, close }: {
  tab: FilesTabState
  width: number
  platform: string | undefined
  tabs: ReactNode
  canDock: boolean
  closing: boolean
  cancelClose: () => void
  close: () => void
}) {
  const trUi = useUiText()
  const client = useAgentClient()
  const [panel, update] = usePanel()
  const sessionCwd = useAtomValue(activeSessionCwd)
  const native = useNativeOpenPath()
  const [browsingRoot, setBrowsingRoot] = useState(false)
  const revealPath = useAtomSet(client.Files.RevealPath)
  const openPath = useAtomSet(client.Files.OpenPath)
  const [preview, setPreview] = useState(false)
  const [discard, setDiscard] = useState(false)
  const [edits, setEdits] = useAtom(fileEdits)
  const [treeWidth, setTreeWidth] = useTreeWidth()
  const [source, setSource] = useState(false)
  const [problem, setProblem] = useState<SaveProblem | null>(null)
  const [saving, setSaving] = useState(false)
  const write = useAtomSet(client.Files.WriteFile, { mode: "promiseExit" })
  const root = useAtomValue(client.Files.ListDirectory({ cwd: sessionCwd, path: tab.root })).result
  const path = Option.flatMap(tab.target, (target) => target._tag === "path" ? Option.some(target.path) : Option.none())
  const editable = Option.exists(path, isTextFile)
  const [loaded, setLoaded] = useState<Option.Option<string>>(Option.none())
  const stored = edits[tab.id]
  // An edit belongs to the file it was started on; once the tab shows another file it no longer applies.
  const editing = stored !== undefined && Option.contains(path, stored.path) ? stored : null
  // Reopen a draft even after the editor provider was unmounted by a page change.
  const [restored] = useState(editing)
  const dirty = editing !== null && editing.draft !== editing.base
  const setEditing = (next: ((current: Editing | null) => Editing | null) | Editing | null) => setEdits((current) => {
    const own = current[tab.id] ?? null
    const value = typeof next === "function" ? next(own) : next
    const { [tab.id]: _, ...rest } = current
    return value === null ? rest : { ...rest, [tab.id]: value }
  })
  // With no file chosen yet, the tree fills the panel; otherwise it sits beside the file.
  const treeFills = Option.isNone(tab.target)

  useEffect(() => { setProblem(null); setSource(false); setPreview(false) }, [Option.getOrUndefined(path)])

  // A file chosen while this tab has unsaved edits opens in a tab of its own, so the edits are never dropped.
  const open = (target: string) => {
    if (editing) {
      update((state, id) => openFile(state, { _tag: "path", path: target }, id, sessionCwd))
      return
    }
    update((state) => navigate(treeFills ? setTree(state, tab.id, false) : state, tab.id, { _tag: "path", path: target }))
  }

  const finish = () => {
    setProblem(null)
    setEditing(null)
    setDiscard(false)
    setPreview(false)
    setSource(false)
    if (closing) close()
  }

  const save = async (base: string) => {
    if (!editing || Option.isNone(path)) return
    if (saving) return
    if (!dirty) return finish()
    setSaving(true)
    const exit = await write({ cwd: sessionCwd, path: path.value, content: editing.draft, baseSha256: sha256(base) })
    setSaving(false)
    if (Exit.isSuccess(exit)) {
      finish()
      return
    }
    cancelClose()
    const failure = Option.getOrUndefined(Cause.failureOption(exit.cause))
    setProblem(failure?._tag === "FileChangedOnDisk" ? { _tag: "changed" }
      : { _tag: "failed", message: failure?._tag === "FileNotEditable" ? "This file isn’t UTF-8 text, so it can’t be saved from here." : failure?._tag === "FileAccessDenied" ? "Magnitude doesn’t have permission to save this file." : "This file couldn’t be saved." })
  }

  const onKeyDown = (event: React.KeyboardEvent) => {
    if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "s" && editing) {
      event.preventDefault()
      void save(editing.base)
    }
  }

  const rootPath = Result.isSuccess(root) ? root.value.path : undefined
  const file = Option.getOrUndefined(path)
  const ext = file ? extension(file) : ""
  const formatted = MARKDOWN.has(ext) || ext === "csv"
  const view: TextView = { source: editing ? !preview : source, edit: editing !== null && !preview }
  const action = editing ? "Save" : "Edit"
  const initialText = restored && restored.session === editing?.session ? restored.draft : editing?.base
  const start = () => {
    if (editing) return void save(editing.base)
    if (file && Option.isSome(loaded)) setEditing({ path: file, session: createId(), base: loaded.value, draft: loaded.value })
  }

  const chooseFallbackRoot = choosePath(
    native,
    { title: trUi("Show a folder"), defaultPath: Option.none() },
    (folder) => update((state) => setRoot(state, tab.id, folder)),
    () => setBrowsingRoot(true),
  )

  return (
    <div className="panel-tab-body" onKeyDownCapture={onKeyDown}>
      {editable && Option.isSome(path) && <LoadedText key={path.value} cwd={sessionCwd} path={path.value} onText={setLoaded} />}
      <div className="workspace-panelhead">
        {tabs}
        {preview && editing && <button className="workspace-icon" aria-label={trUi("Resume editing")} onClick={() => setPreview(false)}><PencilSimpleIcon size={18} /></button>}
        <Menu.Root>
          <Menu.Trigger aria-label={trUi("Panel options")} className="workspace-icon"><DotsThreeIcon size={20} weight="bold" /></Menu.Trigger>
          <Menu.Portal>
            <Menu.Positioner sideOffset={5} align="end" className="workspace-menu-layer">
              <Menu.Popup className="workspace-panel-menu">
                {editing ? <>
                  <Menu.Item onClick={() => setPreview(!preview)}><EyeIcon />{preview ? trUi("Resume editing") : trUi("Preview draft")}</Menu.Item>
                  {dirty && <Menu.Item onClick={() => setDiscard(true)}><ArrowCounterClockwiseIcon />{trUi("Discard changes")}</Menu.Item>}
                </> : formatted && <Menu.Item onClick={() => setSource(!source)}>{source ? <EyeIcon /> : <CodeIcon />}{source ? trUi("Show preview") : trUi("Show source")}</Menu.Item>}
                {canDock && <Menu.Item onClick={() => update(s => setExpanded(s, !s.expanded))}>
                  {panel.expanded ? <ArrowsInSimpleIcon /> : <ArrowsOutSimpleIcon />}{panel.expanded ? trUi("Restore panel") : trUi("Expand panel")}
                </Menu.Item>}
                <Menu.Item onClick={() => update((s, id) => addTab(s, id, sessionCwd))}><PlusIcon />{trUi("Open another file")}</Menu.Item>
                {!treeFills && <Menu.Item onClick={() => update(s => setTree(s, tab.id, !tab.tree))}><TreeViewIcon />{tab.tree ? trUi("Hide file tree") : trUi("Show file tree")}</Menu.Item>}
                {!editing && tab.back.length > 0 && <Menu.Item onClick={() => update(s => goBack(s, tab.id))}><CaretLeftIcon />{trUi("Back")}</Menu.Item>}
                {!editing && tab.forward.length > 0 && <Menu.Item onClick={() => update(s => goForward(s, tab.id))}><CaretRightIcon />{trUi("Forward")}</Menu.Item>}
                {file && <>
                  <Menu.Separator />
                  <Menu.Item onClick={() => openPath({path: file})}><ArrowSquareOutIcon />{trUi("Open in default app")}</Menu.Item>
                  <Menu.Item onClick={() => revealPath({path: file})}><FolderOpenIcon />{trUi(revealLabel(platform))}</Menu.Item>
                  <Menu.Item onClick={() => Effect.runFork(Effect.ignore(writeClipboardText(file)))}><CopyIcon />{trUi("Copy path")}</Menu.Item>
                </>}
              </Menu.Popup>
            </Menu.Positioner>
          </Menu.Portal>
        </Menu.Root>
      </div>
      {editing && (closing || discard) && (
        <Dialog open onOpenChange={next => { if (!next && !saving) { cancelClose(); setDiscard(false) } }}>
          <DialogContent className="workspace-confirm" showCloseButton={false}>
            <DialogTitle>{closing ? trUi("Save changes before closing?") : trUi("Discard changes?")}</DialogTitle>
            <DialogDescription>{editing.path.split(/[\\/]/).at(-1)}{" "}{trUi("has unsaved edits.")}</DialogDescription>
            <div className="workspace-confirm-actions">
              <button disabled={saving} onClick={() => { cancelClose(); setDiscard(false) }}>{trUi("Cancel")}</button>
              <button disabled={saving} className="workspace-discard" onClick={finish}>{trUi("Discard")}</button>
              {closing && <button disabled={saving} className="workspace-save" onClick={() => void save(editing.base)}>{trUi("Save")}</button>}
            </div>
          </DialogContent>
        </Dialog>
      )}
      {problem && (
        <div role="alert" className="panel-banner">
          {problem._tag === "changed"
            ? <>
              <span>{trUi("This file changed on disk since you started editing.")}</span>
              <button type="button" onClick={finish}>{trUi("Reload")}</button>
              <button type="button" onClick={() => Option.match(loaded, { onNone: () => {}, onSome: (latest) => void save(latest) })}>{trUi("Overwrite")}</button>
            </>
            : <span>{trUi(problem.message)}</span>}
        </div>
      )}
      <div className="panel-files">
        {!treeFills && <div className="workspace-document">
          {editable && (Option.isSome(loaded) || editing) && <ActionTooltip side="bottom" label={action} trigger={
            <button className="workspace-file-action" aria-label={action} disabled={saving} onClick={start}>
              {editing ? <CheckIcon size={18} /> : <PencilSimpleIcon size={18} />}
            </button>
          } />}
          <div className="panel-file workspace-preview" inert={saving}>
            <FileBody
              target={tab.target.value}
              view={view}
              editText={preview ? editing?.draft : initialText}
              editKey={editing ? `${tab.id}:${editing.session}` : undefined}
              onOpen={open}
              onEdit={(draft) => setEditing((current) => current && { ...current, draft })}
            />
          </div>
        </div>}
        {tab.tree && (rootPath !== undefined || Result.isFailure(root)) && (
          <div className="panel-tree-column" data-fill={treeFills ? "" : undefined} style={treeFills ? undefined : { width: Math.min(treeWidth, width - MIN_FILE_WIDTH) }}>
            {rootPath !== undefined ? (
              <FileTree
                key={rootPath}
                root={tab.root}
                rootPath={rootPath}
                selected={path}
                onOpen={open}
                onRoot={(folder) => update((state) => setRoot(state, tab.id, folder))}
                onClose={treeFills ? undefined : () => update((state) => setTree(state, tab.id, false))}
              />
            ) : (
              <div className="panel-tree p-4 space-y-3">
                <p className="panel-note p-0">{trUi("This folder couldn’t be opened.")}</p>
                <button type="button" className="inline-flex items-center gap-1.5 rounded-md border border-slate-200 px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:text-slate-200 dark:hover:bg-slate-800" onClick={chooseFallbackRoot}>
                  <FolderOpenIcon className="size-3.5" aria-hidden="true" />
                  {trUi("Show another folder")}
                </button>
                <FolderPicker open={browsingRoot} onOpenChange={setBrowsingRoot} initialPath={Option.none()} title={trUi("Show a folder")} description={trUi("Choose the folder the file tree starts from.")} confirmLabel={trUi("Show folder")} onChoose={(folder) => update((state) => setRoot(state, tab.id, folder))} />
              </div>
            )}
            {!treeFills && <ColumnResizeHandle width={treeWidth} onResize={setTreeWidth} max={width - MIN_FILE_WIDTH} />}
          </div>
        )}
      </div>
    </div>
  )
}

/** Reads a text file whole, for editing; a file larger than the editor takes is not offered for editing. */
function LoadedText({ cwd, path, onText }: { cwd: string; path: string; onText: (text: Option.Option<string>) => void }) {
  const read = useFileRead({ cwd, path, format: "text", offset: 0, limit: Option.some(MAX_TEXT_BYTES) })
  const text = Result.isSuccess(read) && Option.isNone(read.value.next) ? read.value.content : undefined
  useEffect(() => { onText(Option.fromNullable(text)) }, [text])
  useEffect(() => () => onText(Option.none()), [])
  return null
}

function ColumnResizeHandle({ width, onResize, max }: { width: number; onResize: (width: number) => void; max: number }) {
  const trUi = useUiText()
  const start = useRef<{ x: number; width: number } | null>(null)
  return (
    <div
      className="panel-column-resize"
      role="separator"
      aria-orientation="vertical"
      aria-label={trUi("Resize file tree")}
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

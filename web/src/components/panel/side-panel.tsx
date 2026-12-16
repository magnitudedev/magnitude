import { useEffect, useLayoutEffect, useRef, useState } from "react"
import { useAtom } from "@effect-atom/atom-react"
import { Option } from "effect"
import { ArrowsInIcon, ArrowsOutIcon, FileIcon, FolderSimpleIcon, PlusIcon, SidebarSimpleIcon, XIcon } from "@phosphor-icons/react"
import { useNarrowViewport } from "../../lib/viewport"
import { Dialog, DialogContent } from "../ui/dialog"
import { AlertDialog, AlertDialogAction, AlertDialogCancel, AlertDialogContent, AlertDialogDescription, AlertDialogFooter, AlertDialogHeader, AlertDialogTitle } from "../ui/alert-dialog"
import { CodeHighlighting } from "./code-view"
import { targetName } from "./file-body"
import { FilesTab, fileEdits, unsavedOf } from "./files-tab"
import {
  activate, activeTab, addTab, closePanel, closeTab, openPanel, setExpanded, usePanel,
  type PanelTab, type TabId,
} from "./state"
import { MIN_PANEL_WIDTH, MIN_CHAT_WIDTH, panelWidth, usePreferredWidths, useTreeWidth, type WidthKind } from "./widths"

const widthKind = (tab: Option.Option<PanelTab>): WidthKind => Option.match(tab, {
  onNone: () => "tree",
  onSome: (current) => !current.tree ? "files" : Option.isSome(current.target) ? "files-tree" : "tree",
})

const tabLabel = (tab: PanelTab) => Option.match(tab.target, { onNone: () => "Files", onSome: targetName })

/** The room right of the app sidebar, which the chat and the panel share. */
function useSharedSpace(anchor: React.RefObject<HTMLElement | null>) {
  const [space, setSpace] = useState(0)
  useLayoutEffect(() => {
    const shell = anchor.current?.parentElement
    if (!shell) return
    const measure = () => setSpace(Math.round(shell.getBoundingClientRect().width))
    measure()
    const observer = new ResizeObserver(measure)
    observer.observe(shell)
    return () => observer.disconnect()
  }, [anchor])
  return space
}

/**
 * The files panel at the window's right edge beside the chat: tabs of files with an optional tree,
 * with a button in the top-right corner that opens and closes it. It can fill the chat area, and on
 * a narrow window (or whenever the shared space can't fit both chat and panel) it opens in a dialog over the chat.
 */
export function SidePanel({ platform }: { platform: string | undefined }) {
  const [state, update] = usePanel()
  const narrow = useNarrowViewport()
  const toggleRef = useRef<HTMLButtonElement>(null)
  const space = useSharedSpace(toggleRef)
  const overlay = narrow || (space > 0 && space < MIN_CHAT_WIDTH + MIN_PANEL_WIDTH)
  const [preferred, savePreferred] = usePreferredWidths()
  const [treeWidth] = useTreeWidth()
  const [dragging, setDragging] = useState(false)
  const [edits, setEdits] = useAtom(fileEdits)
  const unsaved = unsavedOf(edits)
  const [closing, setClosing] = useState<TabId | null>(null)
  const current = activeTab(state)
  const kind = widthKind(current)
  const width = state.expanded ? space : panelWidth(kind, space, preferred, treeWidth)

  useEffect(() => {
    if (!state.expanded) return
    const onKey = (event: KeyboardEvent) => {
      const target = event.target
      const typing = target instanceof HTMLElement && (target.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(target.tagName))
      if (event.key === "Escape" && !event.defaultPrevented && !typing) update((current) => setExpanded(current, false))
    }
    window.addEventListener("keydown", onKey)
    return () => window.removeEventListener("keydown", onKey)
  }, [state.expanded, update])

  const close = (id: TabId) => {
    setEdits((current) => {
      const { [id]: _, ...rest } = current
      return rest
    })
    update((current) => closeTab(current, id))
  }
  // The tab in front stays in view when the strip scrolls.
  useEffect(() => {
    document.querySelector(".panel-tab[data-active]")?.scrollIntoView({ block: "nearest", inline: "nearest" })
  }, [Option.getOrUndefined(state.active), state.tabs.length])

  const requestClose = (id: TabId) => unsaved.includes(id) ? setClosing(id) : close(id)

  const content = (
    <CodeHighlighting>
      <div className="panel-tabs-row" data-platform={platform}>
        <div className="panel-tabs" role="tablist" aria-label="Files panel tabs">
          {state.tabs.map((tab) => (
            <div key={tab.id} className="panel-tab" data-active={Option.contains(state.active, tab.id) ? "" : undefined}>
              <button type="button" role="tab" aria-selected={Option.contains(state.active, tab.id)} className="panel-tab-main" title={tabLabel(tab)} onClick={() => update((current) => activate(current, tab.id))}>
                {Option.isSome(tab.target) ? <FileIcon aria-hidden="true" /> : <FolderSimpleIcon aria-hidden="true" />}
                <span className="truncate">{tabLabel(tab)}</span>
              </button>
              {unsaved.includes(tab.id) && <span className="panel-tab-unsaved" aria-label="Unsaved changes" />}
              <button type="button" className="panel-tab-close" aria-label={`Close ${tabLabel(tab)}`} onClick={() => requestClose(tab.id)}><XIcon /></button>
            </div>
          ))}
        </div>
        <button type="button" className="panel-icon-button panel-new-tab" aria-label="New tab" title="New tab" onClick={() => update((current, id) => addTab(current, id))}><PlusIcon /></button>
        <span className="panel-tabs-spacer" />
        {overlay ? (
          <button type="button" className="panel-icon-button" aria-label="Close files panel" title="Close files panel" onClick={() => update(closePanel)}>
            <XIcon />
          </button>
        ) : (
          <button type="button" className="panel-icon-button panel-expand" aria-label={state.expanded ? "Exit full screen" : "Full screen"} title={state.expanded ? "Exit full screen" : "Full screen"} onClick={() => update((current) => setExpanded(current, !current.expanded))}>
            {state.expanded ? <ArrowsInIcon /> : <ArrowsOutIcon />}
          </button>
        )}
      </div>
      {state.tabs.map((tab) => {
        const front = Option.contains(state.active, tab.id)
        if (!front) return null
        return (
          <div key={tab.id} className="panel-tab-panel">
            <FilesTab tab={tab} width={width} platform={platform} />
          </div>
        )
      })}
    </CodeHighlighting>
  )

  return <>
    {state.open && !overlay && (
      <aside
        className="panel"
        aria-label="Files panel"
        data-expanded={state.expanded ? "" : undefined}
        data-dragging={dragging ? "" : undefined}
        style={{ width: Math.max(MIN_PANEL_WIDTH, width) }}
      >
        {!state.expanded && <PanelResizeHandle width={width} space={space} onDragging={setDragging} onResize={(next) => savePreferred(kind, next)} />}
        {content}
      </aside>
    )}
    {overlay && (
      <Dialog open={state.open} onOpenChange={(open) => update((current, id) => open ? openPanel(current, id) : closePanel(current))}>
        <DialogContent
          className={`inset-x-auto ${narrow ? "top-14" : "top-0"} right-0 bottom-0 left-auto flex w-[min(560px,100vw)] max-w-none translate-x-0 translate-y-0 flex-col gap-0 overflow-hidden rounded-none border-y-0 border-r-0 p-0 sm:max-w-none panel-mobile`}
          showCloseButton={false}
        >
          {content}
        </DialogContent>
      </Dialog>
    )}
    <button
      ref={toggleRef}
      type="button"
      hidden={state.open && overlay}
      aria-label={state.open ? "Close files panel" : "Open files panel"}
      aria-expanded={state.open}
      onClick={() => update((current, id) => current.open ? closePanel(current) : openPanel(current, id))}
      className="chat-side-panel-toggle"
      data-narrow={narrow ? "" : undefined}
      data-platform={platform}
    >
      {state.open ? <XIcon className="size-4" /> : <SidebarSimpleIcon className="size-5 -scale-x-100" />}
    </button>
    <AlertDialog open={closing !== null} onOpenChange={(open) => { if (!open) setClosing(null) }}>
      <AlertDialogContent data-side-panel-overlay="">
        <AlertDialogHeader>
          <AlertDialogTitle>Discard unsaved changes?</AlertDialogTitle>
          <AlertDialogDescription>This tab has edits that haven’t been saved. Closing it discards them.</AlertDialogDescription>
        </AlertDialogHeader>
        <AlertDialogFooter>
          <AlertDialogCancel>Keep editing</AlertDialogCancel>
          <AlertDialogAction onClick={() => { if (closing) close(closing); setClosing(null) }}>Discard</AlertDialogAction>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  </>
}

/** The panel's left edge: drag it, or use the arrow keys, to set the width for what the panel shows. */
function PanelResizeHandle({ width, space, onResize, onDragging }: { width: number; space: number; onResize: (width: number) => void; onDragging: (dragging: boolean) => void }) {
  const clamp = (next: number) => Math.min(Math.max(MIN_PANEL_WIDTH, next), Math.max(MIN_PANEL_WIDTH, space - MIN_CHAT_WIDTH))
  return (
    <div
      className="chat-side-panel-resize"
      role="separator"
      aria-orientation="vertical"
      aria-label="Resize files panel"
      aria-valuenow={Math.round(width)}
      tabIndex={0}
      onPointerDown={(event) => {
        event.preventDefault()
        const startX = event.clientX
        const startWidth = width
        onDragging(true)
        const move = (moved: PointerEvent) => onResize(clamp(startWidth + startX - moved.clientX))
        const up = () => { onDragging(false); window.removeEventListener("pointermove", move); window.removeEventListener("pointerup", up) }
        window.addEventListener("pointermove", move)
        window.addEventListener("pointerup", up)
      }}
      onKeyDown={(event) => {
        if (event.key === "ArrowLeft") { event.preventDefault(); onResize(clamp(width + 24)) }
        if (event.key === "ArrowRight") { event.preventDefault(); onResize(clamp(width - 24)) }
      }}
    />
  )
}

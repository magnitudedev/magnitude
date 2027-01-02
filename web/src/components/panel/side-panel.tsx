import { useUiText } from "../../i18n/draft"
import { useEffect, useLayoutEffect, useRef, useState, type CSSProperties } from "react"
import { useAtom, useAtomValue } from "@effect-atom/atom-react"
import { Option } from "effect"
import { FileTextIcon, FolderSimpleIcon, PlusIcon, SidebarSimpleIcon, TableIcon, XIcon } from "@phosphor-icons/react"
import { ActionTooltip, TooltipProvider } from "../ui/tooltip"
import { CodeHighlighting } from "./code-view"
import { targetName } from "./file-body"
import { FilesTab, fileEdits, unsavedOf } from "./files-tab"
import { activate, activeSessionCwd, activeTab, addTab, closePanel, closeTab, openPanel, setExpanded, usePanel, type TabId } from "./state"
import { MIN_PANEL_WIDTH, MIN_CHAT_WIDTH, panelWidth, usePreferredWidths, useTreeWidth } from "./widths"

/** The strip and both window controls stay put while the document slides over the space chat gives up. */
export function SidePanel({ platform, sidebarHidden }: { platform: string | undefined; sidebarHidden: boolean }) {
  const trUi = useUiText()
  const [state, update] = usePanel()
  const sessionCwd = useAtomValue(activeSessionCwd)
  const dock = useRef<HTMLDivElement>(null)
  const [layout, setLayout] = useState({space: 0, full: false})
  const [preferred, savePreferred] = usePreferredWidths()
  const [treeWidth] = useTreeWidth()
  const [edits, setEdits] = useAtom(fileEdits)
  const unsaved = unsavedOf(edits)
  const [closing, setClosing] = useState<TabId | null>(null)
  const current = Option.getOrUndefined(activeTab(state))
  const kind = current?.tree && Option.isSome(current.target) ? "files-tree" : "files"
  const min = platform === "win32" ? 400 : MIN_PANEL_WIDTH
  const canDock = layout.space >= MIN_CHAT_WIDTH + min
  const expanded = layout.full || !canDock
  const width = expanded ? layout.space : panelWidth(kind, layout.space, preferred, treeWidth, min)
  const label = state.open ? trUi("Close right panel") : trUi("Open right panel")

  // Use the sidebar's inner width, not the animated viewport. Freeze the geometry during exit.
  useLayoutEffect(() => {
    if (!state.open) return
    const sidebar = document.querySelector<HTMLElement>(".workspace-strip")!
    const measure = () => setLayout({space: document.documentElement.clientWidth - (sidebarHidden ? 0 : sidebar.offsetWidth), full: state.expanded})
    measure()
    const observer = new ResizeObserver(measure)
    observer.observe(document.documentElement)
    observer.observe(sidebar)
    return () => observer.disconnect()
  }, [state.open, state.expanded, sidebarHidden])

  useLayoutEffect(() => {
    if (!state.open || !expanded) return
    const main = dock.current!.parentElement!.querySelector("main")!
    main.inert = true
    return () => { main.inert = false }
  }, [state.open, expanded])

  useEffect(() => {
    if (!state.open) return
    const onKey = (event: KeyboardEvent) => {
      if (event.key !== "Escape" || event.defaultPrevented || document.querySelector('[role="dialog"],[role="alertdialog"],[role="menu"]')) return
      if (event.composedPath().some(node => node instanceof HTMLElement && node.matches("input,textarea,[contenteditable]"))) return
      update((s) => s.expanded && canDock ? setExpanded(s, false) : closePanel(s))
    }
    window.addEventListener("keydown", onKey)
    return () => window.removeEventListener("keydown", onKey)
  }, [state.open, canDock, update])

  const close = (id: TabId) => {
    setClosing(null)
    setEdits(({ [id]: _, ...rest }) => rest)
    update(s => closeTab(s, id))
  }
  const requestClose = (id: TabId) => {
    if (!unsaved.includes(id)) return close(id)
    update(s => activate(s, id))
    setClosing(id)
  }
  const tabs = <>
    {state.tabs.length === 1 && current && Option.isNone(current.target)
      ? <span className="workspace-filename">{trUi("Open a file")}</span>
      : <>
        <div className="workspace-tabs" role="tablist" aria-label={trUi("Right panel tabs")}>
          {state.tabs.map(tab => {
            const active = tab.id === current?.id
            const dirty = unsaved.includes(tab.id)
            const fileName = Option.match(tab.target, { onNone: () => "Open a file", onSome: targetName })
            const pathTarget = Option.isSome(tab.target) && tab.target.value._tag === "path" ? tab.target.value : undefined
            const name = pathTarget?.tabLabel ?? fileName
            const Icon = Option.isNone(tab.target) ? FolderSimpleIcon : fileName.endsWith(".csv") ? TableIcon : FileTextIcon
            return <div key={tab.id} data-active={active} data-dirty={dirty}>
              <button role="tab" aria-selected={active} aria-label={name} title={pathTarget?.path ?? name}
                onClick={() => update(s => activate(s, tab.id))}>
                <Icon size={15} /><span>{name}</span>
              </button>
              <span className="workspace-tab-end">
                {dirty && <i aria-label={trUi("Unsaved changes")} />}
                <button className="workspace-icon" aria-label={trUi("Close {name}", { name })} onClick={() => requestClose(tab.id)}><XIcon /></button>
              </span>
            </div>
          })}
        </div>
        <span className="workspace-add">
          <ActionTooltip side="bottom" label={trUi("Open another file")} trigger={
            <button className="workspace-icon" aria-label={trUi("Open another file")} onClick={() => update((s, id) => addTab(s, id, sessionCwd))}><PlusIcon size={18} /></button>
          } />
        </span>
      </>}
    <span className="workspace-space" />
  </>
  useLayoutEffect(() => {
    const strip = dock.current?.querySelector(".workspace-tabs")
    if (!strip) return
    const reveal = () => strip.querySelector('[aria-selected="true"]')?.parentElement?.scrollIntoView({ block: "nearest", inline: "nearest" })
    reveal()
    const observer = new ResizeObserver(reveal)
    observer.observe(strip)
    return () => observer.disconnect()
  }, [current?.id, state.tabs.length, state.open, width])

  return <TooltipProvider>
    <div ref={dock} id="right-panel" className="workspace-dock" inert={!state.open}
      data-open={state.open} data-expanded={expanded} style={{"--panel-size": width + "px"} as CSSProperties}>
      {width > 0 && current && <CodeHighlighting>
        <aside aria-label={trUi("Right panel")} className="workspace-inspector" data-expanded={expanded}>
          {!expanded && <PanelResizeHandle width={width} space={layout.space} min={min} onResize={next => savePreferred(kind, next)} />}
          <FilesTab key={current.id} tab={current} width={width} platform={platform} tabs={tabs} canDock={canDock}
            closing={closing === current.id} cancelClose={() => setClosing(null)} close={() => close(current.id)} />
        </aside>
      </CodeHighlighting>}
    </div>
    <ActionTooltip side="bottom" label={label} trigger={
      <button className="workspace-icon workspace-panel-toggle" aria-controls="right-panel" aria-label={label}
        aria-expanded={state.open} onClick={() => update((s, id) => state.open ? closePanel(s) : openPanel(s, id, sessionCwd))}>
        <SidebarSimpleIcon size={19} /><XIcon size={18} />
      </button>
    } />
  </TooltipProvider>
}

/** The panel's left edge: drag it, or use the arrow keys, to set the width for what the panel shows. */
function PanelResizeHandle({ width, space, onResize, min }: { width: number; space: number; onResize: (width: number) => void; min: number }) {
  const trUi = useUiText()
  const clamp = (next: number) => Math.min(Math.max(min, next), Math.max(min, space - MIN_CHAT_WIDTH))
  return (
    <div
      className="workspace-resize"
      role="separator"
      aria-orientation="vertical"
      aria-label={trUi("Resize right panel")}
      aria-valuemin={min} aria-valuemax={space - MIN_CHAT_WIDTH} aria-valuenow={Math.round(width)}
      tabIndex={0}
      onPointerDown={(event) => {
        event.preventDefault()
        const startX = event.clientX
        const startWidth = width
        const move = (moved: PointerEvent) => onResize(clamp(startWidth + startX - moved.clientX))
        const up = () => { window.removeEventListener("pointermove", move); window.removeEventListener("pointerup", up) }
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

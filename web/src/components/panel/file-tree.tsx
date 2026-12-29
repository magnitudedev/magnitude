import { useUiText } from "../../i18n/draft"
import { useEffect, useMemo, useRef, useState } from "react"
import { Result, useAtomValue } from "@effect-atom/atom-react"
import { Option } from "effect"
import { useAgentClient } from "@magnitudedev/client-common"
import type { FolderListing } from "@magnitudedev/sdk"
import { FileTree as Tree, useFileTree } from "@pierre/trees/react"
import { FileIcon, FolderIcon, FolderOpenIcon, MagnifyingGlassIcon, XIcon } from "@phosphor-icons/react"
import { ActionTooltip } from "../ui/tooltip"
import { FolderPicker, choosePath, useNativeOpenPath } from "../folder-picker"
import { baseName, joinPath } from "./file-body"

/** Stands in for a folder's entries until it is opened, so an unread folder still shows as one that opens. */
const PLACEHOLDER = "​Loading…"

const isPlaceholder = (path: string) => path.endsWith(PLACEHOLDER)
const isFolder = (path: string) => path.endsWith("/")

/** A folder's entries as tree paths under `prefix` (`""` for the root, else ending in `/`); hidden entries are left out. */
const entryPaths = (prefix: string, listing: FolderListing) => listing.entries
  .filter((entry) => !entry.hidden)
  .flatMap((entry) => entry.kind === "directory" ? [`${prefix}${entry.name}/`, `${prefix}${entry.name}/${PLACEHOLDER}`] : [`${prefix}${entry.name}`])

/** A tree path written as an absolute path under the root, with the root's own separator. */
const absoluteOf = (rootPath: string, treePath: string) =>
  treePath.replace(/\/$/, "").split("/").filter(Boolean).reduce((path, segment) => joinPath(path, segment), rootPath)

/** The tree path of an absolute path under the root, or none when it lies outside it. */
const treePathOf = (rootPath: string, absolute: string): Option.Option<string> => {
  const normalize = (path: string) => path.replace(/\\/g, "/").replace(/\/+$/, "")
  const root = normalize(rootPath)
  const target = normalize(absolute)
  return target.startsWith(`${root}/`) ? Option.some(target.slice(root.length + 1)) : Option.none()
}

/** Ancestors of a tree path, outermost first, each as a folder path. */
const ancestorsOf = (treePath: string) => {
  const segments = treePath.split("/").filter(Boolean)
  return segments.slice(0, -1).map((_, index) => `${segments.slice(0, index + 1).join("/")}/`)
}

/** Reads one folder and hands back its listing; mounted for each folder being opened. */
function FolderRead({ root, folder, onRead }: { root: string; folder: string; onRead: (folder: string, listing: Option.Option<FolderListing>) => void }) {
  const client = useAgentClient()
  const result = useAtomValue(client.Files.ListDirectory({ cwd: root, path: folder === "" ? root : absoluteOf(root, folder) })).result
  useEffect(() => {
    if (Result.isSuccess(result)) onRead(folder, Option.some(result.value))
    else if (Result.isFailure(result)) onRead(folder, Option.none())
  }, [result])
  return null
}

/**
 * The folder tree beside a file: it starts at `root` (the home folder by default) and reads each folder as it opens.
 * Choosing a file opens it; the open file is revealed and selected; the search box searches the whole folder.
 */
export function FileTree({ root, rootPath, selected, onOpen, onRoot, onClose }: {
  root: string
  rootPath: string
  selected: Option.Option<string>
  onOpen: (path: string) => void
  onRoot: (path: string) => void
  onClose: (() => void) | undefined
}) {
  const trUi = useUiText()
  const [reading, setReading] = useState<ReadonlyArray<string>>([""])
  const [read, setRead] = useState<ReadonlySet<string>>(() => new Set())
  const [query, setQuery] = useState("")
  const opening = useRef(onOpen)
  opening.current = onOpen
  // Selecting the open file to reveal it is not a choice of a file, so it opens nothing.
  const shown = useRef(selected)
  shown.current = selected
  const { model } = useFileTree({
    paths: [],
    initialExpansion: "closed",
    flattenEmptyDirectories: false,
    search: false,
    // The tree marks the last pointer selection as focused even after focus leaves it.
    unsafeCSS: '[data-item-focused="true"]:not(:focus-visible)::before { outline: none; }',
    density: "compact",
    // The tree scrolls a focused row into view by the height it has measured; until it has measured, it assumes this
    // many rows show. Too few, and the first click on a lower row scrolls the list under the pointer and misses.
    initialVisibleRowCount: 80,
    onSelectionChange: (paths) => {
      const [path] = paths
      if (paths.length !== 1 || path === undefined || isFolder(path) || isPlaceholder(path)) return
      const absolute = absoluteOf(rootPath, path)
      const same = (left: string, right: string) => left.replace(/\\/g, "/") === right.replace(/\\/g, "/")
      if (!Option.exists(shown.current, (current) => same(current, absolute))) opening.current(absolute)
    },
  })

  // A folder opened in the tree that hasn't been read yet gets read now.
  useEffect(() => model.subscribe(() => {
    const rows = model.getVisibleRows(0, model.getVisibleCount())
    const unread = rows.filter((row) => row.kind === "directory" && row.isExpanded && !read.has(row.path)).map((row) => row.path)
    if (unread.length > 0) setReading((current) => [...current, ...unread.filter((path) => !current.includes(path))])
  }), [model, read])

  const onRead = (folder: string, listing: Option.Option<FolderListing>) => {
    // The entries go in before the placeholder comes out: a folder left empty for a moment closes again.
    model.batch([
      ...Option.match(listing, { onNone: () => [], onSome: (found) => entryPaths(folder, found).map((path) => ({ type: "add" as const, path })) }),
      ...(folder === "" ? [] : [{ type: "remove" as const, path: `${folder}${PLACEHOLDER}` }]),
    ])
    setRead((current) => new Set([...current, folder]))
    setReading((current) => current.filter((path) => path !== folder))
  }

  // The open file shows in the tree: its folders are read and opened in turn, then it is selected and scrolled to.
  // That happens once per file; afterwards folders the person opens or closes are left alone and the list stays put.
  const target = useMemo(() => Option.flatMap(selected, (path) => treePathOf(rootPath, path)), [selected, rootPath])
  const revealed = useRef<string | null>(null)
  useEffect(() => {
    if (Option.isNone(target)) { revealed.current = null; return }
    if (revealed.current === target.value || !read.has("")) return
    for (const folder of ancestorsOf(target.value)) {
      const item = model.getItem(folder)
      if (item && "expand" in item && !item.isExpanded()) item.expand()
      if (!read.has(folder)) return
    }
    const item = model.getItem(target.value)
    if (item && !item.isSelected()) item.select()
    model.scrollToPath(target.value, { focus: false, offset: "nearest" })
    revealed.current = target.value
  }, [target, read, model])

  return (
    <div className="panel-tree">
      <TreeHeader rootPath={rootPath} onRoot={onRoot} onClose={onClose} />
      <label className="panel-tree-search">
        <MagnifyingGlassIcon aria-hidden="true" />
        <input type="search" placeholder={trUi("Search files")} aria-label={trUi("Search files")} value={query} onChange={(event) => setQuery(event.target.value)} />
        {query && <button type="button" aria-label={trUi("Clear search")} onClick={() => setQuery("")}><XIcon /></button>}
      </label>
      {query.trim()
        ? <SearchResults rootPath={rootPath} query={query.trim()} onOpen={onOpen} onFolder={(path) => { setQuery(""); onRoot(path) }} />
        : <Tree model={model} className="panel-tree-list" />}
      {reading.map((folder) => <FolderRead key={folder} root={root} folder={folder} onRead={onRead} />)}
    </div>
  )
}

function TreeHeader({ rootPath, onRoot, onClose }: { rootPath: string; onRoot: (path: string) => void; onClose: (() => void) | undefined }) {
  const trUi = useUiText()
  const native = useNativeOpenPath()
  const [browsing, setBrowsing] = useState(false)
  const choose = choosePath(native, { title: trUi("Show a folder"), defaultPath: Option.some(rootPath) }, onRoot, () => setBrowsing(true))
  return (
    <div className="panel-tree-head">
      <FolderIcon aria-hidden="true" className="shrink-0" />
      <span className="truncate" title={rootPath}>{baseName(rootPath)}</span>
      <ActionTooltip label={trUi("Show another folder")} side="bottom" trigger={
        <button type="button" className="panel-icon-button ml-auto" aria-label={trUi("Show another folder")} onClick={choose}><FolderOpenIcon /></button>
      } />
      {onClose && <button type="button" className="panel-icon-button" aria-label={trUi("Close file tree")} title={trUi("Close file tree")} onClick={onClose}><XIcon /></button>}
      <FolderPicker open={browsing} onOpenChange={setBrowsing} initialPath={Option.some(rootPath)} title={trUi("Show a folder")} description={trUi("Choose the folder the file tree starts from.")} confirmLabel={trUi("Show folder")} onChoose={onRoot} />
    </div>
  )
}

function SearchResults({ rootPath, query, onOpen, onFolder }: { rootPath: string; query: string; onOpen: (path: string) => void; onFolder: (path: string) => void }) {
  const trUi = useUiText()
  const client = useAgentClient()
  const result = useAtomValue(client.Files.SearchMentions({ cwd: rootPath, query, limit: 60, visibleLimit: 60, includeRecent: false })).result
  if (Result.isInitial(result)) return <p className="panel-note">{trUi("Searching…")}</p>
  if (Result.isFailure(result)) return <p className="panel-note">{trUi("This folder couldn’t be searched.")}</p>
  if (result.value.candidates.length === 0) return <p className="panel-note">{trUi("No files match.")}</p>
  return (
    <ul className="panel-tree-results" aria-label={trUi("Search results")}>
      {result.value.candidates.map((candidate) => {
        const path = /^(\/|[A-Za-z]:[\\/])/.test(candidate.path) ? candidate.path : joinPath(rootPath, candidate.path.replace(/\/$/, ""))
        const folder = candidate.kind === "directory"
        const relative = candidate.path.replace(/\/$/, "")
        const parent = relative.includes("/") ? relative.slice(0, relative.lastIndexOf("/")) : ""
        return (
          <li key={candidate.path}>
            <button type="button" title={path} onClick={() => folder ? onFolder(path) : onOpen(path)}>
              {folder ? <FolderIcon aria-hidden="true" /> : <FileIcon aria-hidden="true" />}
              <span className="truncate">{baseName(relative)}</span>
              {parent && <span className="panel-tree-result-folder truncate">{parent}</span>}
            </button>
          </li>
        )
      })}
    </ul>
  )
}

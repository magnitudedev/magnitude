import { useUiText } from "../../i18n/draft"
import { lazy, Suspense, useEffect, useMemo, useRef, useState, type DependencyList } from "react"
import { Result, useAtomSet, useAtomValue } from "@effect-atom/atom-react"
import { Cause, Option } from "effect"
import type { SessionId, StoredFile } from "@magnitudedev/sdk"
import { useAgentClient, useFileRead } from "@magnitudedev/client-common"
import { FileIcon } from "@phosphor-icons/react"
import pdfWorkerUrl from "pdfjs-dist/build/pdf.worker.min.mjs?url"
import { ChatMarkdown } from "../chat/markdown"
import { storedFileLabel } from "../chat/transcript"
import { CodeView } from "./code-view"
import { activeSessionCwd, type FileTarget } from "./state"
import type { OfficeKind } from "./office-viewer"

const OfficeViewer = lazy(() => import("./office-viewer"))

export const extension = (name: string) => (name.match(/\.([^./\\]+)$/)?.[1] ?? "").toLowerCase()
const IMAGE = new Set(["png", "jpg", "jpeg", "gif", "webp", "svg", "bmp"])
export const MARKDOWN = new Set(["md", "markdown", "mdx"])
const OFFICE: Readonly<Record<string, OfficeKind>> = { docx: "word", docm: "word", xlsx: "excel", xlsm: "excel", pptx: "powerpoint", pptm: "powerpoint" }
/** Office files from before 2007 and OpenDocument files, which the Office viewers cannot read. */
const UNVIEWABLE_DOCUMENTS = new Set(["doc", "xls", "ppt", "odt", "ods", "odp"])
const BINARY = new Set(["pdf", "zip", "gz", "tar", "dmg", "exe", "mp3", "mp4", "mov", "wav", "heic", ...Object.keys(OFFICE), ...UNVIEWABLE_DOCUMENTS])
const MIME: Readonly<Record<string, string>> = { png: "image/png", jpg: "image/jpeg", jpeg: "image/jpeg", gif: "image/gif", webp: "image/webp", svg: "image/svg+xml", bmp: "image/bmp" }
const MAX_PREVIEW_CHARS = 67_000_000
const MAX_ROWS = 2_000
export const MAX_TEXT_BYTES = 8 * 1024 * 1024

export const baseName = (path: string) => path.replace(/[\\/]+$/, "").split(/[\\/]/).pop() || path
export const targetName = (target: FileTarget) => target._tag === "path" ? baseName(target.path) : storedFileLabel(target.file)
const base64Bytes = (base64: string) => Math.floor((base64.length * 3) / 4) - (base64.endsWith("==") ? 2 : base64.endsWith("=") ? 1 : 0)
const decodeBase64 = (base64: string) => Uint8Array.from(atob(base64), (char) => char.charCodeAt(0))

/** Whether a file is shown as text, so it can be edited and shown as source. */
export const isTextFile = (name: string) => {
  const ext = extension(name)
  return !IMAGE.has(ext) && !BINARY.has(ext)
}

export const formatSize = (bytes: number) => {
  const units = ["bytes", "KB", "MB", "GB"]
  const exponent = Math.min(units.length - 1, Math.floor(Math.log(Math.max(bytes, 1)) / Math.log(1024)))
  return exponent === 0 ? `${bytes} bytes` : `${(bytes / 1024 ** exponent).toFixed(1)} ${units[exponent]}`
}

type Loaded<A> = { readonly _tag: "loading" } | { readonly _tag: "done"; readonly value: A } | { readonly _tag: "failed" }

function useLoaded<A>(load: () => Promise<A>, deps: DependencyList): Loaded<A> {
  const [state, setState] = useState<Loaded<A>>({ _tag: "loading" })
  useEffect(() => {
    let live = true
    setState({ _tag: "loading" })
    load().then(
      (value) => live && setState({ _tag: "done", value }),
      () => live && setState({ _tag: "failed" }),
    )
    return () => { live = false }
  }, deps)
  return state
}

const Note = ({ children }: { children: string }) => <p className="panel-note">{children}</p>

function FallbackCard({ name, bytes, open }: { name: string; bytes: number; open?: () => void }) {
  const trUi = useUiText()
  return (
    <div className="chat-viewer-fallback">
      <FileIcon aria-hidden="true" className="chat-viewer-fallback-icon" />
      <p className="truncate text-sm font-semibold" title={name}>{name}</p>
      <p className="text-xs text-slate-500">{formatSize(bytes)}{" "}{trUi("· No preview available")}</p>
      {open && <button type="button" className="chat-tool-open" onClick={open}>{trUi("Open in default app")}</button>}
    </div>
  )
}

function PdfBody({ data }: { data: Uint8Array }) {
  const trUi = useUiText()
  const pages = useRef<HTMLDivElement>(null)
  const state = useLoaded(async () => {
    const pdfjs = await import("pdfjs-dist")
    pdfjs.GlobalWorkerOptions.workerSrc = pdfWorkerUrl
    const task = pdfjs.getDocument({ data: data.slice() })
    return { task, document: await task.promise }
  }, [data])
  useEffect(() => {
    const container = pages.current
    if (state._tag !== "done" || !container) return
    let live = true
    const width = container.clientWidth
    const ratio = window.devicePixelRatio || 1
    void (async () => {
      for (let number = 1; number <= state.value.document.numPages && live; number++) {
        const page = await state.value.document.getPage(number)
        const viewport = page.getViewport({ scale: (width / page.getViewport({ scale: 1 }).width) * ratio })
        const canvas = document.createElement("canvas")
        canvas.className = "chat-viewer-pdf-page"
        canvas.width = viewport.width
        canvas.height = viewport.height
        if (live) container.append(canvas)
        await page.render({ canvas, viewport }).promise
      }
    })()
    return () => {
      live = false
      container.replaceChildren()
      void state.value.task.destroy()
    }
  }, [state])
  if (state._tag === "failed") return <Note>{trUi("This PDF could not be opened.")}</Note>
  return (
    <>
      {state._tag === "loading" && <Note>{trUi("Loading…")}</Note>}
      <div ref={pages} className="chat-viewer-pdf" />
    </>
  )
}

function SheetTable({ rows }: { rows: ReadonlyArray<ReadonlyArray<unknown>> }) {
  const trUi = useUiText()
  const [header = [], ...body] = rows.slice(0, MAX_ROWS)
  const columns = Math.max(0, ...rows.slice(0, MAX_ROWS).map((row) => row.length))
  const cells = (row: ReadonlyArray<unknown>) => Array.from({ length: columns }, (_, index) => String(row[index] ?? ""))
  return (
    <>
      {rows.length > MAX_ROWS && <Note>{trUi("Showing the first {count} rows.", { count: MAX_ROWS.toLocaleString() })}</Note>}
      <div className="chat-viewer-sheet">
        <table>
          <thead>
            <tr><th />{cells(header).map((cell, index) => <th key={index}>{cell}</th>)}</tr>
          </thead>
          <tbody>
            {body.map((row, rowIndex) => (
              <tr key={rowIndex}><th>{rowIndex + 1}</th>{cells(row).map((cell, index) => <td key={index}>{cell}</td>)}</tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  )
}

function CsvBody({ text }: { text: string }) {
  const trUi = useUiText()
  const state = useLoaded(async () => {
    const { default: Papa } = await import("papaparse")
    return Papa.parse<string[]>(text, { skipEmptyLines: true, preview: MAX_ROWS + 1 }).data
  }, [text])
  if (state._tag === "loading") return <Note>{trUi("Loading…")}</Note>
  if (state._tag === "failed") return <Note>{trUi("This file could not be read as CSV.")}</Note>
  return <SheetTable rows={state.value} />
}

/** How a text file is shown: markdown and CSV have a formatted view, everything else is code; `source` shows the text itself. */
export interface TextView {
  readonly source: boolean
  readonly edit: boolean
}

function TextBody({ text, name, view, onOpen, onEdit, editKey, truncated }: {
  text: string
  name: string
  view: TextView
  onOpen: (path: string) => void
  onEdit?: (text: string) => void
  editKey?: string
  truncated?: boolean
}) {
  const trUi = useUiText()
  const ext = extension(name)
  if (!view.source && !view.edit && MARKDOWN.has(ext)) return <div className="panel-markdown"><ChatMarkdown content={text} notify={() => {}} openFile={onOpen} /></div>
  if (!view.source && !view.edit && ext === "csv") return <CsvBody text={text} />
  return (
    <>
      {truncated && <Note>{trUi("Showing the first {size} of this file.", { size: formatSize(MAX_TEXT_BYTES) })}</Note>}
      <CodeView name={name} text={text} edit={view.edit && !truncated} editKey={editKey} onEdit={onEdit} />
    </>
  )
}

/** Picks the preview for a file read as base64, falling back to a card for anything without one. */
function BinaryBody({ name, base64, mediaType, open, view, onOpen }: { name: string; base64: string; mediaType?: string; open?: () => void; view: TextView; onOpen: (path: string) => void }) {
  const trUi = useUiText()
  const ext = extension(name)
  const data = useMemo(() => base64.length > MAX_PREVIEW_CHARS ? undefined : decodeBase64(base64), [base64])
  if (!data) return <FallbackCard name={name} bytes={base64Bytes(base64)} open={open} />
  if (IMAGE.has(ext) || mediaType?.startsWith("image/")) return <img className="chat-viewer-image" src={`data:${mediaType ?? MIME[ext] ?? "image/png"};base64,${base64}`} alt={name} />
  if (ext === "pdf" || mediaType === "application/pdf") return <PdfBody data={data} />
  const office = OFFICE[ext]
  if (office) return <Suspense fallback={<Note>{trUi("Loading…")}</Note>}><OfficeViewer key={name} kind={office} data={data} name={name} /></Suspense>
  if (mediaType?.startsWith("text/") || ext === "csv") return <TextBody text={new TextDecoder().decode(data)} name={name} view={view} onOpen={onOpen} />
  return <FallbackCard name={name} bytes={data.length} open={open} />
}

/** A path inside a folder, written with the folder's own separator. */
export const joinPath = (folder: string, entry: string) => {
  const separator = folder.includes("\\") && !folder.includes("/") ? "\\" : "/"
  return `${folder.replace(/[\\/]+$/, "")}${separator}${entry}`
}

function PathBody({ path, view, editText, editKey, onOpen, onEdit }: { path: string; view: TextView; editText?: string; editKey?: string; onOpen: (path: string) => void; onEdit?: (text: string) => void }) {
  const trUi = useUiText()
  const client = useAgentClient()
  const sessionCwd = useAtomValue(activeSessionCwd)
  const openPath = useAtomSet(client.Files.OpenPath)
  const ext = extension(path)
  const binary = IMAGE.has(ext) || BINARY.has(ext)
  const read = useFileRead({ cwd: sessionCwd, path, format: binary ? "base64" : "text", offset: 0, limit: binary ? Option.none() : Option.some(MAX_TEXT_BYTES) })
  const open = () => openPath({ path })
  if (Result.isInitial(read)) return <Note>{trUi("Loading…")}</Note>
  if (Result.isFailure(read)) {
    const tag = Option.getOrUndefined(Option.map(Cause.failureOption(read.cause), (error) => error._tag))
    if (tag === "PathNotFile") return <FolderBody path={path} onOpen={onOpen} />
    return <Note>{tag === "FileNotFound" ? trUi("This file no longer exists.") : trUi("This file could not be opened.")}</Note>
  }
  const name = baseName(path)
  if (binary) return <BinaryBody name={name} base64={read.value.content} open={open} view={view} onOpen={onOpen} />
  if (read.value.content.length > MAX_PREVIEW_CHARS || read.value.content.includes("\u0000")) return <FallbackCard name={name} bytes={read.value.size} open={open} />
  // While editing, the editor keeps the text it started from, so a change on disk doesn't replace the edit underneath it.
  const text = editText ?? read.value.content
  return <TextBody text={text} name={name} view={view} onOpen={onOpen} onEdit={onEdit} editKey={editKey} truncated={Option.isSome(read.value.next)} />
}

/** A folder opened as a file: its files, each opening in place. */
function FolderBody({ path, onOpen }: { path: string; onOpen: (path: string) => void }) {
  const trUi = useUiText()
  const client = useAgentClient()
  const listing = useAtomValue(client.Files.ListFiles({ cwd: path, limit: 200 })).result
  if (Result.isInitial(listing)) return <Note>{trUi("Loading…")}</Note>
  if (Result.isFailure(listing)) return <Note>{trUi("This folder could not be opened.")}</Note>
  if (listing.value.length === 0) return <Note>{trUi("This folder has no files to show.")}</Note>
  return (
    <ul className="chat-viewer-listing">
      {listing.value.map((entry) => (
        <li key={entry}>
          <button type="button" className="chat-viewer-entry" title={joinPath(path, entry)} onClick={() => onOpen(joinPath(path, entry))}>
            <FileIcon aria-hidden="true" /> {entry}
          </button>
        </li>
      ))}
    </ul>
  )
}

function BlobBody({ sessionId, file, view, onOpen }: { sessionId: SessionId; file: StoredFile; view: TextView; onOpen: (path: string) => void }) {
  const trUi = useUiText()
  const client = useAgentClient()
  const name = storedFileLabel(file)
  const read = useAtomValue(client.Session.ReadBlob({ sessionId, blobId: file.id })).result
  if (Result.isInitial(read)) return <Note>{trUi("Loading…")}</Note>
  if (Result.isFailure(read)) return <Note>{trUi("This attachment could not be opened.")}</Note>
  return <BinaryBody name={name} base64={read.value.data} mediaType={read.value.mediaType} view={{ ...view, edit: false }} onOpen={onOpen} />
}

/** A file's preview by its type: code and text, markdown, CSV, PDF, Word, Excel, PowerPoint, images, or a card for the rest. */
export function FileBody({ target, view, editText, editKey, onOpen, onEdit }: { target: FileTarget; view: TextView; editText?: string; editKey?: string; onOpen: (path: string) => void; onEdit?: (text: string) => void }) {
  return target._tag === "path"
    ? <PathBody key={target.path} path={target.path} view={view} editText={editText} editKey={editKey} onOpen={onOpen} onEdit={onEdit} />
    : <BlobBody sessionId={target.sessionId} file={target.file} view={view} onOpen={onOpen} />
}

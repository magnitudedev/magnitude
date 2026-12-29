import { useUiText } from "../../i18n/draft"
import { useEffect, useRef, useState } from "react"
import { DocxEditor, type DocxEditorRef } from "@betteroffice/docx-react"
import "@betteroffice/docx-react/styles.css"
import { EditorToolbar, XlsxEditor } from "@betteroffice/xlsx-react"
import { PptxEditor, type PptxAsyncEditorApi } from "@betteroffice/pptx-react"
import type { PptxFontFace } from "@betteroffice/pptx"
import { configureDefaultFonts } from "@betteroffice/docx/layout"
import { useResolvedAppearance } from "../../stores/appearance-store"

configureDefaultFonts({ load: () => import("@betteroffice/fonts") })

export type OfficeKind = "word" | "excel" | "powerpoint"

const Note = ({ children }: { children: string }) => <p className="panel-note">{children}</p>

type FontSet = "standard" | "with-cjk"

const isCjk = (script: string | undefined) => script?.startsWith("cjk-") === true

/**
 * The bundled faces a presentation lays out with, read once each and kept for the rest. The Chinese, Japanese
 * and Korean faces are most of the bytes, so they are read only for a deck whose text needs them. Faces that
 * stand in for an Office font are also offered under that font's name, so a deck set in Calibri or Arial lays
 * out with the metric-compatible face.
 */
const presentationFonts = new Map<FontSet, Promise<ReadonlyArray<PptxFontFace>>>()
const loadPresentationFonts = (set: FontSet) => {
  const cached = presentationFonts.get(set)
  if (cached) return cached
  const loading = import("@betteroffice/fonts").then(async ({ BUNDLED_FONTS, loadBundledFontBytes }) => {
    const faces = await Promise.all(BUNDLED_FONTS.filter((face) => set === "with-cjk" || !isCjk(face.script)).map(async (face) => {
      const bytes = new Uint8Array(await loadBundledFontBytes(face))
      const style = { bold: face.weight === 700, italic: face.style === "italic", bytes }
      return [{ family: face.family, ...style }, ...(face.metricCompatWith ? [{ family: face.metricCompatWith, ...style }] : [])]
    }))
    return faces.flat()
  })
  presentationFonts.set(set, loading)
  loading.catch(() => presentationFonts.delete(set))
  return loading
}

const CJK_TEXT = /[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff]/

/** A presentation, opened with the standard faces and opened again with the CJK faces once its text turns out to need them. */
function Presentation({ data, name, onFailed }: { data: Uint8Array; name: string; onFailed: (error: unknown) => void }) {
  const trUi = useUiText()
  const [set, setSet] = useState<FontSet>("standard")
  const [fonts, setFonts] = useState<ReadonlyArray<PptxFontFace>>()
  useEffect(() => {
    let live = true
    loadPresentationFonts(set).then((loaded) => live && setFonts(loaded), (error: unknown) => live && onFailed(error))
    return () => { live = false }
  }, [set])
  if (!fonts) return <Note>{trUi("Loading…")}</Note>
  const checkScripts = (api: PptxAsyncEditorApi) => {
    if (set === "standard") api.exportMarkdown().then((exported) => { if (exported.ok && CJK_TEXT.test(exported.content.markdown)) setSet("with-cjk") }, () => {})
  }
  return <PptxEditor key={set} file={data} fileName={name} fonts={fonts} readOnly showToolbar={false} downloadOnSave={false} loadingIndicator={<Note>{trUi("Loading…")}</Note>} onReady={checkScripts} onError={onFailed} className="panel-office" />
}

/** A page's width at 100%, letter size at 96 pixels an inch, and the room kept around it. */
const PAGE_WIDTH = 816
const PAGE_MARGIN = 48

/** The zoom that fits a page across the panel: never past 100%, and never so small it can't be read. */
const fittingZoom = (width: number) => Math.min(1, Math.max(0.3, (width - PAGE_MARGIN) / PAGE_WIDTH))

/** Changes show as marks beside the text rather than cards, which would take the panel's width from the page. */
const TRACKED_CHANGES = { display: "dots" } as const

/** A Word document whose pages are zoomed to fit the panel's width, and again whenever the panel is resized. */
function WordDocument({ data, name, onFailed }: { data: Uint8Array; name: string; onFailed: (error: unknown) => void }) {
  const appearance = useResolvedAppearance()
  const host = useRef<HTMLDivElement>(null)
  const editor = useRef<DocxEditorRef>(null)
  const [zoom, setZoom] = useState<number>()
  const applied = useRef<number | undefined>(undefined)
  useEffect(() => {
    const element = host.current
    if (!element) return
    const observer = new ResizeObserver(([entry]) => {
      const next = fittingZoom(entry!.contentRect.width)
      if (applied.current === undefined) setZoom(next)
      else if (Math.abs(applied.current - next) > 0.01) editor.current?.commands.execute("zoom", { scale: next }).catch(() => {})
      applied.current = next
    })
    observer.observe(element)
    return () => observer.disconnect()
  }, [])
  return (
    <div ref={host} className="panel-office">
      {zoom !== undefined && (
        <DocxEditor ref={editor} documentBuffer={data} documentName={name} mode="viewing" readOnly initialZoom={zoom} showToolbar={false} showFileOpen={false} showHelpMenu={false} showOutlineButton={false} trackedChanges={TRACKED_CHANGES} commentsSidebarOpen={false} downloadOnSave={false} colorMode={appearance} onError={(error, info) => { if (!info?.recoverable) onFailed(error) }} />
      )}
    </div>
  )
}

/** A Word document, spreadsheet or presentation, shown read-only with its engine in a worker of its own. */
export default function OfficeViewer({ kind, data, name }: { kind: OfficeKind; data: Uint8Array; name: string }) {
  const trUi = useUiText()
  const [failed, setFailed] = useState(false)
  useEffect(() => setFailed(false), [data])
  const onFailed = (error: unknown) => {
    console.error(`The ${kind} viewer could not open ${name}`, error)
    setFailed(true)
  }
  if (failed) return <Note>{trUi(kind === "word" ? "This document could not be opened." : kind === "excel" ? "This workbook could not be opened." : "This presentation could not be opened.")}</Note>
  switch (kind) {
    case "word":
      return <WordDocument data={data} name={name} onFailed={onFailed} />
    case "excel":
      return <XlsxEditor file={data} fileName={name} readOnly toolbar={<EditorToolbar.FormulaBar />} downloadOnSave={false} loadingIndicator={<Note>{trUi("Loading…")}</Note>} onError={onFailed} className="panel-office" />
    case "powerpoint":
      return <Presentation data={data} name={name} onFailed={onFailed} />
  }
}

/// <reference path="./pdf-worker.d.ts" />
import { createHash } from "node:crypto"
import { Effect, Option } from "effect"
import { excelEngine, powerPointEngine, wordEngine } from "./office-engines"

/** A document read as text: what it is, for the header the model sees, and its text. */
export interface DocumentText {
  readonly kind: string
  readonly text: string
}

const extensionOf = (path: string) => {
  const name = path.slice(path.lastIndexOf("/") + 1).toLowerCase()
  const dot = name.lastIndexOf(".")
  return dot > 0 ? name.slice(dot + 1) : ""
}

interface PdfWidget {
  readonly subtype?: string
  readonly fieldType?: string
  readonly fieldName?: string
  readonly fieldValue?: unknown
  readonly alternativeText?: string
  readonly checkBox?: boolean
  readonly radioButton?: boolean
  readonly buttonValue?: unknown
  readonly pushButton?: boolean
}

/**
 * The filled-in values of a PDF page's form fields, which live in the fields rather than the page's text: a
 * line per field with its label (the field's tooltip, else its name) and value.
 */
const formFields = (annotations: ReadonlyArray<PdfWidget>): ReadonlyArray<string> => annotations.flatMap((field) => {
  if (field.subtype !== "Widget" || field.pushButton) return []
  const label = (field.alternativeText || field.fieldName || "").trim()
  const value = field.fieldValue
  if (field.checkBox) return [`- ${label}: ${value !== undefined && value !== "Off" && value !== "" ? "checked" : "not checked"}`]
  if (field.radioButton) return value !== undefined && value === field.buttonValue ? [`- ${label}: ${String(value)} (chosen)`] : []
  const shown = Array.isArray(value) ? value.join(", ") : value === undefined || value === null ? "" : String(value)
  return field.fieldType === "Tx" || field.fieldType === "Ch" ? [`- ${label}: ${shown === "" ? "(empty)" : shown}`] : []
})

const pdfText = (bytes: Uint8Array) => Effect.tryPromise(async () => {
  const pdfjs = await import("pdfjs-dist/legacy/build/pdf.mjs")
  // The worker runs on this thread; registering it statically keeps it inside a compiled executable.
  const worker = await import("pdfjs-dist/legacy/build/pdf.worker.mjs")
  Object.assign(globalThis, { pdfjsWorker: worker })
  const task = pdfjs.getDocument({ data: new Uint8Array(bytes), useSystemFonts: false, verbosity: 0 })
  const document = await task.promise
  try {
    const pages: Array<string> = []
    let blank = 0
    for (let number = 1; number <= document.numPages; number++) {
      const page = await document.getPage(number)
      const content = await page.getTextContent()
      const text = content.items.map((item) => "str" in item ? `${item.str}${item.hasEOL ? "\n" : ""}` : "").join("").trim()
      const fields = formFields(await page.getAnnotations())
      if (text === "" && fields.length === 0) blank += 1
      const body = [text === "" ? "(This page has no text: it is an image, such as a scan.)" : text, ...(fields.length > 0 ? [`Form fields:\n${fields.join("\n")}`] : [])]
      pages.push(`--- Page ${number} of ${document.numPages} ---\n${body.join("\n\n")}`)
    }
    const note = blank === document.numPages
      ? "This PDF has no text layer: its pages are only images, such as scans, so their words can't be read as text.\n\n"
      : ""
    return { kind: "PDF", text: `${note}${pages.join("\n\n")}` }
  } finally {
    await task.destroy()
  }
})

const STORY_LABELS: Readonly<Record<string, string>> = { header: "Header", footer: "Footer", footnote: "Footnotes", endnote: "Endnotes", comment: "Comment" }

/**
 * The export's markdown without the markers that point back into the file, which mean nothing to the model;
 * each part of a Word document other than its body (headers, footers, notes, comments) gets a heading line, and a
 * comment's heading says who wrote it and when, from `comments` by story.
 */
const withoutExportMarkers = (markdown: string, comments: ReadonlyMap<string, string> = new Map()) => markdown
  .replace(/<!-- (?:docx|pptx|xlsx)-export:\d+ -->/g, "")
  .replace(/<!-- docx-story: (\S+) (\w+) -->/g, (_, story: string, kind: string) =>
    kind === "comment" && comments.has(story) ? `--- ${comments.get(story)} ---` : STORY_LABELS[kind] === undefined ? "" : `--- ${STORY_LABELS[kind]} ---`)
  .split("\n").filter((line, index, lines) => line.trim() !== "" || (index > 0 && lines[index - 1]!.trim() !== "")).join("\n")
  .replace(/\n{3,}/g, "\n\n").trim()

/** A comment's heading: its author and date, and whether it is a reply or resolved. */
const commentHeading = (comment: { readonly author: string | null; readonly date: string | null; readonly parentId: string | null; readonly resolved: boolean }) =>
  [
    comment.parentId === null ? "Comment" : "Reply",
    comment.author ? ` by ${comment.author}` : "",
    comment.date ? ` on ${comment.date.slice(0, 10)}` : "",
    comment.resolved ? " (resolved)" : "",
  ].join("")

const wordText = (bytes: Uint8Array) => Effect.tryPromise(async () => {
  const { exportDocxMarkdown, exportDocxStructured } = await wordEngine()
  const content = await exportDocxMarkdown(bytes, { revisionView: "markup", stories: ["body", "headers", "footers", "footnotes", "endnotes", "comments"] })
  const comments = content.markdown.includes(" comment -->")
    ? new Map((await exportDocxStructured(bytes, { revisionView: "markup", stories: ["comments"] })).stories.flatMap((story) => story.comment ? [[story.story, commentHeading(story.comment)] as const] : []))
    : new Map<string, string>()
  return { kind: "Word document", text: withoutExportMarkers(content.markdown, comments) }
})

const slidesText = (bytes: Uint8Array) => Effect.tryPromise(async () => {
  const { exportPptxMarkdown } = await powerPointEngine()
  const content = await exportPptxMarkdown(bytes, { includeHiddenSlides: true, includeNotes: true, includeComments: true })
  return { kind: "presentation", text: withoutExportMarkers(content.markdown) }
})

/** The most cells read from one sheet; a larger sheet shows its first rows and says how many it has. */
const MAX_SHEET_CELLS = 2_000_000

/** The most cells the engine returns from one read, so a sheet is read in bands of rows under it. */
const READ_CELLS = 100_000

const columnName = (index: number): string => index < 26 ? String.fromCharCode(65 + index) : `${columnName(Math.floor(index / 26) - 1)}${String.fromCharCode(65 + (index % 26))}`

const tableCell = (text: string) => text.replace(/\\/g, "\\\\").replace(/\|/g, "\\|").replace(/\r?\n/g, " ")

/** The rows and columns of an A1 range such as `B2:F40`, zero-based. */
const rangeBounds = (range: string) => {
  const corner = (cell: string) => {
    const match = /^([A-Z]+)(\d+)$/.exec(cell)!
    const column = [...match[1]!].reduce((total, letter) => total * 26 + letter.charCodeAt(0) - 64, 0) - 1
    return { row: Number(match[2]) - 1, column }
  }
  const [from, to = from] = range.split(":") as [string, string?]
  return { start: corner(from), end: corner(to) }
}

/**
 * A workbook as text, sheet by sheet: a table of each sheet's used range with row numbers and column
 * letters, then every formula with its result. Opening the workbook calculates its formulas, so a value
 * the file never stored still shows.
 */
/** Sheets wider than this are written one row per line with each value labelled, since a wide table can't be read across. */
const WIDE_COLUMNS = 16

/** A first row that names the columns: text in at least half its cells and no numbers. */
const headerRow = (row: ReadonlyArray<{ readonly displayText: string }>) => {
  const filled = row.filter((cell) => cell.displayText.trim() !== "")
  return filled.length >= row.length / 2 && filled.every((cell) => Number.isNaN(Number(cell.displayText.replace(/[,$£€%]/g, ""))))
}

const sheetsText = (bytes: Uint8Array) => Effect.tryPromise(async () => {
  const { openWorkbook } = await excelEngine()
  const workbook = openWorkbook(bytes)
  try {
    const catalog = workbook.readCells({ ranges: [] })
    if (!catalog.ok) throw new Error("the workbook could not be read")
    const sections = catalog.sheets.map((sheet, index) => {
      const hidden = sheet.visibility !== undefined && sheet.visibility !== "visible" ? " (hidden)" : ""
      const heading = `--- Sheet: ${sheet.name}${hidden} ---`
      const exported = workbook.exportStructured({ scope: [{ sheet: index }], includeHiddenSheets: true, maxCells: 1 })
      const used = exported.ok ? exported.content.sheets[0]?.usedRange : undefined
      if (used === undefined || used === null) return `${heading}\n(empty)`
      const bounds = rangeBounds(used)
      const columns = bounds.end.column - bounds.start.column + 1
      const rows = bounds.end.row - bounds.start.row + 1
      const shownRows = Math.max(1, Math.min(rows, Math.floor(MAX_SHEET_CELLS / columns)))
      const lastRow = bounds.start.row + shownRows
      const letters = Array.from({ length: columns }, (_, offset) => columnName(bounds.start.column + offset))
      const wide = columns > WIDE_COLUMNS
      const lines = wide
        ? [heading, `Cells ${used}`, "[A wide sheet: one row per line, each value with its column's letter and, when the first row names the columns, its name.]"]
        : [heading, `Cells ${used}`, `|  | ${letters.join(" | ")} |`, `| ---: | ${letters.map(() => "---").join(" | ")} |`]
      let names: ReadonlyArray<string> | undefined
      const formulas: Array<string> = []
      const band = Math.max(1, Math.floor(READ_CELLS / columns))
      for (let first = bounds.start.row; first < lastRow; first += band) {
        const last = Math.min(lastRow, first + band)
        const range = `${columnName(bounds.start.column)}${first + 1}:${columnName(bounds.end.column)}${last}`
        const read = workbook.readCells({ ranges: [{ sheetId: sheet.sheetId, range: { kind: "a1", a1: range } }] })
        if (!read.ok) {
          lines.push(`[Rows ${first + 1}-${last} could not be read.]`)
          continue
        }
        read.ranges[0]?.cells.forEach((row, offset) => {
          const number = first + offset + 1
          if (!wide) lines.push(`| ${number} | ${row.map((cell) => tableCell(cell.displayText)).join(" | ")} |`)
          else if (number === bounds.start.row + 1 && headerRow(row)) {
            names = row.map((cell) => cell.displayText.trim())
            lines.push(`Row ${number} (column names): ${row.map((cell, index) => `${letters[index]}=${cell.displayText.trim()}`).filter((pair) => !pair.endsWith("=")).join("; ")}`)
          } else {
            const values = row.flatMap((cell, index) => cell.displayText.trim() === "" ? [] : [`${names?.[index] ? `${names[index]} (${letters[index]})` : letters[index]} = ${cell.displayText.trim()}`])
            lines.push(`Row ${number}: ${values.length > 0 ? values.join("; ") : "(empty)"}`)
          }
          for (const cell of row) if (cell.formula !== null) formulas.push(`${cell.a1}: =${cell.formula} → ${cell.displayText === "" ? "(empty)" : cell.displayText}`)
        })
      }
      if (shownRows < rows) lines.push(`[Showing rows ${bounds.start.row + 1}-${lastRow} of ${bounds.start.row + 1}-${bounds.end.row + 1}.]`)
      if (formulas.length > 0) lines.push("", "Formulas:", ...formulas)
      return lines.join("\n")
    })
    return { kind: "spreadsheet", text: sections.join("\n\n") }
  } finally {
    workbook.dispose()
  }
})

const READERS: Record<string, (bytes: Uint8Array) => Effect.Effect<DocumentText, unknown>> = {
  pdf: pdfText,
  docx: wordText,
  docm: wordText,
  pptx: slidesText,
  pptm: slidesText,
  xlsx: sheetsText,
  xlsm: sheetsText,
}

/** Whether a file's name says it is a document whose text can be read: PDF, Word, PowerPoint or Excel. */
export const isDocument = (path: string) => extensionOf(path) in READERS

const OFFICE_FOLDERS = { "word/": "docx", "ppt/": "pptx", "xl/": "xlsx" } as const

/** The names of a ZIP archive's entries, from its central directory. */
const zipEntryNames = (bytes: Uint8Array): ReadonlyArray<string> => {
  const buffer = Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  const end = buffer.lastIndexOf("PK\x05\x06", undefined, "latin1")
  if (end === -1 || end + 22 > buffer.length) return []
  const names: Array<string> = []
  let at = buffer.readUInt32LE(end + 16)
  for (let left = buffer.readUInt16LE(end + 10); left > 0; left -= 1) {
    if (at + 46 > buffer.length || buffer.readUInt32LE(at) !== 0x02014b50) return []
    const nameLength = buffer.readUInt16LE(at + 28)
    names.push(buffer.toString("utf8", at + 46, at + 46 + nameLength))
    at += 46 + nameLength + buffer.readUInt16LE(at + 30) + buffer.readUInt16LE(at + 32)
  }
  return names
}

/** The reader for a document whose name has no document extension, such as a chat attachment saved under its ID. */
const formatOfContent = (bytes: Uint8Array): string | undefined => {
  const signature = Buffer.from(bytes.subarray(0, 5)).toString("latin1")
  if (signature === "%PDF-") return "pdf"
  if (!signature.startsWith("PK\x03\x04")) return undefined
  const names = zipEntryNames(bytes)
  if (!names.includes("[Content_Types].xml")) return undefined
  return Object.entries(OFFICE_FOLDERS).find(([folder]) => names.some((name) => name.startsWith(folder)))?.[1]
}

/**
 * The last few documents read, by their bytes: the agent reads a long document a page at a time, and
 * opening a large workbook again for every page would take seconds each time.
 */
const recent: Array<{ readonly key: string; readonly text: DocumentText }> = []
const RECENT_DOCUMENTS = 4

const contentKey = (format: string, bytes: Uint8Array) => `${format}:${bytes.length}:${createHash("sha1").update(bytes).digest("base64url")}`

/** The text of a document, or none when it is not one or cannot be parsed. */
export const documentText = (path: string, bytes: Uint8Array): Effect.Effect<Option.Option<DocumentText>> => {
  const format = isDocument(path) ? extensionOf(path) : formatOfContent(bytes)
  const reader = format === undefined ? undefined : READERS[format]
  if (format === undefined || reader === undefined) return Effect.succeedNone
  const key = contentKey(format, bytes)
  const cached = recent.find((entry) => entry.key === key)
  if (cached !== undefined) return Effect.succeedSome(cached.text)
  return reader(bytes).pipe(
    Effect.tap((text) => Effect.sync(() => {
      recent.unshift({ key, text })
      recent.splice(RECENT_DOCUMENTS)
    })),
    Effect.map(Option.some),
    Effect.catchAllCause((cause) => Effect.logWarning(`The text of ${path} could not be read`, cause).pipe(Effect.as(Option.none()))),
  )
}

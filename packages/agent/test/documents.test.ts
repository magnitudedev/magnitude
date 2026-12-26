import { readFileSync } from "node:fs"
import { mkdtemp, writeFile } from "node:fs/promises"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { BunContext } from "@effect/platform-bun"
import type { RawMessageUpload } from "@magnitudedev/acn-protocol/schemas/attachments"
import { ToolCallId } from "@magnitudedev/acn-protocol/schemas/identifier"
import { Effect, Either, Option } from "effect"
import { describe, expect, it } from "vitest"
import { materializeMessage } from "../src/attachments"
import { saveImage } from "../src/images"
import { documentText, isDocument } from "../src/tools/documents"
import { readTool } from "../src/tools/read"
import { machineShell } from "../src/tools/shell-select"

const FILES = join(import.meta.dirname, "fixtures/documents")

// PDF.js's polyfills read the stack of errors from code they evaluate, whose positions vitest's source maps
// reject with an error of their own; a stack it can't map is left unmapped instead.
const prepareStackTrace = Error.prepareStackTrace
Error.prepareStackTrace = (error, frames) => {
  try {
    return prepareStackTrace ? prepareStackTrace(error, frames) : String(error)
  } catch {
    return String(error)
  }
}

const read = async (name: string) => {
  const text = await Effect.runPromise(documentText(join(FILES, name), new Uint8Array(readFileSync(join(FILES, name)))))
  return Option.getOrThrow(text)
}

describe("document text", () => {
  it("reads only Word, Excel and PowerPoint files from 2007 on, and PDFs", () => {
    for (const name of ["a.docx", "a.docm", "a.xlsx", "a.xlsm", "a.pptx", "a.pptm", "a.pdf"]) expect(isDocument(name)).toBe(true)
    for (const name of ["a.doc", "a.xls", "a.ppt", "a.odt", "a.ods", "a.odp", "a.txt"]) expect(isDocument(name)).toBe(false)
  })

  it("reads a Word document's body, tables, tracked changes, headers, footers and comments, without export markers", async () => {
    const { kind, text } = await read("contract.docx")
    expect(kind).toBe("Word document")
    expect(text).toContain("Either party may end this agreement with **45 days** written notice.")
    expect(text).toMatch(/\| Design approval \| 15 April 2026 \| £7,360 \|/)
    expect(text).toContain('<del data-author="Priya Shah"')
    expect(text).toContain("including the photography licensed for this project")
    expect(text).toMatch(/--- Header ---\n\nHarbor Lane Studio — Confidential/)
    expect(text).toMatch(/--- Footer ---\n\nAgreement HL-2026-014/)
    expect(text).toMatch(/--- Comment by Tom Becker on \d{4}-\d{2}-\d{2} ---\n\nCheck whether VAT is included in this figure\./)
    expect(text).not.toMatch(/<!--/)
  })

  it("keeps right-to-left, Chinese, Japanese and emoji text intact", async () => {
    const { text } = await read("translations.docx")
    expect(text).toContain("レモンタルト")
    expect(text).toContain("柠檬挞配鲜奶油")
    expect(text).toContain("تارت الليمون")
    expect(text).toContain("🍋🥧")
  })

  it("reads a long Word document whole, so the agent can page to a fact deep inside it", async () => {
    const { text } = await read("handbook.docx")
    expect(text).toContain("Chapter 60:")
    expect(text).toContain("The fire assembly point is the car park behind the pharmacy")
  })

  it("lays out each sheet as a table with row numbers and column letters, including hidden sheets", async () => {
    const { kind, text } = await read("garden-budget.xlsx")
    expect(kind).toBe("spreadsheet")
    expect(text).toContain("--- Sheet: Summary ---\nCells A1:F9\n|  | A | B | C | D | E | F |")
    expect(text).toContain("| 5 | Tools | $650 | $702 | -$52 |")
    expect(text).toContain("--- Sheet: Volunteers (hidden) ---")
    expect(text).toContain("| 4 | Leila Haddad | 07700 900789 | 58 |")
  })

  it("calculates formulas the file never stored a result for, and lists each with its result", async () => {
    const { text } = await read("garden-budget.xlsx")
    expect(text).toContain("| 9 | Total | $4,330 | $3,172 | $1,158 |")
    expect(text).toContain("B9: =SUM(B4:B8) → $4,330")
    expect(text).toContain('F4: =IF(COUNTIF(D4:D8,"<0")>0,"Yes","No") → Yes')
  })

  it("reads all 100,000 rows of a large workbook in bands, and its later sheets", async () => {
    const { text } = await read("sales-log.xlsx")
    expect(text).toContain("Cells A1:G100001")
    expect(text).toMatch(/\n\| 100001 \| ORD-100000 \|/)
    expect(text).toContain("--- Sheet: Notes ---")
    expect(text).not.toContain("could not be read")
  }, 60_000)

  it("writes a wide sheet one row per line, each value labelled with its column's name and letter", async () => {
    const { text } = await read("sensors-wide.xlsx")
    expect(text).toContain("Row 1 (column names): A=Time; B=Sensor 1;")
    const row = text.split("\n").find((line) => line.startsWith("Row 15:"))!
    expect(row).toContain("Time (A) = 13:00")
    expect(row).toContain("Sensor 77 (BZ) = 25;")
    expect(row).toContain("Sensor 120 (DQ) = ")
  })

  it("reads slides with their titles, bullets, tables and notes, including hidden slides", async () => {
    const { kind, text } = await read("q3-review.pptx")
    expect(kind).toBe("presentation")
    expect(text).toContain("## Slide 2")
    expect(text).toContain("Opened the Bristol store in August")
    expect(text).toContain("beat its first-month target by 18%")
    expect(text).toMatch(/\| Bristol \| 142 \| 120 \|/)
    expect(text).toContain("Scenario B raises prices 3% from January")
    expect(text).not.toMatch(/<!--/)
  })

  it("reads all 200 slides of a long presentation", async () => {
    const { text } = await read("training-200.pptx")
    expect(text).toContain("## Slide 200")
    expect(text).toContain("Forklift certificates must be renewed every 24 months.")
  })

  it("reads a document again from memory when its bytes are unchanged", async () => {
    const started = performance.now()
    await read("sales-log.xlsx")
    expect(performance.now() - started).toBeLessThan(1000)
  }, 60_000)

  it("reads a PDF page by page, keeping a table's rows on their lines", async () => {
    const { kind, text } = await read("quarterly-report.pdf")
    expect(kind).toBe("PDF")
    expect(text).toContain("--- Page 3 of 4 ---\n3. Sales by region (GBP)")
    expect(text).toMatch(/Southwest 36,900 38,400 58,240 40,100 173,640/)
    expect(text).toContain("--- Page 4 of 4 ---\n4. Staffing and outlook\nHeadcount at year end was 214")
  })

  it("reads the values filled into a PDF form's fields, which aren't part of its page text", async () => {
    const { text } = await read("permit-form.pdf")
    expect(text).toContain("Form fields:\n- Full name: Daniel Okafor\n- Address: 22 Orchard Row, Elmstead\n- Vehicle registration: LK19 XRP")
    expect(text).toContain("- Existing permit number: EP-40917")
    expect(text).toContain("- Blue badge holder: checked")
    expect(text).toContain("- Second vehicle: not checked")
  })

  it("says a scanned PDF has no text instead of returning empty pages", async () => {
    const { text } = await read("scanned-invoice.pdf")
    expect(text).toMatch(/^This PDF has no text layer: its pages are only images/)
    expect(text).toContain("--- Page 1 of 1 ---\n(This page has no text: it is an image, such as a scan.)")
    expect(text).not.toContain("2,040")
  })

  it("reads nothing from an empty, damaged or mislabelled file", async () => {
    for (const name of ["empty.docx", "truncated.docx", "not-really.xlsx"]) {
      const text = await Effect.runPromise(documentText(name, new Uint8Array(readFileSync(join(FILES, name)))))
      expect(Option.isNone(text)).toBe(true)
    }
  })
})

describe("reading a chat attachment from where it was saved", () => {
  const PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="

  const readPath = (root: string, path: string) => Effect.runPromise(Effect.either(readTool.execute({ path }, {
    callId: ToolCallId.make("call"),
    workingDirectory: root,
    homeDirectory: root,
    sessionDirectory: root,
    limitBytes: 50 * 1024,
    shell: machineShell(),
    skills: [],
    saveImage: (image) => saveImage(root, image).pipe(Effect.provide(BunContext.layer)),
    reportOutput: () => Effect.void,
  })).pipe(Effect.provide(BunContext.layer)))

  const readAttached = async (upload: RawMessageUpload) => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-attached-"))
    const { createdBlobIds } = await Effect.runPromise(
      materializeMessage({ sessionDirectory: root, homeDirectory: root, text: "", uploads: [upload], mentions: [] })
        .pipe(Effect.provide(BunContext.layer)),
    )
    return Either.getOrThrow(await readPath(root, join(root, "blobs", createdBlobIds[0]!)))
  }

  it("reads documents as their text", async () => {
    for (const [name, text] of [
      ["quarterly-report.pdf", "Annual sales review"],
      ["contract.docx", "Either party may end this agreement"],
      ["q3-review.pptx", "Q3 Review"],
      ["garden-budget.xlsx", "--- Sheet: Summary ---"],
    ] as const) {
      const { content, details } = await readAttached({
        type: "raw_file", filename: name, mediaType: "application/octet-stream", data: readFileSync(join(FILES, name)).toString("base64"),
      })
      expect(Option.getOrThrow(details)).toMatchObject({ _tag: "file_read", kind: "document" })
      expect(content[0]).toMatchObject({ _tag: "text", text: expect.stringContaining(text) })
    }
  })

  it("shows an image", async () => {
    const { content } = await readAttached({ type: "raw_image_file", filename: "dot.png", mediaType: "image/png", data: PNG, width: 1, height: 1 })
    expect(content[0]).toMatchObject({ _tag: "file", file: { mediaType: "image/png" } })
  })

  it("still reads text that starts like an image as text, and refuses other archives", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-attached-"))
    await writeFile(join(root, "notes"), "GIF files are banned here")
    const notes = Either.getOrThrow(await readPath(root, join(root, "notes")))
    expect(notes.content[0]).toMatchObject({ text: "1: GIF files are banned here" })

    const zip = Buffer.from(readFileSync(join(FILES, "contract.docx")).toString("latin1").replaceAll("[Content_Types].xml", "[Content_Typos].xml"), "latin1")
    await writeFile(join(root, "archive"), zip)
    const archive = await readPath(root, join(root, "archive"))
    expect(Either.isLeft(archive) && archive.left.message).toBe(`${join(root, "archive")} is a binary file.`)
  })
})

import { mkdtemp, rm } from "node:fs/promises"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { Effect, Option, Stream } from "effect"
import { afterEach, beforeEach, describe, expect, it } from "vitest"
import {
  applyChatUpdate,
  chatAttachmentFile,
  type ChatMessage,
  generateAttachmentId,
  responseExceedsContext,
  type RawMessageUpload,
  type SessionId,
  type WatchedChat,
} from "@magnitudedev/acn-protocol"
import type { StoredChatAttachment } from "@magnitudedev/storage"
import { extractPdfText, imageInfo, materializeUploads, MAX_EXTRACTED_TEXT_CHARS } from "./attachments"
import { done, model, newChat, newId, payload, sqliteServiceFixture, started, text, visionModel } from "./chat.test-support"
import { buildRequest, droppedImageIds, droppedImages, MAX_REQUEST_IMAGE_BYTES } from "./request"
import { InferenceFailed } from "./inference"
import { ChatService } from "./service"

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

/** Minimal valid 1x1 red PNG. */
const PNG_1X1 = Buffer.from(
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8DwHwAFBQIAX8jx0gAAAABJRU5ErkJggg==",
  "base64",
)

/** Minimal valid 2x3 GIF89a header. */
const GIF_2X3 = Uint8Array.from([
  0x47, 0x49, 0x46, 0x38, 0x39, 0x61, // GIF89a
  0x02, 0x00, 0x03, 0x00,             // width=2, height=3
  0x00, 0x00, 0x00,
])

/** Builds a valid minimal PDF containing the given page text lines (empty string = blank/scanned page). */
const makeMinimalPdf = (pages: ReadonlyArray<string>): Uint8Array => {
  const objects: string[] = []
  const pageIds: number[] = []
  const fontId = 3 + pages.length * 2

  // 1: Catalog, 2: Pages (placeholders filled once we know page IDs)
  objects.push("")
  objects.push("")

  for (let i = 0; i < pages.length; i++) {
    const pageId = 3 + i * 2
    const contentId = pageId + 1
    pageIds.push(pageId)
    const body = pages[i]!
    const stream = body.length > 0
      ? `BT /F1 12 Tf 72 720 Td (${body.replace(/[()\\]/g, "\\$&")}) Tj ET`
      : ""
    objects.push(
      `<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 ${fontId} 0 R >> >> /Contents ${contentId} 0 R >>`,
    )
    objects.push(`<< /Length ${Buffer.byteLength(stream, "utf8")} >>\nstream\n${stream}\nendstream`)
  }

  objects[0] = `<< /Type /Catalog /Pages 2 0 R >>`
  objects[1] = `<< /Type /Pages /Kids [${pageIds.map((id) => `${id} 0 R`).join(" ")}] /Count ${pageIds.length} >>`
  objects.push(`<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>`)

  let out = "%PDF-1.4\n"
  const offsets: number[] = [0]
  for (let i = 0; i < objects.length; i++) {
    offsets.push(Buffer.byteLength(out, "utf8"))
    out += `${i + 1} 0 obj\n${objects[i]}\nendobj\n`
  }
  const xrefOffset = Buffer.byteLength(out, "utf8")
  out += `xref\n0 ${objects.length + 1}\n0000000000 65535 f \n`
  for (let i = 1; i <= objects.length; i++) {
    out += `${String(offsets[i]).padStart(10, "0")} 00000 n \n`
  }
  out += `trailer\n<< /Size ${objects.length + 1} /Root 1 0 R >>\nstartxref\n${xrefOffset}\n%%EOF\n`
  return Buffer.from(out, "utf8")
}

/** Minimal valid JPEG with APP0, fill bytes (0xFF 0xFF), standalone TEM (0xFF 0x01), and SOF0 320x240. */
const JPEG_320X240_WITH_FILL = Uint8Array.from([
  0xff, 0xd8,                                           // SOI
  0xff, 0xe0, 0x00, 0x04, 0x00, 0x00,                   // APP0 (length 4)
  0xff, 0xff, 0xff, 0x01,                               // Fill bytes + standalone TEM marker
  0xff, 0xff, 0xc0, 0x00, 0x0b,                         // Fill byte + SOF0 (length 11)
  0x08,                                                 // precision
  0x00, 0xf0,                                           // height = 240
  0x01, 0x40,                                           // width = 320
  0x01, 0x01, 0x11, 0x00,                               // component info
  0xff, 0xd9,                                           // EOI
])

/** Minimal valid VP8X WebP 640x480 header. */
const WEBP_VP8X_640X480 = Uint8Array.from([
  0x52, 0x49, 0x46, 0x46, 0x1a, 0x00, 0x00, 0x00,       // RIFF
  0x57, 0x45, 0x42, 0x50,                               // WEBP
  0x56, 0x50, 0x38, 0x58,                               // VP8X
  0x0a, 0x00, 0x00, 0x00,                               // chunk size
  0x00, 0x00, 0x00, 0x00,                               // flags
  0x7f, 0x02, 0x00,                                     // width - 1 = 639 -> 640
  0xdf, 0x01, 0x00,                                     // height - 1 = 479 -> 480
  0x00,
])

/** Minimal PNG header with extreme 1000x1 aspect ratio (exceeds engine's 200:1 ASPECT_LIMIT). */
const PNG_EXTREME_ASPECT = (() => {
  const bytes = Uint8Array.from(PNG_1X1)
  const view = new DataView(bytes.buffer)
  view.setUint32(16, 1000)
  view.setUint32(20, 1)
  return bytes
})()

/** Minimal PNG header with 0x0 dimensions (corrupt). */
const PNG_ZERO_DIM = (() => {
  const bytes = Uint8Array.from(PNG_1X1)
  const view = new DataView(bytes.buffer)
  view.setUint32(16, 0)
  view.setUint32(20, 0)
  return bytes
})()

/** Minimal valid PDF with a Standard /Encrypt dictionary (triggers pdfjs PasswordException). */
const makeEncryptedPdf = (): Uint8Array => {
  const objects = [
    `<< /Type /Catalog /Pages 2 0 R >>`,
    `<< /Type /Pages /Kids [3 0 R] /Count 1 >>`,
    `<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>`,
    `<< /Filter /Standard /V 1 /R 2 /O <0000000000000000000000000000000000000000000000000000000000000000> /U <0000000000000000000000000000000000000000000000000000000000000000> /P -4 >>`,
  ]
  let out = "%PDF-1.4\n"
  const offsets: number[] = [0]
  for (let i = 0; i < objects.length; i++) {
    offsets.push(Buffer.byteLength(out, "utf8"))
    out += `${i + 1} 0 obj\n${objects[i]}\nendobj\n`
  }
  const xrefOffset = Buffer.byteLength(out, "utf8")
  out += `xref\n0 ${objects.length + 1}\n0000000000 65535 f \n`
  for (let i = 1; i <= objects.length; i++) out += `${String(offsets[i]).padStart(10, "0")} 00000 n \n`
  out += `trailer\n<< /Size ${objects.length + 1} /Root 1 0 R /Encrypt 4 0 R /ID [<01> <01>] >>\nstartxref\n${xrefOffset}\n%%EOF\n`
  return Buffer.from(out, "utf8")
}

describe("imageInfo & PDF extraction", () => {
  it("sniffs PNG, JPEG (with fill bytes & standalone markers), WebP, and GIF headers, rejecting zero-dim and corrupt bytes", () => {
    expect(imageInfo(PNG_1X1)).toEqual(Option.some({ mediaType: "image/png", width: 1, height: 1 }))
    expect(imageInfo(GIF_2X3)).toEqual(Option.some({ mediaType: "image/gif", width: 2, height: 3 }))
    expect(imageInfo(JPEG_320X240_WITH_FILL)).toEqual(Option.some({ mediaType: "image/jpeg", width: 320, height: 240 }))
    expect(imageInfo(WEBP_VP8X_640X480)).toEqual(Option.some({ mediaType: "image/webp", width: 640, height: 480 }))
    expect(imageInfo(PNG_ZERO_DIM)).toEqual(Option.none())
    expect(imageInfo(Buffer.from("not an image"))).toEqual(Option.none())
  })

  it("extracts multi-page text from a PDF, flags blank/scanned PDFs, and handles encrypted/corrupt PDFs", async () => {
    const pdf = makeMinimalPdf(["Hello from page one", "Second page secret 42"])
    const extracted = await Effect.runPromise(extractPdfText(pdf, "report.pdf"))
    expect(extracted.pageCount).toBe(2)
    expect(extracted.allBlank).toBe(false)
    expect(extracted.text).toContain("--- Page 1 of 2 ---")
    expect(extracted.text).toContain("Hello from page one")
    expect(extracted.text).toContain("--- Page 2 of 2 ---")
    expect(extracted.text).toContain("Second page secret 42")

    const blank = await Effect.runPromise(extractPdfText(makeMinimalPdf([""]), "scan.pdf"))
    expect(blank.allBlank).toBe(true)

    const encryptedErr = await Effect.runPromise(Effect.flip(extractPdfText(makeEncryptedPdf(), "locked.pdf")))
    expect(encryptedErr.message).toContain("password-protected")

    const corruptErr = await Effect.runPromise(Effect.flip(extractPdfText(Buffer.from("%PDF-1.4\ntruncated"), "broken.pdf")))
    expect(corruptErr.message).toContain("could not be read as a PDF")
  })
})

describe("materializeUploads", () => {
  it("materializes PNG, UTF-8 text, and PDF uploads cleanly", async () => {
    const pdfBytes = makeMinimalPdf(["Quarterly revenue increased 24%"])
    const uploads: ReadonlyArray<RawMessageUpload> = [
      { type: "raw_image_file", filename: "chart.png", mediaType: "image/png", width: 1, height: 1, data: PNG_1X1.toString("base64") },
      { type: "raw_text_file", filename: "notes.ts", data: Buffer.from("export const x = 42\n").toString("base64") },
      { type: "raw_file", filename: "q4.pdf", mediaType: "application/pdf", data: Buffer.from(pdfBytes).toString("base64") },
    ]
    const result = await Effect.runPromise(materializeUploads(uploads))
    expect(result.attachments).toHaveLength(3)
    expect(result.stored).toHaveLength(3)
    expect(result.attachments[0]?._tag).toBe("image")
    expect(result.attachments[1]).toMatchObject({ _tag: "text_file", name: "notes.ts", truncated: false })
    expect(result.attachments[2]).toMatchObject({ _tag: "file", name: "q4.pdf", mediaType: "application/pdf", pageCount: Option.some(1), truncated: false })
    expect(Option.getOrUndefined(result.stored[2]!.text)).toContain("Quarterly revenue increased 24%")
  })

  it("rejects scanned PDFs, binary text files, corrupt images, and unsupported file types", async () => {
    const scannedFailure = await Effect.runPromise(Effect.flip(materializeUploads([
      { type: "raw_file", filename: "scan.pdf", mediaType: "application/pdf", data: Buffer.from(makeMinimalPdf([""])).toString("base64") },
    ])))
    expect(scannedFailure.message).toContain("scanned PDF")

    const binaryTextFailure = await Effect.runPromise(Effect.flip(materializeUploads([
      { type: "raw_text_file", filename: "fake.txt", data: Buffer.from([0x00, 0x01, 0x02]).toString("base64") },
    ])))
    expect(binaryTextFailure.message).toContain("UTF-8")

    const unsupportedFailure = await Effect.runPromise(Effect.flip(materializeUploads([
      { type: "raw_file", filename: "archive.zip", mediaType: "application/zip", data: Buffer.from("PK").toString("base64") },
    ])))
    expect(unsupportedFailure.message).toContain("not a supported file type")

    const corruptImageFailure = await Effect.runPromise(Effect.flip(materializeUploads([
      { type: "raw_image_file", filename: "broken.png", mediaType: "image/png", width: 1, height: 1, data: Buffer.from("nope").toString("base64") },
    ])))
    expect(corruptImageFailure.message).toContain("could not be decoded")

    const gifFailure = await Effect.runPromise(Effect.flip(materializeUploads([
      { type: "raw_image_file", filename: "anim.gif", mediaType: "image/gif", width: 2, height: 3, data: Buffer.from(GIF_2X3).toString("base64") },
    ])))
    expect(gifFailure.message).toContain("GIF")

    const aspectFailure = await Effect.runPromise(Effect.flip(materializeUploads([
      { type: "raw_image_file", filename: "banner.png", mediaType: "image/png", width: 1000, height: 1, data: Buffer.from(PNG_EXTREME_ASPECT).toString("base64") },
    ])))
    expect(aspectFailure.message).toContain("unsupported dimensions")
  })

  it("caps extracted PDF text at MAX_EXTRACTED_TEXT_CHARS and marks truncated", async () => {
    // 60 pages x 60 lines x 64 chars = ~230,000 visible chars inside MediaBox (> 200k cap)
    const objects: string[] = ["", ""]
    const pageIds: number[] = []
    const pageCount = 60
    const fontId = 3 + pageCount * 2
    const line = "A".repeat(64)
    const lines = Array.from({ length: 60 }, (_, idx) => `${idx === 0 ? "" : "0 -11 Td "}(${line}) Tj`).join(" ")
    const stream = `BT /F1 10 Tf 36 760 Td ${lines} ET`
    for (let i = 0; i < pageCount; i++) {
      const pageId = 3 + i * 2
      pageIds.push(pageId)
      objects.push(`<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 ${fontId} 0 R >> >> /Contents ${pageId + 1} 0 R >>`)
      objects.push(`<< /Length ${Buffer.byteLength(stream, "utf8")} >>\nstream\n${stream}\nendstream`)
    }
    objects[0] = `<< /Type /Catalog /Pages 2 0 R >>`
    objects[1] = `<< /Type /Pages /Kids [${pageIds.map((id) => `${id} 0 R`).join(" ")}] /Count ${pageCount} >>`
    objects.push(`<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>`)
    let out = "%PDF-1.4\n"
    const offsets: number[] = [0]
    for (let i = 0; i < objects.length; i++) {
      offsets.push(Buffer.byteLength(out, "utf8"))
      out += `${i + 1} 0 obj\n${objects[i]}\nendobj\n`
    }
    const xrefOffset = Buffer.byteLength(out, "utf8")
    out += `xref\n0 ${objects.length + 1}\n0000000000 65535 f \n`
    for (let i = 1; i <= objects.length; i++) out += `${String(offsets[i]).padStart(10, "0")} 00000 n \n`
    out += `trailer\n<< /Size ${objects.length + 1} /Root 1 0 R >>\nstartxref\n${xrefOffset}\n%%EOF\n`
    const bigPdf = Buffer.from(out, "utf8")

    const result = await Effect.runPromise(materializeUploads([
      { type: "raw_file", filename: "book.pdf", mediaType: "application/pdf", data: bigPdf.toString("base64") },
    ]))
    const att = result.attachments[0]
    expect(att?._tag).toBe("file")
    if (att?._tag === "file") {
      expect(att.pageCount).toEqual(Option.some(pageCount))
      expect(att.truncated).toBe(true)
    }
    expect(Option.getOrUndefined(result.stored[0]!.text)?.length).toBe(MAX_EXTRACTED_TEXT_CHARS)
  })
})

describe("buildRequest with attachments", () => {
  it("sends image_url for vision models and text fallback for text-only models", async () => {
    const imgId = Effect.runSync(generateAttachmentId)
    const pdfId = Effect.runSync(generateAttachmentId)
    const history: ReadonlyArray<ChatMessage> = [
      {
        _tag: "user",
        id: newId(),
        text: "Summarize both",
        time: started(newId(), 0).time,
        attachments: [
          { _tag: "image", image: { id: imgId, name: "pic.png", mediaType: "image/png", bytes: PNG_1X1.byteLength, width: 1, height: 1 } },
          { _tag: "file", id: pdfId, name: "doc.pdf", mediaType: "application/pdf", bytes: 120, pageCount: Option.some(2), truncated: false },
        ],
      },
    ]
    const stored = new Map<typeof imgId, StoredChatAttachment>([
      [imgId, { id: imgId, mediaType: "image/png", bytes: Option.some(PNG_1X1), text: Option.none() }],
      [pdfId, { id: pdfId, mediaType: "application/pdf", bytes: Option.none(), text: Option.some("PDF body text") }],
    ])
    const visionReq = await Effect.runPromise(buildRequest(history, started(newId(), 1), { vision: true, attachments: stored }))
    const userMsg = visionReq.messages[1]!
    expect(userMsg.role).toBe("user")
    expect(Array.isArray(userMsg.content)).toBe(true)
    const parts = userMsg.content as ReadonlyArray<{ readonly type: string; readonly text?: string; readonly image_url?: { readonly url: string } }>
    expect(parts.some((p) => p.type === "image_url" && p.image_url?.url.startsWith("data:image/png;base64,"))).toBe(true)
    expect(parts.some((p) => p.type === "text" && p.text?.includes("[Attached PDF: doc.pdf, 2 pages]\nPDF body text"))).toBe(true)
    expect(parts.at(-1)).toEqual({ type: "text", text: "Summarize both" })

    const textOnlyReq = await Effect.runPromise(buildRequest(history, started(newId(), 1), { vision: false, attachments: stored }))
    const fallbackParts = textOnlyReq.messages[1]!.content as ReadonlyArray<{ readonly type: string; readonly text?: string }>
    expect(fallbackParts.some((p) => p.type === "image_url")).toBe(false)
    expect(fallbackParts.some((p) => p.type === "text" && p.text?.includes("[This model cannot view images.]"))).toBe(true)
  })

  it("drops oldest images in batches of 8 once over 16 images and respects the request byte budget", () => {
    expect(droppedImages(16)).toBe(0)
    expect(droppedImages(17)).toBe(8)
    expect(droppedImages(24)).toBe(8)
    expect(droppedImages(25)).toBe(16)

    // 4 x 7 MiB = 28 MiB > 20 MiB MAX_REQUEST_IMAGE_BYTES -> drops oldest 2 images, keeping newest 2 (14 MiB)
    const bigImages = Array.from({ length: 4 }, (_, i) => ({
      id: Effect.runSync(generateAttachmentId),
      name: `photo-${i}.jpg`,
      mediaType: "image/jpeg" as const,
      bytes: 7 * 1024 * 1024,
      width: 1000,
      height: 1000,
    }))
    expect(7 * 1024 * 1024 * 4).toBeGreaterThan(MAX_REQUEST_IMAGE_BYTES)
    const dropped = droppedImageIds(bigImages)
    expect(dropped.has(bigImages[0]!.id)).toBe(true)
    expect(dropped.has(bigImages[1]!.id)).toBe(true)
    expect(dropped.has(bigImages[2]!.id)).toBe(false)
    expect(dropped.has(bigImages[3]!.id)).toBe(false)
  })
})

describe("ChatService end-to-end attachments (SQLite)", () => {
  let root: string
  beforeEach(async () => {
    root = await mkdtemp(join(tmpdir(), "magnitude-chat-attach-"))
  })
  afterEach(async () => {
    await rm(root, { recursive: true, force: true })
  })

  it("reuses the failed turn's image, PDF, and text file in a new chat", async () => {
    let requests = 0
    const f = await Effect.runPromise(sqliteServiceFixture(() => requests++ === 0
      ? Stream.fail(new InferenceFailed({ error: { _tag: "inference", code: "context_length_exceeded", message: "Context exceeded", param: Option.none() } }))
      : Stream.make(text("Recovered"), done()), root))
    const sourceId = newChat()
    const targetId = newChat()
    const imageData = PNG_1X1.toString("base64")

    await f.run(Effect.gen(function* () {
      const chats = yield* ChatService
      const completed = (chatId: SessionId) => chats.watch(chatId).pipe(
        Stream.scan(Option.none<WatchedChat>(), (previous, update) => Option.some(applyChatUpdate(previous, update))),
        Stream.filterMap((state) => Option.flatMap(state, (chat) => {
          if (chat._tag !== "open") return Option.none()
          const response = chat.messages.at(-1)
          return response?._tag === "assistant" && Option.isSome(response.end)
            ? Option.some({ messages: chat.messages, response }) : Option.none()
        })),
        Stream.runHead,
        Effect.map(Option.getOrThrow),
        Effect.timeout("3 seconds"),
      )

      yield* chats.start({
        ...payload(sourceId, "", [
          { type: "raw_image_file", filename: "photo.png", mediaType: "image/png", width: 1, height: 1, data: imageData },
          { type: "raw_file", filename: "report.pdf", mediaType: "application/pdf", data: Buffer.from(makeMinimalPdf(["PDF content 582"])).toString("base64") },
          { type: "raw_text_file", filename: "notes.txt", data: Buffer.from("Text content 582").toString("base64") },
        ]),
        model: visionModel.id,
      })
      const source = yield* completed(sourceId)
      expect(responseExceedsContext(source.response)).toBe(true)
      const message = source.messages[0]
      if (message?._tag !== "user") throw new Error("Expected the failed turn's user message")
      const originals = message.attachments.map(chatAttachmentFile)
      const uploads = originals.map((file) => ({ type: "saved_attachment" as const, chatId: sourceId, messageId: message.id, attachmentId: file.id }))
      const recovered = { ...payload(targetId, ""), model: visionModel.id, uploads }

      expect(yield* Effect.flip(chats.start({ ...recovered, model }))).toMatchObject({ _tag: "InvalidChatRequest", reason: "vision_unsupported" })
      expect(yield* Effect.flip(chats.start({ ...recovered, uploads: [{ ...uploads[0]!, messageId: newId() }] }))).toMatchObject({ _tag: "ChatAttachmentRejected" })
      yield* chats.start(recovered)
      const target = yield* completed(targetId)
      const newMessage = target.messages[0]
      if (newMessage?._tag !== "user") throw new Error("Expected the recovered user message")
      const copies = newMessage.attachments.map(chatAttachmentFile)
      expect(copies.map(({ name }) => name)).toEqual(["photo.png", "report.pdf", "notes.txt"])
      expect(copies.every((copy) => originals.every((original) => original.id !== copy.id))).toBe(true)
      const parts = f.requests[1]?.messages[1]?.content
      expect(parts).toEqual(expect.arrayContaining([
        { type: "image_url", image_url: { url: `data:image/png;base64,${imageData}` } },
        expect.objectContaining({ type: "text", text: expect.stringContaining("PDF content 582") }),
        expect.objectContaining({ type: "text", text: expect.stringContaining("Text content 582") }),
      ]))

      yield* chats.remove(sourceId)
      const [photo, pdf, notes] = yield* Effect.forEach(copies, ({ id }) => chats.readAttachment(targetId, id))
      expect(photo?.data).toEqual(Option.some(imageData))
      expect(Option.getOrUndefined(pdf!.text)).toContain("PDF content 582")
      expect(notes?.text).toEqual(Option.some("Text content 582"))
    }))
  })

  it("stores images and PDFs, hides extracted text from transcript, serves ReadChatAttachment, and cleans up on RemoveChat", async () => {
    const f = await Effect.runPromise(
      sqliteServiceFixture(() => Stream.make(text("Looks great!"), done()), root),
    )
    const chatId = newChat()
    const pdfBytes = makeMinimalPdf(["Hidden PDF content 98765"])

    await f.run(Effect.gen(function* () {
      const chats = yield* ChatService
      // Rejects image upload on non-vision model
      const rejected = yield* Effect.flip(chats.start({
        ...payload(chatId, "", [
          { type: "raw_image_file", filename: "photo.png", mediaType: "image/png", width: 1, height: 1, data: PNG_1X1.toString("base64") },
        ]),
        model,
      }))
      expect(rejected._tag).toBe("InvalidChatRequest")

      // Starts chat with image-only message on vision model (auto-titles from filename)
      yield* chats.start({
        ...payload(chatId, "", [
          { type: "raw_image_file", filename: "sunset.png", mediaType: "image/png", width: 1, height: 1, data: PNG_1X1.toString("base64") },
        ]),
        model: visionModel.id,
      })

      // Wait for first turn to finish via watch snapshot/updates
      const page = yield* chats.list(0, 10)
      expect(page.chats[0]?.title).toBe("sunset.png")

      // Wait until generation completes so we can send turn 2
      yield* Effect.sleep("50 millis")

      // Turn 2: attach PDF + short user question on text-only model (mid-chat switch!)
      yield* chats.send({
        ...payload(chatId, "What number is in the PDF?", [
          { type: "raw_file", filename: "secret.pdf", mediaType: "application/pdf", data: Buffer.from(pdfBytes).toString("base64") },
        ]),
        model,
      })
      yield* Effect.sleep("50 millis")

      // Inspect WatchChat snapshot: extracted PDF text is NOT in message.text
      const snap = yield* Stream.runHead(chats.watch(chatId))
      expect(Option.isSome(snap) && snap.value._tag === "snapshot").toBe(true)
      if (Option.isSome(snap) && snap.value._tag === "snapshot") {
        const userMessages = snap.value.messages.filter((m) => m._tag === "user")
        expect(userMessages).toHaveLength(2)
        expect(userMessages[0]!.text).toBe("")
        expect(userMessages[0]!.attachments[0]?._tag).toBe("image")
        expect(userMessages[1]!.text).toBe("What number is in the PDF?")
        expect(userMessages[1]!.text).not.toContain("Hidden PDF content")
        const pdfAtt = userMessages[1]!.attachments[0]!
        expect(pdfAtt._tag).toBe("file")

        // ReadChatAttachment returns bytes for image and extracted text for PDF
        const imgAtt = userMessages[0]!.attachments[0]!
        if (imgAtt._tag === "image") {
          const imgContent = yield* chats.readAttachment(chatId, imgAtt.image.id)
          expect(imgContent.mediaType).toBe("image/png")
          expect(Option.getOrUndefined(imgContent.data)).toBe(PNG_1X1.toString("base64"))
        }
        if (pdfAtt._tag === "file") {
          const pdfContent = yield* chats.readAttachment(chatId, pdfAtt.id)
          expect(pdfContent.mediaType).toBe("application/pdf")
          expect(Option.getOrUndefined(pdfContent.text)).toContain("Hidden PDF content 98765")
        }
      }

      // Check actual inference requests: turn 1 sent image_url, turn 2 fell back on image and inlined PDF text
      expect(f.requests).toHaveLength(2)
      const turn1Parts = f.requests[0]!.messages[1]!.content as ReadonlyArray<{ readonly type: string }>
      expect(turn1Parts.some((p) => p.type === "image_url")).toBe(true)
      const turn2User1 = f.requests[1]!.messages[1]!.content as ReadonlyArray<{ readonly type: string; readonly text?: string }>
      expect(turn2User1.some((p) => p.type === "image_url")).toBe(false)
      expect(turn2User1.some((p) => p.text?.includes("cannot view images"))).toBe(true)
      const turn2User2 = f.requests[1]!.messages[3]!.content as ReadonlyArray<{ readonly type: string; readonly text?: string }>
      expect(turn2User2.some((p) => p.text?.includes("Hidden PDF content 98765"))).toBe(true)

      // Removing chat deletes attachments too
      yield* chats.remove(chatId)
      const missingId = yield* generateAttachmentId
      const afterRemove = yield* Effect.flip(chats.readAttachment(chatId, missingId))
      expect(afterRemove._tag).toBe("ChatNotFound")
    }))
  })
})

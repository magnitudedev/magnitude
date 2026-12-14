/// <reference path="./pdf-worker.d.ts" />
import { isUtf8 } from "node:buffer"
import { Effect, Option } from "effect"
import {
  type ChatAttachment,
  chatAttachmentFile,
  ChatAttachmentRejected,
  type ChatStorageFailed,
  generateAttachmentId,
  imageMediaTypeFromFilename,
  type ImageMediaType,
  MAX_FILE_UPLOAD_BYTES,
  MAX_IMAGE_FILE_UPLOAD_BYTES,
  MAX_MESSAGE_UPLOAD_BYTES,
  MAX_MESSAGE_UPLOAD_COUNT,
  MAX_TEXT_FILE_UPLOAD_BYTES,
  type RawMessageUpload,
  type SavedImage,
} from "@magnitudedev/acn-protocol"
import type { StoredChatAttachment } from "@magnitudedev/storage"

/** Maximum extracted characters inlined from a single text file or PDF. */
export const MAX_EXTRACTED_TEXT_CHARS = 200_000

/** Matches `inference/engine/artifacts/src/preprocessing.rs` (`MAX_IMAGE_DIMENSION`, `ASPECT_LIMIT`). */
const MAX_IMAGE_DIMENSION = 32_768
const MAX_IMAGE_ASPECT_RATIO = 200

const reject = (detail: string) => new ChatAttachmentRejected({ detail })

const clipboardFilename = (mediaType: ImageMediaType) => {
  switch (mediaType) {
    case "image/jpeg": return "pasted-image.jpg"
    case "image/webp": return "pasted-image.webp"
    case "image/gif": return "pasted-image.gif"
    default: return "pasted-image.png"
  }
}

const uploadName = (upload: RawMessageUpload) =>
  upload.type === "raw_image_clipboard" ? clipboardFilename(upload.mediaType) : upload.filename

const base64DecodedBytes = (data: string) => {
  const padding = data.endsWith("==") ? 2 : data.endsWith("=") ? 1 : 0
  return Math.max(0, Math.floor((data.length * 3) / 4) - padding)
}

const isPdfUpload = (filename: string, mediaType: string) =>
  mediaType.toLowerCase() === "application/pdf" || filename.toLowerCase().endsWith(".pdf")

const validImageInfo = (mediaType: ImageMediaType, width: number, height: number) =>
  width > 0 && height > 0 ? Option.some({ mediaType, width, height }) : Option.none()

/** An image's type and dimensions from its first bytes: PNG, JPEG, GIF or WebP. */
export const imageInfo = (
  bytes: Uint8Array,
): Option.Option<{ readonly mediaType: ImageMediaType; readonly width: number; readonly height: number }> => {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  if (bytes.length > 24 && bytes[0] === 0x89 && bytes[1] === 0x50 && bytes[2] === 0x4e && bytes[3] === 0x47) {
    return validImageInfo("image/png", view.getUint32(16), view.getUint32(20))
  }
  if (bytes.length > 10 && bytes[0] === 0x47 && bytes[1] === 0x49 && bytes[2] === 0x46) {
    return validImageInfo("image/gif", view.getUint16(6, true), view.getUint16(8, true))
  }
  if (
    bytes.length > 30 &&
    bytes[0] === 0x52 && bytes[1] === 0x49 && bytes[2] === 0x46 && bytes[3] === 0x46 &&
    bytes[8] === 0x57 && bytes[9] === 0x45 && bytes[10] === 0x42 && bytes[11] === 0x50
  ) {
    const chunk = String.fromCharCode(bytes[12]!, bytes[13]!, bytes[14]!, bytes[15]!)
    if (chunk === "VP8X") {
      return validImageInfo(
        "image/webp",
        1 + (bytes[24]! | (bytes[25]! << 8) | (bytes[26]! << 16)),
        1 + (bytes[27]! | (bytes[28]! << 8) | (bytes[29]! << 16)),
      )
    }
    if (chunk === "VP8 ") {
      return validImageInfo("image/webp", view.getUint16(26, true) & 0x3fff, view.getUint16(28, true) & 0x3fff)
    }
    if (chunk === "VP8L") {
      const b = bytes
      return validImageInfo(
        "image/webp",
        1 + (((b[22]! & 0x3f) << 8) | b[21]!),
        1 + (((b[24]! & 0x0f) << 10) | (b[23]! << 2) | ((b[22]! & 0xc0) >> 6)),
      )
    }
  }
  if (bytes.length > 4 && bytes[0] === 0xff && bytes[1] === 0xd8) {
    let offset = 2
    while (offset < bytes.length) {
      if (bytes[offset] !== 0xff) return Option.none()
      while (offset < bytes.length && bytes[offset] === 0xff) offset += 1
      if (offset >= bytes.length) return Option.none()
      const marker = bytes[offset]!
      offset += 1
      // Standalone markers without a length payload (stuffed 0x00, TEM, RST0..RST7, SOI, EOI).
      if (marker === 0x00 || marker === 0x01 || (marker >= 0xd0 && marker <= 0xd9)) {
        if (marker === 0xd9) return Option.none()
        continue
      }
      if (offset + 2 > bytes.length) return Option.none()
      const length = view.getUint16(offset)
      if (length < 2 || offset + length > bytes.length) return Option.none()
      if (marker >= 0xc0 && marker <= 0xcf && marker !== 0xc4 && marker !== 0xc8 && marker !== 0xcc) {
        if (offset + 7 > bytes.length) return Option.none()
        return validImageInfo("image/jpeg", view.getUint16(offset + 5), view.getUint16(offset + 3))
      }
      offset += length
    }
  }
  return Option.none()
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
 * The filled-in values of a PDF page's form fields, which live in the fields rather than the page's text:
 * a line per field with its label (the field's tooltip, else its name) and value.
 */
const formFields = (annotations: ReadonlyArray<PdfWidget>): ReadonlyArray<string> =>
  annotations.flatMap((field) => {
    if (field.subtype !== "Widget" || field.pushButton) return []
    const label = (field.alternativeText || field.fieldName || "").trim()
    const value = field.fieldValue
    if (field.checkBox) {
      return [`- ${label}: ${value !== undefined && value !== "Off" && value !== "" ? "checked" : "not checked"}`]
    }
    if (field.radioButton) {
      return value !== undefined && value === field.buttonValue ? [`- ${label}: ${String(value)} (chosen)`] : []
    }
    const shown = Array.isArray(value) ? value.join(", ") : value === undefined || value === null ? "" : String(value)
    return field.fieldType === "Tx" || field.fieldType === "Ch"
      ? [`- ${label}: ${shown === "" ? "(empty)" : shown}`]
      : []
  })

export interface ExtractedPdf {
  readonly text: string
  readonly pageCount: number
  readonly allBlank: boolean
}

/** Extracts per-page text and filled-in form fields from a PDF using pdfjs-dist on the main thread. */
export const extractPdfText = (bytes: Uint8Array, name: string): Effect.Effect<ExtractedPdf, ChatAttachmentRejected> =>
  Effect.tryPromise({
    try: async () => {
      const pdfjs = await import("pdfjs-dist/legacy/build/pdf.mjs")
      // Register the worker statically so Bun bundles it inside compiled executables.
      const worker = await import("pdfjs-dist/legacy/build/pdf.worker.mjs")
      Object.assign(globalThis, { pdfjsWorker: worker })
      const task = pdfjs.getDocument({ data: new Uint8Array(bytes), useSystemFonts: false, verbosity: 0 })
      const document = await task.promise
      try {
        const pages: Array<string> = []
        let blank = 0
        let totalChars = 0
        for (let number = 1; number <= document.numPages; number++) {
          const page = await document.getPage(number)
          const content = await page.getTextContent()
          const text = content.items
            .map((item) => ("str" in item ? `${item.str}${item.hasEOL ? "\n" : ""}` : ""))
            .join("")
            .trim()
          const fields = formFields((await page.getAnnotations()) as ReadonlyArray<PdfWidget>)
          if (text === "" && fields.length === 0) blank += 1
          const body = [
            text === "" ? "(This page has no text: it is an image, such as a scan.)" : text,
            ...(fields.length > 0 ? [`Form fields:\n${fields.join("\n")}`] : []),
          ]
          const section = `--- Page ${number} of ${document.numPages} ---\n${body.join("\n\n")}`
          pages.push(section)
          totalChars += (pages.length > 1 ? 2 : 0) + section.length
          // Stop parsing remaining pages once we already have non-blank text past the extraction cap.
          if (totalChars > MAX_EXTRACTED_TEXT_CHARS && blank < number) break
        }
        return {
          text: pages.join("\n\n"),
          pageCount: document.numPages,
          allBlank: document.numPages === 0 || blank === document.numPages,
        }
      } finally {
        await task.destroy()
      }
    },
    catch: (error) => {
      const errName =
        typeof error === "object" && error !== null && "name" in error ? String(error.name) : ""
      const detail = errName === "PasswordException"
        ? `${name} is password-protected and cannot be read.`
        : `${name} could not be read as a PDF.`
      const reason = error instanceof Error ? error.message : String(error)
      return { detail, reason }
    },
  }).pipe(
    Effect.catchAll(({ detail, reason }) =>
      Effect.logWarning(`PDF extraction failed for ${name}: ${reason}`).pipe(
        Effect.zipRight(Effect.fail(reject(detail))),
      ),
    ),
  )

const decodeBase64 = (data: string, name: string): Effect.Effect<Uint8Array, ChatAttachmentRejected> =>
  Effect.try({
    try: () => new Uint8Array(Buffer.from(data, "base64")),
    catch: () => reject(`${name} is not valid base64 data.`),
  })

const capExtractedText = (raw: string): { readonly text: string; readonly truncated: boolean } => {
  const clean = raw.toWellFormed()
  if (clean.length <= MAX_EXTRACTED_TEXT_CHARS) return { text: clean, truncated: false }
  return { text: clean.slice(0, MAX_EXTRACTED_TEXT_CHARS).toWellFormed(), truncated: true }
}

export interface MaterializedUploads {
  readonly attachments: ReadonlyArray<ChatAttachment>
  readonly stored: ReadonlyArray<StoredChatAttachment>
}

export type ResolvedChatUpload = RawMessageUpload | {
  readonly type: "saved_attachment"
  readonly attachment: ChatAttachment
  readonly load: Effect.Effect<Option.Option<StoredChatAttachment>, ChatStorageFailed>
}

export const hasImageUpload = (uploads: ReadonlyArray<ResolvedChatUpload>): boolean =>
  uploads.some((upload) => upload.type === "saved_attachment"
    ? upload.attachment._tag === "image"
    : upload.type === "raw_image_clipboard" || upload.type === "raw_image_file")

/**
 * Validates and materializes uploaded images, text/code files, and PDFs into lightweight event metadata
 * plus out-of-band storage payloads (`bytes` for images, `extracted_text` for text/PDFs).
 */
export const materializeUploads = (
  uploads: ReadonlyArray<ResolvedChatUpload>,
) =>
  Effect.gen(function* () {
    if (uploads.length === 0) return { attachments: [], stored: [] }
    if (uploads.length > MAX_MESSAGE_UPLOAD_COUNT) {
      return yield* reject(`A message can carry up to ${MAX_MESSAGE_UPLOAD_COUNT} files.`)
    }
    const estimatedTotal = uploads.reduce((sum, upload) => sum + (upload.type === "saved_attachment"
      ? chatAttachmentFile(upload.attachment).bytes
      : base64DecodedBytes(upload.data)), 0)
    if (estimatedTotal > MAX_MESSAGE_UPLOAD_BYTES) {
      return yield* reject("The attachments are larger than 25 MB together.")
    }

    const attachments: Array<ChatAttachment> = []
    const stored: Array<StoredChatAttachment> = []
    let actualTotal = 0

    for (const upload of uploads) {
      if (upload.type === "saved_attachment") {
        const attachment = upload.attachment
        const file = chatAttachmentFile(attachment)
        actualTotal += file.bytes
        if (actualTotal > MAX_MESSAGE_UPLOAD_BYTES) return yield* reject("The attachments are larger than 25 MB together.")
        const source = yield* upload.load
        if (Option.isNone(source)) return yield* reject(`${file.name} is no longer available in its original chat.`)
        const id = yield* generateAttachmentId
        attachments.push(attachment._tag === "image"
          ? { ...attachment, image: { ...attachment.image, id } }
          : { ...attachment, id })
        stored.push({ ...source.value, id })
        continue
      }
      const name = uploadName(upload)
      const bytes = yield* decodeBase64(upload.data, name)
      actualTotal += bytes.byteLength
      if (actualTotal > MAX_MESSAGE_UPLOAD_BYTES) {
        return yield* reject("The attachments are larger than 25 MB together.")
      }

      switch (upload.type) {
        case "raw_image_clipboard":
        case "raw_image_file": {
          if (bytes.byteLength > MAX_IMAGE_FILE_UPLOAD_BYTES) {
            return yield* reject(`${name} is larger than 8 MB, so it cannot be shown to the model.`)
          }
          const info = yield* Option.match(imageInfo(bytes), {
            onNone: () =>
              Option.match(Option.fromNullable(imageMediaTypeFromFilename(name)), {
                onNone: () => Effect.fail(reject(`${name} is not an image the model can view.`)),
                onSome: () => Effect.fail(reject(`${name} could not be decoded as an image.`)),
              }),
            onSome: Effect.succeed,
          })
          // `magnitude-inference` decodes PNG, JPEG, and WebP only (`image` crate features).
          if (info.mediaType === "image/gif") {
            return yield* reject(`${name} is a GIF, which local models cannot view. Attach PNG, JPEG, or WebP images.`)
          }
          if (
            info.width > MAX_IMAGE_DIMENSION ||
            info.height > MAX_IMAGE_DIMENSION ||
            Math.max(info.width, info.height) / Math.min(info.width, info.height) > MAX_IMAGE_ASPECT_RATIO
          ) {
            return yield* reject(`${name} has unsupported dimensions (${info.width}×${info.height}).`)
          }
          const id = yield* generateAttachmentId
          const image: SavedImage = {
            id,
            name,
            mediaType: info.mediaType,
            bytes: bytes.byteLength,
            width: info.width,
            height: info.height,
          }
          attachments.push({ _tag: "image", image })
          stored.push({ id, mediaType: info.mediaType, bytes: Option.some(bytes), text: Option.none() })
          break
        }

        case "raw_text_file": {
          if (bytes.byteLength > MAX_TEXT_FILE_UPLOAD_BYTES) {
            return yield* reject(`${name} is larger than 500 KB.`)
          }
          if (bytes.includes(0) || !isUtf8(bytes)) {
            return yield* reject(`${name} is not a UTF-8 text file and cannot be attached.`)
          }
          const decoded = new TextDecoder().decode(bytes)
          const capped = capExtractedText(decoded)
          const id = yield* generateAttachmentId
          attachments.push({ _tag: "text_file", id, name, bytes: bytes.byteLength, truncated: capped.truncated })
          stored.push({ id, mediaType: "text/plain", bytes: Option.none(), text: Option.some(capped.text) })
          break
        }

        case "raw_file": {
          if (!isPdfUpload(name, upload.mediaType)) {
            return yield* reject(
              `${name} is not a supported file type. Attach PNG, JPEG, or WebP images, PDFs, or plain text/code files.`,
            )
          }
          if (bytes.byteLength > MAX_FILE_UPLOAD_BYTES) {
            return yield* reject(`${name} is larger than 25 MB.`)
          }
          const pdf = yield* extractPdfText(bytes, name)
          if (pdf.allBlank) {
            return yield* reject(`${name} has no readable text layer (it appears to be a scanned PDF).`)
          }
          const capped = capExtractedText(pdf.text)
          const id = yield* generateAttachmentId
          attachments.push({
            _tag: "file",
            id,
            name,
            mediaType: "application/pdf",
            bytes: bytes.byteLength,
            pageCount: Option.some(pdf.pageCount),
            truncated: capped.truncated,
          })
          stored.push({ id, mediaType: "application/pdf", bytes: Option.none(), text: Option.some(capped.text) })
          break
        }
      }
    }

    return { attachments, stored }
  })

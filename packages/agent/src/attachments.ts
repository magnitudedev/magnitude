import { isUtf8 } from "node:buffer"
import { FileSystem } from "@effect/platform/FileSystem"
import { Path } from "@effect/platform/Path"
import { Data, Effect, Option } from "effect"
import type { Attachment } from "@magnitudedev/acn-protocol/schemas/agent-event"
import {
  imageMediaTypeFromFilename,
  MAX_MESSAGE_UPLOAD_BYTES,
  MAX_TEXT_FILE_UPLOAD_BYTES,
  type RawMentionOccurrence,
  type RawMessageUpload,
} from "@magnitudedev/acn-protocol/schemas/attachments"
import { generateAttachmentId } from "@magnitudedev/acn-protocol/schemas/identifier"
import { saveImage } from "./images"
import { cutText } from "./tools/output"
import { skillInstructions } from "./tools/skill"
import { resolvePath } from "./tools/paths"

// Uploads and mentions become a message's attachments when it is sent (cowork 4): bytes saved in
// the session's `attachments/` folder, text inlined, and a mention's content captured at send time,
// so history never changes when the file does later.

export class AttachmentRejected extends Data.TaggedError("AttachmentRejected")<{ readonly detail: string }> {}

const MENTION_LIMIT_BYTES = 50 * 1024
const LISTING_LIMIT = 200
const MENTION_READ_LIMIT_BYTES = 16 * 1024 * 1024

const decode = (data: string, name: string) => Effect.try({
  try: () => new Uint8Array(Buffer.from(data, "base64")),
  catch: () => new AttachmentRejected({ detail: `${name} is not valid base64 data.` }),
})

const uploadName = (upload: RawMessageUpload) => upload.type === "raw_image_clipboard" ? "pasted-image.png" : upload.filename

export const materializeUploads = (sessionDirectory: string, uploads: ReadonlyArray<RawMessageUpload>) => Effect.gen(function* () {
  const fs = yield* FileSystem
  const path = yield* Path
  const saved = (name: string, mediaType: string, bytes: Uint8Array) => Effect.gen(function* () {
    const id = yield* generateAttachmentId
    const directory = path.join(sessionDirectory, "attachments")
    yield* fs.makeDirectory(directory, { recursive: true })
    yield* fs.writeFile(path.join(directory, id + path.extname(name)), bytes)
    return { _tag: "file", id, name, mediaType, bytes: bytes.byteLength } satisfies Attachment as Attachment
  })
  const total = uploads.reduce((sum, upload) => sum + Math.ceil((upload.data.length * 3) / 4), 0)
  if (total > MAX_MESSAGE_UPLOAD_BYTES) return yield* new AttachmentRejected({ detail: "The attachments are larger than 25 MB together." })
  return yield* Effect.forEach(uploads, (upload) => Effect.gen(function* () {
    const name = uploadName(upload)
    const bytes = yield* decode(upload.data, name)
    switch (upload.type) {
      case "raw_image_clipboard":
      case "raw_image_file": {
        const image = yield* saveImage(sessionDirectory, { name, bytes }).pipe(Effect.mapError((error) => new AttachmentRejected({ detail: error.message })))
        return { _tag: "image", image } satisfies Attachment as Attachment
      }
      case "raw_text_file": {
        if (bytes.byteLength > MAX_TEXT_FILE_UPLOAD_BYTES) return yield* new AttachmentRejected({ detail: `${name} is larger than 500 KB.` })
        // Text in another encoding (a Latin-1 or UTF-16 export) is saved as a file the model reads with its tools.
        if (bytes.includes(0) || !isUtf8(bytes)) return yield* saved(name, "text/plain", bytes)
        const id = yield* generateAttachmentId
        return { _tag: "text_file", id, name, bytes: bytes.byteLength, content: new TextDecoder().decode(bytes) } satisfies Attachment as Attachment
      }
      case "raw_file":
        return yield* saved(name, upload.mediaType, bytes)
    }
  }).pipe(Effect.catchTag("SystemError", "BadArgument", (error) => Effect.fail(new AttachmentRejected({ detail: `${uploadName(upload)} could not be saved: ${error.message}` })))))
})

export const materializeMentions = (sessionDirectory: string, homeDirectory: string, mentions: ReadonlyArray<RawMentionOccurrence>) => Effect.gen(function* () {
  const fs = yield* FileSystem
  const seen = new Set<string>()
  const attachments: Attachment[] = []
  for (const occurrence of mentions) {
    const mention = occurrence.attachment
    const target = yield* resolvePath(mention.path, homeDirectory)
    const key = `${target}:${mention.type === "mention_file_range" ? `${mention.startLine}-${mention.endLine}` : ""}`
    if (seen.has(key)) continue
    seen.add(key)
    // A picked skill goes with the message as its instructions, read now so the message keeps what it said.
    if (mention.type === "mention_skill") {
      const text = yield* fs.readFileString((yield* Path).join(target, "SKILL.md")).pipe(Effect.option)
      attachments.push(Option.match(text, {
        onNone: (): Attachment => ({ _tag: "mentioned_other", path: target }),
        onSome: (content): Attachment => ({ _tag: "skill", name: mention.name, path: target, content: cutText(skillInstructions(content), MENTION_LIMIT_BYTES, "head").text }),
      }))
      continue
    }
    const info = yield* fs.stat(target).pipe(Effect.option)
    if (Option.isNone(info)) {
      attachments.push({ _tag: "mentioned_other", path: target })
      continue
    }
    if (info.value.type === "Directory") {
      const names = yield* fs.readDirectory(target).pipe(Effect.orElseSucceed((): ReadonlyArray<string> => []))
      const sorted = names.slice().sort((a, b) => a.localeCompare(b))
      const listing = [...sorted.slice(0, LISTING_LIMIT), ...(sorted.length > LISTING_LIMIT ? [`[${sorted.length - LISTING_LIMIT} more entries]`] : [])].join("\n")
      attachments.push({ _tag: "mentioned_directory", path: target, listing })
      continue
    }
    // A pipe or device never finishes reading, and a large file (a video, a disk image) is no text to include;
    // either is named for the model to look at with its tools.
    if (info.value.type !== "File" || Number(info.value.size) > MENTION_READ_LIMIT_BYTES) {
      attachments.push({ _tag: "mentioned_other", path: target })
      continue
    }
    const bytes = yield* fs.readFile(target).pipe(Effect.option)
    if (Option.isNone(bytes)) {
      attachments.push({ _tag: "mentioned_other", path: target })
      continue
    }
    if (imageMediaTypeFromFilename(target) !== null) {
      const saved = yield* saveImage(sessionDirectory, { name: target.split(/[\\/]/).pop() ?? target, bytes: bytes.value }).pipe(Effect.option)
      attachments.push(Option.match(saved, {
        onNone: (): Attachment => ({ _tag: "mentioned_other", path: target }),
        onSome: (image): Attachment => ({ _tag: "mentioned_image", path: target, image }),
      }))
      continue
    }
    if (bytes.value.subarray(0, 8192).includes(0) || !isUtf8(bytes.value)) {
      attachments.push({ _tag: "mentioned_other", path: target })
      continue
    }
    const lines = new TextDecoder().decode(bytes.value).replace(/\r?\n$/, "").split(/\r?\n/)
    const range = mention.type === "mention_file_range" ? Option.some({ start: mention.startLine, end: mention.endLine }) : Option.none()
    const selected = Option.match(range, {
      onNone: () => lines,
      onSome: ({ start, end }) => lines.slice(Math.max(0, start - 1), end),
    })
    const first = Option.match(range, { onNone: () => 1, onSome: ({ start }) => start })
    const cut = cutText(selected.map((line, index) => `${first + index}: ${line}`).join("\n"), MENTION_LIMIT_BYTES, "head")
    attachments.push({ _tag: "mentioned_file", path: target, range, content: cut.text, cut: cut.cut })
  }
  return attachments
})

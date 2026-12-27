import { isUtf8 } from "node:buffer"
import { FileSystem } from "@effect/platform/FileSystem"
import { Path } from "@effect/platform/Path"
import { Data, Effect, Exit, Option } from "effect"
import type { ContentBlock, StoredFile, UserPart } from "@magnitudedev/acn-protocol/schemas/agent-event"
import {
  imageMediaTypeFromFilename,
  MAX_MESSAGE_UPLOAD_BYTES,
  MAX_TEXT_FILE_UPLOAD_BYTES,
  type RawMentionOccurrence,
  type RawMessageUpload,
} from "@magnitudedev/acn-protocol/schemas/attachments"
import type { BlobId } from "@magnitudedev/acn-protocol/schemas/identifier"
import { removeBlobs, writeBlobAtomically } from "./blobs"
import { imageDimensions, isViewableImageMediaType, saveImage, viewableImageInfo } from "./images"
import { cutText } from "./tools/output"
import { resolvePath } from "./tools/paths"
import { loadSkillSnapshot } from "./tools/skill"

// Materializes user message text, inline/trailing mentions, and uploads into ordered `UserPart[]`:
// - All uploaded files (images, text files, binary documents) are stored atomically in `blobs/<id>`.
// - Inline mentions split text cleanly into ordered parts with zero stored offsets or duplication.
// - Repeated mentions in the same message are deduplicated by resolved `path` + `range`.
// - Tracks `createdBlobIds` so the caller can roll back newly written blobs if committing fails.

export class AttachmentRejected extends Data.TaggedError("AttachmentRejected")<{ readonly detail: string }> {}

const MENTION_LIMIT_BYTES = 50 * 1024
const LISTING_LIMIT = 200
const MENTION_READ_LIMIT_BYTES = 16 * 1024 * 1024

const decodeBase64 = (data: string, name: string) => Effect.try({
  try: () => new Uint8Array(Buffer.from(data, "base64")),
  catch: () => new AttachmentRejected({ detail: `${name} is not valid base64 data.` }),
})

const uploadName = (upload: RawMessageUpload) =>
  upload.type === "raw_image_clipboard" ? "pasted-image.png" : upload.filename

export interface MaterializedMessage {
  readonly parts: ReadonlyArray<UserPart>
  readonly createdBlobIds: ReadonlyArray<BlobId>
}

const materializeSingleMention = (
  sessionDirectory: string,
  workingDirectory: string,
  homeDirectory: string,
  mention: RawMentionOccurrence["attachment"],
  seen: Set<string>,
  createdBlobIds: BlobId[],
): Effect.Effect<UserPart, never, FileSystem | Path> =>
  Effect.gen(function* () {
    const fs = yield* FileSystem
    const target = yield* resolvePath(mention.path, workingDirectory, homeDirectory)

    if (mention.type === "mention_skill") {
      const key = `skill:${target}`
      if (seen.has(key)) {
        return { _tag: "skill", name: mention.name, path: target, snapshot: Option.none() } satisfies UserPart
      }
      seen.add(key)
      const snapshot = yield* loadSkillSnapshot(target, MENTION_LIMIT_BYTES).pipe(Effect.option)
      return { _tag: "skill", name: mention.name, path: target, snapshot } satisfies UserPart
    }

    const range = mention.type === "mention_file_range"
      ? Option.some({ start: mention.startLine, end: mention.endLine })
      : Option.none()
    const key = `${target}:${Option.match(range, { onNone: () => "", onSome: (r) => `${r.start}-${r.end}` })}`
    const alreadySeen = seen.has(key)
    seen.add(key)

    if (mention.type === "mention_directory") {
      if (alreadySeen) {
        return { _tag: "directory_mention", path: target, snapshot: Option.none() } satisfies UserPart
      }
      const info = yield* fs.stat(target).pipe(Effect.option)
      if (Option.isNone(info) || info.value.type !== "Directory") {
        return { _tag: "directory_mention", path: target, snapshot: Option.none() } satisfies UserPart
      }
      const names = yield* fs.readDirectory(target).pipe(Effect.orElseSucceed((): ReadonlyArray<string> => []))
      const sorted = names.slice().sort((a, b) => a.localeCompare(b))
      return {
        _tag: "directory_mention",
        path: target,
        snapshot: Option.some({
          entries: sorted.slice(0, LISTING_LIMIT),
          truncated: sorted.length > LISTING_LIMIT ? Option.some(true) : Option.none(),
        }),
      } satisfies UserPart
    }

    if (alreadySeen) {
      return { _tag: "file_mention", path: target, range, snapshot: Option.none() } satisfies UserPart
    }

    const info = yield* fs.stat(target).pipe(Effect.option)
    if (Option.isNone(info)) {
      return { _tag: "file_mention", path: target, range, snapshot: Option.none() } satisfies UserPart
    }
    if (info.value.type === "Directory") {
      const names = yield* fs.readDirectory(target).pipe(Effect.orElseSucceed((): ReadonlyArray<string> => []))
      const sorted = names.slice().sort((a, b) => a.localeCompare(b))
      return {
        _tag: "directory_mention",
        path: target,
        snapshot: Option.some({
          entries: sorted.slice(0, LISTING_LIMIT),
          truncated: sorted.length > LISTING_LIMIT ? Option.some(true) : Option.none(),
        }),
      } satisfies UserPart
    }
    // A pipe, device, or very large file is referenced without an inline snapshot so the model can inspect it via tools.
    if (info.value.type !== "File" || Number(info.value.size) > MENTION_READ_LIMIT_BYTES) {
      return { _tag: "file_mention", path: target, range, snapshot: Option.none() } satisfies UserPart
    }
    const bytes = yield* fs.readFile(target).pipe(Effect.option)
    if (Option.isNone(bytes)) {
      return { _tag: "file_mention", path: target, range, snapshot: Option.none() } satisfies UserPart
    }
    if (imageMediaTypeFromFilename(target) !== null) {
      const saved = yield* saveImage(sessionDirectory, {
        name: target.split(/[\\/]/).pop() ?? target,
        bytes: bytes.value,
      }).pipe(Effect.option)
      if (Option.isNone(saved)) {
        return { _tag: "file_mention", path: target, range, snapshot: Option.none() } satisfies UserPart
      }
      createdBlobIds.push(saved.value.id)
      const content: ReadonlyArray<ContentBlock> = [{ _tag: "file", file: saved.value }]
      return { _tag: "file_mention", path: target, range, snapshot: Option.some({ content }) } satisfies UserPart
    }
    if (bytes.value.subarray(0, 8192).includes(0) || !isUtf8(bytes.value)) {
      return { _tag: "file_mention", path: target, range, snapshot: Option.none() } satisfies UserPart
    }
    const lines = new TextDecoder().decode(bytes.value).replace(/\r?\n$/, "").split(/\r?\n/)
    const selected = Option.match(range, {
      onNone: () => lines,
      onSome: ({ start, end }) => lines.slice(Math.max(0, start - 1), end),
    })
    const first = Option.match(range, { onNone: () => 1, onSome: ({ start }) => start })
    const cut = cutText(selected.map((line, index) => `${first + index}: ${line}`).join("\n"), MENTION_LIMIT_BYTES, "head")
    const content: ReadonlyArray<ContentBlock> = [{
      _tag: "text",
      text: cut.text,
      saved: Option.none(),
      truncated: cut.cut ? Option.some(true) : Option.none(),
    }]
    return { _tag: "file_mention", path: target, range, snapshot: Option.some({ content }) } satisfies UserPart
  })

export const materializeMessage = (input: {
  readonly sessionDirectory: string
  readonly workingDirectory?: string
  readonly homeDirectory: string
  readonly text: string
  readonly uploads: ReadonlyArray<RawMessageUpload>
  readonly mentions: ReadonlyArray<RawMentionOccurrence>
  readonly reusedFiles?: ReadonlyArray<StoredFile>
}): Effect.Effect<MaterializedMessage, AttachmentRejected, FileSystem | Path> =>
  Effect.gen(function* () {
    const workingDirectory = input.workingDirectory ?? input.homeDirectory
    const createdBlobIds: BlobId[] = []
    const work = Effect.gen(function* () {
      const total = input.uploads.reduce((sum, upload) => sum + Math.ceil((upload.data.length * 3) / 4), 0)
      if (total > MAX_MESSAGE_UPLOAD_BYTES) {
        return yield* new AttachmentRejected({ detail: "The attachments are larger than 25 MB together." })
      }

      const parts: UserPart[] = []
      const seenMentions = new Set<string>()

      // 1. Interleave typed text with valid non-overlapping inline mentions in exact document order.
      const inline = input.mentions
        .filter((m): m is RawMentionOccurrence & { readonly placement: { readonly _tag: "inline"; readonly start: number; readonly end: number } } =>
          m.placement._tag === "inline" && m.placement.start >= 0 && m.placement.end >= m.placement.start && m.placement.end <= input.text.length)
        .slice()
        .sort((a, b) => a.placement.start - b.placement.start)
      const trailing = input.mentions.filter((m) => m.placement._tag === "trailing")

      let cursor = 0
      for (const occurrence of inline) {
        const { start, end } = occurrence.placement
        if (start < cursor) continue
        const before = input.text.slice(cursor, start)
        if (before.length > 0) parts.push({ _tag: "text", text: before })
        const mentionPart = yield* materializeSingleMention(
          input.sessionDirectory,
          workingDirectory,
          input.homeDirectory,
          occurrence.attachment,
          seenMentions,
          createdBlobIds,
        )
        parts.push(mentionPart)
        cursor = end
      }
      const rest = input.text.slice(cursor)
      if (rest.length > 0) parts.push({ _tag: "text", text: rest })

      // 2. Append trailing mentions.
      for (const occurrence of trailing) {
        const mentionPart = yield* materializeSingleMention(
          input.sessionDirectory,
          workingDirectory,
          input.homeDirectory,
          occurrence.attachment,
          seenMentions,
          createdBlobIds,
        )
        parts.push(mentionPart)
      }

      // 3. Re-attach previously saved blobs (e.g. from a restored withdrawn draft).
      for (const file of input.reusedFiles ?? []) {
        parts.push({ _tag: "file", file })
      }

      // 4. Materialize new uploads atomically into `blobs/<id>`.
      for (const upload of input.uploads) {
        const name = uploadName(upload)
        const bytes = yield* decodeBase64(upload.data, name)
        const saved = yield* Effect.gen(function* () {
          switch (upload.type) {
            case "raw_image_clipboard":
            case "raw_image_file":
              return yield* saveImage(input.sessionDirectory, { name, bytes }).pipe(
                Effect.mapError((error) => new AttachmentRejected({ detail: error.message })),
              )
            case "raw_text_file":
              if (bytes.byteLength > MAX_TEXT_FILE_UPLOAD_BYTES) {
                return yield* new AttachmentRejected({ detail: `${name} is larger than 500 KB.` })
              }
              return yield* writeBlobAtomically(input.sessionDirectory, {
                bytes,
                mediaType: "text/plain",
                name,
              })
            case "raw_file": {
              const dims = isViewableImageMediaType(upload.mediaType)
                ? Option.getOrUndefined(viewableImageInfo(bytes))
                : upload.mediaType.startsWith("image/")
                ? Option.getOrUndefined(imageDimensions(bytes))
                : undefined
              return yield* writeBlobAtomically(input.sessionDirectory, {
                bytes,
                mediaType: upload.mediaType,
                name,
                ...(dims !== undefined ? { width: dims.width, height: dims.height } : {}),
              })
            }
          }
        }).pipe(
          Effect.catchTag("SystemError", "BadArgument", (error) =>
            Effect.fail(new AttachmentRejected({ detail: `${name} could not be saved: ${error.message}` })),
          ),
        )
        createdBlobIds.push(saved.id)
        parts.push({ _tag: "file", file: saved })
      }

      return { parts, createdBlobIds } satisfies MaterializedMessage
    })

    return yield* work.pipe(
      Effect.onExit((exit) => Exit.isFailure(exit) ? removeBlobs(input.sessionDirectory, createdBlobIds) : Effect.void),
    )
  })

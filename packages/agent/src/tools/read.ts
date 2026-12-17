import { type File, FileSystem } from "@effect/platform/FileSystem"
import { Path } from "@effect/platform/Path"
import { Effect, Option, Schema } from "effect"
import { imageMediaTypeFromFilename } from "@magnitudedev/acn-protocol/schemas/attachments"
import type { ContentBlock } from "@magnitudedev/acn-protocol/schemas/agent-event"
import { documentText, isDocument } from "./documents"
import { cutLine, cutText } from "./output"
import { accentTwin, nearMisses, resolvePath } from "./paths"
import { defineTool, failure, fileBlock, success, textBlock, type ToolContext } from "./tool"

const DEFAULT_LINES = 2000
const LISTING_LIMIT = 100
const MAX_FILE_BYTES = 256 * 1024 * 1024

const ReadInput = Schema.Struct({
  path: Schema.String.annotations({ description: "Absolute path of the file or folder to read. ~ is the home folder." }),
  offset: Schema.optional(Schema.Number.pipe(Schema.int(), Schema.positive())).annotations({ description: "The 1-based line to start from. Defaults to 1." }),
  limit: Schema.optional(Schema.Number.pipe(Schema.int(), Schema.positive())).annotations({ description: "How many lines to read. Defaults to 2000." }),
})

const notFound = (target: string) => Effect.flatMap(nearMisses(target), (candidates) =>
  Effect.fail(failure(
    `${target} does not exist.`,
    candidates.length > 0 ? `Did you mean one of these?\n${candidates.join("\n")}` : "Search for it with glob.",
  )))

/** A file's text: UTF-8, else (an older Windows or Latin-1 file) Windows-1252, saying so rather than showing replacement marks. */
const decodeText = (bytes: Uint8Array) => {
  if (bytes[0] === 0xff && bytes[1] === 0xfe) return new TextDecoder("utf-16le").decode(bytes)
  if (bytes[0] === 0xfe && bytes[1] === 0xff) return new TextDecoder("utf-16be").decode(bytes)
  try {
    return new TextDecoder("utf-8", { fatal: true }).decode(bytes)
  } catch {
    return new TextDecoder("windows-1252").decode(bytes)
  }
}

export const readTool = defineTool({
  name: "read",
  description: () => [
    "Read a file or list a folder on the user's computer.",
    "Files come back with numbered lines (`N: text`), at most 2000 lines at a time; continue a long file with `offset`.",
    "Images (png, jpg, webp, gif) come back as images you can see.",
    "PDFs, Word documents (docx), PowerPoint presentations (pptx) and Excel workbooks (xlsx) come back as their text: pages, slides with their notes, sheets as tables with every formula and its result.",
    "A folder comes back as its entries, folders ending in `/`.",
    "Use glob to find files by name and grep to search their contents; read is for a path you know.",
  ].join(" "),
  input: ReadInput,
  execute: (input, context) => Effect.gen(function* () {
    const fs = yield* FileSystem
    const asked = yield* resolvePath(input.path, context.homeDirectory)
    const found = yield* fs.stat(asked).pipe(
      Effect.map((info) => ({ target: asked, info, note: Option.none<string>() })),
      Effect.catchAll(() => Effect.flatMap(accentTwin(asked), Option.match({
        onNone: () => notFound(asked),
        onSome: (twin) => Effect.map(fs.stat(twin).pipe(Effect.catchAll(() => notFound(asked))), (info) => ({
          target: twin,
          info,
          note: Option.some(`[${asked} does not exist; this is ${twin}, the one name there that differs only in accents.]`),
        })),
      }))),
    )
    const { target, info } = found
    return yield* readFound(target, info, input, context).pipe(
      Effect.map((result) => Option.match(found.note, {
        onNone: () => result,
        onSome: (note) => ({ ...result, content: [textBlock(note), ...result.content] }),
      })),
    )
  }),
})

const readFound = (target: string, info: File.Info, input: typeof ReadInput.Type, context: ToolContext) =>
  Effect.gen(function* () {
    const fs = yield* FileSystem
    const path = yield* Path

    if (info.type === "Directory") {
      const names = yield* fs.readDirectory(target).pipe(Effect.mapError(() => failure(`${target} could not be listed.`)))
      const shown = yield* Effect.forEach(names.slice().sort((a, b) => a.localeCompare(b)).slice(0, LISTING_LIMIT), (name) =>
        fs.stat(path.join(target, name)).pipe(
          Effect.map((entry) => entry.type === "Directory" ? `${name}/` : name),
          Effect.orElseSucceed(() => name),
        ), { concurrency: 16 })
      const content: ReadonlyArray<ContentBlock> = shown.length > 0 ? [textBlock(shown.join("\n"))] : []
      return success(content, {
        _tag: "file_read",
        path: target,
        kind: "directory",
        startLine: Option.some(1),
        endLine: Option.some(shown.length),
        totalLines: Option.some(names.length),
      })
    }

    // A pipe or device would never finish reading (a FIFO waits for a writer, /dev/zero never ends).
    if (info.type !== "File") {
      return yield* Effect.fail(failure(
        `${target} is not a regular file (it is a ${info.type}).`,
        "Reading a pipe or device waits for whatever writes to it, so leave it unless the user says what that is.",
      ))
    }
    if (Number(info.size) > MAX_FILE_BYTES) {
      return yield* Effect.fail(failure(
        `${target} is ${Math.round(Number(info.size) / 1024 / 1024)} MB, too large to read whole.`,
        "Use shell with head, tail or a search to read part of it.",
      ))
    }

    const mediaType = imageMediaTypeFromFilename(target)
    if (mediaType !== null) {
      const bytes = yield* fs.readFile(target).pipe(Effect.mapError(() => failure(`${target} could not be read.`)))
      const image = yield* context.saveImage({ name: path.basename(target), bytes })
      return success([fileBlock(image)], {
        _tag: "file_read",
        path: target,
        kind: "image",
        startLine: Option.none(),
        endLine: Option.none(),
        totalLines: Option.none(),
      })
    }

    const bytes = yield* fs.readFile(target).pipe(Effect.mapError(() => failure(`${target} could not be read.`)))
    const document = yield* documentText(target, bytes)
    const utf16 = (bytes[0] === 0xff && bytes[1] === 0xfe) || (bytes[0] === 0xfe && bytes[1] === 0xff)
    if (Option.isNone(document) && !utf16 && bytes.subarray(0, 8192).includes(0)) {
      return yield* Effect.fail(isDocument(target)
        ? failure(`${target} could not be opened as a document.`, "It may be damaged or password-protected. Tell the user, rather than guessing at its contents.")
        : failure(`${target} is a binary file.`, "Use shell with a tool that understands its format."))
    }

    const kind = Option.isSome(document) ? "document" as const : "file" as const
    const text = Option.match(document, { onNone: () => decodeText(bytes), onSome: (found) => found.text })
    // A final line break ends the last line rather than starting another.
    const lines = text.length === 0 ? [] : text.replace(/\r?\n$/, "").split(/\r?\n/)
    const total = lines.length
    if (total === 0) {
      return success([], {
        _tag: "file_read",
        path: target,
        kind,
        startLine: Option.none(),
        endLine: Option.none(),
        totalLines: Option.some(0),
      })
    }
    const start = input.offset ?? 1
    if (start > total) {
      return yield* Effect.fail(failure(`${target} has ${total} lines; offset ${start} is past the end.`))
    }
    const wanted = lines.slice(start - 1, start - 1 + (input.limit ?? DEFAULT_LINES))
    const numbered = wanted.map((line, index) => `${start + index}: ${cutLine(line)}`).join("\n")
    const cut = cutText(numbered, context.limitBytes, "head")
    // A line shown only in part is read again from its start.
    const end = Math.max(start, start + cut.shownLines - 1 - (cut.partial ? 1 : 0))
    return success([textBlock(cut.text)], {
      _tag: "file_read",
      path: target,
      kind,
      startLine: Option.some(start),
      endLine: Option.some(end),
      totalLines: Option.some(total),
    })
  })

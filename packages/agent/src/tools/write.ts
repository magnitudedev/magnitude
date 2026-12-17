import { FileSystem } from "@effect/platform/FileSystem"
import { Effect, Either, Option, Schema } from "effect"
import { changeableFile, resolvePath, writeAtomically } from "./paths"
import { decodeTextFile, encodeTextFile, PLAIN_TEXT, UNENCODABLE_HINT, unencodable } from "./text"
import { defineTool, failure, success } from "./tool"

const DISPLAY_CHARS = 20_000

const WriteInput = Schema.Struct({
  path: Schema.String.annotations({ description: "Absolute path of the file to write. ~ is the home folder." }),
  content: Schema.String.annotations({ description: "The file's complete new content." }),
})

export const writeTool = defineTool({
  name: "write",
  description: () => [
    "Create a file, or replace a file's whole content. Missing folders are created.",
    "To change part of an existing file, use edit instead.",
    "Read an existing file before replacing it, so nothing the user wrote is lost.",
  ].join(" "),
  input: WriteInput,
  execute: (input, context) => Effect.gen(function* () {
    const fs = yield* FileSystem
    const target = yield* resolvePath(input.path, context.homeDirectory)
    const existed = yield* fs.exists(target).pipe(Effect.orElseSucceed(() => false))
    let content: string | Uint8Array = input.content
    if (existed) {
      yield* changeableFile(target)
      // A replaced file keeps its own format: its encoding, its BOM, and its CRLF line endings.
      const format = yield* fs.readFile(target).pipe(Effect.map((bytes) => decodeTextFile(bytes)?.format ?? PLAIN_TEXT), Effect.orElseSucceed(() => PLAIN_TEXT))
      content = yield* Either.match(encodeTextFile(input.content, format), {
        onLeft: (character) => Effect.fail(failure(unencodable(target, character), UNENCODABLE_HINT)),
        onRight: Effect.succeed,
      })
    }
    yield* writeAtomically(target, content).pipe(Effect.mapError((error) => failure(`${target} could not be written: ${error.message}`)))
    const lines = input.content.length === 0 ? 0 : input.content.replace(/\r?\n$/, "").split("\n").length
    return success([], {
      _tag: "file_change",
      changes: [{
        path: target,
        type: existed ? "edit" : "create",
        lines: Option.some(lines),
        replacements: Option.none(),
        startLine: Option.none(),
        before: Option.none(),
        after: Option.some(input.content.slice(0, DISPLAY_CHARS)),
      }],
    })
  }),
})

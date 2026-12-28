import { FileSystem } from "@effect/platform/FileSystem"
import { Effect, Either, Option, Schema } from "effect"
import { changeableFile, resolvePath, writeAtomically } from "./paths"
import { decodeTextFile, encodeTextFile, unencodable } from "./text"
import { defineTool, failure, success, textBlock } from "./tool"

const EditInput = Schema.Struct({
  path: Schema.String.annotations({ description: "Path of the file to change (relative to CWD, absolute, or ~ for the home directory)." }),
  oldString: Schema.String.annotations({ description: "The exact text to replace, with enough surrounding lines to appear only once." }),
  newString: Schema.String.annotations({ description: "The text to put in its place." }),
  replaceAll: Schema.optional(Schema.Boolean).annotations({ description: "Replace every occurrence instead of exactly one." }),
})

// Small models often miss exact matches by a quote, dash or space. A miss is retried with those
// variants made equal, mapping the match back to the file's own text (OpenCode's behaviour). Each variant is one
// character for one, so a position in the normalized text is the same position in the file's.
const variants: ReadonlyArray<readonly [RegExp, string]> = [
  [/[‘’‚‛]/g, "'"],
  [/[“”„‟]/g, "\""],
  [/[‐‑‒–—―]/g, "-"],
  [/ /g, " "],
]

const normalize = (text: string) => variants.reduce((current, [pattern, plain]) => current.replace(pattern, plain), text)

interface Match {
  readonly start: number
  readonly end: number
}

const occurrences = (haystack: string, needle: string): ReadonlyArray<Match> => {
  const found: Match[] = []
  if (needle.length === 0) return found
  let index = haystack.indexOf(needle)
  while (index !== -1) {
    found.push({ start: index, end: index + needle.length })
    index = haystack.indexOf(needle, index + needle.length)
  }
  return found
}

/** Lines matching the old text with trailing whitespace ignored, as positions in the original. */
const lineTolerantMatches = (content: string, oldString: string): ReadonlyArray<Match> => {
  const lines = content.split("\n")
  const wanted = oldString.split("\n").map((line) => normalize(line).trimEnd())
  const offsets: number[] = []
  let offset = 0
  for (const line of lines) {
    offsets.push(offset)
    offset += line.length + 1
  }
  const matches: Match[] = []
  for (let i = 0; i + wanted.length <= lines.length; i++) {
    if (wanted.every((line, j) => normalize(lines[i + j]!).trimEnd() === line)) {
      const last = i + wanted.length - 1
      matches.push({ start: offsets[i]!, end: offsets[last]! + lines[last]!.length })
      i = last
    }
  }
  return matches
}

/** Where the old text stands in the file: exactly, else with variants made equal, else with trailing whitespace ignored too. */
const findMatches = (content: string, oldString: string): ReadonlyArray<Match> => {
  const exact = occurrences(content, oldString)
  if (exact.length > 0) return exact
  const variant = occurrences(normalize(content), normalize(oldString))
  return variant.length > 0 ? variant : lineTolerantMatches(content, oldString)
}

const lineOf = (content: string, index: number) => content.slice(0, index).split("\n").length

/** The file's lines most like the old text's first line, as a hint after a miss. */
const nearestLines = (content: string, oldString: string) => {
  const first = normalize(oldString.split("\n").find((line) => line.trim().length > 0) ?? "").trim().toLowerCase()
  if (first.length === 0) return ""
  const words = first.split(/\W+/).filter((word) => word.length > 2)
  const lines = content.split("\n")
  const scored = lines
    .map((line, index) => ({ index, score: words.filter((word) => line.toLowerCase().includes(word)).length }))
    .filter(({ score }) => score > 0)
    .sort((left, right) => right.score - left.score)
    .slice(0, 3)
  return scored
    .map(({ index }) => lines.slice(Math.max(0, index - 2), index + 3).map((line, offset) => `${Math.max(0, index - 2) + offset + 1}: ${line}`).join("\n"))
    .join("\n---\n")
}

export const editTool = defineTool({
  name: "edit",
  readOnly: false,
  description: () => [
    "Replace text in an existing file.",
    "`oldString` must match the file exactly and appear once; include surrounding lines to make it unique, or set `replaceAll`.",
    "Read the file first so the text matches. Line endings are kept as the file has them.",
  ].join(" "),
  input: EditInput,
  execute: (input, context) => Effect.gen(function* () {
    const fs = yield* FileSystem
    const target = yield* resolvePath(input.path, context.workingDirectory, context.homeDirectory)
    yield* changeableFile(target)
    const bytes = yield* fs.readFile(target).pipe(Effect.mapError(() => failure(`${target} could not be read.`)))
    if (input.oldString === input.newString) return yield* Effect.fail(failure("oldString and newString are the same; nothing would change."))
    if (input.oldString.length === 0) return yield* Effect.fail(failure("oldString is empty."))
    const decoded = decodeTextFile(bytes)
    if (decoded === undefined) {
      return yield* Effect.fail(failure(`${target} is a binary file, not text.`))
    }
    const { format } = decoded

    // A file whose every line ends in CRLF is matched as LF and written back as CRLF; a mixed file is left as it is.
    const content = format.crlf ? decoded.text.replace(/\r\n/g, "\n") : decoded.text
    const oldString = input.oldString.replace(/\r\n/g, "\n")
    const newString = input.newString.replace(/\r\n/g, "\n")

    const matches = findMatches(content, oldString)
    if (matches.length === 0) {
      const hint = nearestLines(content, oldString)
      return yield* Effect.fail(failure(
        `oldString was not found in ${target}.`,
        hint.length > 0 ? { content: [textBlock(hint)] } : {},
      ))
    }
    if (matches.length > 1 && input.replaceAll !== true) {
      return yield* Effect.fail(failure(`oldString appears ${matches.length} times in ${target}.`))
    }
    const chosen = input.replaceAll === true ? matches : matches.slice(0, 1)
    let next = ""
    let cursor = 0
    for (const match of chosen) {
      next += content.slice(cursor, match.start) + newString
      cursor = match.end
    }
    next += content.slice(cursor)
    const encoded = yield* Either.match(encodeTextFile(next, format), {
      onLeft: (character) => Effect.fail(failure(unencodable(target, character))),
      onRight: Effect.succeed,
    })
    yield* writeAtomically(target, encoded).pipe(Effect.mapError((error) => failure(`${target} could not be written: ${error.message}`)))

    const startLine = lineOf(content, chosen[0]!.start)
    const matched = content.slice(chosen[0]!.start, chosen[0]!.end)
    return success([], {
      _tag: "file_change",
      changes: [{
        path: target,
        type: "edit",
        lines: Option.some(newString.split("\n").length),
        replacements: Option.some(chosen.length),
        startLine: Option.some(startLine),
        before: matched !== input.oldString ? Option.some(matched) : Option.none(),
        after: newString !== input.newString ? Option.some(newString) : Option.none(),
      }],
    })
  }),
})

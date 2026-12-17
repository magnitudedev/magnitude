import { FileSystem } from "@effect/platform/FileSystem"
import { Path } from "@effect/platform/Path"
import { Effect, Option, Schema } from "effect"
import type { ContentBlock } from "@magnitudedev/acn-protocol/schemas/agent-event"
import { cutLine, cutText } from "./output"
import { resolvePath } from "./paths"
import { ripgrep } from "./ripgrep"
import { defineTool, failure, success, textBlock } from "./tool"

const RESULT_LIMIT = 100

const folder = (input: string | undefined, homeDirectory: string) => Effect.gen(function* () {
  const fs = yield* FileSystem
  const target = yield* resolvePath(input ?? "~", homeDirectory)
  const info = yield* fs.stat(target).pipe(Effect.mapError(() => failure(`${target} does not exist.`)))
  if (info.type !== "Directory") return yield* Effect.fail(failure(`${target} is not a folder.`))
  return target
})

/** What a search that found nothing passed over, so "no matches" is not read as "nowhere". */
const skippedNote = (unreadable: ReadonlyArray<string>, hidden: boolean) => {
  const skipped = hidden ? "Files ignored by .gitignore were not searched." : "Hidden folders and files ignored by .gitignore were not searched."
  if (unreadable.length === 0) return skipped
  return `Some paths could not be opened, so they were not searched: ${unreadable.slice(0, 5).join(", ")}${unreadable.length > 5 ? ` and ${unreadable.length - 5} more` : ""}. ${skipped}`
}

/** A pattern that names hidden files or folders, such as `.env` or a `.github` folder, searches them, which ripgrep otherwise skips. */
const hiddenFor = (pattern: string) => /(^|[\\/])\.[^./\\]/.test(pattern) ? ["--hidden"] : []

const GLOB_CHARACTER = /[*?[\]{}]/

/**
 * A glob given as a full path (`/Users/sam/Documents/*.pdf` or `~/Documents/*.pdf`), which ripgrep would match
 * against nothing, as the folder before its first wildcard and the pattern under it.
 */
const splitPattern = (pattern: string, folder: string | undefined, homeDirectory: string) => Effect.gen(function* () {
  const path = yield* Path
  const trimmed = pattern.trim()
  if (!path.isAbsolute(trimmed) && !trimmed.startsWith("~")) return { folder, pattern: trimmed }
  const absolute = yield* resolvePath(trimmed, homeDirectory)
  const parts = absolute.split(/[\\/]/)
  const wild = parts.findIndex((part) => GLOB_CHARACTER.test(part))
  const at = wild === -1 ? parts.length - 1 : wild
  // A drive alone (`C:` from a pattern such as `C:\*.txt`) is the drive's root.
  const before = parts.slice(0, at).join(path.sep) || path.sep
  return { folder: /^[A-Za-z]:$/.test(before) ? `${before}${path.sep}` : before, pattern: parts.slice(at).join("/") }
})

const GlobInput = Schema.Struct({
  pattern: Schema.String.annotations({ description: "A glob such as `**/*.pdf` or `**/*budget*`." }),
  path: Schema.optional(Schema.String).annotations({ description: "The folder to search. Defaults to the home folder." }),
})

export const globTool = defineTool({
  name: "glob",
  description: () => [
    "Find files by name under a folder, newest first; letter case does not matter. Hidden folders and ignored files are skipped.",
    "Use it to locate the user's files before reading them; never ask the user for a path you can find.",
    "Search a likely folder (Documents, Desktop, Downloads, a project folder) before the whole home folder.",
  ].join(" "),
  input: GlobInput,
  execute: (input, context) => Effect.gen(function* () {
    const fs = yield* FileSystem
    const path = yield* Path
    const { folder: asked, pattern } = yield* splitPattern(input.pattern, input.path, context.homeDirectory)
    const root = yield* folder(asked, context.homeDirectory)
    const { lines: found, unreadable } = yield* ripgrep(["--files", ...hiddenFor(pattern), "--iglob", pattern], root, RESULT_LIMIT * 5)
    const withTimes = yield* Effect.forEach(found, (relative) => {
      const absolute = path.join(root, relative)
      return fs.stat(absolute).pipe(
        Effect.map((info) => ({ absolute, time: info.mtime._tag === "Some" ? info.mtime.value.getTime() : 0 })),
        Effect.orElseSucceed(() => ({ absolute, time: 0 })),
      )
    }, { concurrency: 16 })
    const sorted = withTimes.sort((left, right) => right.time - left.time).map(({ absolute }) => absolute)
    const listed = cutText(sorted.slice(0, RESULT_LIMIT).join("\n"), context.limitBytes, "head")
    const shown = listed.text.length === 0 ? [] : listed.text.split("\n")
    const truncated = found.length > RESULT_LIMIT || listed.cut
    const content: ReadonlyArray<ContentBlock> = shown.length > 0
      ? [textBlock(shown.join("\n"))]
      : [textBlock(skippedNote(unreadable, hiddenFor(pattern).length > 0))]
    return success(content, {
      _tag: "search",
      path: Option.some(root),
      matches: shown.length,
      files: Option.none(),
      truncated,
    })
  }),
})

const GrepInput = Schema.Struct({
  pattern: Schema.String.annotations({ description: "A regular expression to search file contents for." }),
  path: Schema.optional(Schema.String).annotations({ description: "The folder or file to search. Defaults to the home folder." }),
  include: Schema.optional(Schema.String).annotations({ description: "Only search files matching this glob, such as `*.md`." }),
})

export const grepTool = defineTool({
  name: "grep",
  description: () => [
    "Search the contents of text files for a regular expression.",
    "Results come back as `path:line: text`. Hidden folders and ignored files are skipped.",
    "Narrow it with `path` and `include`; a home-wide search is slow.",
  ].join(" "),
  input: GrepInput,
  execute: (input, context) => Effect.gen(function* () {
    const fs = yield* FileSystem
    const target = yield* resolvePath(input.path ?? "~", context.homeDirectory)
    const info = yield* fs.stat(target).pipe(Effect.mapError(() => failure(`${target} does not exist.`)))
    const args = ["-n", "--with-filename", "--no-heading", "--color", "never", "--max-columns", "500", ...(input.include === undefined ? [] : [...hiddenFor(input.include), "--iglob", input.include]), "-e", input.pattern, info.type === "Directory" ? "." : target]
    const cwd = info.type === "Directory" ? target : context.homeDirectory
    const { lines, unreadable } = yield* ripgrep(args, cwd, RESULT_LIMIT)
    const path = yield* Path
    const matched = lines.slice(0, RESULT_LIMIT).map((line) => {
      const match = /^(.*?):(\d+):(.*)$/.exec(line)
      if (match === null) return { file: "", text: cutLine(line, 500) }
      const file = path.isAbsolute(match[1]!) ? match[1]! : path.join(cwd, match[1]!)
      return { file, text: `${file}:${match[2]}: ${cutLine(match[3]!.trim(), 500)}` }
    })
    const listed = cutText(matched.map(({ text }) => text).join("\n"), context.limitBytes, "head")
    const shown = listed.text.length === 0 ? [] : listed.text.split("\n")
    const files = new Set(matched.slice(0, shown.length).map(({ file }) => file)).size
    const truncated = lines.length > RESULT_LIMIT || listed.cut
    const content: ReadonlyArray<ContentBlock> = shown.length > 0
      ? [textBlock(shown.join("\n"))]
      : [textBlock(skippedNote(unreadable, input.include !== undefined && hiddenFor(input.include).length > 0))]
    return success(content, {
      _tag: "search",
      path: Option.some(target),
      matches: shown.length,
      files: Option.some(files),
      truncated,
    })
  }),
})

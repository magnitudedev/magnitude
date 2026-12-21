import { FileSystem } from "@effect/platform/FileSystem"
import { Path } from "@effect/platform/Path"
import { Effect, Option, Schema } from "effect"
import type { ContentBlock } from "@magnitudedev/acn-protocol/schemas/agent-event"
import { resolvePath } from "./paths"
import { ripgrep } from "./ripgrep"
import { defineTool, failure, success, textBlock } from "./tool"

const RESULT_LIMIT = 100

const folder = (input: string | undefined, workingDirectory: string, homeDirectory: string) => Effect.gen(function* () {
  const fs = yield* FileSystem
  const target = yield* resolvePath(input ?? workingDirectory, workingDirectory, homeDirectory)
  const info = yield* fs.stat(target).pipe(Effect.mapError(() => failure(`${target} does not exist.`)))
  if (info.type !== "Directory") return yield* Effect.fail(failure(`${target} is not a folder.`))
  return target
})

/** Unreadable paths encountered during a search, as raw lines (no baked prose). */
const unreadableBlock = (unreadable: ReadonlyArray<string>): ReadonlyArray<ContentBlock> =>
  unreadable.length > 0 ? [textBlock(unreadable.slice(0, 5).join("\n"))] : []

/** A pattern that names hidden files or folders, such as `.env` or a `.github` folder, searches them, which ripgrep otherwise skips. */
const hiddenFor = (pattern: string) => /(^|[\\/])\.[^./\\]/.test(pattern) ? ["--hidden"] : []

const GLOB_CHARACTER = /[*?[\]{}]/

/**
 * A glob given as a full path (`/Users/sam/Documents/*.pdf` or `~/Documents/*.pdf`), which ripgrep would match
 * against nothing, as the folder before its first wildcard and the pattern under it.
 */
const splitPattern = (pattern: string, folder: string | undefined, workingDirectory: string, homeDirectory: string) => Effect.gen(function* () {
  const path = yield* Path
  const trimmed = pattern.trim()
  if (!path.isAbsolute(trimmed) && !trimmed.startsWith("~")) return { folder, pattern: trimmed }
  const absolute = yield* resolvePath(trimmed, workingDirectory, homeDirectory)
  const parts = absolute.split(/[\\/]/)
  const wild = parts.findIndex((part) => GLOB_CHARACTER.test(part))
  const at = wild === -1 ? parts.length - 1 : wild
  // A drive alone (`C:` from a pattern such as `C:\*.txt`) is the drive's root.
  const before = parts.slice(0, at).join(path.sep) || path.sep
  return { folder: /^[A-Za-z]:$/.test(before) ? `${before}${path.sep}` : before, pattern: parts.slice(at).join("/") }
})

const GlobInput = Schema.Struct({
  pattern: Schema.String.annotations({ description: "A glob such as `**/*.pdf` or `**/*budget*`." }),
  path: Schema.optional(Schema.String).annotations({ description: "The directory to search. Defaults to the working directory (CWD)." }),
})

export const globTool = defineTool({
  name: "glob",
  readOnly: true,
  description: () => [
    "Find files by name under a directory, newest first; letter case does not matter. Hidden folders and ignored files are skipped.",
    "Use it to locate the user's files before reading them; never ask the user for a path you can find.",
    "Defaults to the working directory (CWD); pass an explicit path (such as ~/Downloads or ~/Documents) to search elsewhere.",
  ].join(" "),
  input: GlobInput,
  execute: (input, context) => Effect.gen(function* () {
    const fs = yield* FileSystem
    const path = yield* Path
    const { folder: asked, pattern } = yield* splitPattern(input.pattern, input.path, context.workingDirectory, context.homeDirectory)
    const root = yield* folder(asked, context.workingDirectory, context.homeDirectory)
    const { lines: found, unreadable } = yield* ripgrep(["--files", ...hiddenFor(pattern), "--iglob", pattern], root, RESULT_LIMIT * 5, context.homeDirectory)
    const withTimes = yield* Effect.forEach(found, (relative) => {
      const absolute = path.join(root, relative)
      return fs.stat(absolute).pipe(
        Effect.map((info) => ({ absolute, time: info.mtime._tag === "Some" ? info.mtime.value.getTime() : 0 })),
        Effect.orElseSucceed(() => ({ absolute, time: 0 })),
      )
    }, { concurrency: 16 })
    const sorted = withTimes.sort((left, right) => right.time - left.time).map(({ absolute }) => absolute)
    const shown = sorted.slice(0, RESULT_LIMIT)
    const truncated = found.length > RESULT_LIMIT
    const content: ReadonlyArray<ContentBlock> = shown.length > 0
      ? [textBlock(shown.join("\n"))]
      : unreadableBlock(unreadable)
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
  path: Schema.optional(Schema.String).annotations({ description: "The directory or file to search. Defaults to the working directory (CWD)." }),
  include: Schema.optional(Schema.String).annotations({ description: "Only search files matching this glob, such as `*.md`." }),
})

export const grepTool = defineTool({
  name: "grep",
  readOnly: true,
  description: () => [
    "Search the contents of text files for a regular expression.",
    "Results come back as `path:line: text`. Hidden folders and ignored files are skipped.",
    "Defaults to the working directory (CWD); narrow with `path` and `include` when searching broad directories.",
  ].join(" "),
  input: GrepInput,
  execute: (input, context) => Effect.gen(function* () {
    const fs = yield* FileSystem
    const target = yield* resolvePath(input.path ?? context.workingDirectory, context.workingDirectory, context.homeDirectory)
    const info = yield* fs.stat(target).pipe(Effect.mapError(() => failure(`${target} does not exist.`)))
    const path = yield* Path
    const args = ["-n", "--with-filename", "--no-heading", "--color", "never", ...(input.include === undefined ? [] : [...hiddenFor(input.include), "--iglob", input.include]), "-e", input.pattern, info.type === "Directory" ? "." : target]
    const cwd = info.type === "Directory" ? target : path.dirname(target)
    const { lines, unreadable } = yield* ripgrep(args, cwd, RESULT_LIMIT, info.type === "Directory" ? context.homeDirectory : undefined)
    const matched = lines.slice(0, RESULT_LIMIT).map((line) => {
      const match = /^(.*?):(\d+):(.*)$/.exec(line)
      if (match === null) return { file: "", text: line }
      const file = path.isAbsolute(match[1]!) ? match[1]! : path.join(cwd, match[1]!)
      return { file, text: `${file}:${match[2]}: ${match[3]!.trim()}` }
    })
    const shown = matched.map(({ text }) => text)
    const files = new Set(matched.map(({ file }) => file)).size
    const truncated = lines.length > RESULT_LIMIT
    const content: ReadonlyArray<ContentBlock> = shown.length > 0
      ? [textBlock(shown.join("\n"))]
      : unreadableBlock(unreadable)
    return success(content, {
      _tag: "search",
      path: Option.some(target),
      matches: shown.length,
      files: Option.some(files),
      truncated,
    })
  }),
})

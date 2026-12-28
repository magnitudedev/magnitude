import { sep } from "node:path"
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

/** A wildcard in the last part of a pattern, or in the last part of one of its `{a,b}` alternatives. */
const WILDCARD_NAME = /[*?[][^/]*([,}]|$)/

const GLOB_CHARACTER = /[*?[\]{}]/

/** A pattern without a leading `./`, which ripgrep's paths never carry. */
const withoutDotSlash = (pattern: string) => pattern.replace(/^(?:\.\/+)+/, "")

/** A glob for every file name `pattern` could match, in any letter case. Only its plain ASCII text narrows the names. */
const nameGlob = (pattern: string) => {
  const name = pattern.slice(pattern.lastIndexOf("/") + 1).replace(/\\.|\[[!^]?\]?[^\]]*\]|[?:]|[^\x00-\x7f]/gu, "*")
  // Uneven braces mean the last slash was inside them, so this is only a piece of the pattern.
  if (name.split("{").length !== name.split("}").length) return "*"
  return name.replace(/[a-z]/gi, (letter) => `[${letter.toLowerCase()}${letter.toUpperCase()}]`)
}

/**
 * The ripgrep arguments that search the files a glob matches, and a check for each path ripgrep prints.
 *
 * ripgrep searches whatever its own globs match, ignored or not. That suits a pattern that names a file, such as `.env`,
 * but a wildcard would bring in build output. Its file types keep the ignore rules, so a wildcard goes through one.
 * A type compares only the file name and its letter case, so `matches` compares the whole path.
 */
const including = (pattern: string) => {
  const hidden = hiddenFor(pattern)
  if (pattern.startsWith("!") || hidden.length > 0 || !WILDCARD_NAME.test(pattern)) {
    return { args: [...hidden, "--iglob", pattern], matches: () => true }
  }
  const glob = new Bun.Glob((pattern.includes("/") ? pattern.replace(/^\//, "") : `**/${pattern}`).toLowerCase())
  // The pattern itself is included so that ripgrep reports a malformed one. A type cannot contain a colon, and on
  // Windows it does not read `\` as an escape.
  const types = [nameGlob(pattern), pattern.replace(/\\.|:/gu, "?")]
  return {
    args: [...types.flatMap((type) => ["--type-add", `included:${type}`]), "--type", "included"],
    matches: (path: string) => glob.match(path.replace(/^\.[\\/]/, "").replaceAll(sep, "/").toLowerCase()),
  }
}

/**
 * A glob given as a full path (`/Users/sam/Documents/*.pdf` or `~/Documents/*.pdf`) or from a parent folder
 * (`../notes/*.md`), which ripgrep would match against nothing, as the folder before its first wildcard and the
 * pattern under it. A leading `./` is dropped, for the same reason.
 */
const splitPattern = (pattern: string, folder: string | undefined, workingDirectory: string, homeDirectory: string) => Effect.gen(function* () {
  const path = yield* Path
  const trimmed = pattern.trim()
  const relative = withoutDotSlash(trimmed)
  let absolute: string
  let base: string[] = []
  if (/^\.\.[\\/]/.test(relative)) {
    const from = yield* resolvePath(folder ?? workingDirectory, workingDirectory, homeDirectory)
    absolute = path.resolve(from, trimmed)
    base = from.split(/[\\/]/)
  } else if (path.isAbsolute(trimmed) || trimmed.startsWith("~")) {
    absolute = yield* resolvePath(trimmed, workingDirectory, homeDirectory)
  } else {
    return { folder, pattern: relative }
  }
  const parts = absolute.split(/[\\/]/)
  // Folders inherited from the search path, such as [old], are literal.
  let start = 0
  while (start < base.length && base[start] === parts[start]) start++
  const wild = parts.findIndex((part, index) => index >= start && GLOB_CHARACTER.test(part))
  const at = wild === -1 ? parts.length - 1 : wild
  const before = parts.slice(0, at).join(path.sep) || path.sep
  // A drive alone (`C:` from a pattern such as `C:\*.txt`) is the drive's root.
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
    const { args, matches } = including(pattern)
    const { lines: found, unreadable } = yield* ripgrep(["--files", ...args], root, RESULT_LIMIT * 5, context.homeDirectory, matches)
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
    const isFolder = info.type === "Directory"
    const include = input.include === undefined ? undefined : including(withoutDotSlash(input.include.trim()))
    const args = ["-n", "--with-filename", "--null", "--no-heading", "--color", "never", ...(include?.args ?? []), "-e", input.pattern, isFolder ? "." : target]
    const cwd = isFolder ? target : path.dirname(target)
    // A file given as the path is searched whatever `include` says. ripgrep ends a path with NUL, except in its warning about a binary file.
    const keep = isFolder && include !== undefined
      ? (line: string) => include.matches(/^(.*?)(?:\0|: WARNING: )/.exec(line)?.[1] ?? line)
      : undefined
    const { lines, unreadable } = yield* ripgrep(args, cwd, RESULT_LIMIT, isFolder ? context.homeDirectory : undefined, keep)
    const matched = lines.slice(0, RESULT_LIMIT).map((line) => {
      const match = /^(.*?)\0(\d+):(.*)$/.exec(line)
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

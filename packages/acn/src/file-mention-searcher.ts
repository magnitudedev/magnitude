import * as Command from "@effect/platform/Command"
import * as CommandExecutor from "@effect/platform/CommandExecutor"
import * as Path from "@effect/platform/Path"
import {
  AbsolutePathSchema,
  DirectoryAccessDenied,
  FileChangedOnDisk,
  FileNotEditable,
  FileSystemUnavailable,
  RelativePathSchema,
  type FolderListing,
  type DirectoryCandidate,
  type DirectoryNotFound,
  type DirectoryPath,
  FileAccessDenied,
  FileNotFound,
  type InvalidDirectoryPath,
  type MentionAttachment,
  type MentionCandidate,
  type PathNotDirectory,
  type PathNotFile,
  type RawMentionOccurrence,
  type ReadFileResult,
  type ResolvePathResult,
  type SearchDirectoriesResult,
  type SearchMentionsResult,
  type WatchFileEvent,
} from "@magnitudedev/acn-protocol"
import { createHash } from "node:crypto"
import { homedir } from "node:os"
import { createId } from "@magnitudedev/generate-id"
import { resolveRgPath } from "@magnitudedev/ripgrep"
import { Chunk, Context, Data, Effect, Layer, Option, Stream } from "effect"
import { FileSystemManager, type ResolveContainedPathError } from "./file-system-manager"

export type TraversalError =
  | DirectoryNotFound
  | DirectoryAccessDenied
  | PathNotDirectory
  | FileSystemUnavailable

export type WriteHostFileError =
  | InvalidDirectoryPath
  | FileNotFound
  | FileAccessDenied
  | PathNotFile
  | FileChangedOnDisk
  | FileNotEditable
  | FileSystemUnavailable

export type ReadHostFileError =
  | InvalidDirectoryPath
  | FileNotFound
  | FileAccessDenied
  | PathNotFile
  | FileSystemUnavailable

/** A client supplied an impossible mention span (ACN-internal, not wire). */
export class InvalidMentionPlacement extends Data.TaggedError("InvalidMentionPlacement")<{
  readonly start: number
  readonly end: number
}> {}

export interface FileMentionSearcher {
  readonly listFiles: (cwd: DirectoryPath, request: {
    readonly glob?: string | undefined
    readonly limit: number
  }) => Effect.Effect<ReadonlyArray<string>, TraversalError>
  readonly searchMentions: (cwd: DirectoryPath, request: {
    readonly query: string
    readonly limit: number
    readonly visibleLimit: number
    readonly includeRecent: boolean
    readonly recent: ReadonlyArray<string>
  }) => Effect.Effect<SearchMentionsResult, TraversalError>
  readonly searchDirectories: (request: {
    readonly query: string
    readonly limit: number
  }) => Effect.Effect<SearchDirectoriesResult>
  readonly readFile: (cwd: DirectoryPath, request: {
    readonly path: string
    readonly format: "text" | "base64"
    readonly offset: number
    readonly limit: Option.Option<number>
  }) => Effect.Effect<ReadFileResult, ReadHostFileError>
  readonly listDirectory: (cwd: DirectoryPath, request: {
    readonly path: string
  }) => Effect.Effect<FolderListing, TraversalError | InvalidDirectoryPath>
  readonly writeFile: (cwd: DirectoryPath, request: {
    readonly path: string
    readonly content: string
    readonly baseSha256: string
  }) => Effect.Effect<void, WriteHostFileError>
  readonly checkFileExists: (
    cwd: DirectoryPath,
    path: string,
  ) => Effect.Effect<boolean, InvalidDirectoryPath>
  readonly resolvePath: (cwd: DirectoryPath, request: {
    readonly path: string
    readonly checkExists: boolean
  }) => Effect.Effect<ResolvePathResult, InvalidDirectoryPath>
  readonly watchFile: (
    cwd: DirectoryPath,
    path: string,
  ) => Stream.Stream<WatchFileEvent, InvalidDirectoryPath>
  readonly collectMentionOccurrences: (input: {
    readonly cwd: DirectoryPath
    readonly scratchpadPath: string
    readonly content: string
    readonly provided: ReadonlyArray<RawMentionOccurrence>
  }) => Effect.Effect<ReadonlyArray<RawMentionOccurrence>, InvalidMentionPlacement>
}

export const FileMentionSearcher = Context.GenericTag<FileMentionSearcher>(
  "acn/FileMentionSearcher",
)

// ---------------------------------------------------------------------------
// Pure candidate helpers
// ---------------------------------------------------------------------------

/** The SHA-256 (hex) of text as UTF-8, which is how a client names the version of a file it edited. */
const sha256 = (text: string) => createHash("sha256").update(text, "utf8").digest("hex")

const TRAILING_PUNCTUATION = new Set([".", ",", ";", "!", "?", ")", "]", "}"])

const BINARY_EXTENSIONS = new Set([
  ".exe", ".dll", ".so", ".o", ".pyc", ".class", ".jar", ".zip", ".tar", ".gz", ".bin", ".dat",
  ".db", ".sqlite", ".woff", ".woff2", ".ttf", ".eot", ".ico", ".mp3", ".mp4", ".mov", ".avi",
])

const IMAGE_EXTENSIONS = new Set([".png", ".jpg", ".jpeg", ".gif", ".webp"])

function globToRegExp(glob: string): RegExp {
  const escaped = glob
    .replace(/\*\*/g, "<<<GLOBSTAR>>>")
    .replace(/\./g, "\\.")
    .replace(/\*/g, "[^/]*")
    .replace(/<<<GLOBSTAR>>>/g, ".*")
    .replace(/\?/g, ".")
  return new RegExp(`^${escaped}$`)
}

function extensionOf(path: string): string {
  const name = path.slice(path.lastIndexOf("/") + 1)
  const dot = name.lastIndexOf(".")
  return dot <= 0 ? "" : name.slice(dot).toLowerCase()
}

function shouldKeepMentionPath(path: string): boolean {
  const extension = extensionOf(path)
  if (!extension) return true
  if (IMAGE_EXTENSIONS.has(extension)) return true
  return !BINARY_EXTENSIONS.has(extension)
}

function baseOf(path: string): string {
  const normalized = path.endsWith("/") ? path.slice(0, -1) : path
  const separator = normalized.lastIndexOf("/")
  return separator >= 0 ? normalized.slice(separator + 1) : normalized
}

function isSubsequence(query: string, text: string): boolean {
  if (!query) return true
  let queryIndex = 0
  let textIndex = 0
  while (queryIndex < query.length && textIndex < text.length) {
    if (query[queryIndex] === text[textIndex]) queryIndex++
    textIndex++
  }
  return queryIndex === query.length
}

/** Folders of generated files skipped wherever they are. */
const SKIPPED = ["!**/node_modules/**", "!**/dist/**", "!**/.git/**"]

/** The system's application data in the home folder, which holds caches rather than the user's files. */
const HOME_APPLICATION_DATA = ["!/Library/**", "!/AppData/**"]

/** How deep an empty mention query looks for nearby paths. */
const NEARBY_DEPTH = 2

/** A query as literal glob text, so characters such as `*`, `[` or `{` match only themselves. */
const escapeGlob = (text: string) => text.replace(/[\\*?[\]{}!]/g, (char) => `\\${char}`)

/** How many folders deep a relative path is, to prefer nearer paths among equal matches. */
const depthOf = (path: string) => path.split("/").filter(Boolean).length

function rankMentionPath(path: string, queryLower: string): number {
  const base = baseOf(path).toLowerCase()
  const full = path.toLowerCase()
  if (base.startsWith(queryLower)) return 0
  if (full.includes(queryLower)) return 1
  if (isSubsequence(queryLower, full)) return 2
  return 999
}

function collectMentionDirectories(paths: ReadonlyArray<string>): string[] {
  const directories = new Set<string>()
  for (const filePath of paths) {
    const parts = filePath.split("/").filter(Boolean)
    if (parts.length <= 1) continue
    let current = ""
    for (let index = 0; index < parts.length - 1; index++) {
      current += `${parts[index]}/`
      directories.add(current)
    }
  }
  return [...directories].sort((left, right) => left.localeCompare(right))
}

interface LineRange {
  readonly start: number
  readonly end: number
}

function expandLineRange(lineRange: LineRange): LineRange {
  if (lineRange.start !== lineRange.end) return lineRange
  return { start: Math.max(1, lineRange.start - 10), end: lineRange.end + 10 }
}

function parsePathAndRange(raw: string): { readonly path: string; readonly lineRange?: LineRange } {
  if (raw.endsWith(":")) return { path: raw.slice(0, -1) }
  const rangeMatch = raw.match(/:([\d]+)(?:-([\d]+))?$/)
  if (!rangeMatch || rangeMatch.index === 1 || rangeMatch[1] === undefined) return { path: raw }
  const start = Number.parseInt(rangeMatch[1], 10)
  const end = rangeMatch[2] !== undefined ? Number.parseInt(rangeMatch[2], 10) : start
  if (!Number.isFinite(start) || !Number.isFinite(end) || start < 1 || end < 1 || end < start) {
    return { path: raw }
  }
  return { path: raw.slice(0, rangeMatch.index), lineRange: expandLineRange({ start, end }) }
}

function toMentionFileCandidate(path: string, lineRange?: LineRange): MentionCandidate {
  return {
    path,
    kind: "file",
    contentType: "text",
    warning: false,
    ...(lineRange ? { lineRange } : {}),
  }
}

function toMentionDirectoryCandidate(path: string): MentionCandidate {
  return { path, kind: "directory", contentType: "directory", warning: false }
}

function isPathPrefix(query: string): boolean {
  return query.startsWith("/")
    || query.startsWith("~")
    || query.startsWith(".")
    || query.includes("/")
}

// ---------------------------------------------------------------------------
// Pure mention-text helpers
// ---------------------------------------------------------------------------

function looksFileLike(raw: string): boolean {
  return raw.includes("/")
    || raw.includes(".")
    || raw.includes("~")
    || /:\d+(?:-\d+)?$/.test(raw)
}

function maskCode(text: string): string {
  // Mention placements use JavaScript string offsets (UTF-16 code units).
  // split("") preserves that coordinate system; spreading would collapse
  // surrogate pairs and shift every span after an astral character.
  const chars = text.split("")
  let index = 0
  let inFence = false
  let lineStart = true

  while (index < chars.length) {
    if (lineStart) {
      const rest = chars.slice(index).join("")
      if (/^([ \t]*)(```|~~~)/.test(rest)) inFence = !inFence
    }
    if (inFence) {
      if (chars[index] !== "\n") chars[index] = " "
      lineStart = chars[index] === "\n"
      index++
      continue
    }
    if (chars[index] === "`") {
      const start = index
      index++
      while (index < chars.length && chars[index] !== "`") index++
      if (index < chars.length) {
        for (let masked = start; masked <= index; masked++) {
          if (chars[masked] !== "\n") chars[masked] = " "
        }
        index++
        continue
      }
    }
    lineStart = chars[index] === "\n"
    index++
  }
  return chars.join("")
}

function stripTrailingPunctuation(raw: string): string {
  let value = raw
  while (value.length > 0 && TRAILING_PUNCTUATION.has(value[value.length - 1] ?? "")) {
    value = value.slice(0, -1)
  }
  return value
}

interface InlineMentionCandidate {
  readonly raw: string
  readonly start: number
  readonly end: number
}

function extractInlineMentionCandidates(text: string): InlineMentionCandidate[] {
  const masked = maskCode(text)
  const candidates: InlineMentionCandidate[] = []
  const regex = /(^|[\s([{])@([^\s<>"'`]+)/g
  let match: RegExpExecArray | null
  while ((match = regex.exec(masked)) !== null) {
    const raw = match[2]
    if (!raw || !looksFileLike(raw)) continue
    const start = match.index + (match[1]?.length ?? 0)
    const stripped = stripTrailingPunctuation(raw)
    candidates.push({ raw, start, end: start + 1 + stripped.length })
  }
  return candidates
}

function expandExplicitMentionRange(mention: MentionAttachment): MentionAttachment {
  if (mention.type !== "mention_file_range") return mention
  const range = expandLineRange({ start: mention.startLine, end: mention.endLine })
  return { ...mention, startLine: range.start, endLine: range.end }
}

function overlaps(start: number, end: number, otherStart: number, otherEnd: number): boolean {
  return start < otherEnd && otherStart < end
}

type InlineOccurrence = RawMentionOccurrence & {
  readonly placement: { readonly _tag: "inline"; readonly start: number; readonly end: number }
}

const isInline = (occurrence: RawMentionOccurrence): occurrence is InlineOccurrence =>
  occurrence.placement._tag === "inline"

const validateProvidedOccurrences = (
  content: string,
  provided: ReadonlyArray<RawMentionOccurrence>,
): Effect.Effect<ReadonlyArray<RawMentionOccurrence>, InvalidMentionPlacement> =>
  Effect.gen(function* () {
    const inline = provided.filter(isInline).sort(
      (left, right) => left.placement.start - right.placement.start,
    )
    let previousEnd = -1
    for (const occurrence of inline) {
      const { start, end } = occurrence.placement
      if (
        !Number.isInteger(start) || !Number.isInteger(end)
        || start < 0 || end <= start || end > content.length
        || start < previousEnd
        || !content.slice(start, end).startsWith(occurrence.attachment.type === "mention_skill" ? "$" : "@")
      ) {
        return yield* new InvalidMentionPlacement({ start, end })
      }
      previousEnd = end
    }
    return [...inline, ...provided.filter((item) => item.placement._tag === "trailing")]
  })

export const FileMentionSearcherLive: Layer.Layer<
  FileMentionSearcher,
  never,
  FileSystemManager | CommandExecutor.CommandExecutor | Path.Path
> = Layer.effect(
  FileMentionSearcher,
  Effect.gen(function* () {
    const fileSystem = yield* FileSystemManager
    const executor = yield* CommandExecutor.CommandExecutor
    const paths = yield* Path.Path
    // Relative directory-picker queries resolve against the agent host cwd,
    // matching the existing product behavior of that host-wide surface.
    const hostBase = yield* fileSystem.normalizeDirectory(process.cwd()).pipe(Effect.orDie)

    /**
     * Up to `limit` paths under `cwd`, relative to it, as ripgrep finds them. Globs narrow the walk inside
     * ripgrep, and reading stops at the limit, which ends the process, so a large folder such as the home
     * folder costs one bounded walk. ripgrep is an optional accelerator: if it cannot run, the fallback walk
     * is used. Its exit status is not consulted, since unreadable folders make it report an error while
     * every path it could read is still valid.
     */
    const ripgrepPaths = (
      cwd: DirectoryPath,
      request: { readonly globs: ReadonlyArray<string>; readonly maxDepth?: number; readonly limit: number },
    ): Effect.Effect<Option.Option<ReadonlyArray<string>>> =>
      Effect.gen(function* () {
        const rgPath = yield* Effect.tryPromise(() => resolveRgPath())
        const command = Command.make(
          rgPath,
          "--files",
          ...(request.maxDepth === undefined ? [] : ["--max-depth", String(request.maxDepth)]),
          ...request.globs.flatMap((glob) => ["--iglob", glob]),
          // Exclusions come last, in the same kind of flag: ripgrep follows the last matching glob only among
          // globs of one kind, so an exclusion given with -g does not override a match from --iglob.
          ...SKIPPED.flatMap((glob) => ["--iglob", glob]),
          ...(paths.resolve(cwd) === paths.resolve(homedir()) ? HOME_APPLICATION_DATA.flatMap((glob) => ["--iglob", glob]) : []),
          cwd,
        ).pipe(Command.workingDirectory(cwd))
        const lines = yield* Effect.scoped(executor.start(command).pipe(
          Effect.flatMap((process) => process.stdout.pipe(
            Stream.decodeText(),
            Stream.splitLines,
            Stream.filter((line) => line.trim().length > 0),
            Stream.take(request.limit),
            Stream.runCollect,
          )),
        ))
        return Option.some(Chunk.toReadonlyArray(lines).map((line) => paths.relative(cwd, line.trim())))
      }).pipe(
        Effect.catchAllCause(() => Effect.succeed(Option.none())),
      )

    const walkPaths = (cwd: DirectoryPath, limit: number) =>
      fileSystem.openDirectory(cwd).pipe(Effect.flatMap((open) => open.walkFiles({ limit })))

    const listFiles = Effect.fn("acn.file-mention-searcher.list-files")(function* (
      cwd: DirectoryPath,
      request: { readonly glob?: string | undefined; readonly limit: number },
    ) {
      const viaRipgrep = yield* ripgrepPaths(cwd, { globs: request.glob === undefined ? [] : [request.glob], limit: request.limit })
      if (Option.isSome(viaRipgrep)) return viaRipgrep.value
      const entries = yield* walkPaths(cwd, request.limit)
      const filtered = request.glob !== undefined
        ? entries.filter((entry) => globToRegExp(request.glob ?? "").test(entry))
        : entries
      return filtered.slice(0, request.limit)
    })

    /** Paths a mention query could name: those whose name, or a folder on whose path, contains it; near ones when it is empty. */
    const mentionPaths = Effect.fn("acn.file-mention-searcher.mention-paths")(function* (
      cwd: DirectoryPath,
      queryLower: string,
      limit: number,
    ) {
      const pattern = escapeGlob(queryLower)
      const request = queryLower.length === 0
        ? { globs: [], maxDepth: NEARBY_DEPTH, limit }
        : { globs: [queryLower.includes("/") ? `**/*${pattern}*` : `*${pattern}*`, `**/*${pattern}*/**`], limit }
      const viaRipgrep = yield* ripgrepPaths(cwd, request)
      if (Option.isSome(viaRipgrep)) return viaRipgrep.value
      return yield* walkPaths(cwd, limit)
    })

    const directoryLabel = (path: string): string => {
      const base = paths.basename(path)
      return base.length > 0 ? base : path
    }

    const isDirectory = (path: string): Effect.Effect<boolean> =>
      Effect.suspend(() => fileSystem.inspectPath(AbsolutePathSchema.make(path))).pipe(
        Effect.map((inspection) => inspection._tag === "directory"),
      )

    /** Lexical prefix containment (used for mention resolution allowances). */
    const isUnderPrefix = (absolute: string, prefix: string): boolean => {
      const relative = paths.relative(prefix, absolute)
      return relative === "" || (relative !== ".." && !relative.startsWith(`..${paths.sep}`))
    }

    const resolveInlineMention = (
      cwd: DirectoryPath,
      scratchpadPath: string,
      candidate: string,
    ): Effect.Effect<MentionAttachment | null> =>
      Effect.gen(function* () {
        const attempts = [candidate]
        const stripped = stripTrailingPunctuation(candidate)
        if (stripped !== candidate) attempts.push(stripped)

        for (const attempt of attempts) {
          const parsed = parsePathAndRange(attempt)
          if (!parsed.path || !looksFileLike(parsed.path)) continue
          const resolved = yield* fileSystem.resolveHostPath(cwd, parsed.path, {
            expandHome: true,
          }).pipe(Effect.option)
          if (Option.isNone(resolved)) continue
          const allowed = isUnderPrefix(resolved.value, cwd)
            || (scratchpadPath !== "" && isUnderPrefix(resolved.value, scratchpadPath))
          if (!allowed) continue
          const inspection = yield* fileSystem.inspectPath(resolved.value)
          if (inspection._tag === "directory") {
            return { type: "mention_directory", path: parsed.path }
          }
          if (inspection._tag === "file") {
            return parsed.lineRange !== undefined
              ? {
                  type: "mention_file_range",
                  path: parsed.path,
                  startLine: parsed.lineRange.start,
                  endLine: parsed.lineRange.end,
                }
              : { type: "mention_file", path: parsed.path }
          }
        }
        return null
      })

    return FileMentionSearcher.of({
      listFiles,

      searchMentions: Effect.fn("acn.file-mention-searcher.search-mentions")(function* (
        cwd,
        request,
      ) {
        const parsed = parsePathAndRange(request.query)
        const queryLower = parsed.path.toLowerCase()
        const fileLimit = Math.max(request.limit * 25, 1000)
        const files = (yield* mentionPaths(cwd, queryLower, fileLimit)).filter(shouldKeepMentionPath)
        const directories = collectMentionDirectories(files)
        const allCandidates: MentionCandidate[] = [
          ...files.map((path) => toMentionFileCandidate(path, parsed.lineRange)),
          ...directories.map(toMentionDirectoryCandidate),
        ]
        // Recently mentioned paths that still exist and match the query come first, newest first.
        const recentCandidates: MentionCandidate[] = []
        for (const path of request.includeRecent ? request.recent : []) {
          if (recentCandidates.length >= request.visibleLimit) break
          if (recentCandidates.some((item) => item.path === path)) continue
          if (queryLower && rankMentionPath(path, queryLower) >= 999) continue
          const inspection = yield* fileSystem.resolveHostPath(cwd, path, { expandHome: true }).pipe(
            Effect.flatMap((absolute) => fileSystem.inspectPath(absolute)),
            Effect.orElseSucceed(() => ({ _tag: "missing" as const })),
          )
          if (inspection._tag === "file") recentCandidates.push(toMentionFileCandidate(path, parsed.lineRange))
          else if (inspection._tag === "directory") recentCandidates.push(toMentionDirectoryCandidate(path))
        }
        const recentSet = new Set(recentCandidates.map((item) => item.path))

        if (!queryLower) {
          const rest = allCandidates
            .filter((item) => !recentSet.has(item.path))
            .sort((left, right) => left.path.localeCompare(right.path))
            .slice(0, request.limit)
          const ranked = [...recentCandidates, ...rest]
          const candidates = ranked.slice(0, request.visibleLimit)
          const visibleRecent = candidates.filter((item) => recentSet.has(item.path))
          return {
            query: parsed.path,
            ...(parsed.lineRange ? { lineRange: parsed.lineRange } : {}),
            candidates,
            recentCandidates: visibleRecent,
            overflowCount: Math.max(0, ranked.length - request.visibleLimit),
          }
        }

        const matched = allCandidates
          .filter((candidate) => !recentSet.has(candidate.path))
          .map((candidate) => ({ candidate, rank: rankMentionPath(candidate.path, queryLower) }))
          .filter((entry) => entry.rank < 999)
          .sort((left, right) =>
            (left.rank - right.rank) || (depthOf(left.candidate.path) - depthOf(right.candidate.path))
            || left.candidate.path.localeCompare(right.candidate.path))
          .slice(0, request.limit)
          .map((entry) => entry.candidate)
        const ranked = [...recentCandidates, ...matched]

        return {
          query: parsed.path,
          ...(parsed.lineRange ? { lineRange: parsed.lineRange } : {}),
          candidates: ranked.slice(0, request.visibleLimit),
          recentCandidates: ranked.slice(0, request.visibleLimit).filter((item) => recentSet.has(item.path)),
          overflowCount: Math.max(0, ranked.length - request.visibleLimit),
        }
      }),

      searchDirectories: Effect.fn("acn.file-mention-searcher.search-directories")(function* (
        request,
      ) {
        const trimmed = request.query.trim()
        const candidates: DirectoryCandidate[] = []
        const seen = new Set<string>()
        const push = (candidate: DirectoryCandidate) => {
          if (seen.has(candidate.path)) return
          seen.add(candidate.path)
          candidates.push(candidate)
        }

        if (trimmed && isPathPrefix(trimmed)) {
          const exact = yield* fileSystem.resolveHostPath(hostBase, trimmed, {
            expandHome: true,
          }).pipe(Effect.option)
          if (Option.isSome(exact) && (yield* isDirectory(exact.value))) {
            push({ path: exact.value, label: directoryLabel(exact.value), source: "exact" })
          }
        }

        if (candidates.length < request.limit && trimmed && isPathPrefix(trimmed)) {
          const expanded = yield* fileSystem.resolveHostPath(hostBase, trimmed, {
            expandHome: true,
          }).pipe(Effect.option)
          if (Option.isSome(expanded)) {
            const parent = trimmed.endsWith("/")
              ? expanded.value
              : AbsolutePathSchema.make(paths.dirname(expanded.value))
            const fragment = trimmed.endsWith("/")
              ? ""
              : paths.basename(expanded.value).toLowerCase()
            const listing = yield* fileSystem.listHostSubdirectories(parent)
            if (listing._tag === "listed") {
              const ranked = listing.names
                .map((name) => {
                  const nameLower = name.toLowerCase()
                  const rank = !fragment
                    ? 1
                    : nameLower.startsWith(fragment)
                      ? 0
                      : nameLower.includes(fragment)
                        ? 2
                        : 999
                  return { name, rank }
                })
                .filter((entry) => entry.rank < 999)
                .sort((left, right) =>
                  (left.rank - right.rank) || left.name.localeCompare(right.name))
                .slice(0, request.limit - candidates.length)
              for (const entry of ranked) {
                const path = paths.join(parent, entry.name)
                push({ path, label: directoryLabel(path), source: "filesystem" })
                if (candidates.length >= request.limit) break
              }
            }
          }
        }

        return { query: request.query, candidates: candidates.slice(0, request.limit) }
      }),

      readFile: Effect.fn("acn.file-mention-searcher.read-file")(function* (cwd, request) {
        const absolute = yield* fileSystem.resolveHostPath(cwd, request.path, { expandHome: true })
        const bytes = yield* fileSystem.readHostFile(absolute)
        const start = Math.min(bytes.length, Math.max(0, request.offset))
        const rest = bytes.subarray(start)
        // A page of text ends after its last whole line, so no line or character is split between pages.
        const length = Option.match(request.limit, {
          onNone: () => rest.length,
          onSome: (limit) => {
            if (rest.length <= limit) return rest.length
            const newline = request.format === "text" ? rest.lastIndexOf(10, Math.max(0, limit - 1)) : -1
            return newline >= 0 ? newline + 1 : Math.max(1, limit)
          },
        })
        const slice = rest.subarray(0, length)
        return {
          path: request.path,
          content: request.format === "base64"
            ? Buffer.from(slice).toString("base64")
            : new TextDecoder().decode(slice),
          format: request.format,
          size: bytes.length,
          next: length < rest.length ? Option.some(start + length) : Option.none(),
        }
      }),

      listDirectory: Effect.fn("acn.file-mention-searcher.list-directory")(function* (cwd, request) {
        const absolute = yield* fileSystem.resolveHostPath(cwd, request.path, { expandHome: true })
        const opened = yield* fileSystem.openDirectory(yield* fileSystem.normalizeDirectory(absolute))
        const entries = yield* opened.listDirectory(RelativePathSchema.make("")).pipe(
          Effect.mapError((error) => error._tag === "FileAccessDenied" ? new DirectoryAccessDenied({ path: absolute })
            : error._tag === "DirectoryNotFound" || error._tag === "PathNotDirectory" || error._tag === "FileSystemUnavailable" ? error
            : new FileSystemUnavailable({ path: absolute })),
        )
        return {
          path: absolute,
          entries: entries
            .map((entry) => ({ name: entry.name, kind: entry.kind, hidden: entry.name.startsWith(".") }))
            .sort((left, right) => left.kind === right.kind
              ? left.name.localeCompare(right.name, undefined, { sensitivity: "base", numeric: true })
              : left.kind === "directory" ? -1 : 1),
        }
      }),

      writeFile: Effect.fn("acn.file-mention-searcher.write-file")(function* (cwd, request) {
        const absolute = yield* fileSystem.resolveHostPath(cwd, request.path, { expandHome: true })
        const parent = yield* fileSystem.normalizeDirectory(paths.dirname(absolute))
        const name = RelativePathSchema.make(paths.basename(absolute))
        const opened = yield* fileSystem.openDirectory(parent).pipe(
          Effect.mapError((error) => error._tag === "FileSystemUnavailable" ? error
            : error._tag === "DirectoryAccessDenied" ? new FileAccessDenied({ path: absolute })
            : new FileNotFound({ path: absolute })),
        )
        const current = (bytes: Uint8Array) => {
          try {
            return Option.some(new TextDecoder("utf-8", { fatal: true }).decode(bytes))
          } catch {
            return Option.none<string>()
          }
        }
        const asFileError = (error: ResolveContainedPathError | FileChangedOnDisk) =>
          error._tag === "DirectoryNotFound" || error._tag === "PathNotDirectory" ? new FileNotFound({ path: absolute }) : error
        const original = yield* opened.readFile(name).pipe(Effect.mapError(asFileError))
        const text = current(original)
        if (Option.isNone(text)) return yield* new FileNotEditable({ path: absolute })
        // The text keeps the file's own line endings and byte-order mark, which the editor never shows.
        const crlf = /\r\n/.test(text.value) && !/(^|[^\r])\n/.test(text.value)
        const bom = original[0] === 0xef && original[1] === 0xbb && original[2] === 0xbf
        const content = crlf ? request.content.replace(/\r?\n/g, "\r\n") : request.content
        const bytes = new TextEncoder().encode(content)
        const metadata = yield* opened.stat(name)
        const unchanged = opened.readFile(name).pipe(
          Effect.mapError(asFileError),
          Effect.flatMap((latest) => Option.exists(current(latest), (latestText) => sha256(latestText) === request.baseSha256)
            ? Effect.void
            : Effect.fail(new FileChangedOnDisk({ path: absolute }))),
        )
        yield* opened.writeFileAtomic(name, bom ? new Uint8Array([0xef, 0xbb, 0xbf, ...bytes]) : bytes, {
          ...(metadata._tag === "file" ? { mode: metadata.mode } : {}),
          guard: unchanged,
        }).pipe(Effect.mapError(asFileError))
      }),

      checkFileExists: Effect.fn("acn.file-mention-searcher.check-file-exists")(function* (
        cwd,
        path,
      ) {
        const absolute = yield* fileSystem.resolveHostPath(cwd, path, { expandHome: true })
        const inspection = yield* fileSystem.inspectPath(absolute)
        return inspection._tag === "file"
          || inspection._tag === "directory"
          || inspection._tag === "other"
      }),

      resolvePath: Effect.fn("acn.file-mention-searcher.resolve-path")(function* (cwd, request) {
        const absolute = yield* fileSystem.resolveHostPath(cwd, request.path, { expandHome: true })
        if (!request.checkExists) {
          return { resolved: absolute, exists: false, isDirectory: false }
        }
        const inspection = yield* fileSystem.inspectPath(absolute)
        return {
          resolved: absolute,
          exists: inspection._tag === "file"
            || inspection._tag === "directory"
            || inspection._tag === "other",
          isDirectory: inspection._tag === "directory",
        }
      }),

      watchFile: (cwd, path) => Stream.unwrap(
        fileSystem.resolveHostPath(cwd, path, { expandHome: true }).pipe(
          Effect.map((absolute) => {
            const display = paths.relative(cwd, absolute) || path
            return fileSystem.watchHostFile(absolute).pipe(
              Stream.map((event): WatchFileEvent => ({ event: event._tag, path: display })),
            )
          }),
        ),
      ),

      collectMentionOccurrences: Effect.fn("acn.file-mention-searcher.collect-mention-occurrences")(
        function* (input) {
          const validated = (yield* validateProvidedOccurrences(input.content, input.provided))
            .map((occurrence) => ({
              ...occurrence,
              attachment: expandExplicitMentionRange(occurrence.attachment),
            }))
          const inline = validated.filter(isInline)
          const discovered: InlineOccurrence[] = []

          for (const candidate of extractInlineMentionCandidates(input.content)) {
            const taken = inline.some((occurrence) => overlaps(
              candidate.start,
              candidate.end,
              occurrence.placement.start,
              occurrence.placement.end,
            ))
            if (taken) continue
            const resolved = yield* resolveInlineMention(
              input.cwd,
              input.scratchpadPath,
              candidate.raw,
            )
            if (resolved === null) continue
            discovered.push({
              occurrenceId: createId(),
              attachment: resolved,
              placement: { _tag: "inline", start: candidate.start, end: candidate.end },
            })
          }

          const orderedInline: RawMentionOccurrence[] = [...inline, ...discovered]
            .sort((left, right) => left.placement.start - right.placement.start)
          const trailing = validated.filter((item) => item.placement._tag === "trailing")
          return [...orderedInline, ...trailing]
        },
      ),
    })
  }),
)

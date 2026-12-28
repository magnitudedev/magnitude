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
  type MentionCandidate,
  type PathNotDirectory,
  type PathNotFile,
  type ReadFileResult,
  type ResolvePathResult,
  type SearchDirectoriesResult,
  type SearchMentionsResult,
  type WatchFileEvent,
} from "@magnitudedev/acn-protocol"
import { createHash } from "node:crypto"
import { homedir } from "node:os"
import { resolveRgPath } from "@magnitudedev/ripgrep"
import { Chunk, Context, Effect, Layer, Option, Stream } from "effect"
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
}

export const FileMentionSearcher = Context.GenericTag<FileMentionSearcher>(
  "acn/FileMentionSearcher",
)

// ---------------------------------------------------------------------------
// Pure candidate helpers
// ---------------------------------------------------------------------------

/** The SHA-256 (hex) of text as UTF-8, which is how a client names the version of a file it edited. */
const sha256 = (text: string) => createHash("sha256").update(text, "utf8").digest("hex")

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

/** Folders of generated files pruned wherever they appear. */
const SKIPPED = ["!node_modules/", "!dist/", "!.git/"]
const SKIPPED_DIR_NAMES = new Set(["node_modules", "dist", ".git"])

/**
 * Top-level home folders never descended into during an implicit home-wide walk: system caches, media
 * libraries, and OS-managed personal folders whose traversal triggers macOS permission prompts.
 * An explicit path prefix (such as `Downloads/` or `Pictures/`) roots the search inside that folder instead.
 */
const HOME_SYSTEM_AND_MEDIA = [
  "Library",
  "AppData",
  "Applications",
  "Movies",
  "Music",
  "Pictures",
  "Public",
  ".Trash",
  "$Recycle.Bin",
] as const

const HOME_PROTECTED_USER_FOLDERS = [
  "Desktop",
  "Documents",
  "Downloads",
] as const

const HOME_IMPLICIT_SKIPPED_NAMES = [
  ...HOME_SYSTEM_AND_MEDIA,
  ...HOME_PROTECTED_USER_FOLDERS,
] as const

const HOME_IMPLICIT_SKIPPED = HOME_IMPLICIT_SKIPPED_NAMES.map((name) => `!/${name}/`)
const HOME_IMPLICIT_SKIPPED_SET = new Set(HOME_IMPLICIT_SKIPPED_NAMES.map((name) => name.toLowerCase()))
const HOME_HIDDEN_FROM_EMPTY = new Set(HOME_SYSTEM_AND_MEDIA.map((name) => name.toLowerCase()))
const HOME_SYSTEM_HIDDEN = new Set(["library", "appdata", ".trash", "$recycle.bin"])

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

export const makeFileMentionSearcherLayer = (
  homeDirectory: string = homedir(),
): Layer.Layer<
  FileMentionSearcher,
  never,
  FileSystemManager | CommandExecutor.CommandExecutor | Path.Path
> => Layer.effect(
  FileMentionSearcher,
  Effect.gen(function* () {
    const fileSystem = yield* FileSystemManager
    const executor = yield* CommandExecutor.CommandExecutor
    const paths = yield* Path.Path
    const resolvedHome = paths.resolve(homeDirectory)
    const isHome = (directory: DirectoryPath) =>
      process.platform === "win32" || process.platform === "darwin"
        ? paths.resolve(directory).toLowerCase() === resolvedHome.toLowerCase()
        : paths.resolve(directory) === resolvedHome
    // Relative directory-picker queries resolve against the agent host cwd,
    // matching the existing product behavior of that host-wide surface.
    const hostBase = yield* fileSystem.normalizeDirectory(process.cwd()).pipe(Effect.orDie)

    /**
     * Up to `limit` paths under `cwd`, relative to it, as ripgrep finds them. Globs narrow the walk inside
     * ripgrep, and reading stops at the limit, which ends the process, so a large folder such as the home
     * folder costs one bounded walk. Passing `.` lets rooted exclusions (`!/Desktop/`) prune top-level folders
     * before `opendir`, avoiding OS permission prompts. ripgrep is an optional accelerator: if it cannot run,
     * the fallback walk is used. Its exit status is not consulted, since unreadable folders make it report an
     * error while every path it could read is still valid.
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
          ...(isHome(cwd) ? HOME_IMPLICIT_SKIPPED.flatMap((glob) => ["--iglob", glob]) : []),
          ".",
        ).pipe(Command.workingDirectory(cwd))
        const lines = yield* Effect.scoped(executor.start(command).pipe(
          // Warnings nobody reads fill the pipe and block ripgrep.
          Effect.tap((process) => Effect.forkScoped(Stream.runDrain(process.stderr))),
          Effect.flatMap((process) => process.stdout.pipe(
            Stream.decodeText(),
            Stream.splitLines,
            Stream.filter((line) => line.trim().length > 0),
            Stream.take(request.limit),
            Stream.runCollect,
          )),
        ))
        return Option.some(
          Chunk.toReadonlyArray(lines).map((line) => line.trim().replace(/\\/g, "/").replace(/^\.\//, "")),
        )
      }).pipe(
        Effect.catchAllCause(() => Effect.succeed(Option.none())),
      )

    const walkPaths = (cwd: DirectoryPath, limit: number) =>
      fileSystem.openDirectory(cwd).pipe(
        Effect.flatMap((open) => open.walkFiles({
          limit,
          skipDirs: SKIPPED_DIR_NAMES,
          ...(isHome(cwd) ? { skipTopLevel: HOME_IMPLICIT_SKIPPED_SET } : {}),
        })),
      )

    const listDirectEntries = (directory: DirectoryPath) =>
      fileSystem.openDirectory(directory).pipe(
        Effect.flatMap((open) => open.listDirectory(RelativePathSchema.make(""))),
        Effect.catchAll(() => Effect.succeed([] as const)),
      )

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

    /**
     * Resolves an explicit leading folder prefix in a mention query (such as `Downloads/budget` or
     * `~/Pictures/shot`) by matching each directory segment against depth-1 listings. Only named
     * folders are entered, so untouched siblings never trigger OS permission prompts.
     */
    const resolveExplicitPrefix = (cwd: DirectoryPath, normalizedPath: string) =>
      Effect.gen(function* () {
        if (!normalizedPath.includes("/") || normalizedPath.startsWith("/")) return Option.none()
        const parts = normalizedPath.split("/")
        const dirSegments = parts.slice(0, -1)
        let currentDir = cwd
        const matchedSegments: string[] = []
        for (const segment of dirSegments) {
          if (segment.length === 0 || segment === "." || segment === "..") break
          const entries = yield* listDirectEntries(currentDir)
          const segmentLower = segment.toLowerCase()
          const hit = entries.find((entry) => entry.kind === "directory" && entry.name === segment)
            ?? entries.find((entry) => entry.kind === "directory" && entry.name.toLowerCase() === segmentLower)
          if (hit === undefined) break
          const nextDir = yield* fileSystem.normalizeDirectory(paths.join(currentDir, hit.name)).pipe(Effect.option)
          if (Option.isNone(nextDir)) break
          currentDir = nextDir.value
          matchedSegments.push(hit.name)
        }
        if (matchedSegments.length === 0) return Option.none()
        return Option.some({
          searchRoot: currentDir,
          prefix: `${matchedSegments.join("/")}/`,
          subQuery: parts.slice(matchedSegments.length).join("/"),
        })
      })

    const directoryLabel = (path: string): string => {
      const base = paths.basename(path)
      return base.length > 0 ? base : path
    }

    const isDirectory = (path: string): Effect.Effect<boolean> =>
      Effect.suspend(() => fileSystem.inspectPath(AbsolutePathSchema.make(path))).pipe(
        Effect.map((inspection) => inspection._tag === "directory"),
      )

    return FileMentionSearcher.of({
      listFiles,

      searchMentions: Effect.fn("acn.file-mention-searcher.search-mentions")(function* (
        cwd,
        request,
      ) {
        const parsed = parsePathAndRange(request.query)
        const slashNormalized = parsed.path.replace(/\\/g, "/")
        const effectivePath = isHome(cwd) && slashNormalized.startsWith("~/")
          ? slashNormalized.slice(2)
          : slashNormalized
        const queryLower = effectivePath.toLowerCase()
        const fileLimit = Math.max(request.limit * 25, 1000)

        // Recently mentioned paths that lie under `cwd`, still exist, and match the query come first, newest first.
        const recentCandidates: MentionCandidate[] = []
        for (const rawRecent of request.includeRecent ? request.recent : []) {
          if (recentCandidates.length >= request.visibleLimit) break
          const resolved = yield* fileSystem.resolveHostPath(cwd, rawRecent, { expandHome: true }).pipe(Effect.option)
          if (Option.isNone(resolved)) continue
          const relativeRaw = paths.relative(cwd, resolved.value).replace(/\\/g, "/")
          if (relativeRaw.length === 0 || relativeRaw.startsWith("..") || paths.isAbsolute(relativeRaw)) continue
          const candidatePath = rawRecent.endsWith("/") && !relativeRaw.endsWith("/") ? `${relativeRaw}/` : relativeRaw
          if (recentCandidates.some((item) => item.path === candidatePath || item.path === `${relativeRaw}/`)) continue
          if (queryLower && rankMentionPath(candidatePath, queryLower) >= 999) continue
          const inspection = yield* fileSystem.inspectPath(resolved.value).pipe(
            Effect.orElseSucceed(() => ({ _tag: "missing" as const })),
          )
          if (inspection._tag === "file") recentCandidates.push(toMentionFileCandidate(relativeRaw, parsed.lineRange))
          else if (inspection._tag === "directory") recentCandidates.push(toMentionDirectoryCandidate(candidatePath))
        }
        const recentSet = new Set(recentCandidates.map((item) => item.path))

        const scoped = yield* resolveExplicitPrefix(cwd, effectivePath)

        let allCandidates: MentionCandidate[]
        let rankTargetLower = queryLower
        let stripPrefix = ""

        if (Option.isSome(scoped)) {
          const { searchRoot, prefix, subQuery } = scoped.value
          const subQueryLower = subQuery.toLowerCase()
          rankTargetLower = subQueryLower
          stripPrefix = prefix
          const files = (yield* mentionPaths(searchRoot, subQueryLower, fileLimit).pipe(
            Effect.catchAll(() => Effect.succeed<ReadonlyArray<string>>([])),
          )).filter(shouldKeepMentionPath)
          const directories = collectMentionDirectories(files)
          const direct = yield* listDirectEntries(searchRoot)
          const seen = new Set<string>()
          allCandidates = []
          const addFile = (relative: string) => {
            const full = `${prefix}${relative}`
            if (seen.has(full)) return
            seen.add(full)
            allCandidates.push(toMentionFileCandidate(full, parsed.lineRange))
          }
          const addDir = (relative: string) => {
            const full = `${prefix}${relative}`
            if (seen.has(full)) return
            seen.add(full)
            allCandidates.push(toMentionDirectoryCandidate(full))
          }
          for (const entry of direct) {
            if (entry.name.startsWith(".") && !subQueryLower.startsWith(".")) continue
            if (entry.kind === "directory") {
              if (!SKIPPED_DIR_NAMES.has(entry.name.toLowerCase())) addDir(`${entry.name}/`)
            } else if (shouldKeepMentionPath(entry.name)) {
              addFile(entry.name)
            }
          }
          for (const file of files) addFile(file)
          for (const dir of directories) addDir(dir)
        } else if (isHome(cwd) && queryLower.length === 0) {
          // Depth-1 home listing avoids entering TCC-protected folders while keeping Desktop/Documents/Downloads visible.
          const direct = yield* listDirectEntries(cwd)
          allCandidates = []
          for (const entry of direct) {
            if (entry.name.startsWith(".")) continue
            if (HOME_HIDDEN_FROM_EMPTY.has(entry.name.toLowerCase())) continue
            if (entry.kind === "directory") {
              allCandidates.push(toMentionDirectoryCandidate(`${entry.name}/`))
            } else if (shouldKeepMentionPath(entry.name)) {
              allCandidates.push(toMentionFileCandidate(entry.name, parsed.lineRange))
            }
          }
        } else {
          const files = (yield* mentionPaths(cwd, queryLower, fileLimit)).filter(shouldKeepMentionPath)
          const directories = collectMentionDirectories(files)
          const seen = new Set<string>()
          allCandidates = []
          for (const file of files) {
            if (seen.has(file)) continue
            seen.add(file)
            allCandidates.push(toMentionFileCandidate(file, parsed.lineRange))
          }
          for (const dir of directories) {
            if (seen.has(dir)) continue
            seen.add(dir)
            allCandidates.push(toMentionDirectoryCandidate(dir))
          }
          if (isHome(cwd)) {
            // Include top-level home folder names (e.g. Downloads/, Desktop/) without descending into them.
            const direct = yield* listDirectEntries(cwd)
            for (const entry of direct) {
              if (entry.name.startsWith(".")) continue
              if (HOME_SYSTEM_HIDDEN.has(entry.name.toLowerCase())) continue
              if (entry.kind === "directory") {
                const dirPath = `${entry.name}/`
                if (!seen.has(dirPath)) {
                  seen.add(dirPath)
                  allCandidates.push(toMentionDirectoryCandidate(dirPath))
                }
              } else if (shouldKeepMentionPath(entry.name) && !seen.has(entry.name)) {
                seen.add(entry.name)
                allCandidates.push(toMentionFileCandidate(entry.name, parsed.lineRange))
              }
            }
          }
        }

        if (!rankTargetLower) {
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
          .map((candidate) => {
            const pathForRank = stripPrefix && candidate.path.startsWith(stripPrefix)
              ? candidate.path.slice(stripPrefix.length)
              : candidate.path
            return { candidate, pathForRank, rank: rankMentionPath(pathForRank, rankTargetLower) }
          })
          .filter((entry) => entry.rank < 999)
          .sort((left, right) =>
            (left.rank - right.rank) || (depthOf(left.pathForRank) - depthOf(right.pathForRank))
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
        // A link is written through to the file it points at, as reading it does.
        const absolute = yield* fileSystem.resolveHostPath(cwd, request.path, { expandHome: true }).pipe(
          Effect.flatMap(fileSystem.followLinks),
        )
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
    })
  }),
)

export const FileMentionSearcherLive: Layer.Layer<
  FileMentionSearcher,
  never,
  FileSystemManager | CommandExecutor.CommandExecutor | Path.Path
> = makeFileMentionSearcherLayer()

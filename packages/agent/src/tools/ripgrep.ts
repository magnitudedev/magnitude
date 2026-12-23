import { resolve } from "node:path"
import * as Command from "@effect/platform/Command"
import { CommandExecutor } from "@effect/platform/CommandExecutor"
import { Chunk, Duration, Effect, Fiber, Stream } from "effect"
import { resolveRgPath } from "@magnitudedev/ripgrep"
import { failure } from "./tool"

// Folders skipped wherever they appear: git internals, dependency trees, and recycle bins.
const SKIPPED = ["!.git/", "!node_modules/", "!.Trash/", "!$Recycle.Bin/"]

// Top-level home folders skipped when searching the home folder itself: caches and media libraries
// whose traversal triggers unrelated OS permission prompts. Explicit searches inside them still work.
const HOME_SKIPPED = [
  "!/Library/",
  "!/AppData/",
  "!/Applications/",
  "!/Movies/",
  "!/Music/",
  "!/Pictures/",
  "!/Public/",
]

const SEARCH_TIMEOUT = Duration.seconds(30)

const STDERR_KEPT = 2000

/**
 * Runs ripgrep and returns at most `limit + 1` lines of its output that `keep` accepts, stopping it once it has them, and
 * the paths it could not open. When it finds nothing because it failed (a bad pattern, say), the search fails with
 * ripgrep's own message.
 */
const sameDirectory = (left: string, right: string) =>
  process.platform === "win32" || process.platform === "darwin"
    ? resolve(left).toLowerCase() === resolve(right).toLowerCase()
    : resolve(left) === resolve(right)

export const ripgrep = (
  args: ReadonlyArray<string>,
  cwd: string,
  limit: number,
  homeDirectory?: string,
  keep: (line: string) => boolean = () => true,
) => Effect.gen(function* () {
  const executor = yield* CommandExecutor
  const rg = yield* Effect.tryPromise(() => resolveRgPath()).pipe(Effect.mapError(() => failure("Search is unavailable: ripgrep could not be started.")))
  const homeExclusions = homeDirectory !== undefined && sameDirectory(cwd, homeDirectory) ? HOME_SKIPPED : []
  // The skipped folders come last and as --iglob, as the search's own globs are: ripgrep applies every -g glob before
  // any --iglob one, and a later glob overrides an earlier one.
  const command = Command.make(
    rg,
    ...args,
    ...SKIPPED.flatMap((glob) => ["--iglob", glob]),
    ...homeExclusions.flatMap((glob) => ["--iglob", glob]),
  ).pipe(Command.workingDirectory(cwd))
  const lines = yield* Effect.scoped(Effect.gen(function* () {
    const process = yield* executor.start(command)
    // Drained throughout so a flood of warnings (unreadable folders) never blocks ripgrep.
    const stderr = yield* process.stderr.pipe(
      Stream.decodeText(),
      Stream.runFold("", (kept, text) => kept.length >= STDERR_KEPT ? kept : (kept + text).slice(0, STDERR_KEPT)),
      Effect.fork,
    )
    const found = Chunk.toReadonlyArray(yield* process.stdout.pipe(
      Stream.decodeText(),
      Stream.splitLines,
      Stream.filter((line) => line.length > 0 && keep(line)),
      Stream.take(limit + 1),
      Stream.runCollect,
    ))
    if (found.length > limit) return { lines: found, unreadable: [] }
    const code = yield* process.exitCode
    const warnings = code === 2 ? yield* Fiber.join(stderr) : ""
    // Kept text cut at the limit ends in a partial line, which is dropped.
    const cutAt = warnings.lastIndexOf("\n")
    const whole = warnings.length >= STDERR_KEPT && cutAt >= 0 ? warnings.slice(0, cutAt + 1) : warnings
    const messages = whole.split("\n").map((line) => line.replace(/^rg: /, "").trim()).filter((line) => line.length > 0)
    // A folder or file it could not open is a warning about that path; anything else (a bad pattern) is the search failing.
    const unreadable = messages.filter((line) => /\(os error \d+\)$/.test(line))
    if (code === 2 && found.length === 0 && unreadable.length < messages.length) {
      const message = messages.slice(0, 6).join("\n")
      return yield* Effect.fail(failure(`The search failed: ${message || "ripgrep reported an error."}`))
    }
    return { lines: found, unreadable: unreadable.map((line) => {
      const match = /^(.*): ([^:]*?)\.? \(os error \d+\)$/.exec(line)
      return match === null ? line : `${resolve(cwd, match[1]!)} (${match[2]!.toLowerCase()})`
    }) }
  })).pipe(
    Effect.timeoutFail({ duration: SEARCH_TIMEOUT, onTimeout: () => failure("The search took longer than 30 seconds.") }),
    Effect.mapError((error) => error._tag === "ToolFailure" ? error : failure(`The search failed: ${error.message}`)),
  )
  return lines
})

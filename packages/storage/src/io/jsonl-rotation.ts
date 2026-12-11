import { type PlatformError } from "@effect/platform/Error"
import * as FileSystem from "@effect/platform/FileSystem"
import { Effect } from "effect"
import { renameSync, statSync, unlinkSync } from "node:fs"

/**
 * Diagnostics JSONL files (`logs.jsonl`, `traces.jsonl`) are append-only and were
 * never capped: a long-running `magnitude serve` grows them until writes start
 * failing with ENOSPC. Each file is bounded to one live file plus a single
 * rotated copy, so the pair costs at most twice this budget.
 */
export const JSONL_FILE_MAX_BYTES = 10 * 1024 * 1024

/** The single rotated copy kept for `filePath`. A second rotation replaces it. */
export const rotatedJsonLinesFile = (filePath: string): string =>
  `${filePath}.1`

const overflows = (currentBytes: number, incomingBytes: number): boolean =>
  currentBytes > 0 && currentBytes + incomingBytes > JSONL_FILE_MAX_BYTES

/**
 * Rotate `filePath` to `<filePath>.1` when the next append would take it past
 * the cap. Rotation is a rename, so the append that follows stays O(1).
 */
export function rotateJsonLinesIfFullSync(
  filePath: string,
  incomingBytes: number
): boolean {
  let currentBytes: number
  try {
    currentBytes = statSync(filePath).size
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") return false
    throw error
  }
  if (!overflows(currentBytes, incomingBytes)) return false

  const rotated = rotatedJsonLinesFile(filePath)
  try {
    unlinkSync(rotated)
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error
  }
  renameSync(filePath, rotated)
  return true
}

/** Effect twin of {@link rotateJsonLinesIfFullSync} for the async append path. */
export const rotateJsonLinesIfFull = (
  filePath: string,
  incomingBytes: number
): Effect.Effect<boolean, PlatformError, FileSystem.FileSystem> =>
  Effect.gen(function* () {
    const fs = yield* FileSystem.FileSystem
    const currentBytes = yield* fs.stat(filePath).pipe(
      Effect.map((info) => Number(info.size)),
      Effect.catchTag("SystemError", (error) =>
        error.reason === "NotFound" ? Effect.succeed(0) : Effect.fail(error)
      )
    )
    if (!overflows(currentBytes, incomingBytes)) return false

    const rotated = rotatedJsonLinesFile(filePath)
    yield* fs.remove(rotated).pipe(
      Effect.catchTag("SystemError", (error) =>
        error.reason === "NotFound" ? Effect.void : Effect.fail(error)
      )
    )
    yield* fs.rename(filePath, rotated)
    return true
  })

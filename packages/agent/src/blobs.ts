import { FileSystem } from "@effect/platform/FileSystem"
import { Path } from "@effect/platform/Path"
import { Effect, Exit, Option } from "effect"
import type { StoredFile } from "@magnitudedev/acn-protocol/schemas/agent-event"
import { type BlobId, generateBlobId } from "@magnitudedev/acn-protocol/schemas/identifier"
import { joinContainedPath } from "@magnitudedev/storage"

// Single owner of session-owned immutable files under `sessions/<sessionId>/blobs/<blobId>`.
// All blobs are written atomically via `.tmp` + rename before any event references them.

export const BLOBS_DIR = "blobs"

export const blobsDirectory = (path: Path, sessionDirectory: string): string =>
  path.join(sessionDirectory, BLOBS_DIR)

export const blobFilePath = (path: Path, sessionDirectory: string, id: BlobId): string =>
  joinContainedPath(blobsDirectory(path, sessionDirectory), id, "blobId")

export interface WriteBlobInput {
  readonly bytes: Uint8Array
  readonly mediaType: string
  readonly name?: string
  readonly width?: number
  readonly height?: number
  readonly durationMs?: number
  readonly truncated?: boolean
}

/** Write immutable bytes to `sessions/<sessionId>/blobs/<id>` via atomic temp-file rename. */
export const writeBlobAtomically = (sessionDirectory: string, input: WriteBlobInput) =>
  Effect.gen(function* () {
    const fs = yield* FileSystem
    const path = yield* Path
    const id = yield* generateBlobId
    const dir = blobsDirectory(path, sessionDirectory)
    const tmp = path.join(dir, `${id}.tmp`)
    const final = path.join(dir, id)
    yield* fs.makeDirectory(dir, { recursive: true })
    yield* fs.writeFile(tmp, input.bytes).pipe(
      Effect.andThen(fs.rename(tmp, final)),
      Effect.onExit((exit) => Exit.isFailure(exit) ? fs.remove(tmp).pipe(Effect.ignore) : Effect.void),
    )
    return {
      id,
      mediaType: input.mediaType,
      bytes: input.bytes.byteLength,
      name: Option.fromNullable(input.name),
      width: Option.fromNullable(input.width),
      height: Option.fromNullable(input.height),
      durationMs: Option.fromNullable(input.durationMs),
      truncated: input.truncated ? Option.some(true) : Option.none(),
    } satisfies StoredFile
  })

/** Best-effort rollback of blobs materialized by a command whose commit failed. */
export const removeBlobs = (sessionDirectory: string, ids: ReadonlyArray<BlobId>) =>
  Effect.gen(function* () {
    if (ids.length === 0) return
    const fs = yield* FileSystem
    const path = yield* Path
    yield* Effect.forEach(
      ids,
      (id) => fs.remove(blobFilePath(path, sessionDirectory, id)).pipe(Effect.ignore),
      { discard: true },
    )
  })

/** Best-effort cleanup of orphan `.tmp` files left behind by a crashed blob or shell write. */
export const cleanOrphanBlobTemps = (sessionDirectory: string) =>
  Effect.gen(function* () {
    const fs = yield* FileSystem
    const path = yield* Path
    const dir = blobsDirectory(path, sessionDirectory)
    const entries = yield* fs.readDirectory(dir).pipe(Effect.orElseSucceed(() => [] as ReadonlyArray<string>))
    yield* Effect.forEach(
      entries.filter((name) => name.endsWith(".tmp")),
      (name) => fs.remove(path.join(dir, name)).pipe(Effect.ignore),
      { discard: true },
    )
  })

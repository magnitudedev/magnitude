import * as FileSystem from "@effect/platform/FileSystem"
import * as Path from "@effect/platform/Path"
import { Chunk, Data, Effect, Exit, Fiber, Queue, Ref, Scope } from "effect"
import { redactSecrets } from "./redact-secrets"

export interface LogFile {
  readonly append: (text: string | Uint8Array) => Effect.Effect<void>
}

const encoder = new TextEncoder()
const decoder = new TextDecoder()
const REOPEN_COOLDOWN_MS = 500
const END_OF_LOG = new Uint8Array(0)

class LogRotationError extends Data.TaggedError("LogRotationError")<{
  readonly file: string
  readonly maxBytes: number
}> {
  override get message() {
    return `failed to rotate log file ${this.file} at maxBytes (${this.maxBytes})`
  }
}

/**
 * A diagnostic log of at most `maxBytes`, rotated once to `<file>.1`. Appending never blocks or fails
 * the caller: output queues (dropping when the disk falls behind) and a scoped fiber writes it, and a
 * file that cannot be opened or written is skipped (retrying after a short cooldown rather than
 * permanently muting the log). Closing the scope writes what is still queued.
 * Hugging Face tokens and `Authorization` credentials are redacted before anything is written.
 */
export const openLogFile = (file: string, maxBytes: number) => Effect.gen(function* () {
  const fs = yield* FileSystem.FileSystem
  const path = yield* Path.Path
  const queue = yield* Queue.dropping<Uint8Array>(4096)
  const current = yield* Ref.make<{ readonly handle: FileSystem.File; readonly scope: Scope.CloseableScope; readonly size: number } | null>(null)
  let nextOpenAttemptAt = 0
  let reportedError = false

  const close = Ref.getAndSet(current, null).pipe(
    Effect.flatMap(open => open ? Scope.close(open.scope, Exit.void) : Effect.void),
  )

  const rotateFile = Effect.gen(function* () {
    const backup = `${file}.1`
    // Windows cannot rename over an existing file, and an open reader on `<file>.1`
    // can also block rename. Fall back to truncating in place rather than failing open.
    yield* fs.remove(backup).pipe(Effect.ignore)
    const renamed = yield* fs.rename(file, backup).pipe(Effect.as(true), Effect.orElseSucceed(() => false))
    if (renamed) return true
    return yield* fs.truncate(file, 0).pipe(Effect.as(true), Effect.orElseSucceed(() => false))
  })

  const open = (rotate: boolean) => Effect.gen(function* () {
    yield* fs.makeDirectory(path.dirname(path.resolve(file)), { recursive: true, mode: 0o700 })
    const size = yield* fs.stat(file).pipe(Effect.map(info => Number(info.size)), Effect.orElseSucceed(() => 0))
    const shouldRotate = size > 0 && (rotate || size >= maxBytes)
    const rotated = shouldRotate ? yield* rotateFile : false
    if (shouldRotate && !rotated) {
      // Both rename and in-place truncate failed (e.g. an external reader holds the file locked on
      // Windows). Never reopen for append past `maxBytes` — fail into cooldown and drop writes
      // until rotation succeeds.
      return yield* new LogRotationError({ file, maxBytes })
    }
    const scope = yield* Scope.make()
    const handle = yield* fs.open(file, { flag: "a", mode: 0o600 }).pipe(
      Scope.extend(scope),
      Effect.onError(() => Scope.close(scope, Exit.void)),
    )
    reportedError = false
    nextOpenAttemptAt = 0
    yield* Ref.set(current, { handle, scope, size: rotated ? 0 : size })
  })

  const ensureOpen = (rotate: boolean) => Effect.gen(function* () {
    const state = yield* Ref.get(current)
    if (state && !rotate) return state
    const now = Date.now()
    if (!rotate && now < nextOpenAttemptAt) return null
    if (state && rotate) yield* close
    const ok = yield* open(rotate).pipe(
      Effect.as(true),
      Effect.catchAll(error => {
        nextOpenAttemptAt = Date.now() + REOPEN_COOLDOWN_MS
        if (!reportedError) {
          reportedError = true
          console.error(`[log-file] failed to open ${file}:`, error)
        }
        return Effect.succeed(false)
      }),
    )
    return ok ? yield* Ref.get(current) : null
  })

  const write = (chunks: ReadonlyArray<Uint8Array>) => Effect.gen(function* () {
    for (const chunk of chunks) {
      if (chunk.length === 0) continue
      let target = yield* ensureOpen(false)
      if (!target) return
      if (target.size > 0 && target.size + chunk.length > maxBytes) {
        target = yield* ensureOpen(true)
        if (!target) return
      }
      yield* target.handle.writeAll(chunk)
      yield* Ref.set(current, { ...target, size: target.size + chunk.length })
    }
  }).pipe(Effect.catchAll(error => {
    if (!reportedError) {
      reportedError = true
      console.error(`[log-file] write failed for ${file}:`, error)
    }
    nextOpenAttemptAt = Date.now() + REOPEN_COOLDOWN_MS
    return close
  }))

  yield* ensureOpen(false)
  const writer = yield* Effect.iterate(false, {
    while: done => !done,
    body: () => Effect.gen(function* () {
      const first = yield* Queue.take(queue)
      const rest = yield* Queue.takeAll(queue)
      const batch = [first, ...Chunk.toReadonlyArray(rest)]
      const data = batch.filter(c => c !== END_OF_LOG)
      if (data.length > 0) yield* write(data)
      return batch.some(c => c === END_OF_LOG)
    }),
  }).pipe(Effect.forkDaemon)

  yield* Effect.addFinalizer(() => Effect.gen(function* () {
    yield* Queue.poll(queue).pipe(Effect.whenEffect(Queue.isFull(queue)))
    yield* Queue.offer(queue, END_OF_LOG)
    yield* Fiber.await(writer)
    yield* close
  }))
  return {
    append: text => {
      const encoded = encoder.encode(redactSecrets(typeof text === "string" ? text : decoder.decode(text)))
      return encoded.length === 0 ? Effect.void : Queue.offer(queue, encoded).pipe(Effect.asVoid)
    },
  } satisfies LogFile
})

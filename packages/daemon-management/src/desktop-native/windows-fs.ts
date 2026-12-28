import { Duration, Effect } from "effect"

export type WindowsFsOperation = "rename" | "remove"

const WINDOWS_RENAME_LOCK_CODES: ReadonlySet<string> = new Set(["EPERM", "EBUSY", "EACCES"])
const WINDOWS_REMOVE_LOCK_CODES: ReadonlySet<string> = new Set(["EPERM", "EBUSY", "EACCES", "ENOTEMPTY"])

/**
 * Bounded exponential-then-capped retry delays (~6.25s total) for transient Windows NTFS
 * handle locks (antivirus scanners, delayed kernel image-section teardown, concurrent readers).
 */
export const DEFAULT_WINDOWS_FS_RETRY_DELAYS: ReadonlyArray<Duration.DurationInput> = [
  "50 millis",
  "100 millis",
  "200 millis",
  "400 millis",
  "500 millis",
  "500 millis",
  "500 millis",
  "500 millis",
  "500 millis",
  "500 millis",
  "500 millis",
  "500 millis",
  "500 millis",
  "500 millis",
  "500 millis",
]

/** Extracts a Node/libuv errno code (e.g. `EPERM`, `EBUSY`, `EACCES`) from direct or wrapped errors. */
export const fsErrorCode = (error: unknown): string | undefined => {
  let current: unknown = error
  const seen = new Set<unknown>()
  while (typeof current === "object" && current !== null && !seen.has(current)) {
    seen.add(current)
    if ("code" in current && typeof current.code === "string") return current.code
    if ("cause" in current) current = current.cause
    else break
  }
  return undefined
}

/** True when `error` is a Windows transient file/directory lock error for `operation`. */
export const isWindowsFsLockError = (
  error: unknown,
  platform: string,
  operation: WindowsFsOperation = "rename",
): boolean => {
  if (platform !== "win32") return false
  const code = fsErrorCode(error)
  if (code === undefined) return false
  return operation === "remove" ? WINDOWS_REMOVE_LOCK_CODES.has(code) : WINDOWS_RENAME_LOCK_CODES.has(code)
}

/**
 * Retries a filesystem Effect on transient Windows handle-lock errors (`EPERM`, `EBUSY`, `EACCES`,
 * and `ENOTEMPTY` for recursive removal). Non-lock errors and non-Windows errors fail immediately.
 */
export const retryWindowsFsEffect = <A, E, R>(
  effect: Effect.Effect<A, E, R>,
  options: {
    readonly platform: string
    readonly operation: WindowsFsOperation
    readonly retryDelays?: ReadonlyArray<Duration.DurationInput>
  },
): Effect.Effect<A, E, R> => Effect.gen(function* () {
  const delays = options.platform === "win32" ? (options.retryDelays ?? DEFAULT_WINDOWS_FS_RETRY_DELAYS) : []
  for (let attempt = 0; ; attempt++) {
    const result = yield* Effect.either(effect)
    if (result._tag === "Right") return result.right
    if (attempt < delays.length && isWindowsFsLockError(result.left, options.platform, options.operation)) {
      yield* Effect.sleep(delays[attempt]!)
      continue
    }
    return yield* Effect.fail(result.left)
  }
})

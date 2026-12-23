import { SystemError } from "@effect/platform/Error"
import { Duration, Effect, Fiber, TestClock, TestContext } from "effect"
import { describe, expect, it } from "vitest"
import { DEFAULT_WINDOWS_FS_RETRY_DELAYS, fsErrorCode, isWindowsFsLockError, retryWindowsFsEffect } from "./windows-fs"

const errno = (code: string, message = `${code}: operation failed`) =>
  Object.assign(new Error(message), { code })

describe("windows-fs", () => {
  it("extracts errno codes from direct and wrapped errors", () => {
    expect(fsErrorCode(errno("EPERM"))).toBe("EPERM")
    expect(fsErrorCode(new SystemError({
      reason: "PermissionDenied",
      module: "FileSystem",
      method: "rename",
      cause: errno("EPERM"),
    }))).toBe("EPERM")
    expect(fsErrorCode(new Error("no code"))).toBeUndefined()
  })

  it("classifies Windows lock errors by platform and operation", () => {
    expect(isWindowsFsLockError(errno("EPERM"), "win32", "rename")).toBe(true)
    expect(isWindowsFsLockError(errno("EBUSY"), "win32", "rename")).toBe(true)
    expect(isWindowsFsLockError(errno("EACCES"), "win32", "rename")).toBe(true)
    expect(isWindowsFsLockError(errno("ENOTEMPTY"), "win32", "rename")).toBe(false)
    expect(isWindowsFsLockError(errno("ENOTEMPTY"), "win32", "remove")).toBe(true)
    expect(isWindowsFsLockError(errno("ENOENT"), "win32", "rename")).toBe(false)
    expect(isWindowsFsLockError(errno("EXDEV"), "win32", "rename")).toBe(false)
    expect(isWindowsFsLockError(errno("EPERM"), "linux", "rename")).toBe(false)
    expect(isWindowsFsLockError(errno("EPERM"), "darwin", "rename")).toBe(false)
  })

  it("retries transient Windows EPERM/EBUSY/EACCES with backoff and succeeds", async () => {
    let attempts = 0
    const errors = [errno("EPERM"), errno("EBUSY"), errno("EACCES")]
    const result = await Effect.runPromise(Effect.gen(function* () {
      const fiber = yield* retryWindowsFsEffect(Effect.suspend(() => {
        const current = attempts++
        return current < errors.length ? Effect.fail(errors[current]!) : Effect.succeed("moved")
      }), { platform: "win32", operation: "rename" }).pipe(Effect.fork)
      yield* TestClock.adjust(Duration.millis(50))
      yield* TestClock.adjust(Duration.millis(100))
      yield* TestClock.adjust(Duration.millis(200))
      return yield* Fiber.join(fiber)
    }).pipe(Effect.provide(TestContext.TestContext)))
    expect(result).toBe("moved")
    expect(attempts).toBe(4)
  })

  it("retries transient ENOTEMPTY during Windows directory removal", async () => {
    let attempts = 0
    const result = await Effect.runPromise(retryWindowsFsEffect(Effect.suspend(() => {
      attempts++
      return attempts === 1 ? Effect.fail(errno("ENOTEMPTY")) : Effect.succeed("removed")
    }), { platform: "win32", operation: "remove", retryDelays: ["1 millis"] }))
    expect(result).toBe("removed")
    expect(attempts).toBe(2)
  })

  it("fails after exhausting all retries on persistent Windows EPERM", async () => {
    let attempts = 0
    const error = await Effect.runPromise(retryWindowsFsEffect(Effect.suspend(() => {
      attempts++
      return Effect.fail(errno("EPERM"))
    }), { platform: "win32", operation: "rename", retryDelays: ["1 millis", "1 millis", "1 millis"] }).pipe(Effect.flip))
    expect(fsErrorCode(error)).toBe("EPERM")
    expect(attempts).toBe(4)
  })

  it("fails fast without retrying non-lock errors on Windows", async () => {
    let attempts = 0
    const error = await Effect.runPromise(retryWindowsFsEffect(Effect.suspend(() => {
      attempts++
      return Effect.fail(errno("ENOSPC"))
    }), { platform: "win32", operation: "rename" }).pipe(Effect.flip))
    expect(fsErrorCode(error)).toBe("ENOSPC")
    expect(attempts).toBe(1)
  })

  it("fails fast without retrying EPERM on Unix platforms", async () => {
    let attempts = 0
    const error = await Effect.runPromise(retryWindowsFsEffect(Effect.suspend(() => {
      attempts++
      return Effect.fail(errno("EPERM"))
    }), { platform: "linux", operation: "rename" }).pipe(Effect.flip))
    expect(fsErrorCode(error)).toBe("EPERM")
    expect(attempts).toBe(1)
  })

  it("has a bounded default retry schedule", () => {
    const totalMillis = DEFAULT_WINDOWS_FS_RETRY_DELAYS.reduce<number>((sum, delay) => sum + Duration.toMillis(delay), 0)
    expect(DEFAULT_WINDOWS_FS_RETRY_DELAYS.length).toBeGreaterThanOrEqual(10)
    expect(totalMillis).toBeGreaterThanOrEqual(5_000)
    expect(totalMillis).toBeLessThanOrEqual(10_000)
  })
})

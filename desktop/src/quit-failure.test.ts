import { ApplicationUpdateSource, makeApplicationUpdate } from "@magnitudedev/daemon-management/application-update"
import { PreparedUpdateStore, UpdatePreferences } from "@magnitudedev/daemon-management/desktop-native"
import { Deferred, Effect, Fiber, Option, Queue, Stream } from "effect"
import { describe, expect, it, vi } from "vitest"
import { nativeQuitFailureDecision, resolveQuitFailure, waitForDesktopQuit, type DesktopQuitIntent } from "./quit-failure"

const failFirstShutdown = () => {
  let attempted = false
  return Effect.suspend(() => {
    if (attempted) return Effect.void
    attempted = true
    return Effect.fail({ message: "Cleanup failed" })
  })
}

describe("failed application cleanup", () => {
  it.each([0, 1, 2])("requires the explicit force choice to exit (native choice %s)", async response => {
    const forceQuit = vi.fn()
    const showDialog = vi.fn(async () => ({ response, checkboxChecked: false }))
    const retry = await Effect.runPromise(resolveQuitFailure("The service did not stop", { decide: nativeQuitFailureDecision(showDialog), forceQuit }))
    expect(JSON.stringify(showDialog.mock.calls)).not.toContain("The service did not stop")
    expect(retry).toBe(response === 1)
    expect(forceQuit).toHaveBeenCalledTimes(response === 2 ? 1 : 0)
    expect(showDialog).toHaveBeenCalledWith(expect.objectContaining({
      cancelId: 0,
      defaultId: 1,
      detail: expect.stringContaining("some background processes may still be running"),
    }))
  })

  it.each([["KeepOpen", false, 0], ["RetryQuit", true, 0], ["ForceQuit", false, 1]] as const)("applies the in-app decision %s", async (decision, retry, forced) => {
    const forceQuit = vi.fn()
    expect(await Effect.runPromise(resolveQuitFailure("Cleanup failed", { decide: Effect.succeed(decision), forceQuit }))).toBe(retry)
    expect(forceQuit).toHaveBeenCalledTimes(forced)
  })

  it("retains ownership when the native dialog fails", async () => {
    const forceQuit = vi.fn()
    const retry = await Effect.runPromise(resolveQuitFailure("Cleanup failed", {
      decide: nativeQuitFailureDecision(() => Promise.reject(new Error("Dialog unavailable"))), forceQuit,
    }))
    expect(retry).toBe(false)
    expect(forceQuit).not.toHaveBeenCalled()
  })

  it.each(["RestartUpdate", "Relaunch"] as const)("retries %s with the same intent", intent => Effect.runPromise(
    Effect.gen(function* () {
      const quit = yield* Queue.sliding<DesktopQuitIntent>(1)
      const beforeShutdown = vi.fn()
      const closeUpdates = vi.fn()
      const forceQuit = vi.fn()
      yield* Queue.offer(quit, intent)
      const completed = yield* waitForDesktopQuit(quit, {
        beforeShutdown: intent => Effect.sync(() => beforeShutdown(intent)),
        shutdown: failFirstShutdown(),
        closeUpdates: Effect.sync(() => closeUpdates()),
        isSystemShutdown: () => false,
        decide: Effect.sync(() => {
          expect(closeUpdates).not.toHaveBeenCalled()
          return "RetryQuit" as const
        }),
        forceQuit,
      })

      expect(beforeShutdown.mock.calls).toEqual([[intent], [intent]])
      expect(completed).toBe(intent)
      expect(closeUpdates).toHaveBeenCalledOnce()
      expect(forceQuit).not.toHaveBeenCalled()
    }).pipe(Effect.timeout("3 seconds")),
  ))

  it("can still check for updates after choosing Keep Open", () => Effect.runPromise(
    Effect.gen(function* () {
      const check = vi.fn(() => Effect.succeed(Option.none()))
      const empty = Effect.succeed(Option.none())
      const updates = yield* makeApplicationUpdate().pipe(
        Effect.provideService(ApplicationUpdateSource, {
          check, download: () => Effect.dieMessage("Unexpected download"), stage: () => Effect.void,
        }),
        Effect.provideService(PreparedUpdateStore, {
          read: empty, outcome: empty, previousVersion: empty, hold: empty,
          prepare: () => Effect.void, verify: () => Effect.dieMessage("Unexpected verification"),
          recordAttempt: () => Effect.void, recordFailure: () => Effect.void, complete: () => Effect.void,
          discard: Effect.void, removeAbandonedTransfers: Effect.void,
          recordOutcome: () => Effect.void, markOutcomeReported: Effect.void,
          recordHold: () => Effect.void, releaseHold: Effect.void,
        }),
        Effect.provideService(UpdatePreferences, {
          read: Effect.succeed({ autoDownload: false, pinnedVersion: Option.none() }),
          write: () => Effect.void, writePinnedVersion: () => Effect.void,
        }),
      )
      const quit = yield* Queue.sliding<DesktopQuitIntent>(1)
      const keptOpen = yield* Deferred.make<void>()
      const beforeShutdown = vi.fn()
      const forceQuit = vi.fn()
      yield* Queue.offer(quit, "RestartUpdate")
      const stopped = yield* waitForDesktopQuit(quit, {
        beforeShutdown: intent => Effect.sync(() => beforeShutdown(intent)),
        shutdown: failFirstShutdown(),
        closeUpdates: updates.close,
        isSystemShutdown: () => false,
        decide: Deferred.succeed(keptOpen, undefined).pipe(Effect.as("KeepOpen" as const)),
        forceQuit,
      }).pipe(Effect.forkScoped)
      yield* Deferred.await(keptOpen)
      yield* updates.check("manual")
      yield* updates.changes.pipe(Stream.filter(state => state.check._tag === "Succeeded"), Stream.runHead)
      expect(check).toHaveBeenCalledExactlyOnceWith("manual", { pinned: false })
      expect(beforeShutdown.mock.calls).toEqual([["RestartUpdate"]])
      expect(forceQuit).not.toHaveBeenCalled()

      yield* Queue.offer(quit, "Quit")
      expect(yield* Fiber.join(stopped)).toBe("Quit")
      expect((yield* updates.state).transfer._tag).toBe("Closed")
    }).pipe(Effect.scoped, Effect.timeout("3 seconds")),
  ))
})

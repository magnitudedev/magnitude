import { ApplicationUpdateSource, makeApplicationUpdate } from "@magnitudedev/daemon-management/application-update"
import { PreparedUpdateStore, UpdatePreferences } from "@magnitudedev/daemon-management/desktop-native"
import { Deferred, Effect, Fiber, Option, Queue, Stream, SubscriptionRef } from "effect"
import { describe, expect, it, vi } from "vitest"
import { makeHostActions } from "./host-actions"
import { makeQuitFailureDecider, nativeQuitFailureDecision, resolveQuitFailure, waitForDesktopQuit, type DesktopQuitIntent } from "./quit-failure"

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

describe("quit failure recovery and non-interactive termination", () => {
  const makeTestHarness = (options: {
    readonly windowShown?: boolean
    readonly rendererResponsive?: boolean
    readonly nativeDecision?: Effect.Effect<"KeepOpen" | "RetryQuit" | "ForceQuit", unknown>
  } = {}) => Effect.gen(function* () {
    const hostActions = yield* makeHostActions
    const lossEpoch = yield* SubscriptionRef.make(0)
    const state = {
      windowShown: options.windowShown ?? true,
      rendererResponsive: options.rendererResponsive ?? true,
    }
    const raised = vi.fn()
    const nativeShown = vi.fn()
    const decider = yield* makeQuitFailureDecider({
      canUseInApp: Effect.gen(function* () {
        if (!state.windowShown) return false
        if (!(yield* hostActions.hasSubscriber)) return false
        return state.rendererResponsive
      }),
      armRendererUnavailable: SubscriptionRef.get(lossEpoch).pipe(
        Effect.map(startEpoch =>
          Effect.raceFirst(
            hostActions.awaitNoSubscribers,
            lossEpoch.changes.pipe(
              Stream.filter(epoch => epoch !== startEpoch),
              Stream.runHead,
              Effect.asVoid,
            ),
          ),
        ),
      ),
      showInApp: hostActions.publish({ _tag: "QuitFailed" }),
      raiseWindow: Effect.sync(() => { raised() }),
      showNativeDialog: Effect.sync(() => { nativeShown() }).pipe(
        Effect.zipRight(options.nativeDecision ?? Effect.succeed("ForceQuit" as const)),
      ),
    })
    return {
      hostActions,
      state,
      decider,
      raised,
      nativeShown,
      triggerRendererLoss: SubscriptionRef.update(lossEpoch, n => n + 1),
    }
  })

  it.each(["KeepOpen", "RetryQuit", "ForceQuit"] as const)("uses the in-app modal when window is visible, subscribed, and responsive (%s)", decision => Effect.runPromise(
    Effect.scoped(Effect.gen(function* () {
      const h = yield* makeTestHarness()
      const quitFailed = yield* Deferred.make<void>()
      const sub = yield* Effect.forkScoped(h.hostActions.subscribe.pipe(
        Stream.runForEach(action => action._tag === "QuitFailed" ? Deferred.succeed(quitFailed, undefined) : Effect.void),
      ))
      yield* Effect.sleep("10 millis")

      const decideFiber = yield* Effect.forkScoped(h.decider.decide)
      yield* Deferred.await(quitFailed)
      yield* h.decider.resolve(decision)
      expect(yield* Fiber.join(decideFiber)).toBe(decision)
      expect(h.nativeShown).not.toHaveBeenCalled()
      yield* Fiber.interrupt(sub)
    })).pipe(Effect.timeout("3 seconds")),
  ))

  it("falls back immediately to native dialog when renderer is unsubscribed, hidden, or unresponsive", () => Effect.runPromise(
    Effect.scoped(Effect.gen(function* () {
      // Unsubscribed renderer even though windowShown = true
      const unsubscribed = yield* makeTestHarness({ windowShown: true, nativeDecision: Effect.succeed("ForceQuit") })
      expect(yield* unsubscribed.decider.decide).toBe("ForceQuit")
      expect(unsubscribed.nativeShown).toHaveBeenCalledOnce()

      // Hidden window with active subscriber
      const hidden = yield* makeTestHarness({ windowShown: false, nativeDecision: Effect.succeed("RetryQuit") })
      yield* Effect.forkScoped(Stream.runDrain(hidden.hostActions.subscribe))
      yield* Effect.sleep("10 millis")
      expect(yield* hidden.decider.decide).toBe("RetryQuit")
      expect(hidden.nativeShown).toHaveBeenCalledOnce()

      // Unresponsive renderer with active subscriber
      const hung = yield* makeTestHarness({ windowShown: true, rendererResponsive: false, nativeDecision: Effect.succeed("KeepOpen") })
      yield* Effect.forkScoped(Stream.runDrain(hung.hostActions.subscribe))
      yield* Effect.sleep("10 millis")
      expect(yield* hung.decider.decide).toBe("KeepOpen")
      expect(hung.nativeShown).toHaveBeenCalledOnce()
    })).pipe(Effect.timeout("3 seconds")),
  ))

  it.each(["crash_or_close", "unsubscribe"] as const)("falls back to native dialog when renderer is lost mid-modal (%s)", mode => Effect.runPromise(
    Effect.scoped(Effect.gen(function* () {
      const h = yield* makeTestHarness({ nativeDecision: Effect.succeed("ForceQuit") })
      const quitFailed = yield* Deferred.make<void>()
      const sub = yield* Effect.forkScoped(h.hostActions.subscribe.pipe(
        Stream.runForEach(action => action._tag === "QuitFailed" ? Deferred.succeed(quitFailed, undefined) : Effect.void),
      ))
      yield* Effect.sleep("10 millis")

      const decideFiber = yield* Effect.forkScoped(h.decider.decide)
      yield* Deferred.await(quitFailed)

      if (mode === "crash_or_close") {
        h.state.windowShown = false
        yield* h.triggerRendererLoss
      } else {
        yield* Fiber.interrupt(sub)
      }

      expect(yield* Fiber.join(decideFiber)).toBe("ForceQuit")
      expect(h.nativeShown).toHaveBeenCalledOnce()
    })).pipe(Effect.timeout("3 seconds")),
  ))

  it("handles repeated interactive Quit mid-QuitFailed by raising window and re-publishing QuitFailed (or falling back if renderer gone)", () => Effect.runPromise(
    Effect.scoped(Effect.gen(function* () {
      const h = yield* makeTestHarness({ nativeDecision: Effect.succeed("ForceQuit") })
      const received: string[] = []
      const firstShown = yield* Deferred.make<void>()
      const secondShown = yield* Deferred.make<void>()
      yield* Effect.forkScoped(h.hostActions.subscribe.pipe(
        Stream.runForEach(action => Effect.gen(function* () {
          received.push(action._tag)
          if (received.length === 1) yield* Deferred.succeed(firstShown, undefined)
          if (received.length === 2) yield* Deferred.succeed(secondShown, undefined)
        })),
      ))
      yield* Effect.sleep("10 millis")

      const quit = yield* Queue.sliding<DesktopQuitIntent>(1)
      const forceQuit = vi.fn()
      yield* Queue.offer(quit, "Quit")
      const waitFiber = yield* Effect.forkScoped(waitForDesktopQuit(quit, {
        beforeShutdown: () => Effect.void,
        shutdown: Effect.fail({ message: "Cleanup failed" }),
        closeUpdates: Effect.void,
        isSystemShutdown: () => false,
        decide: h.decider.decide,
        onRepeatQuit: h.decider.onRepeatQuit,
        forceQuit,
      }))

      yield* Deferred.await(firstShown)
      // Repeated Quit while renderer is alive raises window and re-publishes QuitFailed.
      yield* Queue.offer(quit, "Quit")
      yield* Deferred.await(secondShown)
      expect(h.raised).toHaveBeenCalledOnce()
      expect(h.nativeShown).not.toHaveBeenCalled()

      // Repeated Quit after renderer becomes unavailable triggers immediate native fallback.
      h.state.windowShown = false
      yield* Queue.offer(quit, "Quit")
      expect(yield* Fiber.join(waitFiber)).toBe("Quit")
      expect(h.nativeShown).toHaveBeenCalledOnce()
      expect(forceQuit).toHaveBeenCalledOnce()
    })).pipe(Effect.timeout("3 seconds")),
  ))

  it.each(["Terminate", "systemShutdown"] as const)("force-quits immediately without UI dialog on non-interactive %s when shutdown fails", mode => Effect.runPromise(
    Effect.gen(function* () {
      const quit = yield* Queue.sliding<DesktopQuitIntent>(1)
      const decide = vi.fn(() => Effect.succeed("KeepOpen" as const))
      const forceQuit = vi.fn()
      yield* Queue.offer(quit, mode === "Terminate" ? "Terminate" : "Quit")
      const result = yield* waitForDesktopQuit(quit, {
        beforeShutdown: () => Effect.void,
        shutdown: Effect.fail({ message: "Cleanup failed" }),
        closeUpdates: Effect.void,
        isSystemShutdown: () => mode === "systemShutdown",
        decide: Effect.suspend(decide),
        forceQuit,
      })
      expect(result).toBe("Terminate")
      expect(decide).not.toHaveBeenCalled()
      expect(forceQuit).toHaveBeenCalledOnce()
    }).pipe(Effect.timeout("3 seconds")),
  ))

  it("interrupts an active QuitFailed dialog and calls forceQuit when Terminate arrives mid-modal", () => Effect.runPromise(
    Effect.scoped(Effect.gen(function* () {
      const h = yield* makeTestHarness()
      const quitFailed = yield* Deferred.make<void>()
      yield* Effect.forkScoped(h.hostActions.subscribe.pipe(
        Stream.runForEach(action => action._tag === "QuitFailed" ? Deferred.succeed(quitFailed, undefined) : Effect.void),
      ))
      yield* Effect.sleep("10 millis")

      const quit = yield* Queue.sliding<DesktopQuitIntent>(1)
      const forceQuit = vi.fn()
      yield* Queue.offer(quit, "Quit")
      const waitFiber = yield* Effect.forkScoped(waitForDesktopQuit(quit, {
        beforeShutdown: () => Effect.void,
        shutdown: Effect.fail({ message: "Cleanup failed" }),
        closeUpdates: Effect.void,
        isSystemShutdown: () => false,
        decide: h.decider.decide,
        onRepeatQuit: h.decider.onRepeatQuit,
        forceQuit,
      }))

      yield* Deferred.await(quitFailed)
      // SIGTERM arrives while user hasn't answered the modal -> interrupts modal and calls forceQuit immediately.
      yield* Queue.offer(quit, "Terminate")
      expect(yield* Fiber.join(waitFiber)).toBe("Terminate")
      expect(forceQuit).toHaveBeenCalledOnce()
      expect(h.nativeShown).not.toHaveBeenCalled()
    })).pipe(Effect.timeout("3 seconds")),
  ))
})


it("keeps the native Korean quit prompt's retry, cancel, and force response semantics", async () => {
  for (const [response, expected] of [[0, "KeepOpen"], [1, "RetryQuit"], [2, "ForceQuit"]] as const) {
    const show = vi.fn(async (_options: import("electron").MessageBoxOptions) => ({ response, checkboxChecked: false }))
    expect(await Effect.runPromise(nativeQuitFailureDecision(show, () => "ko"))).toBe(expected)
    expect(show.mock.calls[0]?.[0]).toMatchObject({ buttons: ["Magnitude 계속 열어 두기", "종료 다시 시도", "강제 종료"], defaultId: 1, cancelId: 0, type: "warning" })
  }
})

import { Deferred, Effect, Fiber, Option, Stream, SubscriptionRef, TestClock, TestContext } from "effect"
import type { ApplicationUpdateState } from "@magnitudedev/sdk/desktop-host"
import { describe, expect, it } from "vitest"
import type { ApplicationUpdate } from "./application-update"
import { makeHeadlessUpdateControl, reportUpdateOutcome } from "./headless-update"

const fixture = () => {
  const calls: string[] = []
  const call = (name: string) => Effect.sync(() => { calls.push(name) })
  const state: ApplicationUpdateState = {
    transfer: { _tag: "Ready", version: "0.1.6" },
    check: { _tag: "Idle" },
    preference: { _tag: "Known", autoDownload: true, pinnedVersion: Option.none() },
    previousVersion: Option.none(),
    availableVersions: Option.some({ _tag: "Idle" }),
    downgradeMode: Option.some("InPlace"),
  }
  const updates: ApplicationUpdate = { state: Effect.succeed(state), changes: Stream.succeed(state),
    check: () => call("check"), download: call("download"), discard: call("discard"), close: call("close"),
    setPinnedVersion: version => call(`pin:${Option.getOrElse(version, () => "none")}`),
    installVersion: version => call(`installVersion:${version}`),
    refresh: Effect.void,
    requireReady: Effect.die("A live server cannot admit installation"),
    prepareInstall: Effect.die("A live server cannot admit installation"),
    setAutoDownload: () => Effect.die("Control cannot change preferences"),
  }
  return { calls, updates, state }
}
describe("running headless update control", () => {
  it("observes and prepares but refuses to install a package installation, saying how", async () => {
    const { calls, updates, state } = fixture()
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const control = yield* makeHeadlessUpdateControl(updates)
      yield* TestClock.adjust("1 millis")
      expect((yield* control("status")).state).toEqual(state)
      expect(calls).toEqual([])
      const failure = yield* control("install").pipe(Effect.flip)
      expect(failure.message).toContain("magnitude update install")
      expect(calls).toEqual([])
      for (const action of ["check", "download", "discard"] as const) {
        const reply = yield* control(action)
        yield* reply.afterReply
      }
      // The fixture's update is already downloaded, so a download request fetches nothing again.
      expect(calls).toEqual(["check", "discard"])
    })).pipe(Effect.provide(TestContext.TestContext)))
  })
  it("explains how an installation that never installs in place is updated instead", async () => {
    const { calls, updates } = fixture()
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const control = yield* makeHeadlessUpdateControl(updates, Effect.void, { _tag: "Refuse", message: "Pull the new image." })
      expect((yield* control("install").pipe(Effect.flip)).message).toBe("Pull the new image.")
      expect(calls).toEqual([])
    })).pipe(Effect.provide(TestContext.TestContext)))
  })
  it.each(["install", "download"] as const)("%s with nothing offered yet checks, then downloads the offer", async action => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const calls: string[] = []
      const scope = yield* Effect.scope
      const state = yield* SubscriptionRef.make<ApplicationUpdateState>({
        transfer: { _tag: "Idle" },
        check: { _tag: "Idle" },
        preference: { _tag: "Known", autoDownload: false, pinnedVersion: Option.none() },
        previousVersion: Option.none(),
        availableVersions: Option.some({ _tag: "Idle" }),
        downgradeMode: Option.some("InPlace"),
      })
      const updates: ApplicationUpdate = { state: SubscriptionRef.get(state), changes: state.changes,
        check: reason => SubscriptionRef.update(state, (current): ApplicationUpdateState => ({ ...current, check: { _tag: "Checking" } })).pipe(
          Effect.zipRight(Effect.sync(() => { calls.push(`check:${reason}`) })),
          Effect.zipRight(SubscriptionRef.update(state, (current): ApplicationUpdateState => ({ ...current, check: { _tag: "Succeeded", at: 0 },
            transfer: { _tag: "Available", version: "0.2.0", bytes: 1, failed: Option.none() } })).pipe(Effect.delay("1 seconds"), Effect.forkIn(scope))), Effect.asVoid),
        download: Effect.sync(() => { calls.push("download") }).pipe(Effect.zipRight(SubscriptionRef.update(state, (current): ApplicationUpdateState => ({ ...current,
          transfer: { _tag: "Downloading", version: "0.2.0", completed: 0, total: 1 } })))),
        discard: Effect.die("unused"), close: Effect.void, requireReady: Effect.die("unused"), prepareInstall: Effect.die("unused"), setAutoDownload: () => Effect.die("unused"),
        setPinnedVersion: () => Effect.die("unused"), installVersion: () => Effect.die("unused"), refresh: Effect.void,
      }
      const control = yield* makeHeadlessUpdateControl(updates, Effect.void, { _tag: "WhenIdle" })
      yield* TestClock.adjust("1 millis")
      const reply = yield* control(action).pipe(Effect.fork)
      yield* TestClock.adjust("1 seconds")
      expect((yield* Fiber.join(reply)).state.transfer._tag).toBe("Downloading")
      expect(calls).toEqual(["check:manual", "download"])
    })).pipe(Effect.provide(TestContext.TestContext)))
  })
  it("runs no manual check before the service is first ready, so no outcome is reported early", async () => {
    const { calls, updates, state } = fixture()
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const ready = yield* Deferred.make<void>()
      const control = yield* makeHeadlessUpdateControl(updates, Deferred.await(ready))
      expect((yield* control("check")).state).toEqual(state)
      expect(calls).toEqual([])
      yield* Deferred.succeed(ready, undefined)
      yield* TestClock.adjust("1 millis")
      yield* control("check")
      expect(calls).toEqual(["check"])
    })).pipe(Effect.provide(TestContext.TestContext)))
  })
  it("owns one timer that ends with its scope", async () => {
    const { calls, updates } = fixture()
    await Effect.runPromise(Effect.gen(function* () {
      yield* Effect.scoped(Effect.gen(function* () {
        yield* makeHeadlessUpdateControl(updates)
        yield* TestClock.adjust("3 seconds")
        expect(calls).toEqual(["check"])
      }))
      yield* TestClock.adjust("2 hours")
      expect(calls).toEqual(["check"])
    }).pipe(Effect.provide(TestContext.TestContext)))
  })
  it("handles pin, unpin, and explicit version install on WhenIdle installations", async () => {
    const { calls, updates } = fixture()
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const control = yield* makeHeadlessUpdateControl(updates, Effect.void, { _tag: "WhenIdle" }, "0.3.20")
      yield* control("pin")
      yield* control("unpin")
      yield* control("install", Option.some("0.3.16"))
      expect(calls).toEqual(["pin:0.3.20", "pin:none", "installVersion:0.3.16"])
    })).pipe(Effect.provide(TestContext.TestContext)))
  })
})

describe("reporting an outcome now", () => {
  it("waits for the check the update owner runs, so an owner failing before Ready still sends it", async () => {
    const sent: string[] = []
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const response = yield* Deferred.make<void>()
      const scope = yield* Effect.scope
      const state = yield* SubscriptionRef.make<ApplicationUpdateState>({
        transfer: { _tag: "Idle" },
        check: { _tag: "Idle" },
        preference: { _tag: "Known", autoDownload: true, pinnedVersion: Option.none() },
        previousVersion: Option.none(),
        availableVersions: Option.some({ _tag: "Idle" }),
        downgradeMode: Option.some("InPlace"),
      })
      const updates: ApplicationUpdate = { state: SubscriptionRef.get(state), changes: state.changes,
        // Like the real owner: mark the check started, then run the request on a worker and return.
        check: reason => SubscriptionRef.update(state, (current): ApplicationUpdateState => ({ ...current, check: { _tag: "Checking" } })).pipe(
          Effect.zipRight(Deferred.await(response).pipe(Effect.zipRight(Effect.sync(() => { sent.push(reason) })),
            Effect.zipRight(SubscriptionRef.update(state, (current): ApplicationUpdateState => ({ ...current, check: { _tag: "Succeeded", at: 0 } }))), Effect.forkIn(scope))), Effect.asVoid),
        download: Effect.die("unused"), discard: Effect.die("unused"), close: Effect.void,
        requireReady: Effect.die("unused"), prepareInstall: Effect.die("unused"), setAutoDownload: () => Effect.die("unused"),
        setPinnedVersion: () => Effect.die("unused"), installVersion: () => Effect.die("unused"), refresh: Effect.void,
      }
      const reporting = yield* reportUpdateOutcome(updates, "launch").pipe(Effect.fork)
      yield* TestClock.adjust("1 seconds")
      expect(reporting.unsafePoll()).toBeNull()
      yield* Deferred.succeed(response, undefined)
      yield* Fiber.join(reporting)
      expect(sent).toEqual(["launch"])
    })).pipe(Effect.provide(TestContext.TestContext)))
  })
})

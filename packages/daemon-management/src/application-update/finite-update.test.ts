import { Deferred, Effect, Exit, Fiber, Option, Ref, Scope } from "effect"
import { createHash, generateKeyPairSync } from "node:crypto"
import { describe, expect, it } from "vitest"
import { signUpdateRelease } from "../../../release/src/hosted-update/release"
import { PreparedUpdateStore, PreparedUpdateFailed, type PreparedUpdate } from "../desktop-native/prepared-update"
import { UpdatePreferences } from "../desktop-native/update-preferences"
import { ApplicationUpdateFailed, ApplicationUpdateSource } from "./application-update"
import { readPreparedUpdateState, runFiniteUpdatePreparation, runFiniteVersionPreparation, setFiniteUpdatePin } from "./finite-update"

const key = generateKeyPairSync("ed25519")
const release = await Effect.runPromise(signUpdateRelease({ version: "0.1.6", bytes: 1,
  sha256: createHash("sha256").update("x").digest("hex") }, { os: "darwin", arch: "arm64", package: "mac-zip" }, key.privateKey))
const fixture = Effect.gen(function* () {
  const pending = yield* Ref.make<Option.Option<PreparedUpdate>>(Option.none())
  const events: string[] = []
  const event = (name: string) => Effect.sync(() => { events.push(name) })
  const store = PreparedUpdateStore.of({
    read: event("read").pipe(Effect.zipRight(Ref.get(pending))),
    prepare: (_archive, candidate, _from, prepareOptions) => event("publish").pipe(Effect.zipRight(Ref.set(pending, Option.some({ release: candidate, from: Option.none(), ...(prepareOptions?.explicit ? { explicit: true } : {}), installation: { _tag: "Unattempted" } })))),
    discard: event("discard").pipe(Effect.zipRight(Ref.set(pending, Option.none()))),
    removeAbandonedTransfers: event("scratch-cleanup"),
    outcome: Effect.succeed(Option.none()), previousVersion: Effect.succeed(Option.none()), recordOutcome: () => Effect.void, markOutcomeReported: Effect.void, hold: Effect.succeed(Option.none()), recordHold: () => Effect.void, releaseHold: Effect.void,
    verify: () => Effect.die("Preparation cannot install"), recordAttempt: () => Effect.die("Preparation cannot attempt installation"),
    recordFailure: () => Effect.die("Preparation cannot record installation failure"),
    complete: () => Effect.die("Preparation cannot complete an installation"),
  })
  const source = ApplicationUpdateSource.of({
    check: () => event("check").pipe(Effect.as(Option.some(release))),
    download: () => Effect.acquireRelease(event("download").pipe(Effect.as("archive")), () => event("retire-transfer")),
    stage: (archive, target, stageOptions) => store.prepare(archive, target, "1.0.0", stageOptions).pipe(Effect.mapError(error => new ApplicationUpdateFailed({ message: error.message }))),
  })
  const provide = <A, E, R>(effect: Effect.Effect<A, E, R>) => effect.pipe(Effect.provideService(PreparedUpdateStore, store),
    Effect.provideService(ApplicationUpdateSource, source), Effect.provideService(UpdatePreferences, {
      read: Effect.succeed({ autoDownload: true, pinnedVersion: Option.none() }),
      write: () => Effect.die("Finite commands must not change preferences"),
      writePinnedVersion: () => Effect.void,
    }))
  return { pending, events, event, store, source, provide }
})
const run = <A, E>(effect: Effect.Effect<A, E, Scope.Scope>) => Effect.runPromise(effect.pipe(Effect.scoped, Effect.timeout("3 seconds")))

describe("finite application update preparation", () => {
  it("reads saved state without checking or mutating", () => run(Effect.gen(function* () {
    const { events, provide } = yield* fixture
    expect((yield* provide(readPreparedUpdateState)).transfer._tag).toBe("Idle")
    expect(events).toEqual(["read"])
  })))
  it("checks without starting an automatic download even when the preference is enabled", () => run(Effect.gen(function* () {
    const { events, provide } = yield* fixture
    expect((yield* provide(runFiniteUpdatePreparation("check"))).transfer).toEqual({ _tag: "Available", version: "0.1.6", bytes: 1, failed: Option.none() })
    expect(events).toEqual(["read", "check"])
  })))
  it("returns Ready only after durable publication and transfer retirement", () => run(Effect.gen(function* () {
    const { events, provide } = yield* fixture
    expect((yield* provide(runFiniteUpdatePreparation("download"))).transfer).toEqual({ _tag: "Ready", version: "0.1.6" })
    expect(events).toEqual(["read", "check", "scratch-cleanup", "download", "publish", "read", "retire-transfer"])
  })))
  it("waits for publication and cleans up when cancelled", () => run(Effect.gen(function* () {
    const { events, provide, source, event, pending } = yield* fixture
    const entered = yield* Deferred.make<void>()
    const worker = yield* provide(runFiniteUpdatePreparation("download").pipe(Effect.provideService(ApplicationUpdateSource, {
      ...source, stage: () => event("staging").pipe(Effect.zipRight(Deferred.succeed(entered, undefined)), Effect.zipRight(Effect.never)),
    }))).pipe(Effect.forkScoped)
    yield* Deferred.await(entered)
    expect(Exit.isInterrupted(yield* Fiber.interrupt(worker))).toBe(true)
    expect(events.at(-1)).toBe("retire-transfer")
    expect(Option.isNone(yield* Ref.get(pending))).toBe(true)
  })))
  it("does not claim readiness if staging returns without publishing", () => run(Effect.gen(function* () {
    const { events, provide, source } = yield* fixture
    expect(yield* provide(runFiniteUpdatePreparation("download").pipe(Effect.provideService(ApplicationUpdateSource, {
      ...source, stage: () => Effect.void,
    }))).pipe(Effect.isFailure)).toBe(true)
    expect(events.at(-1)).toBe("retire-transfer")
  })))
  it.each(["Unattempted", "Attempted", "Failed"] as const)("preserves an existing %s installer without redownloading", tag => run(Effect.gen(function* () {
    const { pending, events, provide } = yield* fixture
    yield* Ref.set(pending, Option.some({ release, from: Option.none(), installation: tag === "Failed" ? { _tag: tag, kind: "install", reason: "Install failed" } : { _tag: tag } }))
    expect((yield* provide(runFiniteUpdatePreparation("download"))).transfer._tag).toBe(tag === "Unattempted" ? "Ready" : "InstallationFailed")
    expect(events).toEqual(["read", "check"])
  })))
  it.each(["check", "download"] as const)("%s offers a newer release over an older prepared update", action => run(Effect.gen(function* () {
    const { pending, events, provide } = yield* fixture
    const older = yield* signUpdateRelease({ version: "0.1.5", bytes: 1, sha256: createHash("sha256").update("x").digest("hex") }, { os: "darwin", arch: "arm64", package: "mac-zip" }, key.privateKey)
    yield* Ref.set(pending, Option.some({ release: older, from: Option.none(), installation: { _tag: "Unattempted" } }))
    const state = yield* provide(runFiniteUpdatePreparation(action))
    if (action === "check") {
      expect(state.transfer).toEqual({ _tag: "Available", version: release.version, bytes: release.bytes, failed: Option.none() })
      expect(Option.getOrThrow(yield* Ref.get(pending)).release.version).toBe(older.version)
    } else {
      expect(state.transfer).toEqual({ _tag: "Ready", version: release.version })
      expect(events).toContain("publish")
    }
  })))
  it("keeps retained state when discard fails", () => run(Effect.gen(function* () {
    const { pending, provide, store } = yield* fixture
    yield* Ref.set(pending, Option.some({ release, from: Option.none(), installation: { _tag: "Unattempted" } }))
    expect(yield* provide(runFiniteUpdatePreparation("discard").pipe(Effect.provideService(PreparedUpdateStore, {
      ...store, discard: new PreparedUpdateFailed({ message: "Cleanup failed" }),
    }))).pipe(Effect.isFailure)).toBe(true)
    expect(Option.isSome(yield* Ref.get(pending))).toBe(true)
  })))
  it("refuses channel download while pinned and discards channel preparation on pin", () => run(Effect.gen(function* () {
    const { pending, provide } = yield* fixture
    yield* Ref.set(pending, Option.some({ release, from: Option.none(), installation: { _tag: "Unattempted" } }))
    const pinnedRef = yield* Ref.make<Option.Option<string>>(Option.none())
    const pinPrefs = UpdatePreferences.of({
      read: Ref.get(pinnedRef).pipe(Effect.map(pinnedVersion => ({ autoDownload: true, pinnedVersion }))),
      write: () => Effect.void,
      writePinnedVersion: v => Ref.set(pinnedRef, v),
    })
    yield* provide(setFiniteUpdatePin(Option.some("0.1.5")).pipe(Effect.provideService(UpdatePreferences, pinPrefs)))
    expect(Option.isNone(yield* Ref.get(pending))).toBe(true)
    const refused = yield* provide(runFiniteUpdatePreparation("download").pipe(
      Effect.provideService(UpdatePreferences, pinPrefs),
    )).pipe(Effect.flip)
    expect(refused.message).toContain("pinned to 0.1.5")
  })))
  it("prepares an explicit target version and keeps it across channel checks", () => run(Effect.gen(function* () {
    const { provide, source } = yield* fixture
    const older = yield* signUpdateRelease({ version: "0.1.4", bytes: 1, sha256: createHash("sha256").update("x").digest("hex") }, { os: "darwin", arch: "arm64", package: "mac-zip" }, key.privateKey)
    const explicitSource = ApplicationUpdateSource.of({
      ...source,
      resolveVersion: () => Effect.succeed({ release: older, download: "https://github.com/magnitudedev/magnitude/releases/download/release/magnitude.zip" }),
      downloadOffer: () => Effect.succeed("archive"),
    })
    const prepared = yield* provide(runFiniteVersionPreparation("0.1.4").pipe(Effect.provideService(ApplicationUpdateSource, explicitSource)))
    expect(prepared.transfer).toEqual({ _tag: "Ready", version: "0.1.4", explicit: true })
    const checked = yield* provide(runFiniteUpdatePreparation("check").pipe(Effect.provideService(ApplicationUpdateSource, explicitSource)))
    expect(checked.transfer).toEqual({ _tag: "Ready", version: "0.1.4", explicit: true })
  })))
})

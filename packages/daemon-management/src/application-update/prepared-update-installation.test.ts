import { Effect, Option } from "effect"
import { describe, expect, it } from "vitest"
import type { UpdateOutcome } from "@magnitudedev/release/hosted-update"
import { PreparedUpdateFailed, PreparedUpdateStore, type PreparedUpdate } from "@magnitudedev/daemon-management/desktop-native"
import { ApplicationUpdateFailed } from "./application-update"
import { PreparedUpdateInstaller, installPreparedUpdate, reconcilePreparedUpdate, preparedUpdateFailure } from "./prepared-update-installation"

const release = { version: "2.0.0", bytes: 1, sha256: "a".repeat(64), signature: "A".repeat(86) + "==" }
const harness = (installation: PreparedUpdate["installation"] = { _tag: "Unattempted" }) => {
  let pending = Option.some<PreparedUpdate>({ release, from: Option.some("1.0.0"), installation })
  const events: string[] = []
  const outcomes: UpdateOutcome[] = []
  const store: PreparedUpdateStore = {
    outcome: Effect.succeed(Option.none()), previousVersion: Effect.succeed(Option.none()), markOutcomeReported: Effect.void, hold: Effect.succeed(Option.none()), recordHold: () => Effect.void, releaseHold: Effect.void,
    recordOutcome: outcome => Effect.sync(() => { outcomes.push(outcome) }),
    read: Effect.sync(() => pending),
    prepare: () => Effect.die("No download belongs in restart recovery"),
    verify: () => Effect.sync(() => { events.push("verify"); return "retained-installer" }),
    recordAttempt: () => Effect.sync(() => { events.push("attempt"); pending = Option.some({ release, from: Option.some("1.0.0"), installation: { _tag: "Attempted" } }) }),
    recordFailure: (_, kind, reason) => Effect.sync(() => { events.push(`failure:${kind}`); pending = Option.some({ release, from: Option.some("1.0.0"), installation: { _tag: "Failed", kind, reason } }) }),
    complete: () => Effect.sync(() => { events.push("complete"); pending = Option.none() }),
    discard: Effect.sync(() => { events.push("discard"); pending = Option.none() }),
    removeAbandonedTransfers: Effect.sync(() => { events.push("cleanup"); }),
  }
  const installer: PreparedUpdateInstaller = { requiresAuthorization: false, install: archive => Effect.sync(() => {
    expect(archive).toBe("retained-installer")
    expect(Option.getOrThrow(pending).installation._tag).toBe("Attempted")
    events.push("install")
  }) }
  const run = <A, E>(effect: Effect.Effect<A, E, PreparedUpdateStore | PreparedUpdateInstaller>, overrides: Partial<PreparedUpdateStore> = {}, native: Partial<PreparedUpdateInstaller> = {}) =>
    Effect.runPromise(effect.pipe(Effect.provideService(PreparedUpdateStore, { ...store, ...overrides }), Effect.provideService(PreparedUpdateInstaller, { ...installer, ...native })))
  return { run, events, outcomes, pending: () => pending }
}

describe("prepared update installation", () => {
  it("passes caller continuation through the verified durable attempt barrier", async () => {
    const h = harness()
    expect(await h.run(installPreparedUpdate({ continuation: { _tag: "Caller" }, allowAuthorizationPrompt: false }), {}, {
      install: (_archive, _release, continuation) => Effect.sync(() => {
        expect(continuation).toEqual({ _tag: "Caller" })
        expect(Option.getOrThrow(h.pending()).installation._tag).toBe("Attempted")
        h.events.push("install")
      }),
    })).toBe("Started")
    expect(h.events).toEqual(["verify", "attempt", "install"])
  })
  it("preserves an explicit downgrade preparation when installed version is newer, and clears it once applied", async () => {
    const older = { ...release, version: "0.3.16" }
    const h = harness()
    const explicitPending = Option.some<PreparedUpdate>({
      release: older,
      from: Option.some("0.3.20"),
      explicit: true,
      installation: { _tag: "Unattempted" },
    })
    // Running 0.3.20 with an explicit downgrade to 0.3.16 prepared: must NOT be superseded.
    const kept = await h.run(reconcilePreparedUpdate("0.3.20"), { read: Effect.succeed(explicitPending) })
    expect(Option.isSome(kept)).toBe(true)
    expect(h.events).toEqual(["cleanup"])
    // Once 0.3.16 is installed: applied and discarded.
    const applied = await h.run(reconcilePreparedUpdate("0.3.16"), { read: Effect.succeed(explicitPending) })
    expect(Option.isNone(applied)).toBe(true)
    expect(h.outcomes).toContainEqual({ outcome: "applied", version: "0.3.16", from: Option.some("0.3.20"), reason: Option.none() })
    // If manually moved to a third version (0.3.21): superseded and discarded.
    const third = await h.run(reconcilePreparedUpdate("0.3.21"), { read: Effect.succeed(explicitPending) })
    expect(Option.isNone(third)).toBe(true)
  })
  it.each(["Unattempted", "Attempted", "Failed"] as const)("cleans a completed %s update based on installed version", async tag => {
    const h = harness(tag === "Failed" ? { _tag: tag, kind: "install", reason: "previous failure" } : { _tag: tag })
    expect(Option.isNone(await h.run(reconcilePreparedUpdate("3.0.0")))).toBe(true)
    expect(h.events).toEqual(["cleanup", "discard"])
  })
  it("records the applied outcome once a prepared release is the installed one", async () => {
    const h = harness({ _tag: "Attempted" })
    expect(Option.isNone(await h.run(reconcilePreparedUpdate("2.0.0")))).toBe(true)
    expect(h.outcomes).toEqual([{ outcome: "applied", version: "2.0.0", from: Option.some("1.0.0"), reason: Option.none() }])
  })
  it.each([
    [{ _tag: "Attempted" }, "incomplete"],
    [{ _tag: "Failed", kind: "verify", reason: "The downloaded update could not be verified. Download it again before installing." }, "verify"],
    [{ _tag: "Failed", kind: "authorization", reason: "System authorization was cancelled" }, "authorization"],
    [{ _tag: "Failed", kind: "install", reason: "The update installer could not be started." }, "install"],
    // The recorded kind decides, never the wording of the message.
    [{ _tag: "Failed", kind: "install", reason: "System authorization or package installation failed." }, "install"],
    [{ _tag: "Failed", kind: "startup", reason: "The new version did not start." }, "startup"],
  ] as const)("records a still-pending %o as a failed outcome classified %s", async (installation, reason) => {
    const h = harness(installation)
    expect(Option.isSome(await h.run(reconcilePreparedUpdate("1.0.0")))).toBe(true)
    expect(h.outcomes).toEqual([{ outcome: "failed", version: "2.0.0", from: Option.some("1.0.0"), reason: Option.some(reason) }])
  })
  it.each([
    [{ _tag: "Unattempted" }, []],
    [{ _tag: "Attempted" }, [{ outcome: "failed", version: "2.0.0", from: Option.some("1.0.0"), reason: Option.some("incomplete") }]],
    [{ _tag: "Failed", kind: "install", reason: "The package refused." }, [{ outcome: "failed", version: "2.0.0", from: Option.some("1.0.0"), reason: Option.some("install") }]],
  ] as const)("drops a download superseded by a newer installed version without calling %o applied", async (installation, outcomes) => {
    const h = harness(installation)
    expect(Option.isNone(await h.run(reconcilePreparedUpdate("3.0.0")))).toBe(true)
    expect(h.outcomes).toEqual(outcomes)
    expect(h.events).toEqual(["cleanup", "discard"])
  })
  it("records nothing for an unattempted pending update and survives an outcome write failure", async () => {
    const h = harness()
    expect(Option.isSome(await h.run(reconcilePreparedUpdate("1.0.0")))).toBe(true)
    expect(h.outcomes).toEqual([])
    const failing = harness({ _tag: "Attempted" })
    expect(Option.isNone(await failing.run(reconcilePreparedUpdate("2.0.0"), { recordOutcome: () => new PreparedUpdateFailed({ message: "disk full" }) }))).toBe(true)
    expect(failing.events).toEqual(["cleanup", "discard"])
  })
  it("retains an interrupted attempt without inventing an installer error", async () => {
    const h = harness({ _tag: "Attempted" })
    const pending = Option.getOrThrow(await h.run(reconcilePreparedUpdate("1.0.0")))
    expect(preparedUpdateFailure(pending)).toEqual(Option.some("The update did not complete."))
    expect(h.events).toEqual(["cleanup"])
  })
  it.each(["Unattempted", "Attempted", "Failed"] as const)("uses the same retained bytes and attempt barrier for explicit %s installation", async tag => {
    const h = harness(tag === "Failed" ? { _tag: tag, kind: "authorization", reason: "cancelled" } : { _tag: tag })
    expect(await h.run(installPreparedUpdate({ continuation: { _tag: "Desktop", showWindow: true }, allowAuthorizationPrompt: true }))).toBe("Started")
    expect(h.events).toEqual(["verify", "attempt", "install"])
    expect(Option.getOrThrow(h.pending()).installation).toEqual({ _tag: "Attempted" })
  })
  it("defers a background launch before verification, attempting or showing authorization", async () => {
    const h = harness()
    expect(await h.run(installPreparedUpdate({ continuation: { _tag: "Desktop", showWindow: false }, allowAuthorizationPrompt: false }), {}, { requiresAuthorization: true })).toBe("Deferred")
    expect(h.events).toEqual([])
    expect(Option.getOrThrow(h.pending()).installation._tag).toBe("Unattempted")
  })
  it("allows an explicit tray action to authorize installation while preserving a hidden window", async () => {
    const h = harness()
    expect(await h.run(installPreparedUpdate({ continuation: { _tag: "Desktop", showWindow: false }, allowAuthorizationPrompt: true }), {}, {
      requiresAuthorization: true,
      install: (_archive, _release, continuation) => Effect.sync(() => {
        expect(continuation).toEqual({ _tag: "Desktop", showWindow: false })
        expect(Option.getOrThrow(h.pending()).installation._tag).toBe("Attempted")
        h.events.push("install")
      }),
    })).toBe("Started")
    expect(h.events).toEqual(["verify", "attempt", "install"])
  })
  it("never invokes an installer after failed verification or an unsuccessful attempt write", async () => {
    for (const operation of ["verify", "recordAttempt"] as const) {
      const h = harness()
      expect((await h.run(installPreparedUpdate({ continuation: { _tag: "Desktop", showWindow: true }, allowAuthorizationPrompt: true }).pipe(Effect.either), { [operation]: () => new PreparedUpdateFailed({ message: "injected failure" }) }))._tag).toBe("Left")
      expect(h.events).not.toContain("install")
      if (operation === "verify") expect(h.events).toContain("failure:verify")
      else expect(h.events.some(event => event.startsWith("failure"))).toBe(false)
    }
  })
  it("persists a known invocation failure against the same release", async () => {
    const h = harness()
    expect((await h.run(installPreparedUpdate({ continuation: { _tag: "Desktop", showWindow: true }, allowAuthorizationPrompt: true }).pipe(Effect.either), {}, { install: () => new ApplicationUpdateFailed({ message: "System authorization was cancelled" }) }))._tag).toBe("Left")
    expect(h.events).toEqual(["verify", "attempt", "failure:install"])
    expect(Option.getOrThrow(h.pending()).installation).toEqual({ _tag: "Failed", kind: "install", reason: "System authorization was cancelled" })
  })
})

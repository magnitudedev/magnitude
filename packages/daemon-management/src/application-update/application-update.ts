import { Clock, Context, Effect, ExecutionStrategy, Exit, Fiber, Option, Schema, Scope, Stream, SubscriptionRef } from "effect"
import { isNewerVersion } from "@magnitudedev/release"
import { UpdateFailureReason, UpdateRelease, type UpdateCheckReason } from "@magnitudedev/release/hosted-update"
import type { ApplicationUpdateState, ApplicationUpdateUnavailableKind } from "@magnitudedev/sdk/desktop-host"
import { UpdatePreferences } from "../desktop-native/update-preferences"
import { PreparedUpdateStore, type PreparedUpdate } from "../desktop-native/prepared-update"

export class ApplicationUpdateFailed extends Schema.TaggedError<ApplicationUpdateFailed>()("ApplicationUpdateFailed", {
  message: Schema.String,
}) {}
type Candidate = typeof UpdateRelease.Type
export interface ApplicationUpdateSource {
  readonly check: (reason: UpdateCheckReason) => Effect.Effect<Option.Option<Candidate>, ApplicationUpdateFailed>
  readonly download: (candidate: Candidate, progress: (completed: number, total?: number) => Effect.Effect<void>) => Effect.Effect<string, ApplicationUpdateFailed, Scope.Scope>
  readonly stage: (archive: string, candidate: Candidate) => Effect.Effect<void, ApplicationUpdateFailed>
}
export const ApplicationUpdateSource = Context.GenericTag<ApplicationUpdateSource>("@magnitudedev/daemon-management/ApplicationUpdateSource")

const Transfer = Schema.Union(
  Schema.TaggedStruct("Idle", {}),
  Schema.TaggedStruct("Available", { candidate: UpdateRelease, failed: Schema.OptionFromSelf(UpdateFailureReason) }),
  Schema.TaggedStruct("Downloading", { candidate: UpdateRelease, completed: Schema.Number, total: Schema.Number, automatic: Schema.Boolean }),
  Schema.TaggedStruct("Cancelling", { candidate: UpdateRelease }),
  Schema.TaggedStruct("Staging", { candidate: UpdateRelease }),
  Schema.TaggedStruct("Ready", { version: Schema.String }),
  Schema.TaggedStruct("InstallationFailed", { version: Schema.String, message: Schema.String }),
  Schema.TaggedStruct("Failed", { message: Schema.String }),
  Schema.TaggedStruct("Closed", {}),
)
type Transfer = typeof Transfer.Type
type State = { readonly transfer: Transfer; readonly check: ApplicationUpdateState["check"]; readonly preference: ApplicationUpdateState["preference"] }
const present = (state: State): ApplicationUpdateState => {
  const transfer = state.transfer
  switch (transfer._tag) {
    case "Available": return { ...state, transfer: { _tag: "Available", version: transfer.candidate.version, bytes: transfer.candidate.bytes, failed: transfer.failed } }
    case "Downloading": return { ...state, transfer: { _tag: "Downloading", version: transfer.candidate.version, completed: transfer.completed, total: transfer.total } }
    case "Cancelling": return { ...state, transfer: { _tag: "Cancelling" } }
    case "Staging": return { ...state, transfer: { _tag: "Staging", version: transfer.candidate.version } }
    default: return { ...state, transfer }
  }
}
export interface ApplicationUpdate {
  readonly state: Effect.Effect<ApplicationUpdateState>
  readonly changes: Stream.Stream<ApplicationUpdateState>
  readonly check: (reason: UpdateCheckReason) => Effect.Effect<void, ApplicationUpdateFailed>
  readonly download: Effect.Effect<void, ApplicationUpdateFailed>
  readonly discard: Effect.Effect<void, ApplicationUpdateFailed>
  readonly setAutoDownload: (enabled: boolean) => Effect.Effect<void, ApplicationUpdateFailed>
  readonly requireReady: Effect.Effect<void, ApplicationUpdateFailed>
  readonly close: Effect.Effect<void>
}
export const ApplicationUpdate = Context.GenericTag<ApplicationUpdate>("@magnitudedev/daemon-management/ApplicationUpdate")

/** Why `version` is held back from unattended updates, if it failed here; holds saved without a reason were failed installs. */
export const heldUpdateFailure = (store: PreparedUpdateStore, version: string) => store.hold.pipe(
  Effect.map(Option.filter(hold => Option.exists(hold.version, held => held === version))),
  Effect.map(Option.map(hold => Option.getOrElse(hold.reason, () => "install" as const))), Effect.orElseSucceed(() => Option.none()))

const preparedTransfer = (pending: Option.Option<PreparedUpdate>): Transfer => Option.match(pending, {
  onNone: () => ({ _tag: "Idle" }),
  onSome: ({ release, installation }) => installation._tag === "Unattempted"
    ? { _tag: "Ready", version: release.version }
    : { _tag: "InstallationFailed", version: release.version, message: installation._tag === "Failed" ? installation.reason : "The update did not complete." },
})

/** Checks and transfers have independent admission; workers belong to the application owner. */
export const makeApplicationUpdate = (pending: Option.Option<PreparedUpdate> = Option.none()) => Effect.gen(function* () {
  const source = yield* ApplicationUpdateSource
  const store = yield* PreparedUpdateStore
  const preferences = yield* UpdatePreferences
  const preference = yield* preferences.read.pipe(Effect.match({
    onSuccess: autoDownload => ({ _tag: "Known", autoDownload }) as const,
    onFailure: error => ({ _tag: "Unavailable", message: error.message }) as const,
  }))
  const owner = yield* Scope.fork(yield* Scope.Scope, ExecutionStrategy.sequential)
  const state = yield* SubscriptionRef.make<State>({ preference, check: { _tag: "Idle" }, transfer: preparedTransfer(pending) })
  const gate = yield* Effect.makeSemaphore(1)
  let transferWorker: Option.Option<Fiber.RuntimeFiber<void, never>> = Option.none()
  const closed = new ApplicationUpdateFailed({ message: "Magnitude is quitting." })
  const autoEnabled = (current: State) => current.preference._tag === "Known" && current.preference.autoDownload
  const failTransfer = (error: ApplicationUpdateFailed) => gate.withPermits(1)(SubscriptionRef.update(state, (current): State =>
    current.transfer._tag === "Downloading" || current.transfer._tag === "Staging"
      ? { ...current, transfer: { _tag: "Failed", message: error.message } } : current))

  // Caller owns the gate. Cancelling retains admission until scoped file cleanup has finished.
  const startDownload = (candidate: Candidate, automatic: boolean): Effect.Effect<void> => Effect.gen(function* () {
    yield* SubscriptionRef.update(state, (current): State => ({ ...current, transfer: { _tag: "Downloading", candidate, completed: 0, total: candidate.bytes, automatic } }))
    transferWorker = Option.some(yield* Effect.scoped(Effect.gen(function* () {
      const archive = yield* source.download(candidate, (completed, total) => SubscriptionRef.update(state, (current): State => current.transfer._tag === "Downloading"
        ? { ...current, transfer: { ...current.transfer, completed, total: total ?? current.transfer.total } } : current))
      const admitted = yield* gate.withPermits(1)(Effect.gen(function* () {
        const current = yield* SubscriptionRef.get(state)
        if (current.transfer._tag !== "Downloading") return false
        yield* SubscriptionRef.set(state, { ...current, transfer: { _tag: "Staging", candidate } })
        return true
      }))
      if (!admitted) return
      yield* source.stage(archive, candidate)
      yield* gate.withPermits(1)(SubscriptionRef.update(state, (current): State => current.transfer._tag === "Staging"
        ? { ...current, transfer: { _tag: "Ready", version: candidate.version } } : current))
    })).pipe(
      Effect.catchAllDefect(() => Effect.fail(new ApplicationUpdateFailed({ message: "The update could not finish. Check again to retry." }))),
      Effect.catchAll(failTransfer),
      Effect.ensuring(gate.withPermits(1)(Effect.gen(function* () {
        const current = yield* SubscriptionRef.get(state)
        if (current.transfer._tag !== "Cancelling") return
        yield* SubscriptionRef.set(state, { ...current, transfer: { _tag: "Available", candidate: current.transfer.candidate, failed: yield* heldUpdateFailure(store, current.transfer.candidate.version) } })
        if (autoEnabled(current)) yield* startDownload(current.transfer.candidate, true)
      }))),
      Effect.interruptible, Effect.forkIn(owner),
    ))
  })
  const close = Effect.gen(function* () {
    yield* gate.withPermits(1)(SubscriptionRef.update(state, (current): State => ({ ...current, transfer: { _tag: "Closed" } })))
    // Finalizers can acquire the gate; never await them while holding it.
    yield* Scope.close(owner, Exit.void)
  }).pipe(Effect.uninterruptible)
  yield* Effect.addFinalizer(() => close)
  // A version that failed to install or start here is offered, but only a person downloads it again.
  // Downloading explicitly lifts the hold, so an unattended retry follows without waiting it out.
  const releaseHold = store.releaseHold.pipe(Effect.ignore)
  // A person checking again lifts only the wait; the version that failed stays held until downloaded explicitly.
  const liftHoldWait = store.hold.pipe(Effect.flatMap(Option.match({ onNone: () => Effect.void,
    onSome: hold => Option.isSome(hold.version) ? store.recordHold({ ...hold, until: 0 }) : store.releaseHold })), Effect.ignore)
  const check = (reason: UpdateCheckReason) => gate.withPermits(1)(Effect.gen(function* () {
    const current = yield* SubscriptionRef.get(state)
    if (current.transfer._tag === "Closed") return yield* closed
    if (current.check._tag === "Checking") return
    if (reason === "manual") yield* liftHoldWait
    yield* SubscriptionRef.set(state, { ...current, check: { _tag: "Checking" } })
    yield* source.check(reason).pipe(
      Effect.flatMap(candidate => gate.withPermits(1)(Effect.gen(function* () {
        const current = yield* SubscriptionRef.get(state)
        if (current.transfer._tag === "Closed") return
        const settled = ["Idle", "Available", "Failed", "Ready", "InstallationFailed"].includes(current.transfer._tag)
        // The newest release is always the one offered: a newer candidate supersedes a prepared update,
        // which stays installable on disk until the candidate's own preparation replaces it, so a state
        // that no longer shows it reads it back.
        const prepared: Transfer = current.transfer._tag === "Ready" || current.transfer._tag === "InstallationFailed" ? current.transfer
          : settled ? yield* store.read.pipe(Effect.map(preparedTransfer), Effect.orElseSucceed((): Transfer => ({ _tag: "Idle" }))) : { _tag: "Idle" }
        const offered = Option.filter(candidate, release => prepared._tag !== "Ready" && prepared._tag !== "InstallationFailed" || isNewerVersion(release.version, prepared.version))
        const failed = Option.isSome(offered) ? yield* heldUpdateFailure(store, offered.value.version) : Option.none()
        const next: State = { ...current, check: { _tag: "Succeeded", at: yield* Clock.currentTimeMillis },
          transfer: settled ? Option.isSome(offered) ? { _tag: "Available", candidate: offered.value, failed } : prepared : current.transfer }
        yield* SubscriptionRef.set(state, next)
        if (settled && Option.isSome(offered) && autoEnabled(next) && Option.isNone(failed)) yield* startDownload(offered.value, true)
      }))),
      Effect.catchAll(error => gate.withPermits(1)(SubscriptionRef.update(state, (current): State => current.transfer._tag === "Closed" ? current
        : { ...current, check: { _tag: "Failed", message: error.message } }))),
      Effect.catchAllDefect(() => gate.withPermits(1)(SubscriptionRef.update(state, (current): State => current.transfer._tag === "Closed" ? current
        : { ...current, check: { _tag: "Failed", message: "Could not check for updates." } }))),
      Effect.interruptible, Effect.forkIn(owner),
    )
  })).pipe(Effect.uninterruptible)
  return ApplicationUpdate.of({
    state: SubscriptionRef.get(state).pipe(Effect.map(present)), changes: state.changes.pipe(Stream.map(present)), close, check,
    discard: gate.withPermits(1)(Effect.gen(function* () {
      const current = yield* SubscriptionRef.get(state)
      if (current.transfer._tag !== "Ready" && current.transfer._tag !== "InstallationFailed") {
        return yield* new ApplicationUpdateFailed({ message: "There is no prepared update to discard." })
      }
      yield* store.discard.pipe(Effect.mapError(error => new ApplicationUpdateFailed({ message: error.message })))
      yield* SubscriptionRef.set(state, { ...current, transfer: { _tag: "Idle" }, check: { _tag: "Idle" } })
    })).pipe(Effect.uninterruptible),
    requireReady: SubscriptionRef.get(state).pipe(Effect.flatMap(current => (current.transfer._tag === "Ready" || current.transfer._tag === "InstallationFailed") ? Effect.void
      : new ApplicationUpdateFailed({ message: "Download the application update before restarting." }))),
    download: gate.withPermits(1)(Effect.gen(function* () {
      const current = yield* SubscriptionRef.get(state)
      // Already under way or done: the reply's state says so.
      if (["Downloading", "Staging", "Ready"].includes(current.transfer._tag)) return
      if (current.transfer._tag !== "Available") return yield* new ApplicationUpdateFailed({ message: "Check for an available update before downloading." })
      yield* releaseHold
      yield* startDownload(current.transfer.candidate, false)
    })).pipe(Effect.uninterruptible),
    setAutoDownload: enabled => gate.withPermits(1)(Effect.gen(function* () {
      if ((yield* SubscriptionRef.get(state)).transfer._tag === "Closed") return yield* closed
      yield* preferences.write(enabled).pipe(Effect.mapError(error => new ApplicationUpdateFailed({ message: error.message })))
      yield* SubscriptionRef.update(state, (current): State => ({ ...current, preference: { _tag: "Known", autoDownload: enabled } }))
      const current = yield* SubscriptionRef.get(state)
      if (enabled && current.transfer._tag === "Available" && Option.isNone(current.transfer.failed)) yield* startDownload(current.transfer.candidate, true)
      if (!enabled && current.transfer._tag === "Downloading" && current.transfer.automatic) {
        yield* SubscriptionRef.set(state, { ...current, transfer: { _tag: "Cancelling", candidate: current.transfer.candidate } })
        if (Option.isSome(transferWorker)) yield* Fiber.interruptFork(transferWorker.value)
      }
    })).pipe(Effect.uninterruptible),
  })
})

export const unavailableApplicationUpdate = (kind: ApplicationUpdateUnavailableKind, message: string): ApplicationUpdate => {
  const state: ApplicationUpdateState = { transfer: { _tag: "Unavailable", kind, message }, check: { _tag: "Idle" }, preference: { _tag: "Unavailable", message } }
  return { state: Effect.succeed(state), changes: Stream.succeed(state), check: () => new ApplicationUpdateFailed({ message }),
    download: new ApplicationUpdateFailed({ message }), discard: new ApplicationUpdateFailed({ message }), setAutoDownload: () => new ApplicationUpdateFailed({ message }),
    requireReady: new ApplicationUpdateFailed({ message }), close: Effect.void }
}

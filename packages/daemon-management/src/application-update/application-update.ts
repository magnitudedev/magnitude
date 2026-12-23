import { Clock, Context, Effect, ExecutionStrategy, Exit, Fiber, Option, Schema, Scope, Stream, SubscriptionRef } from "effect"
import { isNewerVersion, isValidVersion } from "@magnitudedev/release"
import { UpdateFailureReason, UpdateRelease, type InstallationOffer, type UpdateCheckReason } from "@magnitudedev/release/hosted-update"
import type { ApplicationUpdateAvailableVersions, ApplicationUpdateDowngradeMode, ApplicationUpdateState, ApplicationUpdateUnavailableKind } from "@magnitudedev/sdk/desktop-host"
import { UpdatePreferences, type UpdatePreference } from "../desktop-native/update-preferences"
import { PreparedUpdateStore, type PreparedUpdate } from "../desktop-native/prepared-update"

export class ApplicationUpdateFailed extends Schema.TaggedError<ApplicationUpdateFailed>()("ApplicationUpdateFailed", {
  message: Schema.String,
}) {}

/** Real historical releases before pinning existed do not read `pinnedVersion`; turning off auto-download keeps them pinned. */
export const FIRST_PIN_AWARE_VERSION = "0.3.20"
export const isPrePinVersion = (version: string): boolean =>
  isValidVersion(version) && isNewerVersion(version, "0.0.999") && isNewerVersion(FIRST_PIN_AWARE_VERSION, version)

type Candidate = typeof UpdateRelease.Type
export interface ApplicationUpdateSource {
  readonly check: (reason: UpdateCheckReason, options?: { readonly pinned?: boolean }) => Effect.Effect<Option.Option<Candidate>, ApplicationUpdateFailed>
  readonly download: (candidate: Candidate, progress: (completed: number, total?: number) => Effect.Effect<void>) => Effect.Effect<string, ApplicationUpdateFailed, Scope.Scope>
  readonly stage: (archive: string, candidate: Candidate, options?: { readonly explicit?: boolean }) => Effect.Effect<void, ApplicationUpdateFailed>
  readonly resolveVersion?: (version: string) => Effect.Effect<InstallationOffer, ApplicationUpdateFailed>
  readonly downloadOffer?: (offer: InstallationOffer, progress: (completed: number, total?: number) => Effect.Effect<void>) => Effect.Effect<string, ApplicationUpdateFailed, Scope.Scope>
  readonly listVersions?: Effect.Effect<ReadonlyArray<string>, ApplicationUpdateFailed>
}
export const ApplicationUpdateSource = Context.GenericTag<ApplicationUpdateSource>("@magnitudedev/daemon-management/ApplicationUpdateSource")

const Transfer = Schema.Union(
  Schema.TaggedStruct("Idle", {}),
  Schema.TaggedStruct("Available", { candidate: UpdateRelease, failed: Schema.OptionFromSelf(UpdateFailureReason) }),
  Schema.TaggedStruct("Downloading", { candidate: UpdateRelease, completed: Schema.Number, total: Schema.Number, automatic: Schema.Boolean, explicit: Schema.Boolean }),
  Schema.TaggedStruct("Cancelling", { candidate: UpdateRelease }),
  Schema.TaggedStruct("Staging", { candidate: UpdateRelease, explicit: Schema.Boolean }),
  Schema.TaggedStruct("Ready", { version: Schema.String, explicit: Schema.Boolean }),
  Schema.TaggedStruct("InstallationFailed", { version: Schema.String, message: Schema.String, explicit: Schema.Boolean }),
  Schema.TaggedStruct("Failed", { message: Schema.String }),
  Schema.TaggedStruct("Closed", {}),
)
type Transfer = typeof Transfer.Type
type State = {
  readonly transfer: Transfer
  readonly check: ApplicationUpdateState["check"]
  readonly preference: ApplicationUpdateState["preference"]
  readonly previousVersion: Option.Option<string>
  readonly availableVersions: ApplicationUpdateAvailableVersions
  readonly downgradeMode: ApplicationUpdateDowngradeMode
}
const present = (state: State): ApplicationUpdateState => {
  const transfer = state.transfer
  const base = {
    check: state.check,
    preference: state.preference,
    previousVersion: state.previousVersion,
    availableVersions: Option.some(state.availableVersions),
    downgradeMode: Option.some(state.downgradeMode),
  }
  switch (transfer._tag) {
    case "Available": return { ...base, transfer: { _tag: "Available", version: transfer.candidate.version, bytes: transfer.candidate.bytes, failed: transfer.failed } }
    case "Downloading": return { ...base, transfer: { _tag: "Downloading", version: transfer.candidate.version, completed: transfer.completed, total: transfer.total, ...(transfer.explicit ? { explicit: true } : {}) } }
    case "Cancelling": return { ...base, transfer: { _tag: "Cancelling" } }
    case "Staging": return { ...base, transfer: { _tag: "Staging", version: transfer.candidate.version, ...(transfer.explicit ? { explicit: true } : {}) } }
    case "Ready": return { ...base, transfer: { _tag: "Ready", version: transfer.version, ...(transfer.explicit ? { explicit: true } : {}) } }
    case "InstallationFailed": return { ...base, transfer: { _tag: "InstallationFailed", version: transfer.version, message: transfer.message, ...(transfer.explicit ? { explicit: true } : {}) } }
    default: return { ...base, transfer }
  }
}
export interface ApplicationUpdate {
  readonly state: Effect.Effect<ApplicationUpdateState>
  readonly changes: Stream.Stream<ApplicationUpdateState>
  readonly check: (reason: UpdateCheckReason) => Effect.Effect<void, ApplicationUpdateFailed>
  readonly download: Effect.Effect<void, ApplicationUpdateFailed>
  readonly discard: Effect.Effect<void, ApplicationUpdateFailed>
  readonly setAutoDownload: (enabled: boolean) => Effect.Effect<void, ApplicationUpdateFailed>
  readonly setPinnedVersion: (version: Option.Option<string>) => Effect.Effect<void, ApplicationUpdateFailed>
  readonly installVersion: (version: string) => Effect.Effect<void, ApplicationUpdateFailed>
  readonly refresh: Effect.Effect<void, ApplicationUpdateFailed>
  readonly requireReady: Effect.Effect<void, ApplicationUpdateFailed>
  /** Admits installation of the prepared update, superseding a failed channel update if a newer release is available. */
  readonly prepareInstall: Effect.Effect<"Restart" | "Superseding", ApplicationUpdateFailed>
  readonly close: Effect.Effect<void>
}
export const ApplicationUpdate = Context.GenericTag<ApplicationUpdate>("@magnitudedev/daemon-management/ApplicationUpdate")

export const pinnedUpdateRefusal = (version: string) =>
  `Magnitude is pinned to ${version}. Run \`magnitude update unpin\` to resume updates, or \`magnitude update install <version>\` to switch versions.`

export const linuxDesktopDowngradeRefusal = (version: string) =>
  `Downgrading the Linux desktop package requires a terminal with sudo. Stop Magnitude and run \`magnitude update install ${version}\` (or \`curl -fsSL https://magnitude.dev/install.sh | sh -s -- --desktop --version ${version}\`).`

/** Why `version` is held back from unattended updates, if it failed here; holds saved without a reason were failed installs. */
export const heldUpdateFailure = (store: PreparedUpdateStore, version: string) => store.hold.pipe(
  Effect.map(Option.filter(hold => Option.exists(hold.version, held => held === version))),
  Effect.map(Option.map(hold => Option.getOrElse(hold.reason, () => "install" as const))), Effect.orElseSucceed(() => Option.none()))

const preparedTransfer = (pending: Option.Option<PreparedUpdate>): Transfer => Option.match(pending, {
  onNone: () => ({ _tag: "Idle" }),
  onSome: ({ release, explicit, installation }) => installation._tag === "Unattempted"
    ? { _tag: "Ready", version: release.version, explicit: explicit === true }
    : { _tag: "InstallationFailed", version: release.version, message: installation._tag === "Failed" ? installation.reason : "The update did not complete.", explicit: explicit === true },
})

const presentPreference = (result: UpdatePreference): ApplicationUpdateState["preference"] => ({
  _tag: "Known",
  autoDownload: result.autoDownload,
  pinnedVersion: result.pinnedVersion,
})

export interface ApplicationUpdateOptions {
  readonly currentVersion?: string
  readonly downgradeMode?: ApplicationUpdateDowngradeMode
}

/** Checks and transfers have independent admission; workers belong to the application owner. */
export const makeApplicationUpdate = (
  pending: Option.Option<PreparedUpdate> = Option.none(),
  options: ApplicationUpdateOptions = {},
) => Effect.gen(function* () {
  const source = yield* ApplicationUpdateSource
  const store = yield* PreparedUpdateStore
  const preferences = yield* UpdatePreferences
  const readPreference = preferences.read.pipe(Effect.match({
    onSuccess: presentPreference,
    onFailure: error => ({ _tag: "Unavailable", message: error.message }) as const,
  }))
  const preference = yield* readPreference
  const previousVersion = yield* store.previousVersion.pipe(
    Effect.map(Option.filter(version => version !== options.currentVersion)),
    Effect.orElseSucceed(() => Option.none<string>()),
  )
  const downgradeMode: ApplicationUpdateDowngradeMode = options.downgradeMode ?? "InPlace"
  const owner = yield* Scope.fork(yield* Scope.Scope, ExecutionStrategy.sequential)
  const state = yield* SubscriptionRef.make<State>({
    preference,
    check: { _tag: "Idle" },
    transfer: preparedTransfer(pending),
    previousVersion,
    availableVersions: { _tag: "Idle" },
    downgradeMode,
  })
  const gate = yield* Effect.makeSemaphore(1)
  let transferWorker: Option.Option<Fiber.RuntimeFiber<void, never>> = Option.none()
  const closed = new ApplicationUpdateFailed({ message: "Magnitude is quitting." })
  const pinnedVersionOf = (current: State): Option.Option<string> =>
    current.preference._tag === "Known" ? current.preference.pinnedVersion : Option.none()
  const isPinned = (current: State) => Option.isSome(pinnedVersionOf(current))
  const autoEnabled = (current: State) =>
    current.preference._tag === "Known" && Option.isNone(current.preference.pinnedVersion) && current.preference.autoDownload
  const failTransfer = (error: ApplicationUpdateFailed) => gate.withPermits(1)(SubscriptionRef.update(state, (current): State =>
    current.transfer._tag === "Downloading" || current.transfer._tag === "Staging"
      ? { ...current, transfer: { _tag: "Failed", message: error.message } } : current))

  const syncPreference = Effect.gen(function* () {
    const fresh = yield* readPreference
    yield* SubscriptionRef.update(state, current => ({ ...current, preference: fresh }))
    return yield* SubscriptionRef.get(state)
  })

  // Caller owns the gate. Cancelling retains admission until scoped file cleanup has finished.
  const startTransfer = (
    candidate: Candidate,
    automatic: boolean,
    explicit: boolean,
    acquire: (progress: (completed: number, total?: number) => Effect.Effect<void>) => Effect.Effect<string, ApplicationUpdateFailed, Scope.Scope>,
  ): Effect.Effect<void> => Effect.gen(function* () {
    yield* SubscriptionRef.update(state, (current): State => ({
      ...current,
      transfer: { _tag: "Downloading", candidate, completed: 0, total: candidate.bytes, automatic, explicit },
    }))
    transferWorker = Option.some(yield* Effect.scoped(Effect.gen(function* () {
      const archive = yield* acquire((completed, total) => SubscriptionRef.update(state, (current): State => current.transfer._tag === "Downloading"
        ? { ...current, transfer: { ...current.transfer, completed, total: total ?? current.transfer.total } } : current))
      const admitted = yield* gate.withPermits(1)(Effect.gen(function* () {
        const current = yield* SubscriptionRef.get(state)
        if (current.transfer._tag !== "Downloading") return false
        yield* SubscriptionRef.set(state, { ...current, transfer: { _tag: "Staging", candidate, explicit } })
        return true
      }))
      if (!admitted) return
      yield* source.stage(archive, candidate, { explicit })
      yield* gate.withPermits(1)(SubscriptionRef.update(state, (current): State => current.transfer._tag === "Staging"
        ? { ...current, transfer: { _tag: "Ready", version: candidate.version, explicit } } : current))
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
  const startDownload = (candidate: Candidate, automatic: boolean) =>
    startTransfer(candidate, automatic, false, progress => source.download(candidate, progress))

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
  const canAutoReconcilePinned = (current: State): Option.Option<string> => {
    const pinned = pinnedVersionOf(current)
    if (Option.isNone(pinned) || options.currentVersion === undefined || pinned.value === options.currentVersion) return Option.none()
    if (downgradeMode === "Docker") return Option.none()
    if (downgradeMode === "LinuxTerminal" && !isNewerVersion(pinned.value, options.currentVersion)) return Option.none()
    if (!source.resolveVersion || !source.downloadOffer) return Option.none()
    const t = current.transfer
    if (t._tag === "Downloading" || t._tag === "Staging" || t._tag === "Cancelling" || t._tag === "Closed") return Option.none()
    if ((t._tag === "Ready" || t._tag === "InstallationFailed") && t.version === pinned.value) return Option.none()
    return pinned
  }
  let reconcilingPinned: Option.Option<string> = Option.none()
  const reconcilePinnedTarget = (current: State) => Effect.gen(function* () {
    const target = canAutoReconcilePinned(current)
    if (Option.isNone(target) || Option.contains(reconcilingPinned, target.value)) return
    if (Option.isSome(yield* heldUpdateFailure(store, target.value))) return
    reconcilingPinned = target
    yield* source.resolveVersion!(target.value).pipe(
      Effect.flatMap(offer => gate.withPermits(1)(Effect.gen(function* () {
        const latest = yield* SubscriptionRef.get(state)
        if (!Option.contains(canAutoReconcilePinned(latest), target.value)) return
        if (isPrePinVersion(target.value)) {
          yield* preferences.writePinnedVersion(Option.some(target.value), { disableAutoDownload: true }).pipe(Effect.ignore)
        }
        yield* startTransfer(offer.release, false, true, progress => source.downloadOffer!(offer, progress))
      }))),
      Effect.catchAll(error => gate.withPermits(1)(SubscriptionRef.update(state, (latest): State =>
        latest.transfer._tag === "Closed" ? latest : { ...latest, transfer: { _tag: "Failed", message: error.message } }))),
      Effect.catchAllDefect(() => gate.withPermits(1)(SubscriptionRef.update(state, (latest): State =>
        latest.transfer._tag === "Closed" ? latest : { ...latest, transfer: { _tag: "Failed", message: `Could not resolve Magnitude ${target.value}.` } }))),
      Effect.ensuring(Effect.sync(() => { if (Option.contains(reconcilingPinned, target.value)) reconcilingPinned = Option.none() })),
      Effect.interruptible,
      Effect.forkIn(owner),
    )
  })

  const check = (reason: UpdateCheckReason) => gate.withPermits(1)(Effect.gen(function* () {
    const current = yield* syncPreference
    if (current.transfer._tag === "Closed") return yield* closed
    if (current.check._tag === "Checking") return
    if (reason === "manual") yield* liftHoldWait
    const pinned = isPinned(current)
    yield* SubscriptionRef.set(state, { ...current, check: { _tag: "Checking" } })
    yield* source.check(reason, { pinned }).pipe(
      Effect.flatMap(candidate => gate.withPermits(1)(Effect.gen(function* () {
        const current = yield* syncPreference
        if (current.transfer._tag === "Closed") return
        const settled = ["Idle", "Available", "Failed", "Ready", "InstallationFailed"].includes(current.transfer._tag)
        // The newest release is always the one offered unless an explicit version switch is already
        // prepared; a channel check never supersedes a user-requested explicit version switch.
        const prepared: Transfer = current.transfer._tag === "Ready" || current.transfer._tag === "InstallationFailed" ? current.transfer
          : settled ? yield* store.read.pipe(Effect.map(preparedTransfer), Effect.orElseSucceed((): Transfer => ({ _tag: "Idle" }))) : { _tag: "Idle" }
        const explicitPrepared = (prepared._tag === "Ready" || prepared._tag === "InstallationFailed") && prepared.explicit
        const offered = explicitPrepared
          ? Option.none<Candidate>()
          : Option.filter(candidate, release => prepared._tag !== "Ready" && prepared._tag !== "InstallationFailed" || isNewerVersion(release.version, prepared.version))
        const failed = Option.isSome(offered) ? yield* heldUpdateFailure(store, offered.value.version) : Option.none()
        const next: State = { ...current, check: { _tag: "Succeeded", at: yield* Clock.currentTimeMillis },
          transfer: settled ? Option.isSome(offered) ? { _tag: "Available", candidate: offered.value, failed } : prepared : current.transfer }
        yield* SubscriptionRef.set(state, next)
        if (settled && Option.isSome(offered) && autoEnabled(next) && Option.isNone(failed)) yield* startDownload(offered.value, true)
        yield* reconcilePinnedTarget(next)
      }))),
      Effect.catchAll(error => gate.withPermits(1)(SubscriptionRef.update(state, (current): State => current.transfer._tag === "Closed" ? current
        : { ...current, check: { _tag: "Failed", message: error.message } }))),
      Effect.catchAllDefect(() => gate.withPermits(1)(SubscriptionRef.update(state, (current): State => current.transfer._tag === "Closed" ? current
        : { ...current, check: { _tag: "Failed", message: "Could not check for updates." } }))),
      Effect.interruptible, Effect.forkIn(owner),
    )
  })).pipe(Effect.uninterruptible)

  const setPinnedVersion = (version: Option.Option<string>) => gate.withPermits(1)(Effect.gen(function* () {
    const initial = yield* syncPreference
    if (initial.transfer._tag === "Closed") return yield* closed
    if (Option.isSome(version) && !isValidVersion(version.value)) {
      return yield* new ApplicationUpdateFailed({ message: `Invalid version: ${version.value}` })
    }
    yield* preferences.writePinnedVersion(version).pipe(Effect.mapError(error => new ApplicationUpdateFailed({ message: error.message })))
    yield* SubscriptionRef.update(state, (current): State => ({
      ...current,
      preference: {
        _tag: "Known",
        autoDownload: current.preference._tag === "Known" ? current.preference.autoDownload : true,
        pinnedVersion: version,
      },
    }))
    const current = yield* SubscriptionRef.get(state)
    if (Option.isSome(version)) {
      if (current.transfer._tag === "Downloading" && current.transfer.automatic) {
        yield* SubscriptionRef.set(state, { ...current, transfer: { _tag: "Cancelling", candidate: current.transfer.candidate } })
        if (Option.isSome(transferWorker)) yield* Fiber.interruptFork(transferWorker.value)
      } else if ((current.transfer._tag === "Ready" || current.transfer._tag === "InstallationFailed") && !current.transfer.explicit) {
        yield* store.discard.pipe(Effect.ignore)
        yield* SubscriptionRef.set(state, { ...current, transfer: { _tag: "Idle" } })
      }
      return
    }
    if (autoEnabled(current) && current.transfer._tag === "Available" && Option.isNone(current.transfer.failed)) {
      yield* startDownload(current.transfer.candidate, true)
    }
  })).pipe(Effect.uninterruptible)

  const installVersion = (version: string) => Effect.gen(function* () {
    if (!isValidVersion(version)) return yield* new ApplicationUpdateFailed({ message: `Invalid version: ${version}` })
    const initial = yield* SubscriptionRef.get(state)
    if (initial.transfer._tag === "Closed") return yield* closed
    if (options.currentVersion === version) {
      yield* setPinnedVersion(Option.some(version))
      return
    }
    if (downgradeMode === "Docker") {
      return yield* new ApplicationUpdateFailed({
        message: `Magnitude in a container is updated by its image, not in place. Pull the image (docker pull magnitudedev/magnitude:${version}) and recreate the container.`,
      })
    }
    if (downgradeMode === "LinuxTerminal" && options.currentVersion !== undefined && !isNewerVersion(version, options.currentVersion)) {
      return yield* new ApplicationUpdateFailed({ message: linuxDesktopDowngradeRefusal(version) })
    }
    if (!source.resolveVersion || !source.downloadOffer) {
      return yield* new ApplicationUpdateFailed({ message: "Installing a specific version is not available in this build." })
    }
    const offer = yield* source.resolveVersion(version)
    yield* gate.withPermits(1)(Effect.gen(function* () {
      const current = yield* SubscriptionRef.get(state)
      if (current.transfer._tag === "Closed") return yield* closed
      if (current.transfer._tag === "Downloading" || current.transfer._tag === "Staging" || current.transfer._tag === "Cancelling") {
        if (current.transfer._tag === "Downloading" && current.transfer.automatic && Option.isSome(transferWorker)) {
          yield* Fiber.interruptFork(transferWorker.value)
        } else {
          return yield* new ApplicationUpdateFailed({ message: "Another update download is already in progress." })
        }
      }
      const disableAutoDownload = isPrePinVersion(version)
      yield* preferences.writePinnedVersion(Option.some(version), { disableAutoDownload }).pipe(
        Effect.mapError(error => new ApplicationUpdateFailed({ message: error.message })),
      )
      yield* SubscriptionRef.update(state, (value): State => ({
        ...value,
        preference: {
          _tag: "Known",
          autoDownload: disableAutoDownload ? false : value.preference._tag === "Known" ? value.preference.autoDownload : true,
          pinnedVersion: Option.some(version),
        },
      }))
      yield* releaseHold
      yield* startTransfer(offer.release, false, true, progress => source.downloadOffer!(offer, progress))
    }))
  }).pipe(Effect.uninterruptible)

  const refresh = gate.withPermits(1)(Effect.gen(function* () {
    const current = yield* syncPreference
    if (current.transfer._tag === "Closed") return
    yield* reconcilePinnedTarget(current)
    if (!source.listVersions) return
    if (current.availableVersions._tag === "Loading" || current.availableVersions._tag === "Loaded") return
    yield* SubscriptionRef.set(state, { ...current, availableVersions: { _tag: "Loading" } })
    yield* source.listVersions.pipe(
      Effect.flatMap(versions => gate.withPermits(1)(SubscriptionRef.update(state, (value): State =>
        value.transfer._tag === "Closed" ? value : { ...value, availableVersions: { _tag: "Loaded", versions } }))),
      Effect.catchAll(error => gate.withPermits(1)(SubscriptionRef.update(state, (value): State =>
        value.transfer._tag === "Closed" ? value : { ...value, availableVersions: { _tag: "Failed", message: error.message } }))),
      Effect.catchAllDefect(() => gate.withPermits(1)(SubscriptionRef.update(state, (value): State =>
        value.transfer._tag === "Closed" ? value : { ...value, availableVersions: { _tag: "Failed", message: "Could not load available versions." } }))),
      Effect.interruptible,
      Effect.forkIn(owner),
    )
  })).pipe(Effect.uninterruptible)

  return ApplicationUpdate.of({
    state: SubscriptionRef.get(state).pipe(Effect.map(present)), changes: state.changes.pipe(Stream.map(present)), close, check,
    setPinnedVersion, installVersion, refresh,
    discard: gate.withPermits(1)(Effect.gen(function* () {
      const current = yield* SubscriptionRef.get(state)
      if (current.transfer._tag !== "Ready" && current.transfer._tag !== "InstallationFailed") {
        return yield* new ApplicationUpdateFailed({ message: "There is no prepared update to discard." })
      }
      yield* store.discard.pipe(Effect.mapError(error => new ApplicationUpdateFailed({ message: error.message })))
      yield* SubscriptionRef.set(state, { ...current, transfer: { _tag: "Idle" }, check: { _tag: "Idle" } })
    })).pipe(Effect.uninterruptible),
    requireReady: SubscriptionRef.get(state).pipe(Effect.flatMap(current => {
      if (current.transfer._tag === "Ready" || current.transfer._tag === "InstallationFailed") return Effect.void
      const pinned = pinnedVersionOf(current)
      if (Option.isSome(pinned)) return new ApplicationUpdateFailed({ message: pinnedUpdateRefusal(pinned.value) })
      return new ApplicationUpdateFailed({ message: "Download the application update before restarting." })
    })),
    prepareInstall: Effect.gen(function* () {
      const initial = yield* syncPreference
      if (initial.transfer._tag === "Ready") return "Restart" as const
      if (initial.transfer._tag !== "InstallationFailed") {
        const pinned = pinnedVersionOf(initial)
        if (Option.isSome(pinned)) return yield* new ApplicationUpdateFailed({ message: pinnedUpdateRefusal(pinned.value) })
        return yield* new ApplicationUpdateFailed({ message: "Download the application update before restarting." })
      }
      if (initial.transfer.explicit || isPinned(initial)) return "Restart" as const
      const failedVersion = initial.transfer.version
      // Before retrying a failed channel installer, check if a newer release has been published
      // so users aren't trapped retrying a stale broken installer when a fix is already live.
      const candidate = yield* source.check("manual", { pinned: false }).pipe(
        Effect.timeout("5 seconds"),
        Effect.orElseSucceed(() => Option.none<Candidate>()),
      )
      return yield* gate.withPermits(1)(Effect.gen(function* () {
        const current = yield* syncPreference
        if (current.transfer._tag === "Closed") return yield* closed
        if (current.transfer._tag === "Ready") return "Restart" as const
        if (current.transfer._tag !== "InstallationFailed") {
          if (current.transfer._tag === "Downloading" || current.transfer._tag === "Staging") return "Superseding" as const
          if (current.transfer._tag === "Available") {
            const pinned = pinnedVersionOf(current)
            if (Option.isSome(pinned)) return yield* new ApplicationUpdateFailed({ message: pinnedUpdateRefusal(pinned.value) })
            yield* releaseHold
            yield* startDownload(current.transfer.candidate, false)
            return "Superseding" as const
          }
          return yield* new ApplicationUpdateFailed({ message: "Download the application update before restarting." })
        }
        if (
          !current.transfer.explicit
          && !isPinned(current)
          && current.transfer.version === failedVersion
          && Option.isSome(candidate)
          && isNewerVersion(candidate.value.version, failedVersion)
          && Option.isNone(yield* heldUpdateFailure(store, candidate.value.version))
        ) {
          yield* liftHoldWait
          yield* SubscriptionRef.set(state, {
            ...current,
            check: { _tag: "Succeeded", at: yield* Clock.currentTimeMillis },
          })
          yield* startDownload(candidate.value, false)
          return "Superseding" as const
        }
        return "Restart" as const
      }))
    }),
    download: gate.withPermits(1)(Effect.gen(function* () {
      const current = yield* syncPreference
      const pinned = pinnedVersionOf(current)
      if (Option.isSome(pinned)) return yield* new ApplicationUpdateFailed({ message: pinnedUpdateRefusal(pinned.value) })
      // Already under way or done: the reply's state says so.
      if (["Downloading", "Staging", "Ready"].includes(current.transfer._tag)) return
      if (current.transfer._tag !== "Available") return yield* new ApplicationUpdateFailed({ message: "Check for an available update before downloading." })
      yield* releaseHold
      yield* startDownload(current.transfer.candidate, false)
    })).pipe(Effect.uninterruptible),
    setAutoDownload: enabled => gate.withPermits(1)(Effect.gen(function* () {
      if ((yield* SubscriptionRef.get(state)).transfer._tag === "Closed") return yield* closed
      yield* preferences.write(enabled).pipe(Effect.mapError(error => new ApplicationUpdateFailed({ message: error.message })))
      yield* SubscriptionRef.update(state, (current): State => ({
        ...current,
        preference: {
          _tag: "Known",
          autoDownload: enabled,
          pinnedVersion: current.preference._tag === "Known" ? current.preference.pinnedVersion : Option.none(),
        },
      }))
      const current = yield* SubscriptionRef.get(state)
      if (autoEnabled(current) && current.transfer._tag === "Available" && Option.isNone(current.transfer.failed)) yield* startDownload(current.transfer.candidate, true)
      if (!enabled && current.transfer._tag === "Downloading" && current.transfer.automatic) {
        yield* SubscriptionRef.set(state, { ...current, transfer: { _tag: "Cancelling", candidate: current.transfer.candidate } })
        if (Option.isSome(transferWorker)) yield* Fiber.interruptFork(transferWorker.value)
      }
    })).pipe(Effect.uninterruptible),
  })
})

export const unavailableApplicationUpdate = (kind: ApplicationUpdateUnavailableKind, message: string): ApplicationUpdate => {
  const state: ApplicationUpdateState = {
    transfer: { _tag: "Unavailable", kind, message },
    check: { _tag: "Idle" },
    preference: { _tag: "Unavailable", message },
    previousVersion: Option.none(),
    availableVersions: Option.some({ _tag: "Idle" }),
    downgradeMode: Option.some("InPlace"),
  }
  return {
    state: Effect.succeed(state), changes: Stream.succeed(state),
    check: () => new ApplicationUpdateFailed({ message }),
    download: new ApplicationUpdateFailed({ message }),
    discard: new ApplicationUpdateFailed({ message }),
    setAutoDownload: () => new ApplicationUpdateFailed({ message }),
    setPinnedVersion: () => new ApplicationUpdateFailed({ message }),
    installVersion: () => new ApplicationUpdateFailed({ message }),
    refresh: Effect.void,
    requireReady: new ApplicationUpdateFailed({ message }),
    prepareInstall: new ApplicationUpdateFailed({ message }),
    close: Effect.void,
  }
}

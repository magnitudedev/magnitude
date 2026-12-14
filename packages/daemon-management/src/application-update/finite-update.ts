import { Clock, Effect, Option, Schema } from "effect"
import { isNewerVersion, isValidVersion } from "@magnitudedev/release"
import { UpdateRelease } from "@magnitudedev/release/hosted-update"
import type { ApplicationUpdateState } from "@magnitudedev/sdk/desktop-host"
import { PreparedUpdateStore, type PreparedUpdate } from "../desktop-native/prepared-update"
import { UpdatePreferences } from "../desktop-native/update-preferences"
import { ApplicationUpdateFailed, ApplicationUpdateSource, heldUpdateFailure, isPrePinVersion, pinnedUpdateRefusal } from "./application-update"
import { acquireApplicationMaintenance } from "../desktop-native/application-owner"
import { preparedUpdateFailure } from "./prepared-update-installation"

const presentPrepared = (pending: Option.Option<PreparedUpdate>): ApplicationUpdateState["transfer"] => Option.match(pending, {
  onNone: () => ({ _tag: "Idle" }),
  onSome: record => Option.match(preparedUpdateFailure(record), {
    onNone: () => ({ _tag: "Ready", version: record.release.version, ...(record.explicit ? { explicit: true } : {}) }),
    onSome: message => ({ _tag: "InstallationFailed", version: record.release.version, message, ...(record.explicit ? { explicit: true } : {}) }),
  }),
})

/** Reads persisted preparation and preference only; no source, identity, owner or timer is acquired. */
export const readPreparedUpdateState = Effect.gen(function* () {
  const store = yield* PreparedUpdateStore
  const preferences = yield* UpdatePreferences
  const pending = yield* store.read
  const previousVersion = yield* store.previousVersion.pipe(Effect.orElseSucceed(() => Option.none<string>()))
  const preference = yield* preferences.read.pipe(Effect.match({
    onSuccess: ({ autoDownload, pinnedVersion }) => ({ _tag: "Known", autoDownload, pinnedVersion }) as const,
    onFailure: error => ({ _tag: "Unavailable", message: error.message }) as const,
  }))
  return {
    transfer: presentPrepared(pending),
    check: { _tag: "Idle" },
    preference,
    previousVersion,
    availableVersions: Option.some({ _tag: "Idle" as const }),
    downgradeMode: Option.some("InPlace" as const),
  } satisfies ApplicationUpdateState
}).pipe(Effect.mapError(error => new ApplicationUpdateFailed({ message: error.message })))

export const discardPreparedUpdate = Effect.gen(function* () {
  const store = yield* PreparedUpdateStore
  const initial = yield* readPreparedUpdateState
  if (initial.transfer._tag !== "Ready" && initial.transfer._tag !== "InstallationFailed") {
    return yield* new ApplicationUpdateFailed({ message: "There is no prepared update to discard." })
  }
  yield* store.discard
  return { ...initial, transfer: { _tag: "Idle" } } satisfies ApplicationUpdateState
}).pipe(Effect.mapError(error => new ApplicationUpdateFailed({ message: error.message })))

export const setFiniteUpdatePin = (version: Option.Option<string>) => Effect.gen(function* () {
  const store = yield* PreparedUpdateStore
  const preferences = yield* UpdatePreferences
  if (Option.isSome(version) && !isValidVersion(version.value)) {
    return yield* new ApplicationUpdateFailed({ message: `Invalid version: ${version.value}` })
  }
  yield* preferences.writePinnedVersion(version)
  if (Option.isSome(version)) {
    const pending = yield* store.read
    if (Option.isSome(pending) && !pending.value.explicit) {
      yield* store.discard
    }
  }
  return yield* readPreparedUpdateState
}).pipe(Effect.mapError(error => new ApplicationUpdateFailed({ message: error.message })))

/** Downloads and stages an explicitly requested signed version and sets the version pin. */
export const runFiniteVersionPreparation = (version: string) => Effect.scoped(Effect.gen(function* () {
  if (!isValidVersion(version)) return yield* new ApplicationUpdateFailed({ message: `Invalid version: ${version}` })
  const store = yield* PreparedUpdateStore
  const preferences = yield* UpdatePreferences
  const source = yield* ApplicationUpdateSource
  if (!source.resolveVersion || !source.downloadOffer) {
    return yield* new ApplicationUpdateFailed({ message: "Installing a specific version is not available in this build." })
  }
  const offer = yield* source.resolveVersion(version)
  yield* preferences.writePinnedVersion(Option.some(version), { disableAutoDownload: isPrePinVersion(version) })
  yield* store.removeAbandonedTransfers
  const archive = yield* source.downloadOffer(offer, () => Effect.void)
  yield* source.stage(archive, offer.release, { explicit: true })
  const saved = yield* store.read
  if (Option.isNone(saved) || !Schema.equivalence(UpdateRelease)(saved.value.release, offer.release) || saved.value.installation._tag !== "Unattempted") {
    return yield* new ApplicationUpdateFailed({ message: "The update download did not publish a complete prepared installer." })
  }
  return yield* readPreparedUpdateState
})).pipe(Effect.mapError(error => new ApplicationUpdateFailed({ message: error.message })))

/** Caller retains maintenance ownership. All transfer work ends before this finite command returns. */
export const runFiniteUpdatePreparation = (action: "check" | "download" | "discard") => Effect.scoped(Effect.gen(function* () {
  const store = yield* PreparedUpdateStore
  if (action === "discard") return yield* discardPreparedUpdate
  const initial = yield* readPreparedUpdateState
  const pinned = initial.preference._tag === "Known" ? initial.preference.pinnedVersion : Option.none<string>()
  if (action === "download" && Option.isSome(pinned)) {
    return yield* new ApplicationUpdateFailed({ message: pinnedUpdateRefusal(pinned.value) })
  }
  const source = yield* ApplicationUpdateSource
  const candidate = yield* source.check("manual", { pinned: Option.isSome(pinned) })
  const check = { _tag: "Succeeded", at: yield* Clock.currentTimeMillis } as const
  const explicitPrepared = (initial.transfer._tag === "Ready" || initial.transfer._tag === "InstallationFailed") && initial.transfer.explicit
  if (explicitPrepared) return { ...initial, check }
  // Only a release newer than a prepared update supersedes it.
  const prepared = initial.transfer._tag === "Ready" || initial.transfer._tag === "InstallationFailed" ? Option.some(initial.transfer.version) : Option.none()
  if (Option.isNone(candidate) || Option.exists(prepared, version => !isNewerVersion(candidate.value.version, version))) return { ...initial, check }
  if (action === "check") return { ...initial, check,
    transfer: { _tag: "Available", version: candidate.value.version, bytes: candidate.value.bytes, failed: yield* heldUpdateFailure(store, candidate.value.version) } } satisfies ApplicationUpdateState
  yield* store.removeAbandonedTransfers
  const archive = yield* source.download(candidate.value, () => Effect.void)
  yield* source.stage(archive, candidate.value)
  const saved = yield* store.read
  if (Option.isNone(saved) || !Schema.equivalence(UpdateRelease)(saved.value.release, candidate.value) || saved.value.installation._tag !== "Unattempted") {
    return yield* new ApplicationUpdateFailed({ message: "The update download did not publish a complete prepared installer." })
  }
  return { ...initial, check, transfer: presentPrepared(saved) } satisfies ApplicationUpdateState
})).pipe(Effect.mapError(error => new ApplicationUpdateFailed({ message: error.message })))

/** Admission is nonblocking and rechecks installation after acquiring the application lock. */
export const runApplicationUpdateMaintenance = (directory: string, action: "check" | "download" | "discard") =>
  Effect.scoped(acquireApplicationMaintenance(directory).pipe(Effect.zipRight(runFiniteUpdatePreparation(action))))

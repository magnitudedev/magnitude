import { Clock, Context, Duration, Effect, Option, Schema } from "effect"
import { isNewerVersion, isValidVersion } from "@magnitudedev/release"
import type { UpdateOutcome, UpdateRelease } from "@magnitudedev/release/hosted-update"
import { PreparedUpdateStore, type PreparedUpdate } from "@magnitudedev/daemon-management/desktop-native"
import { UpdateContinuation } from "./update-continuation"
import { ApplicationUpdateFailed } from "./application-update"

export interface PreparedUpdateInstaller {
  readonly requiresAuthorization: boolean
  /** Returns after the native handoff is admitted; the retiring owner then exits. */
  readonly install: (archive: string, release: UpdateRelease, continuation: UpdateContinuation) => Effect.Effect<void, ApplicationUpdateFailed>
}
export const UpdateInstallationIntent = Schema.Struct({
  continuation: UpdateContinuation,
  allowAuthorizationPrompt: Schema.Boolean,
})
export type UpdateInstallationIntent = typeof UpdateInstallationIntent.Type
export const PreparedUpdateInstaller = Context.GenericTag<PreparedUpdateInstaller>("@magnitudedev/daemon-management/PreparedUpdateInstaller")

export const preparedUpdateFailure = (record: PreparedUpdate): Option.Option<string> => {
  switch (record.installation._tag) {
    case "Unattempted": return Option.none()
    case "Attempted": return Option.some("The update did not complete.")
    case "Failed": return Option.some(record.installation.reason)
  }
}

const outcomeOf = (record: PreparedUpdate, applied: boolean): Option.Option<UpdateOutcome> => {
  const attempt = { version: record.release.version, from: record.from }
  if (applied) return Option.some({ ...attempt, outcome: "applied", reason: Option.none() })
  switch (record.installation._tag) {
    case "Unattempted": return Option.none()
    case "Attempted": return Option.some({ ...attempt, outcome: "failed", reason: Option.some("incomplete") })
    case "Failed": return Option.some({ ...attempt, outcome: "failed", reason: Option.some(record.installation.kind) })
  }
}

/** Native exclusion is checked first by bootstrap; this runs before any owned service starts. */
export const reconcilePreparedUpdate = (installedVersion: string) => Effect.gen(function* () {
  const store = yield* PreparedUpdateStore
  if (!isValidVersion(installedVersion)) return yield* new ApplicationUpdateFailed({ message: "Could not identify the installed application version." })
  yield* store.removeAbandonedTransfers
  const pending = yield* store.read
  if (Option.isNone(pending)) return pending
  const prepared = pending.value.release.version
  // Only the prepared version itself was applied. For channel updates, a newer installed version
  // supersedes the download; for explicit version switches (including downgrades), only a change
  // away from the version that prepared it supersedes the download.
  const applied = prepared === installedVersion
  const superseded = pending.value.explicit
    ? Option.exists(pending.value.from, from => installedVersion !== from)
    : isNewerVersion(installedVersion, prepared)
  yield* Option.match(outcomeOf(pending.value, applied), { onNone: () => Effect.void, onSome: store.recordOutcome }).pipe(Effect.ignore)
  if (applied || superseded) {
    yield* store.discard
    return Option.none<PreparedUpdate>()
  }
  return pending
}).pipe(Effect.mapError(error => new ApplicationUpdateFailed({ message: error.message })))

/**
 * The running version, applied by an update, failed before its service first became ready: records
 * `failed`/`startup` for the next check and holds the version back from unattended download and
 * installation, with no unattended attempt before `backoff` passes. Answers whether it recorded
 * anything; a version that already failed this way, or was not applied by an update, is left alone.
 */
export const recordStartupFailure = (runningVersion: string, backoff: Duration.Duration) => Effect.gen(function* () {
  const store = yield* PreparedUpdateStore
  const outcome = yield* store.outcome
  if (Option.isNone(outcome) || outcome.value.outcome !== "applied" || outcome.value.version !== runningVersion) return false
  yield* store.recordOutcome({ ...outcome.value, outcome: "failed", reason: Option.some("startup") })
  yield* store.recordHold({ version: Option.some(outcome.value.version), reason: Option.some("startup"),
    until: (yield* Clock.currentTimeMillis) + Duration.toMillis(backoff) })
  return true
})

/** The startup and explicit-retry paths use this same verification and durable attempt barrier. */
export const installPreparedUpdate = (intent: UpdateInstallationIntent) => Effect.gen(function* () {
  const store = yield* PreparedUpdateStore
  const installer = yield* PreparedUpdateInstaller
  if (!intent.allowAuthorizationPrompt && installer.requiresAuthorization) return "Deferred" as const
  const pending = yield* store.read
  if (Option.isNone(pending)) return yield* new ApplicationUpdateFailed({ message: "Download the application update before restarting." })
  const release = pending.value.release
  const archive = yield* store.verify(release).pipe(
    Effect.tapError(error => store.recordFailure(release, "verify", error.message)),
  )
  // No native invocation is possible if this write fails, including an uncertain fsync result.
  yield* store.recordAttempt(release)
  yield* installer.install(archive, release, intent.continuation).pipe(
    Effect.catchAllDefect(() => new ApplicationUpdateFailed({ message: "The update installer could not be started." })),
    Effect.tapError(error => store.recordFailure(release, "install", error.message)),
  )
  return "Started" as const
}).pipe(Effect.mapError(error => new ApplicationUpdateFailed({ message: error.message })))

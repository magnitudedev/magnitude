import { FileSystem } from "@effect/platform"
import { Context, Effect, Option, Schema, Stream } from "effect"
import { createHash, randomUUID, type KeyObject } from "node:crypto"
import { join, dirname, basename } from "node:path"
import { isNewerVersion } from "@magnitudedev/release"
import { UpdateFailureReason, UpdateOutcome, UpdateRelease, Version, verifyUpdateRelease, updateInstallerFilename, type ReleaseTarget } from "@magnitudedev/release/hosted-update"
import { PrivateFilePermissions } from "./private-files"
import { retryWindowsFsEffect } from "./windows-fs"

export const UpdateInstallation = Schema.Union(
  Schema.TaggedStruct("Unattempted", {}),
  Schema.TaggedStruct("Attempted", {}),
  Schema.TaggedStruct("Failed", {
    reason: Schema.NonEmptyString.pipe(Schema.maxLength(500)),
    // Records written before failures were classified carry only their message.
    kind: Schema.optionalWith(UpdateFailureReason, { default: () => "install", exact: true }),
  }),
)
/** `from` is the version that prepared the update; `explicit` marks an intentional version switch (upgrade or downgrade). */
export const PreparedUpdate = Schema.Struct({
  release: UpdateRelease,
  from: Schema.optionalWith(Version, { as: "Option", exact: true }),
  explicit: Schema.optional(Schema.Boolean),
  installation: UpdateInstallation,
})
export type PreparedUpdate = typeof PreparedUpdate.Type
/** Result of the last prepared update. Sent with the next update check and kept so it is reported once. */
export const UpdateOutcomeRecord = Schema.Struct({ outcome: UpdateOutcome, reported: Schema.Boolean })
export type UpdateOutcomeRecord = typeof UpdateOutcomeRecord.Type
/**
 * Holds back unattended installation after one fails: no unattended attempt starts before `until`
 * (epoch milliseconds), and `version`, which failed to install or to start for `reason`, is never
 * downloaded or installed unattended again. A manual check lifts only the wait; the version stays
 * held across restarts until a person downloads it explicitly.
 */
export const UnattendedHold = Schema.Struct({
  version: Schema.optionalWith(Version, { as: "Option", exact: true }),
  reason: Schema.optionalWith(UpdateFailureReason, { as: "Option", exact: true }),
  until: Schema.Number,
})
export type UnattendedHold = typeof UnattendedHold.Type
export class PreparedUpdateFailed extends Schema.TaggedError<PreparedUpdateFailed>()("PreparedUpdateFailed", {
  message: Schema.String,
}) {}

export interface PreparedUpdateStore {
  readonly read: Effect.Effect<Option.Option<PreparedUpdate>, PreparedUpdateFailed>
  /** `from` is the running version, reported with the attempt's outcome. */
  readonly prepare: (archive: string, release: UpdateRelease, from: string, options?: { readonly explicit?: boolean }) => Effect.Effect<void, PreparedUpdateFailed>
  readonly verify: (release: UpdateRelease) => Effect.Effect<string, PreparedUpdateFailed>
  readonly recordAttempt: (release: UpdateRelease) => Effect.Effect<void, PreparedUpdateFailed>
  readonly recordFailure: (release: UpdateRelease, kind: UpdateFailureReason, reason: string) => Effect.Effect<void, PreparedUpdateFailed>
  /** The release is installed: records `applied` for the next check, then removes the preparation. */
  readonly complete: (release: UpdateRelease) => Effect.Effect<void, PreparedUpdateFailed>
  readonly discard: Effect.Effect<void, PreparedUpdateFailed>
  readonly removeAbandonedTransfers: Effect.Effect<void, PreparedUpdateFailed>
  readonly outcome: Effect.Effect<Option.Option<UpdateOutcome>, PreparedUpdateFailed>
  /** The previous version recorded by the last applied update, even after its outcome has been reported. */
  readonly previousVersion: Effect.Effect<Option.Option<string>, PreparedUpdateFailed>
  readonly recordOutcome: (outcome: UpdateOutcome) => Effect.Effect<void, PreparedUpdateFailed>
  readonly markOutcomeReported: Effect.Effect<void, PreparedUpdateFailed>
  readonly hold: Effect.Effect<Option.Option<UnattendedHold>, PreparedUpdateFailed>
  readonly recordHold: (hold: UnattendedHold) => Effect.Effect<void, PreparedUpdateFailed>
  readonly releaseHold: Effect.Effect<void, PreparedUpdateFailed>
}
export const PreparedUpdateStore = Context.GenericTag<PreparedUpdateStore>("daemon-management/PreparedUpdateStore")

const failed = (message: string) => new PreparedUpdateFailed({ message })
const failureState = (kind: UpdateFailureReason, reason: string): PreparedUpdate["installation"] =>
  ({ _tag: "Failed", kind, reason: reason.trim().slice(0, 500) || "The update did not complete." })

const makePreparedUpdateRecord = (dataDirectory: string) => Effect.gen(function* () {
  const fs = yield* FileSystem.FileSystem
  const permissions = yield* PrivateFilePermissions
  const directory = join(dataDirectory, "updates")
  const equalRelease = Schema.equivalence(UpdateRelease)
  const syncDirectory = process.platform === "win32" ? Effect.void
    : Effect.scoped(fs.open(directory, { flag: "r" }).pipe(Effect.flatMap(file => file.sync)))
  const record = <A, I>(name: string, schema: Schema.Schema<A, I>) => {
    const path = join(directory, name)
    const read = Effect.gen(function* () {
      if (!(yield* fs.exists(path))) return Option.none<A>()
      const info = yield* fs.stat(path)
      if (info.type !== "File" || info.size > 4096n || (yield* fs.realPath(path)) !== join(yield* fs.realPath(directory), name)) {
        return yield* failed("The saved update record is invalid.")
      }
      const bytes = yield* fs.stream(path, { bytesToRead: 4097 }).pipe(Stream.runFold(Buffer.alloc(0), (all, chunk) => Buffer.concat([all, chunk])))
      if (bytes.length > 4096) return yield* failed("The saved update record is too large.")
      const text = yield* Effect.try(() => new TextDecoder("utf-8", { fatal: true }).decode(bytes))
      return Option.some(yield* Schema.decodeUnknown(Schema.parseJson(schema))(text, { onExcessProperty: "error" }))
    })
    const write = (value: A) => Effect.gen(function* () {
      const text = yield* Schema.encode(Schema.parseJson(schema))(value)
      yield* permissions.prepareDirectory(directory)
      const temporary = join(directory, `update-${randomUUID()}.tmp`)
      yield* Effect.acquireUseRelease(permissions.createFile(temporary), () => Effect.gen(function* () {
        yield* Effect.scoped(Effect.gen(function* () {
          const file = yield* fs.open(temporary, { flag: "r+" })
          yield* file.writeAll(Buffer.from(text))
          yield* file.sync
        }))
        yield* retryWindowsFsEffect(fs.rename(temporary, path), { platform: process.platform, operation: "rename" })
        yield* syncDirectory
      }), () => fs.remove(temporary, { force: true }).pipe(Effect.ignore))
    }).pipe(Effect.uninterruptible)
    return { path, read, write }
  }
  const prepared = record("update.json", PreparedUpdate)
  const metadata = prepared.path
  const read = prepared.read.pipe(Effect.mapError(() => failed("The saved update could not be read. Download it again before installing.")))
  const write = (value: PreparedUpdate) => prepared.write(value).pipe(
    Effect.mapError(() => failed("The update state could not be saved. Installation has not been authorized.")))

  const change = (release: UpdateRelease, installation: PreparedUpdate["installation"]) => Effect.gen(function* () {
    const current = yield* read
    if (Option.isNone(current) || !equalRelease(current.value.release, release)) return yield* failed("The prepared update has changed.")
    yield* write({ ...current.value, installation })
  }).pipe(Effect.uninterruptible)

  const outcomes = record("outcome.json", UpdateOutcomeRecord)
  const equalOutcome = Schema.equivalence(UpdateOutcome)
  const readOutcome = outcomes.read.pipe(Effect.catchAll(() => fs.remove(outcomes.path, { force: true }).pipe(Effect.ignore, Effect.as(Option.none<UpdateOutcomeRecord>()))))
  const outcome = readOutcome.pipe(Effect.map(Option.flatMap(record => record.reported ? Option.none() : Option.some(record.outcome))))
  const previousVersion = readOutcome.pipe(Effect.map(Option.flatMap(record =>
    record.outcome.outcome === "applied" ? record.outcome.from : Option.none())))
  const recordOutcome = (value: UpdateOutcome) => Effect.gen(function* () {
    const current = yield* readOutcome
    if (Option.isSome(current) && equalOutcome(current.value.outcome, value)) return
    yield* outcomes.write({ outcome: value, reported: false })
  }).pipe(Effect.mapError(() => failed("The update result could not be saved.")))
  const markOutcomeReported = Effect.gen(function* () {
    const current = yield* readOutcome
    if (Option.isNone(current) || current.value.reported) return
    yield* outcomes.write({ ...current.value, reported: true })
  }).pipe(Effect.mapError(() => failed("The update result could not be saved.")))

  const holds = record("unattended-hold.json", UnattendedHold)
  const hold = holds.read.pipe(Effect.catchAll(() => fs.remove(holds.path, { force: true }).pipe(Effect.ignore, Effect.as(Option.none<UnattendedHold>()))))
  const recordHold = (value: UnattendedHold) => holds.write(value).pipe(Effect.mapError(() => failed("The update hold could not be saved.")))
  const releaseHold = fs.remove(holds.path, { force: true }).pipe(Effect.mapError(() => failed("The update hold could not be removed.")))

  return { read, write, change, directory, metadata, syncDirectory, outcome, previousVersion, recordOutcome, markOutcomeReported, hold, recordHold, releaseHold }
})

/** The helper records only its exact attempt, while retaining the native installation lease. */
export const recordPreparedUpdateFailure = (dataDirectory: string, release: UpdateRelease, kind: UpdateFailureReason, reason: string) =>
  makePreparedUpdateRecord(dataDirectory).pipe(Effect.flatMap(record => record.change(release, failureState(kind, reason))))

/** Call only under application ownership or the native installer handoff lease. No file acts as a lock. */
export const makePreparedUpdateStore = (options: {
  readonly dataDirectory: string
  readonly target: ReleaseTarget
  readonly trustedPublishers: ReadonlyMap<string, KeyObject>
}) => Effect.gen(function* () {
  const fs = yield* FileSystem.FileSystem
  const permissions = yield* PrivateFilePermissions
  const { read, write, change, directory, metadata, syncDirectory, outcome, previousVersion, recordOutcome, markOutcomeReported, hold, recordHold, releaseHold } = yield* makePreparedUpdateRecord(options.dataDirectory)
  const installer = join(directory, updateInstallerFilename(options.target))
  const verifyFile = (path: string, release: UpdateRelease) => Effect.gen(function* () {
    yield* verifyUpdateRelease(release, options.target, options.trustedPublishers)
    const info = yield* fs.stat(path)
    if (info.type !== "File" || info.size !== BigInt(release.bytes) || (yield* fs.realPath(path)) !== join(yield* fs.realPath(dirname(path)), basename(path))) {
      return yield* failed("The downloaded update is missing or has changed.")
    }
    const digest = createHash("sha256")
    let length = 0
    yield* fs.stream(path).pipe(Stream.runForEach(chunk => Effect.gen(function* () {
      length += chunk.length
      if (length > release.bytes) return yield* failed("The downloaded update changed during verification.")
      digest.update(chunk)
    })))
    if (length !== release.bytes || digest.digest("hex") !== release.sha256) return yield* failed("The downloaded update failed publisher verification.")
    return path
  }).pipe(Effect.mapError(() => failed("The downloaded update could not be verified. Download it again before installing.")))

  const discard = Effect.gen(function* () {
    // Metadata is last: an interrupted cleanup remains recognizable on the next launch.
    yield* fs.remove(installer, { force: true })
    yield* fs.remove(metadata, { force: true })
    if (yield* fs.exists(directory)) yield* syncDirectory
  }).pipe(Effect.uninterruptible, Effect.mapError(() => failed("The prepared update could not be removed.")))

  return PreparedUpdateStore.of({
    read, outcome, previousVersion, recordOutcome, markOutcomeReported, hold, recordHold, releaseHold,
    verify: release => verifyFile(installer, release),
    recordAttempt: release => change(release, { _tag: "Attempted" }),
    recordFailure: (release, kind, reason) => change(release, failureState(kind, reason)),
    complete: release => read.pipe(
      Effect.flatMap(current => recordOutcome({ outcome: "applied", version: release.version, from: Option.flatMap(current, current => current.from), reason: Option.none() })),
      Effect.zipRight(discard)),
    prepare: (archive, release, from, prepareOptions) => Effect.gen(function* () {
      yield* verifyUpdateRelease(release, options.target, options.trustedPublishers)
      const current = yield* read
      if (!prepareOptions?.explicit && Option.isSome(current) && !isNewerVersion(release.version, current.value.release.version)) return yield* failed("An update is already prepared.")
      yield* permissions.prepareDirectory(directory)
      const temporary = join(directory, `installer-${randomUUID()}.tmp`)
      yield* Effect.acquireUseRelease(permissions.createFile(temporary), () => Effect.gen(function* () {
        yield* fs.stream(archive, { bytesToRead: release.bytes + 1 }).pipe(Stream.run(fs.sink(temporary, { flag: "r+" })))
        yield* verifyFile(temporary, release)
        yield* Effect.scoped(fs.open(temporary, { flag: "r+" }).pipe(Effect.flatMap(file => file.sync)))
        yield* Effect.gen(function* () {
          // A newer or explicit release replaces an older preparation. Its metadata goes first: an interruption then
          // leaves no preparation, and cleanup removes the orphan installer, never a mismatched pair.
          if (Option.isSome(current)) {
            yield* fs.remove(metadata, { force: true })
            yield* syncDirectory
          }
          yield* retryWindowsFsEffect(fs.rename(temporary, installer), { platform: process.platform, operation: "rename" })
          yield* syncDirectory
          yield* write({ release, from: Option.some(from), ...(prepareOptions?.explicit ? { explicit: true } : {}), installation: { _tag: "Unattempted" } })
        }).pipe(Effect.uninterruptible)
      }), () => fs.remove(temporary, { force: true }).pipe(Effect.ignore))
    }).pipe(Effect.mapError(error => error instanceof PreparedUpdateFailed ? error : failed("The downloaded update could not be saved."))),
    discard,
    removeAbandonedTransfers: Effect.gen(function* () {
      const transfers = join(options.dataDirectory, "update-downloads")
      if (yield* fs.exists(transfers)) {
        for (const name of yield* fs.readDirectory(transfers)) {
          if (/^desktop-update-[a-zA-Z0-9]+$/.test(name)) yield* fs.remove(join(transfers, name), { recursive: true, force: true })
        }
      }
      if (!(yield* fs.exists(directory))) return
      for (const name of yield* fs.readDirectory(directory)) {
        if (/^(?:update|installer)-[a-f0-9-]{36}\.tmp$/.test(name) || /^desktop-update-[a-zA-Z0-9]+$/.test(name)) {
          yield* fs.remove(join(directory, name), { recursive: true, force: true })
        }
      }
      if (Option.isNone(yield* read)) yield* fs.remove(installer, { force: true })
    }).pipe(Effect.mapError(() => failed("An interrupted update download could not be cleaned up."))),
  })
})

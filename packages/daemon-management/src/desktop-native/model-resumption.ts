import { FetchHttpClient, FileSystem } from "@effect/platform"
import { Clock, Duration, Effect, Layer, Option, Schedule, Schema } from "effect"
import { join } from "node:path"
import { localModelResidency, MagnitudeClient, ModelIdSchema, type ModelId } from "@magnitudedev/sdk"

export const ResumptionReasonSchema = Schema.Literal("Update", "Desktop", "Headless", "Restart")
export type ResumptionReason = typeof ResumptionReasonSchema.Type

/**
 * The local models that were loaded before an update, restart, or Headless <-> Desktop ownership
 * handoff, so the next owner loads them again. A record older than `freshness` belongs to a stop
 * that never resumed and is ignored.
 */
const ResidentModels = Schema.parseJson(Schema.Struct({
  recordedAt: Schema.Number,
  // Versions before handoff recorded only updates, and wrote no reason.
  after: Schema.optionalWith(ResumptionReasonSchema, { default: () => "Update" as const }),
  models: Schema.Array(ModelIdSchema),
}))

const freshness = Duration.minutes(15)
const recordFile = (stateDirectory: string) => join(stateDirectory, "models-after-update.json")

const withLocalService = <A, E>(origin: string, use: (client: MagnitudeClient) => Effect.Effect<A, E>) =>
  Effect.scoped(Effect.flatMap(MagnitudeClient, use)).pipe(
    Effect.provide(MagnitudeClient.layer({ origin, autoStart: false }).pipe(Layer.provide(FetchHttpClient.layer))),
    Effect.disconnect,
    Effect.timeout("5 seconds"),
  )

const readResidentModelsFromService = (endpoint: string) =>
  withLocalService(endpoint, client => client.models.getCatalog({})).pipe(
    Effect.map((catalog): ReadonlyArray<ModelId> => catalog._tag === "Initializing" ? [] : catalog.models.flatMap(entry => {
      if (entry._tag !== "Local") return []
      const residency = Option.getOrUndefined(localModelResidency(entry.product))
      return residency && (residency._tag === "Requested" || residency._tag === "Loading" || residency._tag === "Ready")
        ? [entry.product.modelId]
        : []
    })),
  )

const loadModelOnService = (endpoint: string, modelId: ModelId) =>
  withLocalService(endpoint, client => client.models.load({ modelId })).pipe(
    Effect.retry(Schedule.spaced("5 seconds").pipe(Schedule.compose(Schedule.recurs(24)))),
  )

export interface RecordResidentModelsOptions {
  /**
   * When true, an empty observation (`models.length === 0`) will not overwrite or remove an
   * unconsumed fresh `"Headless"` handoff record while the new Desktop owner is still starting.
   */
  readonly preservePendingHandoff?: boolean
  readonly readModels?: (endpoint: string) => Effect.Effect<ReadonlyArray<ModelId>, unknown>
}

export interface ResumeResidentModelsOptions {
  /** When provided, only records matching one of these reasons trigger model loads; others are discarded. */
  readonly reasons?: ReadonlyArray<ResumptionReason>
  readonly loadModel?: (endpoint: string, modelId: ModelId) => Effect.Effect<unknown, unknown>
}

/**
 * Records the local models the service at `endpoint` has loaded, replacing the previous record; none loaded removes
 * it (unless `preservePendingHandoff` protects an unconsumed fresh `"Headless"` handoff). Fails when the service
 * cannot be read, leaving the previous record intact.
 */
export const recordResidentModels = (
  endpoint: string,
  stateDirectory: string,
  after: ResumptionReason,
  options?: RecordResidentModelsOptions,
) => Effect.gen(function* () {
  const models = yield* (options?.readModels ?? readResidentModelsFromService)(endpoint)
  const fs = yield* FileSystem.FileSystem
  const file = recordFile(stateDirectory)
  const now = yield* Clock.currentTimeMillis
  if (models.length === 0) {
    if (options?.preservePendingHandoff && (yield* fs.exists(file))) {
      const existing = yield* fs.readFileString(file).pipe(Effect.flatMap(Schema.decode(ResidentModels)), Effect.option)
      if (Option.isSome(existing)
        && existing.value.after === "Headless"
        && now - existing.value.recordedAt <= Duration.toMillis(freshness)) {
        return
      }
    }
    return yield* fs.remove(file, { force: true })
  }
  const encoded = yield* Schema.encode(ResidentModels)({ recordedAt: now, after, models })
  yield* fs.writeFileString(file, encoded)
})

/** Records loaded local models before stopping for an update, restart, or ownership handoff. */
export const recordResidentModelsBestEffort = (
  endpoint: string,
  stateDirectory: string,
  after: ResumptionReason,
  options?: RecordResidentModelsOptions,
) => recordResidentModels(endpoint, stateDirectory, after, options).pipe(
  Effect.catchAll(error => Effect.logWarning(`Could not record the loaded models before ${recordOccasion[after]}: ${String(error)}`)),
)

/**
 * Once a new owner's service is ready after an update, restart, or Headless <-> Desktop handoff,
 * loads the recorded models again and removes the record.
 */
export const resumeResidentModels = (
  endpoint: string,
  stateDirectory: string,
  notify: (line: string) => Effect.Effect<void>,
  options?: ResumeResidentModelsOptions,
) => Effect.gen(function* () {
  const fs = yield* FileSystem.FileSystem
  const file = recordFile(stateDirectory)
  if (!(yield* fs.exists(file))) return
  const record = yield* fs.readFileString(file).pipe(Effect.flatMap(Schema.decode(ResidentModels)), Effect.option)
  yield* fs.remove(file, { force: true })
  if (Option.isNone(record) || (yield* Clock.currentTimeMillis) - record.value.recordedAt > Duration.toMillis(freshness)) return
  if (options?.reasons !== undefined && !options.reasons.includes(record.value.after)) return
  const load = options?.loadModel ?? loadModelOnService
  yield* Effect.forEach(record.value.models, modelId => load(endpoint, modelId).pipe(
    Effect.zipRight(notify(`Loading ${modelId} again ${resumeOccasion[record.value.after]}.`)),
    Effect.catchAll(() => notify(`Could not load ${modelId} again ${resumeOccasion[record.value.after]}; it loads on its next request.`)),
  ), { discard: true })
}).pipe(Effect.catchAll(error => Effect.logWarning(`Could not read the models to load again: ${String(error)}`)))

const recordOccasion: Record<ResumptionReason, string> = {
  Update: "the update",
  Desktop: "the desktop app stops",
  Headless: "handing off to the desktop app",
  Restart: "the restart",
}

const resumeOccasion: Record<ResumptionReason, string> = {
  Update: "after the update",
  Desktop: "now that the desktop app has quit",
  Headless: "after taking over from the background server",
  Restart: "after the restart",
}

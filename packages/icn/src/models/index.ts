import { Cause, Context, Duration, Effect, Layer } from "effect"
import { dataEquivalence } from "@magnitudedev/utils/data-equivalence"
import {
  ExploreResponse,
  LocalModelsResponse,
  ModelAssessmentsSnapshot,
  type DrafterPruning,
  type LocalModelRemoval,
  type LocalModelsConfiguration,
} from "@magnitudedev/icn-protocol/schemas"
import { IcnClient, type IcnClientService } from "../client.js"
import { makeIcnObservedState, type IcnObservedState } from "../observed-state.js"
import { IcnEvents, refreshOnIcnEvents } from "../events/index.js"

type ExploreReadError = Effect.Effect.Error<ReturnType<IcnClientService["explore"]["getExplore"]>>
type LocalModelsReadError = Effect.Effect.Error<ReturnType<IcnClientService["localModels"]["listLocalModels"]>>
type LocalModelsRefreshError = Effect.Effect.Error<ReturnType<IcnClientService["localModels"]["refreshLocalModels"]>>
export type LocalModelFilesRemovalError = Effect.Effect.Error<ReturnType<IcnClientService["localModels"]["removeLocalModelFiles"]>>
export type LocalModelsConfigureError = Effect.Effect.Error<ReturnType<IcnClientService["localModels"]["configureLocalModels"]>>
export type DrafterPruningError = Effect.Effect.Error<ReturnType<IcnClientService["localModels"]["pruneLocalDrafters"]>>
type AssessmentsReadError = Effect.Effect.Error<ReturnType<IcnClientService["models"]["getModelAssessments"]>>

/** Read-only Explore overlay (curated models, families, and legacy alias migration tables), fetched once on startup. */
export interface IcnExploreService {
  readonly snapshot: typeof ExploreResponse.Type
}
export class IcnExplore extends Context.Tag("@magnitudedev/icn/IcnExplore")<IcnExplore, IcnExploreService>() {}

/**
 * Local models ICN found in the configured locations and declarations (including managed installs).
 * `configure` replaces the whole local-models configuration (the same snapshot twice is a no-op);
 * `removeFiles` deletes Magnitude's copy of an added model and never touches other locations;
 * `pruneDrafters` deletes Magnitude's drafter packages that no model uses any more.
 */
export interface IcnLocalModelsService
  extends IcnObservedState<typeof LocalModelsResponse.Type, LocalModelsReadError> {
  readonly reconcile: Effect.Effect<void, LocalModelsRefreshError | LocalModelsReadError | Cause.TimeoutException>
  readonly configure: (
    configuration: LocalModelsConfiguration,
  ) => Effect.Effect<void, LocalModelsConfigureError | LocalModelsReadError>
  readonly removeFiles: (modelId: string) => Effect.Effect<LocalModelRemoval, LocalModelFilesRemovalError>
  readonly pruneDrafters: Effect.Effect<DrafterPruning, DrafterPruningError>
}
export class IcnLocalModels extends Context.Tag("@magnitudedev/icn/IcnLocalModels")<IcnLocalModels, IcnLocalModelsService>() {}

export interface IcnModelAssessmentsService
  extends IcnObservedState<typeof ModelAssessmentsSnapshot.Type, AssessmentsReadError> {}
export class IcnModelAssessments extends Context.Tag("@magnitudedev/icn/IcnModelAssessments")<
  IcnModelAssessments,
  IcnModelAssessmentsService
>() {}

export interface IcnModelDomainOptions { readonly retryInterval?: Duration.DurationInput }
export interface IcnLocalModelsOptions extends IcnModelDomainOptions {
  readonly reconciliationTimeout?: Duration.DurationInput
}

export const makeIcnExplore = (): Layer.Layer<IcnExplore, ExploreReadError, IcnClient> =>
  Layer.effect(IcnExplore, Effect.gen(function* () {
    const client = yield* IcnClient
    const snapshot = yield* client.explore.getExplore({})
    return IcnExplore.of({ snapshot })
  }))

export const makeIcnLocalModels = (
  options: IcnLocalModelsOptions = {},
): Layer.Layer<IcnLocalModels, LocalModelsReadError, IcnClient | IcnEvents> => Layer.scoped(IcnLocalModels, Effect.gen(function* () {
  const client = yield* IcnClient
  const invalidations = yield* (yield* IcnEvents).subscribe
  const read = client.localModels.listLocalModels({})
  const retryInterval = options.retryInterval ?? "1 second"
  const initial = yield* read
  const observed = yield* makeIcnObservedState(initial, read, dataEquivalence(), {
    initiallyInitialized: true,
  })
  yield* refreshOnIcnEvents(invalidations, new Set(["local-models"]), observed.refresh, "ICN local models", retryInterval)
    .pipe(Effect.forkScoped)
  return IcnLocalModels.of({
    ...observed,
    reconcile: client.localModels.refreshLocalModels({}).pipe(
      Effect.timeout(options.reconciliationTimeout ?? "2 minutes"),
      Effect.asVoid,
      Effect.zipRight(observed.refresh),
    ),
    configure: (configuration) => client.localModels.configureLocalModels({ payload: configuration }).pipe(
      Effect.zipRight(observed.refresh),
    ),
    removeFiles: (modelId) => client.localModels.removeLocalModelFiles({ path: { model_id: modelId } }).pipe(
      Effect.tap(() => observed.refresh.pipe(Effect.ignore)),
    ),
    pruneDrafters: Effect.suspend(() => client.localModels.pruneLocalDrafters({})).pipe(
      Effect.tap(({ removed }) => removed.length > 0 ? observed.refresh.pipe(Effect.ignore) : Effect.void),
    ),
  })
}))

export const makeIcnModelAssessments = (
  options: IcnModelDomainOptions = {},
): Layer.Layer<IcnModelAssessments, AssessmentsReadError, IcnClient | IcnEvents> =>
  Layer.scoped(IcnModelAssessments, Effect.gen(function* () {
    const client = yield* IcnClient
    const invalidations = yield* (yield* IcnEvents).subscribe
    const read = client.models.getModelAssessments({})
    const retryInterval = options.retryInterval ?? "1 second"
    const initial = yield* read
    const observed = yield* makeIcnObservedState(
      initial,
      read,
      dataEquivalence(),
      { initiallyInitialized: true },
    )
    yield* refreshOnIcnEvents(
      invalidations,
      new Set(["model-assessments"]),
      observed.refresh,
      "ICN model assessments",
      retryInterval,
    ).pipe(Effect.forkScoped)
    return IcnModelAssessments.of(observed)
  }))

import { Context, Effect, Layer, Option, Schema, Stream } from "effect"
import { IcnExplore, IcnLocalModels, type IcnLocalModelsService } from "@magnitudedev/icn"
import {
  DrafterReferenceSchema,
  HuggingFaceFormModelIdSchema,
  ModelIdSchema,
  type DrafterReference,
  type HuggingFaceFormModelId,
  type ModelId,
} from "@magnitudedev/acn-protocol"
import type {
  ExploreModel,
  LocalModel as NativeLocalModel,
  ModelFamily,
  UnsupportedLocalModel,
} from "@magnitudedev/icn-protocol/schemas"
import { materializeProjection } from "./materialized-projection"

export interface ExploreModelSource {
  readonly id: HuggingFaceFormModelId
  readonly source: Omit<ExploreModel, "id">
}

export interface LocalModelSource {
  readonly id: ModelId
  readonly source: Omit<NativeLocalModel, "modelId">
}

export interface LocalModelSourcesState {
  readonly localModelsRevision: number
  readonly reconciliationComplete: boolean
  readonly exploreModels: readonly ExploreModelSource[]
  readonly families: readonly ModelFamily[]
  readonly legacyAliases: ReadonlyMap<string, ModelId>
  readonly legacyDrafterAliases: ReadonlyMap<string, DrafterReference>
  readonly localModels: readonly LocalModelSource[]
  readonly hiddenModels: readonly LocalModelSource[]
  readonly unsupported: readonly UnsupportedLocalModel[]
}

export interface LocalModelSourcesApi {
  readonly state: Effect.Effect<LocalModelSourcesState>
  readonly changes: Stream.Stream<LocalModelSourcesState>
  readonly refreshLocalModels: IcnLocalModelsService["reconcile"]
}

export class LocalModelSources extends Context.Tag("LocalModelSources")<LocalModelSources, LocalModelSourcesApi>() {}

const decodeExploreModelId = Schema.decodeUnknown(HuggingFaceFormModelIdSchema)
const decodeModelIdOption = Schema.decodeUnknownOption(ModelIdSchema)
const decodeDrafterRefOption = Schema.decodeUnknownOption(DrafterReferenceSchema)

/** A row whose identity the protocol cannot carry is a native contract defect; it is logged, not fatal. */
const localModelSources = (models: readonly NativeLocalModel[]): Effect.Effect<readonly LocalModelSource[]> =>
  Effect.forEach(models, ({ modelId, ...source }) =>
    Schema.decodeUnknown(ModelIdSchema)(modelId).pipe(
      Effect.map((id): readonly LocalModelSource[] => [{ id, source }]),
      Effect.catchAll(() => Effect.logWarning("ICN published a local model with a non-canonical ID").pipe(
        Effect.annotateLogs({ modelId }),
        Effect.as([]),
      )),
    )).pipe(Effect.map((rows) => rows.flat()))

export const LocalModelSourcesLive: Layer.Layer<LocalModelSources, never, IcnExplore | IcnLocalModels> =
  Layer.scoped(LocalModelSources, Effect.gen(function* () {
    const explore = (yield* IcnExplore).snapshot
    const localModels = yield* IcnLocalModels

    const exploreModels = yield* Effect.forEach(explore.models, ({ id, ...source }) =>
      decodeExploreModelId(id).pipe(Effect.map((decoded): ExploreModelSource => ({ id: decoded, source }))),
    ).pipe(Effect.orDie)

    const legacyAliases = new Map<string, ModelId>()
    for (const [alias, canonical] of Object.entries(Option.getOrElse(explore.legacyAliases, () => ({})))) {
      const decoded = decodeModelIdOption(canonical)
      if (Option.isSome(decoded)) legacyAliases.set(alias, decoded.value)
    }

    const legacyDrafterAliases = new Map<string, DrafterReference>()
    for (const [alias, ref] of Object.entries(Option.getOrElse(explore.legacyDrafterAliases, () => ({})))) {
      const decoded = decodeDrafterRefOption(ref)
      if (Option.isSome(decoded)) legacyDrafterAliases.set(alias, decoded.value)
    }

    const project = localModels.get.pipe(
      Effect.flatMap((local) => Effect.all({
        models: localModelSources(local.state.models),
        hidden: localModelSources(local.state.hidden),
      }).pipe(Effect.map(({ models, hidden }): LocalModelSourcesState => ({
        localModelsRevision: local.state.revision,
        reconciliationComplete: local.state.reconciliationComplete,
        exploreModels,
        families: explore.families,
        legacyAliases,
        legacyDrafterAliases,
        localModels: models,
        hiddenModels: hidden,
        unsupported: local.state.unsupported,
      })))),
      Effect.orDie,
    )

    const projection = yield* materializeProjection({
      project,
      invalidations: localModels.changes,
      equivalent: (left, right) => left.localModelsRevision === right.localModelsRevision,
    })

    return LocalModelSources.of({
      state: projection.get,
      changes: projection.changes,
      refreshLocalModels: localModels.reconcile,
    })
  }))

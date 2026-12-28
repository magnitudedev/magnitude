import { Context, Effect, Layer, Option, Stream } from "effect"
import { dataEquivalence } from "@magnitudedev/utils/data-equivalence"
import {
  localModelProviderModelId,
  Models,
  type LocalModelsState,
  type ModelCatalogEntry,
  type ModelCatalogState,
  type ProviderModelCatalogEntry,
} from "@magnitudedev/acn-protocol"
import { AcnChanges } from "./changes"
import { LocalModels } from "./local-models"
import { LocalProviderOfferings } from "./local-provider-offerings"

export interface ModelCatalogApi {
  readonly state: Effect.Effect<ModelCatalogState>
  readonly changes: Stream.Stream<void>
}

export class ModelCatalog extends Context.Tag("ModelCatalog")<ModelCatalog, ModelCatalogApi>() {}

const servableModelsSignature = (local: LocalModelsState) =>
  local.models.flatMap((model) => {
    if (Option.isNone(localModelProviderModelId(model))) return []
    const serving = model.servingState
    if (serving._tag !== "Assessed" || serving.assessment._tag !== "Fits") return []
    return [{
      modelId: model.modelId,
      origin: model.origin,
      contextLength: serving.assessment.served.contextLength,
      capabilities: serving.capabilities,
      displayName: model.presentation.displayName,
      variantLabel: model.presentation.variantLabel,
    }]
  })

export const projectModelCatalog = (
  offerings: readonly ProviderModelCatalogEntry[],
  local: LocalModelsState,
): ModelCatalogState => {
  const byModel = new Map(offerings.map((model) => [model.providerModelId, model] as const))
  const models: ModelCatalogEntry[] = local.models.map((product): ModelCatalogEntry => ({
    _tag: "Local",
    product,
    offering: Option.fromNullable(byModel.get(product.modelId)),
  }))
  const fields = {
    providers: [],
    models,
    failures: [],
    localModelPreparation: local.preparation,
    unsupportedLocalModels: local.unsupported,
    hiddenLocalModels: local.hidden,
  }
  return local.preparation.discovery.complete ? { _tag: "Ready", ...fields } : { _tag: "Refreshing", ...fields }
}

export const ModelCatalogLive: Layer.Layer<
  ModelCatalog,
  never,
  LocalProviderOfferings | LocalModels | AcnChanges
> = Layer.scoped(ModelCatalog, Effect.gen(function* () {
  const offerings = yield* LocalProviderOfferings
  const local = yield* LocalModels
  const changes = yield* AcnChanges
  const sourceChanges = local.changes.pipe(Stream.map(() => undefined))
  yield* sourceChanges.pipe(
    Stream.runForEach(() => changes.publish({ operation: Models.getCatalog._tag })),
    Effect.forkScoped,
  )
  // A rescan follows a location becoming readable or disappearing, so its state is read again.
  yield* local.changes.pipe(
    Stream.runForEach(() => changes.publish({ operation: Models.listModelLocations._tag })),
    Effect.forkScoped,
  )
  // Only invalidate `ListServableModels` when the servable local-model set itself changes,
  // not on background Explore model assessments or unrelated catalog progress ticks.
  yield* local.states.pipe(
    Stream.map(servableModelsSignature),
    Stream.changesWith(dataEquivalence()),
    Stream.drop(1),
    Stream.runForEach(() => changes.publish({ operation: Models.listServableModels._tag })),
    Effect.forkScoped,
  )
  return ModelCatalog.of({
    state: Effect.zipWith(offerings.catalog, local.state, projectModelCatalog),
    changes: sourceChanges,
  })
}))

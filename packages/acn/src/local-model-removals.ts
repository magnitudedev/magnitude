import { Context, Effect, Layer, Stream, SubscriptionRef } from "effect"
import {
  LocalModelMutationFailed,
  type CatalogComponent,
  type HuggingFaceFormModelId,
  type LocalInferenceError,
  type ModelFailure,
} from "@magnitudedev/acn-protocol"
import { IcnCatalog, IcnClient, IcnLocalModels } from "@magnitudedev/icn"
import type { CatalogInstallationRemoval } from "@magnitudedev/icn-protocol/schemas"
import { icnCommandFailure } from "./icn-command-failure"

export type LocalModelRemovalState =
  | { readonly _tag: "Removing" }
  | { readonly _tag: "RemoveFailed"; readonly failure: ModelFailure }

/** What a completed removal kept: the parts Magnitude stores for a found model that another model needs. */
export interface CatalogRemoval {
  readonly keptComponents: readonly CatalogComponent[]
}

export interface LocalModelRemovalsApi {
  readonly state: Effect.Effect<ReadonlyMap<HuggingFaceFormModelId, LocalModelRemovalState>>
  readonly changes: Stream.Stream<void>
  readonly remove: (modelId: HuggingFaceFormModelId) => Effect.Effect<CatalogRemoval, LocalInferenceError>
  /** A new installation supersedes an earlier removal's failure. */
  readonly forget: (modelId: HuggingFaceFormModelId) => Effect.Effect<void>
}

export class LocalModelRemovals extends Context.Tag("LocalModelRemovals")<
  LocalModelRemovals,
  LocalModelRemovalsApi
>() {}

/** ICN retains an installation it doesn't own outright: only another app's copy (hide it instead), or shared files. */
export const catalogRemovalOutcome = (modelId: HuggingFaceFormModelId) => (
  result: CatalogInstallationRemoval,
): Effect.Effect<CatalogRemoval, LocalModelMutationFailed> => result._tag === "Removed"
  ? Effect.succeed({ keptComponents: result.keptComponents })
  : Effect.fail(new LocalModelMutationFailed({
      code: result.reason === "ExternalOwnership"
        ? "model_removal_retained_external"
        : "model_removal_retained_shared",
      message: result.reason === "ExternalOwnership"
        ? `${modelId} uses files another app manages, which Magnitude never deletes. Hide it with \`magnitude models hide ${modelId}\` instead.`
        : `${modelId} uses files another model on this computer also uses, so they were not removed.`,
      retryable: false,
    }))

const CATALOG_MODEL_NOT_INSTALLED = "catalog_model_not_installed"

/** Removing a model that isn't installed changes nothing, so it is never a failed removal. */
export const notInstalledRemoval = (modelId: HuggingFaceFormModelId) => new LocalModelMutationFailed({
  code: "model_not_installed",
  message: `${modelId} is not installed on this computer, so there is nothing to remove.`,
  retryable: false,
})

const updated = (
  current: ReadonlyMap<HuggingFaceFormModelId, LocalModelRemovalState>,
  update: (next: Map<HuggingFaceFormModelId, LocalModelRemovalState>) => void,
) => {
  const next = new Map(current)
  update(next)
  return next
}

export const LocalModelRemovalsLive: Layer.Layer<
  LocalModelRemovals,
  never,
  IcnClient | IcnCatalog | IcnLocalModels
> =
  Layer.effect(LocalModelRemovals, Effect.gen(function* () {
    const client = yield* IcnClient
    const catalog = yield* IcnCatalog
    const localModels = yield* IcnLocalModels
    const removals = yield* SubscriptionRef.make<ReadonlyMap<HuggingFaceFormModelId, LocalModelRemovalState>>(new Map())
    const clear = (modelId: HuggingFaceFormModelId) =>
      SubscriptionRef.update(removals, (current) => current.has(modelId)
        ? updated(current, (next) => next.delete(modelId))
        : current)
    const remove = (modelId: HuggingFaceFormModelId) => Effect.uninterruptibleMask((restore) => Effect.gen(function* () {
      const admitted = yield* SubscriptionRef.modify(removals, (current) => current.get(modelId)?._tag === "Removing"
        ? [false, current]
        : [true, updated(current, (next) => next.set(modelId, { _tag: "Removing" }))])
      if (!admitted) {
        return yield* new LocalModelMutationFailed({
          code: "model_remove_in_progress",
          message: "This model is already being removed",
          retryable: true,
        })
      }
      const removal = yield* restore(client.catalog.removeCatalogModelInstallation({ path: { model_id: modelId } }).pipe(
        Effect.mapError((cause) => icnCommandFailure("remove", cause)),
        Effect.mapError((failure) => failure.code === CATALOG_MODEL_NOT_INSTALLED ? notInstalledRemoval(modelId) : failure),
        Effect.flatMap(catalogRemovalOutcome(modelId)),
        Effect.tap(() => catalog.refresh.pipe(Effect.ignore)),
        // The catalog model's drafter stays while another model uses it; otherwise it goes too.
        Effect.tap(() => localModels.pruneDrafters.pipe(Effect.ignore)),
        // Nothing to remove, or nothing of Magnitude's to remove (Hide applies), is a refusal, not a failed removal.
        Effect.tapError((failure) => failure.code === "model_not_installed" || failure.code === "model_removal_retained_external"
          ? clear(modelId)
          : SubscriptionRef.update(removals, (current) => updated(current, (next) => next.set(modelId, {
              _tag: "RemoveFailed",
              failure,
            })))),
        Effect.onInterrupt(() => clear(modelId)),
      ))
      yield* clear(modelId)
      return removal
    }))
    return LocalModelRemovals.of({
      state: SubscriptionRef.get(removals),
      changes: removals.changes.pipe(Stream.drop(1), Stream.map(() => undefined)),
      remove,
      forget: clear,
    })
  }))

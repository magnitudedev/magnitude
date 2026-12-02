import { Context, Effect, Layer } from "effect"
import type { CatalogComponent, HuggingFaceFormModelId, LocalModelMutationFailed, LocalModelSyncOutcome, ModelId } from "@magnitudedev/acn-protocol"
import { IcnCatalog, IcnCatalogInstallations, IcnClient } from "@magnitudedev/icn"
import { LocalModelRemovals } from "./local-model-removals"
import { icnCommandFailure } from "./icn-command-failure"

/** Installing or updating a recommended model, whichever command asked for it. */
export interface CatalogModelSyncApi {
  readonly installed: (modelId: ModelId) => Effect.Effect<boolean>
  /** Whether the recommended list has the model at all, whatever its assessment found. */
  readonly listed: (modelId: ModelId) => Effect.Effect<boolean>
  readonly sync: (modelId: HuggingFaceFormModelId) => Effect.Effect<{ readonly outcome: LocalModelSyncOutcome }, LocalModelMutationFailed>
  /** Fetches only one component the model lacks; false when it is already here. */
  readonly downloadComponent: (modelId: HuggingFaceFormModelId, component: CatalogComponent) =>
    Effect.Effect<{ readonly started: boolean }, LocalModelMutationFailed>
}
export class CatalogModelSync extends Context.Tag("CatalogModelSync")<CatalogModelSync, CatalogModelSyncApi>() {}

export const CatalogModelSyncLive: Layer.Layer<
  CatalogModelSync,
  never,
  IcnClient | IcnCatalog | IcnCatalogInstallations | LocalModelRemovals
> = Layer.effect(CatalogModelSync, Effect.gen(function* () {
  const client = yield* IcnClient
  const catalog = yield* IcnCatalog
  const installations = yield* IcnCatalogInstallations
  const removals = yield* LocalModelRemovals
  const installed = (modelId: ModelId) => catalog.get.pipe(Effect.map(({ state }) =>
    state.models.some((model) => model.id === modelId && model.localState._tag === "Installed")))
  const listed = (modelId: ModelId) => catalog.get.pipe(Effect.map(({ state }) => state.models.some((model) => model.id === modelId)))
  return CatalogModelSync.of({
    listed,
    installed,
    sync: (modelId) => Effect.gen(function* () {
      yield* removals.forget(modelId)
      const wasInstalled = yield* installed(modelId)
      const admission = yield* client.catalog.installCatalogModel({ path: { model_id: modelId } }).pipe(
        Effect.mapError((cause) => icnCommandFailure("sync", cause)),
      )
      yield* Effect.all([catalog.refresh, installations.refresh], { discard: true }).pipe(Effect.ignore)
      const outcome: LocalModelSyncOutcome = admission._tag === "Current" ? "AlreadyCurrent" : wasInstalled ? "Updating" : "Installing"
      return { outcome }
    }),
    downloadComponent: (modelId, component) => Effect.gen(function* () {
      const admission = yield* client.catalog.installCatalogComponent({ path: { model_id: modelId, component } }).pipe(
        Effect.mapError((cause) => icnCommandFailure("download_component", cause)),
      )
      yield* Effect.all([catalog.refresh, installations.refresh], { discard: true }).pipe(Effect.ignore)
      return { started: admission._tag !== "Current" }
    }),
  })
}))

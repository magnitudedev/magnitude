import { Effect, Layer, Option, Schema, Stream, SubscriptionRef } from "effect"
import { describe, expect, it } from "vitest"
import {
  LocalModelsStateSchema,
  type ProviderModelCatalogState,
  type SlotSelection,
} from "@magnitudedev/acn-protocol"
import { IcnInstances } from "@magnitudedev/icn"
import { PROVIDER_ID as LOCAL_PROVIDER_ID } from "@magnitudedev/icn/provider"
import { ReasoningEffortSchema } from "@magnitudedev/providers/client"
import { MagnitudeStorage, type MagnitudeStorageShape, type ModelState } from "@magnitudedev/storage"
import { AcnChanges } from "./changes"
import { LocalModels } from "./local-models"
import { LocalProviderOfferings } from "./local-provider-offerings"
import { makeModelSelection, ModelSelection, type ModelSelectionState } from "./model-selection"
import { ModelSlotController, ModelSlotControllerLive } from "./model-slot-controller"
import { ProviderModelCatalog } from "./provider-model-catalog"

describe("model slot reconciliation", () => {
  it("preserves a local selection while its custom model is unavailable", async () => {
    const localModels = Schema.validateSync(LocalModelsStateSchema)({
      preparation: {
        discovery: { complete: true, modelsFound: 1 },
        assessment: { complete: true, settledModels: 1, totalModels: 1 },
        measurement: { _tag: "Measured" },
      },
      models: [{
        modelId: "hf:owner/repository/model.gguf",
        legacyAliases: [],
        origin: Option.some({ _tag: "Found", source: { _tag: "HuggingFaceCache" } }),
        explore: Option.none(),
        presentation: {
          displayName: "model",
          variantLabel: "GGUF",
          description: "",
          sourceLabel: Option.some("Hugging Face cache"),
          variantOf: Option.none(),
          developer: Option.none(),
          license: Option.none(),
          sourceUrls: ["https://huggingface.co/owner/repository"],
        },
        drafter: Option.none(),
        drafterPending: false,
        drafterWithheld: false,
        drafterChoice: { _tag: "Auto" },
        contextChoice: { _tag: "Auto" },
        recommendedDrafter: Option.none(),
        missingProjectorBytes: Option.none(),
        acquisitionState: {
          _tag: "Unavailable",
          installation: {
            _tag: "Resolved",
            installedBytes: 1,
            primaryPath: "/model.gguf",
            ownership: "External",
          },
          failure: {
            code: "invalid_gguf",
            message: "The selected artifact is invalid",
            retryable: false,
          },
        },
        servingState: {
          _tag: "Failed",
          profile: Option.some({ contextLength: 4096 }),
          failure: { code: "invalid_gguf", message: "The selected artifact is invalid", retryable: false },
        },
        storageBytes: 1,
      }],
      unsupported: [],
      hidden: [],
    })
    const selection: SlotSelection = {
      providerId: LOCAL_PROVIDER_ID,
      providerModelId: localModels.models[0]!.modelId,
      reasoningEffort: ReasoningEffortSchema.make("none"),
    }
    const selected: ModelSelectionState = {
      slots: { primary: Option.some(selection), secondary: Option.none() },
      recentModels: { primary: [], secondary: [] },
      favorites: [],
    }
    const cleared: string[] = []
    const catalogState: ProviderModelCatalogState = {
      _tag: "Ready",
      providers: [{
        providerId: LOCAL_PROVIDER_ID,
        displayName: "Local",
        kind: "Local",
        authentication: "NotRequired",
        availability: { _tag: "Available" },
      }],
      models: [],
    }
    const dependencies = Layer.mergeAll(
      Layer.succeed(ModelSelection, ModelSelection.of({
        get: Effect.succeed(selected),
        changes: Stream.never,
        updateSlot: (slotId) => Effect.sync(() => { cleared.push(slotId) }),
        recordUse: () => Effect.void,
        setFavorite: () => Effect.void,
        replaceModel: () => Effect.void,
      })),
      Layer.succeed(LocalModels, LocalModels.of({
        state: Effect.succeed(localModels),
        changes: Stream.never,
        states: Stream.make(localModels),
        refresh: Effect.void,
      })),
      Layer.succeed(LocalProviderOfferings, LocalProviderOfferings.of({
        ready: Effect.succeed(true),
        list: Effect.succeed([]),
        changes: Stream.never,
        catalog: Effect.succeed([]),
        catalogChanges: Stream.never,
        resolve: () => Effect.die("unused"),
      })),
      Layer.succeed(ProviderModelCatalog, ProviderModelCatalog.of({
        state: Effect.succeed(catalogState),
        changes: Stream.never,
        refresh: () => Effect.void,
      })),
      Layer.succeed(IcnInstances, IcnInstances.of({
        get: Effect.succeed({ revision: 0, instances: [] }),
        changes: Stream.never,
        initialized: Effect.succeed(true),
        refresh: Effect.void,
      })),
      Layer.succeed(AcnChanges, AcnChanges.of({
        publish: () => Effect.void,
        stream: Stream.never,
      })),
      Layer.succeed(MagnitudeStorage, {
        config: {
          getContextLimitPolicy: () => Effect.succeed({ softCapRatio: 0.9, softCapMaxTokens: 200_000 }),
        },
      } as unknown as MagnitudeStorageShape),
    )

    await Effect.runPromise(Effect.scoped(ModelSlotController.pipe(
      Effect.provide(ModelSlotControllerLive.pipe(Layer.provide(dependencies))),
      Effect.flatMap((controller) => controller.state),
    )))

    expect(cleared).toEqual([])
    expect(selected.slots.primary).toEqual(Option.some(selection))
  })

  it("rewrites every persisted reference to a catalog model's alias to the catalog ID after an upgrade", async () => {
    const alias = "hf:unsloth/Qwen3.5-4B-MTP-GGUF/Qwen3.5-4B-UD-Q4_K_XL.gguf"
    const catalogId = "qwen3.5-4b:gguf:q4"
    const identity = (providerModelId: string) => ({ providerId: LOCAL_PROVIDER_ID, providerModelId }) as ModelState["favorites"][number]
    const selection = { ...identity(alias), reasoningEffort: ReasoningEffortSchema.make("none") } as SlotSelection
    const ref = await Effect.runPromise(SubscriptionRef.make<ModelState>({
      slots: { primary: Option.some(selection), secondary: Option.none() },
      recentModels: { primary: [identity(alias), identity(catalogId)], secondary: [] },
      favorites: [identity(alias)],
    }))
    const handle = {
      get: SubscriptionRef.get(ref),
      changes: Stream.never,
      modify: (transition: (current: ModelState) => readonly [unknown, ModelState]) => SubscriptionRef.modify(ref, transition),
      update: (transition: (current: ModelState) => ModelState) => SubscriptionRef.updateAndGet(ref, transition),
    } as never
    const localModels = {
      preparation: {
        discovery: { complete: true, modelsFound: 0 },
        assessment: { complete: true, settledModels: 1, totalModels: 1 },
        measurement: { _tag: "Measured" },
      },
      models: [{ modelId: catalogId, legacyAliases: [alias] }],
      unsupported: [],
      hidden: [],
    } as never
    const dependencies = Layer.mergeAll(
      Layer.succeed(ModelSelection, ModelSelection.of(makeModelSelection(handle))),
      Layer.succeed(LocalModels, LocalModels.of({ state: Effect.succeed(localModels), changes: Stream.never, states: Stream.make(localModels), refresh: Effect.void })),
      Layer.succeed(LocalProviderOfferings, LocalProviderOfferings.of({
        ready: Effect.succeed(true),
        list: Effect.succeed([]),
        changes: Stream.never,
        catalog: Effect.succeed([]),
        catalogChanges: Stream.never,
        resolve: () => Effect.die("unused"),
      })),
      Layer.succeed(ProviderModelCatalog, ProviderModelCatalog.of({
        state: Effect.succeed({ _tag: "Ready", providers: [], models: [] }),
        changes: Stream.never,
        refresh: () => Effect.void,
      })),
      Layer.succeed(IcnInstances, IcnInstances.of({
        get: Effect.succeed({ revision: 0, instances: [] }),
        changes: Stream.never,
        initialized: Effect.succeed(true),
        refresh: Effect.void,
      })),
      Layer.succeed(AcnChanges, AcnChanges.of({ publish: () => Effect.void, stream: Stream.never })),
      Layer.succeed(MagnitudeStorage, {
        config: { getContextLimitPolicy: () => Effect.succeed({ softCapRatio: 0.9, softCapMaxTokens: 200_000 }) },
      } as unknown as MagnitudeStorageShape),
    )

    await Effect.runPromise(Effect.scoped(ModelSlotController.pipe(
      Effect.provide(ModelSlotControllerLive.pipe(Layer.provide(dependencies))),
      Effect.flatMap((controller) => controller.state),
    )))

    const persisted = await Effect.runPromise(SubscriptionRef.get(ref))
    expect(Option.map(persisted.slots.primary, ({ providerModelId }) => providerModelId)).toEqual(Option.some(catalogId))
    expect(persisted.recentModels.primary.map(({ providerModelId }) => providerModelId)).toEqual([catalogId])
    expect(persisted.favorites.map(({ providerModelId }) => providerModelId)).toEqual([catalogId])
  })

  it("rewrites persisted legacy catalog IDs for both current recommended models and retired custom models to canonical hf IDs", async () => {
    const legacyCurrent = "qwen3.5-4b:gguf:q4"
    const canonicalCurrent = "hf:unsloth/Qwen3.5-4B-GGUF/Qwen3.5-4B-UD-Q4_K_XL.gguf"
    const legacyRecentOnly = "qwen3.6-35b-a3b:gguf:q2"
    const canonicalRecentOnly = "hf:unsloth/Qwen3.6-35B-A3B-MTP-GGUF/Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf"
    const legacyRetired = "qwen3.5-9b:gguf:q4"
    const canonicalRetired = "hf:unsloth/Qwen3.5-9B-GGUF/Qwen3.5-9B-UD-Q4_K_XL.gguf"
    const identity = (providerModelId: string) => ({ providerId: LOCAL_PROVIDER_ID, providerModelId }) as ModelState["favorites"][number]
    const primarySelection = { ...identity(legacyCurrent), reasoningEffort: ReasoningEffortSchema.make("none") } as SlotSelection
    const secondarySelection = { ...identity(legacyRetired), reasoningEffort: ReasoningEffortSchema.make("none") } as SlotSelection
    const ref = await Effect.runPromise(SubscriptionRef.make<ModelState>({
      slots: { primary: Option.some(primarySelection), secondary: Option.some(secondarySelection) },
      recentModels: { primary: [identity(legacyCurrent), identity(legacyRecentOnly)], secondary: [identity(legacyRetired)] },
      favorites: [identity(legacyCurrent), identity(legacyRetired), identity(legacyRecentOnly)],
    }))
    const handle = {
      get: SubscriptionRef.get(ref),
      changes: Stream.never,
      modify: (transition: (current: ModelState) => readonly [unknown, ModelState]) => SubscriptionRef.modify(ref, transition),
      update: (transition: (current: ModelState) => ModelState) => SubscriptionRef.updateAndGet(ref, transition),
    } as never
    const localModels = {
      preparation: {
        discovery: { complete: true, modelsFound: 0 },
        assessment: { complete: true, settledModels: 2, totalModels: 2 },
        measurement: { _tag: "Measured" },
      },
      models: [
        { modelId: canonicalCurrent, legacyAliases: [legacyCurrent] },
        { modelId: canonicalRecentOnly, legacyAliases: [legacyRecentOnly] },
        { modelId: canonicalRetired, legacyAliases: [legacyRetired] },
      ],
      unsupported: [],
      hidden: [],
    } as never
    const dependencies = Layer.mergeAll(
      Layer.succeed(ModelSelection, ModelSelection.of(makeModelSelection(handle))),
      Layer.succeed(LocalModels, LocalModels.of({ state: Effect.succeed(localModels), changes: Stream.never, states: Stream.make(localModels), refresh: Effect.void })),
      Layer.succeed(LocalProviderOfferings, LocalProviderOfferings.of({
        ready: Effect.succeed(true),
        list: Effect.succeed([]),
        changes: Stream.never,
        catalog: Effect.succeed([]),
        catalogChanges: Stream.never,
        resolve: () => Effect.die("unused"),
      })),
      Layer.succeed(ProviderModelCatalog, ProviderModelCatalog.of({
        state: Effect.succeed({ _tag: "Ready", providers: [], models: [] }),
        changes: Stream.never,
        refresh: () => Effect.void,
      })),
      Layer.succeed(IcnInstances, IcnInstances.of({
        get: Effect.succeed({ revision: 0, instances: [] }),
        changes: Stream.never,
        initialized: Effect.succeed(true),
        refresh: Effect.void,
      })),
      Layer.succeed(AcnChanges, AcnChanges.of({ publish: () => Effect.void, stream: Stream.never })),
      Layer.succeed(MagnitudeStorage, {
        config: { getContextLimitPolicy: () => Effect.succeed({ softCapRatio: 0.9, softCapMaxTokens: 200_000 }) },
      } as unknown as MagnitudeStorageShape),
    )

    await Effect.runPromise(Effect.scoped(ModelSlotController.pipe(
      Effect.provide(ModelSlotControllerLive.pipe(Layer.provide(dependencies))),
      Effect.flatMap((controller) => controller.state),
    )))

    const persisted = await Effect.runPromise(SubscriptionRef.get(ref))
    expect(Option.map(persisted.slots.primary, ({ providerModelId }) => providerModelId)).toEqual(Option.some(canonicalCurrent))
    expect(Option.map(persisted.slots.secondary, ({ providerModelId }) => providerModelId)).toEqual(Option.some(canonicalRetired))
    expect(persisted.recentModels.primary.map(({ providerModelId }) => providerModelId)).toEqual([canonicalCurrent, canonicalRecentOnly])
    expect(persisted.recentModels.secondary.map(({ providerModelId }) => providerModelId)).toEqual([canonicalRetired])
    expect(persisted.favorites.map(({ providerModelId }) => providerModelId)).toEqual([canonicalCurrent, canonicalRetired, canonicalRecentOnly])
  })
})

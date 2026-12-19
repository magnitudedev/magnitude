import { Effect, Layer, Option, Schema, Stream, SubscriptionRef } from "effect"
import { describe, expect, it } from "vitest"
import {
  LocalModelsStateSchema,
  type ProviderModelCatalogState,
  type SlotSelection,
} from "@magnitudedev/acn-protocol"
import { IcnHardware, IcnInstances } from "@magnitudedev/icn"
import { HardwareSnapshot, ModelInstance } from "@magnitudedev/icn-protocol/schemas"
import { PROVIDER_ID as LOCAL_PROVIDER_ID } from "@magnitudedev/icn/provider"
import { ProviderModelIdSchema, ReasoningEffortSchema } from "@magnitudedev/providers/client"
import { MagnitudeStorage, type MagnitudeStorageShape, type ModelState } from "@magnitudedev/storage"
import { AcnChanges } from "./changes"
import { LocalModels } from "./local-models"
import { LocalProviderOfferings } from "./local-provider-offerings"
import { makeModelSelection, ModelSelection, type ModelSelectionState } from "./model-selection"
import { ModelSlotController, ModelSlotControllerLive } from "./model-slot-controller"
import { ProviderModelCatalog } from "./provider-model-catalog"

const emptyHardwareFields = {
  captured_at: 1,
  platform: "linux",
  architecture: "x86_64",
  form_factor: "mini_pc",
  native_build: "test",
  topology_fingerprint: "test",
  chip_cores: 8,
  logical_cpus: 16,
  cpu_pool_cores: 8,
  selected_executor: "host-cpu",
  physical_devices: [{
    id: "host:cpu",
    kind: "cpu",
    executors: [{
      id: "host-cpu",
      backend: "cpu",
      name: "CPU",
      description: "CPU (cpu)",
      device_placement: [0],
      upload_placement: [],
      availability: { type: "available", stable_capacity_bytes: 16_000 },
    }],
  }],
  host_ram: {
    store: {
      id: "system",
      total_capacity_bytes: 16_000,
      capacity_basis: "linux_mem_total",
      allocation_capacity_bytes: 16_000,
    },
    current_free_bytes: 8_000,
  },
  device_memory: [],
  volumes: [],
  access_paths: [{ id: 0, executor: "host-cpu", store: "system" }],
  transfer_paths: [],
  backend_diagnostics: [],
} as const

const emptyHardwareSnapshot = Schema.decodeUnknownSync(HardwareSnapshot)(emptyHardwareFields)

const makeIcnHardwareLayer = (snapshot = emptyHardwareSnapshot) =>
  Layer.succeed(IcnHardware, IcnHardware.of({
    get: Effect.succeed({ revision: 0, state: snapshot }),
    changes: Stream.never,
    initialized: Effect.succeed(true),
    refresh: Effect.void,
  }))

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
      makeIcnHardwareLayer(),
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
      makeIcnHardwareLayer(),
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
      makeIcnHardwareLayer(),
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

  it("folds integrated GPU carve-out streaming tiers onto system in configured local slot residency (#612)", async () => {
    const modelId = ProviderModelIdSchema.make(
      "hf:sergiogmn/Qwen4-35B-A3B-Cyber-GGUF/Qwen4-35B-A3B-Cyber-GSQ-RCO-IQ2_S-00001-of-00002.gguf",
    )
    const igpuId = "uuid:00000000c60000000000000000000000"
    const carveoutStoreId = `device-memory:${igpuId}`
    const apuHardware = Schema.decodeUnknownSync(HardwareSnapshot)({
      ...emptyHardwareFields,
      selected_executor: "vulkan:0",
      physical_devices: [
        ...emptyHardwareFields.physical_devices,
        {
          id: igpuId,
          kind: "integrated_gpu",
          executors: [{
            id: "vulkan:0",
            backend: "vulkan",
            name: "AMD Radeon 780M",
            description: "AMD Radeon 780M (vulkan)",
            device_placement: [1, 2],
            upload_placement: [2],
            availability: { type: "available", stable_capacity_bytes: 28_000 },
          }],
        },
      ],
      device_memory: [{
        physical_device_id: igpuId,
        store: {
          id: carveoutStoreId,
          total_capacity_bytes: 4_000,
          capacity_basis: "vulkan_heap",
          allocation_capacity_bytes: 4_000,
        },
        current_free_bytes: 22_000,
      }],
      access_paths: [
        { id: 0, executor: "host-cpu", store: "system" },
        { id: 1, executor: "vulkan:0", store: carveoutStoreId },
        { id: 2, executor: "vulkan:0", store: "system" },
      ],
    })
    const selection: SlotSelection = {
      providerId: LOCAL_PROVIDER_ID,
      providerModelId: modelId,
      reasoningEffort: ReasoningEffortSchema.make("none"),
    }
    const selected: ModelSelectionState = {
      slots: { primary: Option.some(selection), secondary: Option.none() },
      recentModels: { primary: [], secondary: [] },
      favorites: [],
    }
    const catalogState: ProviderModelCatalogState = {
      _tag: "Ready",
      providers: [{
        providerId: LOCAL_PROVIDER_ID,
        displayName: "Local",
        kind: "Local",
        authentication: "NotRequired",
        availability: { _tag: "Available" },
      }],
      models: [{
        providerId: LOCAL_PROVIDER_ID,
        providerModelId: modelId,
        modelFamilyId: Option.none(),
        displayName: "Qwen4 35B-A3B Cyber",
        variantLabel: Option.none(),
        supportedSlots: ["primary", "secondary"],
        contextWindow: 32_768,
        maxOutputTokens: 8_192,
        memory: Option.none(),
        capabilities: { vision: false, tools: true, structuredOutput: true, reasoning: { supported: false, efforts: [] } },
        availability: { _tag: "Available" },
        pricing: Option.none(),
      } as never],
    }
    const localModels = {
      preparation: {
        discovery: { complete: true, modelsFound: 1 },
        assessment: { complete: true, settledModels: 1, totalModels: 1 },
        measurement: { _tag: "Measured" },
      },
      models: [{ modelId, legacyAliases: [] }],
      unsupported: [],
      hidden: [],
    } as never
    const readyInstance = Schema.decodeUnknownSync(ModelInstance)({
      id: "instance-780m",
      modelId,
      lifecycle: {
        _tag: "Ready",
        allocation: {
          contextWindowTokens: 32_768,
          memoryDomains: [
            { memoryDomainId: carveoutStoreId, modelBytes: 12_000, contextBytes: 1_000, computeBytes: 500, auxiliaryBytes: 100 },
          ],
          promptGroupPlaces: { held: 1, capacity: 4 },
          streaming: {
            experts: 128,
            slots: 48,
            floorSlots: 8,
            ceilingSlots: 96,
            tiers: [{ memoryDomainId: carveoutStoreId, bytes: 10_000 }],
            diskBytes: 16_000,
            tables: [],
          },
        },
        device: { id: "vulkan:0", backend: "vulkan" },
      },
    })
    const dependencies = Layer.mergeAll(
      Layer.succeed(ModelSelection, ModelSelection.of({
        get: Effect.succeed(selected),
        changes: Stream.never,
        updateSlot: () => Effect.void,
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
        list: Effect.succeed([{ providerModelId: modelId } as never]),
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
        get: Effect.succeed({ revision: 1, instances: [readyInstance] }),
        changes: Stream.never,
        initialized: Effect.succeed(true),
        refresh: Effect.void,
      })),
      makeIcnHardwareLayer(apuHardware),
      Layer.succeed(AcnChanges, AcnChanges.of({ publish: () => Effect.void, stream: Stream.never })),
      Layer.succeed(MagnitudeStorage, {
        config: { getContextLimitPolicy: () => Effect.succeed({ softCapRatio: 0.9, softCapMaxTokens: 200_000 }) },
      } as unknown as MagnitudeStorageShape),
    )

    const state = await Effect.runPromise(Effect.scoped(ModelSlotController.pipe(
      Effect.provide(ModelSlotControllerLive.pipe(Layer.provide(dependencies))),
      Effect.flatMap((controller) => controller.state),
    )))

    expect(state.slots.primary._tag).toBe("ConfiguredLocal")
    if (state.slots.primary._tag !== "ConfiguredLocal" || state.slots.primary.residency._tag !== "Ready") {
      throw new Error("expected Ready ConfiguredLocal slot")
    }
    expect(state.slots.primary.residency.allocation.memoryDomains.map((d) => d.memoryDomainId)).toEqual(["system"])
    expect(Option.getOrThrow(state.slots.primary.residency.allocation.streaming).tiers).toEqual([
      { memoryDomainId: "system", bytes: 10_000 },
    ])
  })
})

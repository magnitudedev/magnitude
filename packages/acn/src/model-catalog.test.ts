import { Effect, Layer, Option, PubSub, Ref, Stream, SubscriptionRef } from "effect"
import { describe, expect, it } from "vitest"
import {
  Models,
  type LocalModel,
  type LocalModelsState,
} from "@magnitudedev/acn-protocol"
import { AcnChanges, type AcnChangesApi } from "./changes"
import { LocalModels } from "./local-models"
import { LocalProviderOfferings } from "./local-provider-offerings"
import { ModelCatalogLive, projectModelCatalog } from "./model-catalog"

const local = (overrides: Partial<LocalModelsState> = {}): LocalModelsState => ({
  preparation: {
    discovery: { complete: true, modelsFound: 0 },
    assessment: { complete: true, settledModels: 0, totalModels: 0 },
    measurement: { _tag: "Measured" },
  },
  models: [],
  unsupported: [],
  hidden: [],
  ...overrides,
})

describe("ACN model catalog projection", () => {
  it("reports Refreshing while local discovery is incomplete", () => {
    const result = projectModelCatalog([], local({
      preparation: {
        discovery: { complete: false, modelsFound: 0 },
        assessment: { complete: false, settledModels: 0, totalModels: 0 },
        measurement: { _tag: "Measuring", progress: Option.none() },
      },
    }))

    expect(result._tag).toBe("Refreshing")
    if (result._tag !== "Refreshing") return
    expect(result.models).toEqual([])
    expect(result.failures).toEqual([])
  })

  it("reports Ready once local discovery completes", () => {
    const result = projectModelCatalog([], local())
    expect(result._tag).toBe("Ready")
  })
})

describe("model catalog changes", () => {
  it("asks clients to reread model locations after every local model change", async () => {
    const operations = await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const localChanges = yield* PubSub.unbounded<void>()
      const published = yield* Ref.make<readonly Parameters<AcnChangesApi["publish"]>[0][]>([])
      const layer = ModelCatalogLive.pipe(Layer.provide(Layer.mergeAll(
        Layer.succeed(LocalProviderOfferings, LocalProviderOfferings.of({
          ready: Effect.succeed(true),
          list: Effect.succeed([]),
          changes: Stream.never,
          catalog: Effect.succeed([]),
          catalogChanges: Stream.never,
          resolve: () => Effect.die("unused"),
        })),
        Layer.succeed(LocalModels, LocalModels.of({
          state: Effect.succeed(local()),
          changes: Stream.fromPubSub(localChanges),
          states: Stream.make(local()),
          refresh: Effect.void,
        })),
        Layer.succeed(AcnChanges, AcnChanges.of({
          publish: (change) => Ref.update(published, (all) => [...all, change]),
          stream: Stream.never,
        })),
      )))
      yield* Layer.build(layer)
      yield* Effect.sleep("20 millis")
      yield* PubSub.publish(localChanges, undefined)
      yield* Effect.sleep("20 millis")
      return (yield* Ref.get(published)).map((change) => change.operation)
    })))
    expect(operations).toContain(Models.listModelLocations._tag)
    expect(operations).toContain(Models.getCatalog._tag)
    expect(operations).not.toContain(Models.listServableModels._tag)
  })

  it("invalidates ListServableModels only when servable local models change, not on Explore assessment ticks", async () => {
    const installedFits = {
      modelId: "hf:publisher/installed/model.gguf",
      presentation: { displayName: "Installed Model", variantLabel: "Q4_K_M" },
      acquisitionState: {
        _tag: "Installed",
        installation: { _tag: "Resolved", installedBytes: 1_000, primaryPath: "/models/installed.gguf", ownership: "Magnitude" },
        residencyState: { _tag: "NotLoaded" },
      },
      servingState: {
        _tag: "Assessed",
        capabilities: { vision: false, tools: true, structuredOutput: true, reasoning: { supported: false, efforts: [], defaultEffort: Option.none() } },
        assessment: { _tag: "Fits", profile: { contextLength: 32_768 }, served: { contextLength: 32_768 } },
      },
    } as unknown as LocalModel
    const uninstalledAssessing = {
      modelId: "hf:publisher/explore/model.gguf",
      presentation: { displayName: "Explore Model", variantLabel: "Q4_K_M" },
      acquisitionState: { _tag: "NotInstalled" },
      servingState: { _tag: "Assessing" },
    } as unknown as LocalModel
    const uninstalledAssessed = {
      ...uninstalledAssessing,
      servingState: installedFits.servingState,
    } as unknown as LocalModel

    const published = await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const stateRef = yield* SubscriptionRef.make(local({ models: [uninstalledAssessing] }))
      const localChanges = yield* PubSub.unbounded<void>()
      const events = yield* Ref.make<readonly string[]>([])
      const layer = ModelCatalogLive.pipe(Layer.provide(Layer.mergeAll(
        Layer.succeed(LocalProviderOfferings, LocalProviderOfferings.of({
          ready: Effect.succeed(true),
          list: Effect.succeed([]),
          changes: Stream.never,
          catalog: Effect.succeed([]),
          catalogChanges: Stream.never,
          resolve: () => Effect.die("unused"),
        })),
        Layer.succeed(LocalModels, LocalModels.of({
          state: SubscriptionRef.get(stateRef),
          changes: Stream.fromPubSub(localChanges),
          states: stateRef.changes,
          refresh: Effect.void,
        })),
        Layer.succeed(AcnChanges, AcnChanges.of({
          publish: (change) => Ref.update(events, (all) => [...all, change.operation]),
          stream: Stream.never,
        })),
      )))
      yield* Layer.build(layer)
      yield* Effect.sleep("20 millis")

      // Explore model finishes assessing: GetCatalog updates, ListServableModels must NOT fire.
      yield* SubscriptionRef.set(stateRef, local({ models: [uninstalledAssessed] }))
      yield* PubSub.publish(localChanges, undefined)
      yield* Effect.sleep("20 millis")
      const afterExplore = yield* Ref.get(events)

      // Installed model settles as Fits: ListServableModels MUST fire once.
      yield* SubscriptionRef.set(stateRef, local({ models: [uninstalledAssessed, installedFits] }))
      yield* PubSub.publish(localChanges, undefined)
      yield* Effect.sleep("20 millis")
      const afterInstalled = yield* Ref.get(events)

      return { afterExplore, afterInstalled }
    })))

    expect(published.afterExplore).toContain(Models.getCatalog._tag)
    expect(published.afterExplore).not.toContain(Models.listServableModels._tag)
    expect(published.afterInstalled.filter((op) => op === Models.listServableModels._tag)).toHaveLength(1)
  })

  it("invalidates ListServableModels when a servable model's origin changes", async () => {
    const baseModel = {
      modelId: "local:custom-model",
      origin: Option.some({ _tag: "Found", source: { _tag: "Folder", path: "/models/a" } }),
      presentation: { displayName: "Custom Model", variantLabel: "Q4_K_M" },
      acquisitionState: {
        _tag: "Installed",
        installation: { _tag: "Resolved", installedBytes: 1_000, primaryPath: "/models/a/custom.gguf", ownership: "External" },
        residencyState: { _tag: "NotLoaded" },
      },
      servingState: {
        _tag: "Assessed",
        capabilities: { vision: false, tools: true, structuredOutput: true, reasoning: { supported: false, efforts: [], defaultEffort: Option.none() } },
        assessment: { _tag: "Fits", profile: { contextLength: 32_768 }, served: { contextLength: 32_768 } },
      },
    } as unknown as LocalModel
    const movedOriginModel = {
      ...baseModel,
      origin: Option.some({ _tag: "Found", source: { _tag: "Ollama" } }),
    } as unknown as LocalModel

    const events = await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const stateRef = yield* SubscriptionRef.make(local({ models: [baseModel] }))
      const localChanges = yield* PubSub.unbounded<void>()
      const published = yield* Ref.make<readonly string[]>([])
      const layer = ModelCatalogLive.pipe(Layer.provide(Layer.mergeAll(
        Layer.succeed(LocalProviderOfferings, LocalProviderOfferings.of({
          ready: Effect.succeed(true),
          list: Effect.succeed([]),
          changes: Stream.never,
          catalog: Effect.succeed([]),
          catalogChanges: Stream.never,
          resolve: () => Effect.die("unused"),
        })),
        Layer.succeed(LocalModels, LocalModels.of({
          state: SubscriptionRef.get(stateRef),
          changes: Stream.fromPubSub(localChanges),
          states: stateRef.changes,
          refresh: Effect.void,
        })),
        Layer.succeed(AcnChanges, AcnChanges.of({
          publish: (change) => Ref.update(published, (all) => [...all, change.operation]),
          stream: Stream.never,
        })),
      )))
      yield* Layer.build(layer)
      yield* Effect.sleep("20 millis")

      // Origin change updates owned_by/description in ListServableModels.
      yield* SubscriptionRef.set(stateRef, local({ models: [movedOriginModel] }))
      yield* Effect.sleep("20 millis")
      return yield* Ref.get(published)
    })))

    expect(events.filter((op) => op === Models.listServableModels._tag)).toHaveLength(1)
  })
})

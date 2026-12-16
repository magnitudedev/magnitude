import { Effect, Layer, Option, PubSub, Ref, Stream } from "effect"
import { describe, expect, it } from "vitest"
import {
  Models,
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
  })
})

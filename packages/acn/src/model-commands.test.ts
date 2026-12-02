import { Effect, Fiber, Option, Schema, SubscriptionRef } from "effect"
import { describe, expect, it } from "vitest"
import { IcnClient, IcnInstances } from "@magnitudedev/icn"
import { ModelInstancesSnapshot } from "@magnitudedev/icn-protocol/schemas"
import { ModelIdSchema, PRIMARY_SLOT_ID, type ModelId } from "@magnitudedev/acn-protocol"
import {
  ModelCommands,
  ModelCommandsLive,
  modelCommandFailure,
  type ModelCommandsApi,
} from "./model-commands"
import { CustomModelCommands, type CustomModelCommandsApi } from "./custom-model-commands"
import { LocalModels } from "./local-models"
import { ModelSlotController } from "./model-slot-controller"

const MODEL_A = "hf:owner/model-a-GGUF/model-a-test.gguf"
const MODEL_B = "hf:owner/model-b-GGUF/model-b-test.gguf"
const RETIRED_MODEL = "hf:owner/retired-GGUF/retired-q4.gguf"
const RETIRED_ALIAS = "retired:gguf:q4"
const UPGRADED_ALIAS = "model-a:gguf:test"

const localModels = {
  state: Effect.succeed({
    models: [
      { modelId: MODEL_A, legacyAliases: [UPGRADED_ALIAS], servingState: { _tag: "Assessing" } },
      { modelId: MODEL_B, legacyAliases: [], servingState: { _tag: "Assessing" } },
      { modelId: RETIRED_MODEL, legacyAliases: [RETIRED_ALIAS], servingState: { _tag: "Assessing" } },
    ],
    unsupported: [],
    hidden: [],
  }),
} as never

const customCalls: string[] = []
const customCommands = {
  remove: (modelId: string) => Effect.sync(() => { customCalls.push(`custom remove ${modelId}`); return {} }),
  sync: (modelId: string) => Effect.sync(() => { customCalls.push(`custom sync ${modelId}`); return { outcome: "Installing" as const } }),
  downloadPart: (modelId: string, part: string) => Effect.sync(() => {
    customCalls.push(`custom downloadPart ${modelId} ${part}`)
    return { started: true }
  }),
  cancelSync: (modelId: string) => Effect.sync(() => { customCalls.push(`custom cancel ${modelId}`); return {} }),
  acknowledgeSyncFailure: (modelId: string) => Effect.sync(() => { customCalls.push(`custom acknowledge ${modelId}`); return {} }),
  hide: (modelId: string) => Effect.sync(() => { customCalls.push(`custom hide ${modelId}`) }),
} as unknown as CustomModelCommandsApi

describe("modelCommandFailure", () => {
  it("preserves the server's structured remote failure details", () => {
    const failure = modelCommandFailure("load_model", {
      _tag: "GeneratedClientRemoteError",
      operationId: "ensureModelInstance",
      status: 409,
      headers: {},
      body: {
        error: {
          code: "memory_shortage",
          message: "Not enough memory to load the selected model",
          type: "model_error",
          param: Option.none(),
        },
      },
    } as never)

    expect(failure).toMatchObject({
      _tag: "LocalModelMutationFailed",
      code: "memory_shortage",
      message: "Not enough memory to load the selected model",
      retryable: true,
    })
  })

  it("uses the underlying transport message instead of the wrapper tag", () => {
    const failure = modelCommandFailure("load_model", {
      _tag: "GeneratedClientTransportError",
      operationId: "ensureModelInstance",
      cause: new Error("ICN connection closed while loading"),
    } as never)

    expect(failure).toMatchObject({
      _tag: "LocalModelMutationFailed",
      code: "model_load_model_transport_failed",
      message: "ICN connection closed while loading",
      retryable: true,
    })
  })
})

it("retries active and slot Stop against the exact stopping instance", async () => {
  const stopped: string[] = []
  const snapshot = Schema.decodeUnknownSync(ModelInstancesSnapshot)({ revision: 1, instances: [{
    id: "retained-instance", modelId: MODEL_A,
    lifecycle: { _tag: "Stopping", reason: "user_stop", allocation: { _tag: "Planned" } },
  }] })
  await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
    const commands = yield* ModelCommands
    yield* commands.stopActiveModel
    yield* commands.stopSlot(PRIMARY_SLOT_ID)
  }).pipe(
    Effect.provide(ModelCommandsLive),
    Effect.provideService(CustomModelCommands, customCommands),
    Effect.provideService(LocalModels, localModels),
    Effect.provideService(IcnInstances, { get: Effect.succeed(snapshot) } as never),
    Effect.provideService(IcnClient, { models: { stopModelInstance: ({ path }: { path: { instance_id: string } }) => Effect.sync(() => { stopped.push(path.instance_id); return {} }) } } as never),
    Effect.provideService(ModelSlotController, { state: Effect.succeed({ slots: { primary: { _tag: "ConfiguredLocal", selection: { providerModelId: MODEL_A } } } }) } as never),
  )))
  expect(stopped).toEqual(["retained-instance", "retained-instance"])
})

it("stops a model named by any ID form, and refuses one that isn't on this computer", async () => {
  const added = "hf:owner/repo/model-Q4_K_M.gguf"
  const imported = "local:folder-model-q4_0:aaaaaaaaaaaa"
  const olderLabel = "local:older-name-q4_0:aaaaaaaaaaaa"
  const stopped: string[] = []
  const running = (id: string, modelId: string) => ({ id, modelId, lifecycle: { _tag: "Loading", fraction: 0.5, stage: "loading_weights" } })
  const snapshot = Schema.decodeUnknownSync(ModelInstancesSnapshot)({ revision: 1, instances: [
    running("explore-instance", MODEL_A), running("added-instance", added), running("imported-instance", imported),
  ] })
  const stop = (model: string) => Effect.scoped(Effect.gen(function* () {
    const commands = yield* ModelCommands
    return yield* commands.stopModel(model as ModelId)
  }).pipe(
    Effect.provide(ModelCommandsLive),
    Effect.provideService(CustomModelCommands, customCommands),
    Effect.provideService(LocalModels, { state: Effect.succeed({
      models: [
        { modelId: MODEL_A, legacyAliases: [UPGRADED_ALIAS] },
        { modelId: added, legacyAliases: [] },
        { modelId: MODEL_B, legacyAliases: [] },
      ],
      hidden: [{ modelId: imported, legacyAliases: [] }],
    }) } as never),
    Effect.provideService(IcnInstances, { get: Effect.succeed(snapshot) } as never),
    Effect.provideService(IcnClient, { models: { stopModelInstance: ({ path }: { path: { instance_id: string } }) => Effect.sync(() => { stopped.push(path.instance_id); return {} }) } } as never),
    Effect.provideService(ModelSlotController, {} as never),
  ))
  // A local model named under an older label or legacy alias is the same model.
  for (const model of [MODEL_A, UPGRADED_ALIAS, added, imported, olderLabel]) {
    expect(await Effect.runPromise(stop(model))).toEqual({ stopped: true })
  }
  expect(stopped).toEqual(["explore-instance", "explore-instance", "added-instance", "imported-instance", "imported-instance"])
  const unknown = await Effect.runPromise(stop("hf:owner/repo/missing.gguf").pipe(Effect.flip))
  expect(unknown).toMatchObject({ _tag: "LocalModelMutationFailed", code: "model_not_found", message: "hf:owner/repo/missing.gguf is not a model on this computer." })
  expect(stopped).toHaveLength(5)
  // A model on this computer that isn't running has nothing to stop, and says so.
  expect(await Effect.runPromise(stop(MODEL_B))).toEqual({ stopped: false })
  expect(stopped).toHaveLength(5)
})

it("stops a running model before removing it, and removes an idle model without stopping", async () => {
  customCalls.length = 0
  const calls: string[] = []
  const snapshot = Schema.decodeUnknownSync(ModelInstancesSnapshot)({ revision: 1, instances: [{
    id: "loaded-instance", modelId: MODEL_A,
    lifecycle: { _tag: "Loading", fraction: 0.5, stage: "loading_weights" },
  }] })
  const remove = (model: string) => Effect.scoped(Effect.gen(function* () {
    const commands = yield* ModelCommands
    yield* commands.remove(Schema.decodeUnknownSync(ModelIdSchema)(model))
  }).pipe(
    Effect.provide(ModelCommandsLive),
    Effect.provideService(CustomModelCommands, customCommands),
    Effect.provideService(LocalModels, localModels),
    Effect.provideService(IcnInstances, { get: Effect.succeed(snapshot) } as never),
    Effect.provideService(IcnClient, { models: { stopModelInstance: ({ path }: { path: { instance_id: string } }) => Effect.sync(() => { calls.push(`stop ${path.instance_id}`); return {} }) } } as never),
    Effect.provideService(ModelSlotController, {} as never),
  ))
  await Effect.runPromise(remove(MODEL_A))
  await Effect.runPromise(remove(MODEL_B))
  await Effect.runPromise(remove("hf:owner/repo/model-Q4_K_M.gguf"))
  expect(calls).toEqual(["stop loaded-instance"])
  expect(customCalls).toEqual([
    `custom remove ${MODEL_A}`,
    `custom remove ${MODEL_B}`,
    "custom remove hf:owner/repo/model-Q4_K_M.gguf",
  ])
})

it("canonicalizes and delegates sync, downloadPart, cancelSync, and acknowledgeSyncFailure", async () => {
  customCalls.length = 0
  const result = await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
    const commands = yield* ModelCommands
    const synced = yield* commands.sync(UPGRADED_ALIAS as ModelId)
    const part = yield* commands.downloadPart(UPGRADED_ALIAS as ModelId, "Projector")
    yield* commands.cancelSync(MODEL_A as ModelId)
    yield* commands.acknowledgeSyncFailure(MODEL_A as ModelId)
    return { synced, part }
  }).pipe(
    Effect.provide(ModelCommandsLive),
    Effect.provideService(CustomModelCommands, customCommands),
    Effect.provideService(LocalModels, localModels),
    Effect.provideService(IcnInstances, { get: Effect.succeed({ revision: 1, instances: [] }) } as never),
    Effect.provideService(IcnClient, {} as never),
    Effect.provideService(ModelSlotController, {} as never),
  )))
  expect(result).toEqual({ synced: { outcome: "Installing" }, part: { started: true } })
  expect(customCalls).toEqual([
    `custom sync ${MODEL_A}`,
    `custom downloadPart ${MODEL_A} Projector`,
    `custom cancel ${MODEL_A}`,
    `custom acknowledge ${MODEL_A}`,
  ])
})

describe("load acknowledgement", () => {
  const loadFixture = async (initial: unknown, ensure: (modelId: string) => unknown) => {
    const decode = Schema.decodeUnknownSync(ModelInstancesSnapshot)
    const instances = await Effect.runPromise(SubscriptionRef.make(decode(initial)))
    const slotsRefreshed: string[] = []
    const run = <A, E>(use: (commands: ModelCommandsApi) => Effect.Effect<A, E>) =>
      Effect.runPromise(Effect.scoped(ModelCommands.pipe(
        Effect.flatMap(use),
        Effect.either,
        Effect.provide(ModelCommandsLive),
        Effect.provideService(CustomModelCommands, customCommands),
        Effect.provideService(LocalModels, localModels),
        Effect.provideService(IcnInstances, { get: SubscriptionRef.get(instances), changes: instances.changes } as never),
        Effect.provideService(IcnClient, { models: { ensureModelInstance: ({ payload }: { payload: { modelId: string } }) => ensure(payload.modelId) } } as never),
        Effect.provideService(ModelSlotController, {
          state: Effect.succeed({ slots: { primary: { _tag: "ConfiguredLocal", selection: { providerModelId: MODEL_A } } } }),
          refresh: Effect.sync(() => { slotsRefreshed.push("primary") }),
        } as never),
      )))
    const publish = (snapshot: unknown) => SubscriptionRef.set(instances, decode(snapshot))
    return { run, publish, slotsRefreshed }
  }
  const loading = (revision: number) => ({ revision, instances: [{
    id: "instance-1", modelId: MODEL_A,
    lifecycle: { _tag: "Loading", stage: "optimizing", fraction: 0.1 },
  }] })

  it("acknowledges a load once ICN admits it while the warm demand keeps waiting for readiness", async () => {
    const demands: string[] = []
    let demandInterrupted = false
    const fixture = await loadFixture({ revision: 1, instances: [] }, (modelId) => Effect.sync(() => { demands.push(modelId) }).pipe(
      Effect.zipRight(Effect.never),
      Effect.onInterrupt(() => Effect.sync(() => { demandInterrupted = true })),
    ))
    const outcome = await fixture.run((commands) => Effect.gen(function* () {
      const load = yield* commands.loadModel(Schema.decodeUnknownSync(ModelIdSchema)(MODEL_A)).pipe(Effect.fork)
      yield* Effect.yieldNow()
      expect(Option.isNone(yield* Fiber.poll(load))).toBe(true)
      yield* fixture.publish(loading(2))
      const acknowledged = yield* Fiber.join(load)
      yield* Effect.yieldNow()
      expect(demandInterrupted).toBe(false)
      return acknowledged
    }))

    expect(outcome).toMatchObject({ _tag: "Right", right: {} })
    expect(demands).toEqual([MODEL_A])
  })

  it("delivers the warm demand for an already admitted model and acknowledges without waiting", async () => {
    const demands: string[] = []
    const fixture = await loadFixture(loading(1), (modelId) => Effect.sync(() => { demands.push(modelId) }).pipe(Effect.zipRight(Effect.never)))
    const outcome = await fixture.run((commands) => commands.loadModel(Schema.decodeUnknownSync(ModelIdSchema)(MODEL_A)).pipe(
      Effect.zipLeft(Effect.yieldNow()),
    ))

    expect(outcome).toMatchObject({ _tag: "Right", right: {} })
    expect(demands).toEqual([MODEL_A])
  })

  it("loads an Explore model when a request names its legacy alias", async () => {
    const demands: string[] = []
    const fixture = await loadFixture(loading(1), (modelId) => Effect.sync(() => { demands.push(modelId) }).pipe(Effect.zipRight(Effect.never)))
    const outcome = await fixture.run((commands) => commands.loadModel(UPGRADED_ALIAS as ModelId).pipe(
      Effect.zipLeft(Effect.yieldNow()),
    ))
    expect(outcome).toMatchObject({ _tag: "Right", right: {} })
    expect(demands).toEqual([MODEL_A])
  })

  it("loads a retired model by its legacy alias", async () => {
    const demands: string[] = []
    const retiredLoading = { revision: 1, instances: [{
      id: "instance-retired", modelId: RETIRED_MODEL,
      lifecycle: { _tag: "Loading", stage: "optimizing", fraction: 0.1 },
    }] }
    const fixture = await loadFixture(retiredLoading, (modelId) => Effect.sync(() => { demands.push(modelId) }).pipe(Effect.zipRight(Effect.never)))
    const outcome = await fixture.run((commands) => commands.loadModel(RETIRED_ALIAS as ModelId).pipe(
      Effect.zipLeft(Effect.yieldNow()),
    ))
    expect(outcome).toMatchObject({ _tag: "Right", right: {} })
    expect(demands).toEqual([RETIRED_MODEL])
  })

  it("reports a demand rejected before admission", async () => {
    const fixture = await loadFixture({ revision: 1, instances: [] }, () => Effect.fail({
      _tag: "GeneratedClientRemoteError", operationId: "ensureModelInstance", status: 409, headers: {},
      body: { error: { code: "memory_shortage", message: "Not enough memory", type: "model_error", param: Option.none() } },
    }))
    const outcome = await fixture.run((commands) => commands.loadModel(Schema.decodeUnknownSync(ModelIdSchema)(MODEL_A)))

    expect(outcome).toMatchObject({ _tag: "Left", left: { _tag: "LocalModelMutationFailed", code: "memory_shortage" } })
  })

  it("acknowledges a slot load at admission and refreshes the slot", async () => {
    const fixture = await loadFixture({ revision: 1, instances: [] }, () => Effect.never)
    const outcome = await fixture.run((commands) => Effect.gen(function* () {
      const load = yield* commands.loadSlot(PRIMARY_SLOT_ID).pipe(Effect.fork)
      yield* Effect.yieldNow()
      yield* fixture.publish(loading(2))
      return yield* Fiber.join(load)
    }))

    expect(outcome).toMatchObject({ _tag: "Right", right: {} })
    expect(fixture.slotsRefreshed).toEqual(["primary"])
  })

  it("cancels prior warm demands when rapidly switching A -> B -> C without failing superseded callers", async () => {
    const { Deferred } = await import("effect")
    const { IcnClient, IcnInstances, IcnCatalog, IcnCatalogInstallations } = await import("@magnitudedev/icn")
    const { ModelInstancesSnapshot } = await import("@magnitudedev/icn-protocol/schemas")
    const { ModelIdSchema } = await import("@magnitudedev/acn-protocol")
    const { ModelCommands, ModelCommandsLive } = await import("./model-commands")
    const { ModelSlotController } = await import("./model-slot-controller")
    const { LocalModelRemovals } = await import("./local-model-removals")
    const decode = Schema.decodeUnknownSync(ModelInstancesSnapshot)
    const instances = await Effect.runPromise(SubscriptionRef.make(decode({ revision: 1, instances: [] })))
    const started: string[] = []
    const interrupted: string[] = []
    const startedSignals = {
      "model-a:gguf:test": await Effect.runPromise(Deferred.make<void>()),
      "model-b:gguf:test": await Effect.runPromise(Deferred.make<void>()),
      "model-c:gguf:test": await Effect.runPromise(Deferred.make<void>()),
    }
    const multiLocalModels = {
      state: Effect.succeed({
        models: [
          { _tag: "Catalog", modelId: "model-a:gguf:test", catalogData: { aliases: [] }, storedComponents: [], servingState: { _tag: "Assessing" } },
          { _tag: "Catalog", modelId: "model-b:gguf:test", catalogData: { aliases: [] }, storedComponents: [], servingState: { _tag: "Assessing" } },
          { _tag: "Catalog", modelId: "model-c:gguf:test", catalogData: { aliases: [] }, storedComponents: [], servingState: { _tag: "Assessing" } },
        ],
        unsupported: [],
        hidden: [],
      }),
    } as never

    const outcome = await Effect.runPromise(Effect.gen(function* () {
      const commands = yield* ModelCommands
      const id = (m: string) => Schema.decodeUnknownSync(ModelIdSchema)(m)
      const loadA = yield* commands.loadModel(id("model-a:gguf:test")).pipe(Effect.fork)
      yield* Deferred.await(startedSignals["model-a:gguf:test"])
      const loadB = yield* commands.loadModel(id("model-b:gguf:test")).pipe(Effect.fork)
      yield* Deferred.await(startedSignals["model-b:gguf:test"])
      const loadC = yield* commands.loadModel(id("model-c:gguf:test")).pipe(Effect.fork)
      yield* Deferred.await(startedSignals["model-c:gguf:test"])
      yield* SubscriptionRef.set(instances, decode({
        revision: 2,
        instances: [{ id: "inst-c", modelId: "model-c:gguf:test", lifecycle: { _tag: "Loading", stage: "preparing", fraction: 0 } }],
      }))
      const [resA, resB, resC] = yield* Effect.all([Fiber.join(loadA), Fiber.join(loadB), Fiber.join(loadC)])
      yield* Effect.yieldNow()
      return { resA, resB, resC, interruptedBeforeScopeClose: [...interrupted] }
    }).pipe(
      Effect.provide(ModelCommandsLive.pipe(Layer.provide(CatalogModelSyncLive))),
      Effect.provideService(CustomModelCommands, customCommands),
      Effect.provideService(LocalModels, multiLocalModels),
      Effect.provideService(IcnInstances, { get: SubscriptionRef.get(instances), changes: instances.changes, refresh: Effect.void } as never),
      Effect.provideService(IcnClient, {
        models: {
          ensureModelInstance: ({ payload }: { payload: { modelId: string } }) =>
            Effect.sync(() => { started.push(payload.modelId) }).pipe(
              Effect.zipRight(Deferred.succeed(startedSignals[payload.modelId as keyof typeof startedSignals], undefined)),
              Effect.zipRight(Effect.never),
              Effect.onInterrupt(() => Effect.sync(() => { interrupted.push(payload.modelId) })),
            ),
        },
      } as never),
      Effect.provideService(ModelSlotController, {} as never),
      Effect.provideService(IcnCatalog, {} as never),
      Effect.provideService(IcnCatalogInstallations, {} as never),
      Effect.provideService(LocalModelRemovals, {} as never),
    ))

    expect(outcome).toEqual({
      resA: {},
      resB: {},
      resC: {},
      interruptedBeforeScopeClose: ["model-a:gguf:test", "model-b:gguf:test"],
    })
    expect(started).toEqual(["model-a:gguf:test", "model-b:gguf:test", "model-c:gguf:test"])
  })

  it("joins a duplicate warm load for the same model instead of interrupting it", async () => {
    const { Deferred } = await import("effect")
    const { ModelIdSchema } = await import("@magnitudedev/acn-protocol")
    const demands: string[] = []
    let interrupted = false
    const demandStarted = await Effect.runPromise(Deferred.make<void>())
    const fixture = await loadFixture({ revision: 1, instances: [] }, (modelId) =>
      Effect.sync(() => { demands.push(modelId) }).pipe(
        Effect.zipRight(Deferred.succeed(demandStarted, undefined)),
        Effect.zipRight(Effect.never),
        Effect.onInterrupt(() => Effect.sync(() => { interrupted = true })),
      ))
    const outcome = await fixture.run((commands) => Effect.gen(function* () {
      const id = Schema.decodeUnknownSync(ModelIdSchema)("model-a:gguf:test")
      const first = yield* commands.loadModel(id).pipe(Effect.fork)
      yield* Deferred.await(demandStarted)
      const second = yield* commands.loadModel(id).pipe(Effect.fork)
      yield* Effect.yieldNow()
      yield* fixture.publish(loading(2))
      const results = yield* Effect.all([Fiber.join(first), Fiber.join(second)])
      yield* Effect.yieldNow()
      expect(interrupted).toBe(false)
      return results
    }))

    expect(outcome).toMatchObject({ _tag: "Right", right: [{}, {}] })
    expect(demands).toEqual(["model-a:gguf:test"])
  })

  it("cancels a pending warm demand on stopActiveModel and stopModel, refreshes instances, and supports load -> unload -> load", async () => {
    const { Deferred } = await import("effect")
    const { IcnClient, IcnInstances, IcnCatalog, IcnCatalogInstallations } = await import("@magnitudedev/icn")
    const { ModelInstancesSnapshot } = await import("@magnitudedev/icn-protocol/schemas")
    const { ModelIdSchema } = await import("@magnitudedev/acn-protocol")
    const { ModelCommands, ModelCommandsLive } = await import("./model-commands")
    const { ModelSlotController } = await import("./model-slot-controller")
    const { LocalModelRemovals } = await import("./local-model-removals")
    const decode = Schema.decodeUnknownSync(ModelInstancesSnapshot)
    const instances = await Effect.runPromise(SubscriptionRef.make(decode({
      revision: 1,
      instances: [{
        id: "inst-a",
        modelId: "model-a:gguf:test",
        lifecycle: { _tag: "Stopping", reason: "replacement", allocation: { _tag: "Planned" } },
      }],
    })))
    const started: string[] = []
    const interrupted: string[] = []
    const stopped: string[] = []
    let refreshes = 0
    let publishOnRefresh: unknown = null
    let nextDemandStarted = await Effect.runPromise(Deferred.make<void>())
    const multiLocalModels = {
      state: Effect.succeed({
        models: [
          { _tag: "Catalog", modelId: "model-a:gguf:test", catalogData: { aliases: [] }, storedComponents: [], servingState: { _tag: "Assessing" } },
          { _tag: "Catalog", modelId: "model-b:gguf:test", catalogData: { aliases: [] }, storedComponents: [], servingState: { _tag: "Assessing" } },
        ],
        unsupported: [],
        hidden: [],
      }),
    } as never

    const outcome = await Effect.runPromise(Effect.gen(function* () {
      const commands = yield* ModelCommands
      const id = (m: string) => Schema.decodeUnknownSync(ModelIdSchema)(m)

      // 1. Model A is Stopping, Model B is requested (pending admission), then stopActiveModel fires.
      const loadB = yield* commands.loadModel(id("model-b:gguf:test")).pipe(Effect.fork)
      yield* Deferred.await(nextDemandStarted)
      yield* commands.stopActiveModel
      const bOutcome = yield* Fiber.join(loadB)

      // 2. Model B is requested again, and ICN admits it just as stopModel(B) runs before SSE catches up:
      //    refresh observes the newly admitted instance and stopModel stops it too.
      nextDemandStarted = yield* Deferred.make<void>()
      yield* SubscriptionRef.set(instances, decode({ revision: 2, instances: [] }))
      const loadB2 = yield* commands.loadModel(id("model-b:gguf:test")).pipe(Effect.fork)
      yield* Deferred.await(nextDemandStarted)
      publishOnRefresh = {
        revision: 3,
        instances: [{ id: "inst-b-race", modelId: "model-b:gguf:test", lifecycle: { _tag: "Loading", stage: "preparing", fraction: 0 } }],
      }
      const stopB2 = yield* commands.stopModel(id("model-b:gguf:test"))
      const b2Outcome = yield* Fiber.join(loadB2)

      // 3. After unload, loading Model A again starts a fresh demand cleanly.
      nextDemandStarted = yield* Deferred.make<void>()
      publishOnRefresh = null
      yield* SubscriptionRef.set(instances, decode({ revision: 4, instances: [] }))
      const loadA = yield* commands.loadModel(id("model-a:gguf:test")).pipe(Effect.fork)
      yield* Deferred.await(nextDemandStarted)
      yield* SubscriptionRef.set(instances, decode({
        revision: 5,
        instances: [{ id: "inst-a-2", modelId: "model-a:gguf:test", lifecycle: { _tag: "Loading", stage: "preparing", fraction: 0 } }],
      }))
      const aOutcome = yield* Fiber.join(loadA)
      yield* Effect.yieldNow()
      return { bOutcome, stopB2, b2Outcome, aOutcome, interruptedBeforeScopeClose: [...interrupted] }
    }).pipe(
      Effect.provide(ModelCommandsLive.pipe(Layer.provide(CatalogModelSyncLive))),
      Effect.provideService(CustomModelCommands, customCommands),
      Effect.provideService(LocalModels, multiLocalModels),
      Effect.provideService(IcnInstances, {
        get: SubscriptionRef.get(instances),
        changes: instances.changes,
        refresh: Effect.suspend(() => {
          refreshes += 1
          return publishOnRefresh !== null
            ? SubscriptionRef.set(instances, decode(publishOnRefresh))
            : Effect.void
        }),
      } as never),
      Effect.provideService(IcnClient, {
        models: {
          ensureModelInstance: ({ payload }: { payload: { modelId: string } }) =>
            Effect.sync(() => { started.push(payload.modelId) }).pipe(
              Effect.zipRight(Deferred.succeed(nextDemandStarted, undefined)),
              Effect.zipRight(Effect.never),
              Effect.onInterrupt(() => Effect.sync(() => { interrupted.push(payload.modelId) })),
            ),
          stopModelInstance: ({ path }: { path: { instance_id: string } }) =>
            Effect.sync(() => { stopped.push(path.instance_id); return {} }),
        },
      } as never),
      Effect.provideService(ModelSlotController, {} as never),
      Effect.provideService(IcnCatalog, {} as never),
      Effect.provideService(IcnCatalogInstallations, {} as never),
      Effect.provideService(LocalModelRemovals, {} as never),
    ))

    expect(outcome).toEqual({
      bOutcome: {},
      stopB2: { stopped: true },
      b2Outcome: {},
      aOutcome: {},
      interruptedBeforeScopeClose: ["model-b:gguf:test", "model-b:gguf:test"],
    })
    expect(started).toEqual(["model-b:gguf:test", "model-b:gguf:test", "model-a:gguf:test"])
    expect(stopped).toEqual(["inst-a", "inst-b-race"])
    expect(refreshes).toBe(2)
  })
})

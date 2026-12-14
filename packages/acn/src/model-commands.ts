import { Cause, Context, Deferred, Effect, Exit, Fiber, Layer, Option, Ref, Schema, Stream } from "effect"
import {
  ModelIdSchema,
  ModelSlotMutationRejected,
  ModelVersionNotRunnable,
  PRIMARY_SLOT_ID,
  LocalModelMutationFailed,
  canonicalLocalModelId,
  projectInferenceLoadPlan,
  type ContextChoice,
  type LocalInferenceError,
  type LocalModelPart,
  type LocalModelSyncOutcome,
  type ModelId,
  type ModelLoadPlan,
  type SlotId,
} from "@magnitudedev/acn-protocol"
import { IcnClient, IcnInstances } from "@magnitudedev/icn"
import { LocalModels } from "./local-models"
import { ModelSlotController } from "./model-slot-controller"
import { icnCommandFailure, type IcnCommandError } from "./icn-command-failure"
import { CustomModelCommands } from "./custom-model-commands"

/** Unified model lifecycle commands across all local and Explore models. */
export interface ModelCommandsApi {
  readonly sync: (
    modelId: ModelId,
    context?: Option.Option<ContextChoice>,
  ) => Effect.Effect<{ readonly outcome: LocalModelSyncOutcome }, LocalInferenceError | ModelVersionNotRunnable>
  readonly downloadPart: (modelId: ModelId, part: LocalModelPart) =>
    Effect.Effect<{ readonly started: boolean }, LocalInferenceError>
  readonly cancelSync: (modelId: ModelId) => Effect.Effect<{}, LocalInferenceError>
  readonly acknowledgeSyncFailure: (modelId: ModelId) => Effect.Effect<{}, LocalInferenceError>
  readonly remove: (modelId: ModelId) => Effect.Effect<{}, LocalInferenceError>
  readonly loadSlot: (slotId: SlotId) => Effect.Effect<{}, LocalInferenceError>
  readonly previewSlotLoad: (slotId: SlotId) => Effect.Effect<ModelLoadPlan, LocalInferenceError>
  readonly stopSlot: (slotId: SlotId) => Effect.Effect<{}, LocalInferenceError>
  readonly loadModel: (modelId: ModelId) => Effect.Effect<{}, LocalInferenceError | ModelVersionNotRunnable>
  readonly stopModel: (modelId: ModelId) => Effect.Effect<{ readonly stopped: boolean }, LocalInferenceError>
  readonly stopActiveModel: Effect.Effect<{}, LocalInferenceError>
}
export class ModelCommands extends Context.Tag("ModelCommands")<ModelCommands, ModelCommandsApi>() {}

export const modelCommandFailure = (operation: string, cause: IcnCommandError) =>
  icnCommandFailure(operation, cause)

export const ModelCommandsLive: Layer.Layer<
  ModelCommands,
  never,
  IcnClient | IcnInstances | ModelSlotController | CustomModelCommands | LocalModels
> = Layer.scoped(ModelCommands, Effect.gen(function* () {
  const custom = yield* CustomModelCommands
  const localModels = yield* LocalModels
  const scope = yield* Effect.scope
  const client = yield* IcnClient
  const instances = yield* IcnInstances
  const slots = yield* ModelSlotController

  const canonical = (modelId: ModelId) => localModels.state.pipe(
    Effect.map(({ models, hidden }) => canonicalLocalModelId([...models, ...hidden], modelId)),
  )

  const onThisComputer = (modelId: ModelId) => localModels.state.pipe(Effect.flatMap(({ models, hidden }) =>
    [...models, ...hidden].some((model) => model.modelId === modelId)
      ? Effect.succeed(modelId)
      : Effect.fail(new LocalModelMutationFailed({
          code: "model_not_found",
          message: `${modelId} is not a model on this computer.`,
          retryable: false,
        }))))

  const runnable = (modelId: ModelId) => localModels.state.pipe(Effect.flatMap(({ models, unsupported }) => {
    const served = models.find((model) => model.modelId === modelId)?.servingState
    const reasons = served?._tag === "Assessed" && served.assessment._tag === "Unsupported"
      ? served.assessment.reasons
      : unsupported.find((model) => Option.getOrUndefined(model.modelId) === modelId)?.reasons
    return reasons === undefined
      ? Effect.succeed(modelId)
      : Effect.fail(new ModelVersionNotRunnable({
          reference: modelId,
          version: modelId,
          verdict: { _tag: "Unsupported", reasons },
        }))
  }))

  const selectedLocalModel = (slotId: SlotId) => slots.state.pipe(
    Effect.map((state) => state.slots[slotId === PRIMARY_SLOT_ID ? "primary" : "secondary"]),
    Effect.filterOrFail((slot) => slot._tag === "ConfiguredLocal", () => new ModelSlotMutationRejected({
      slotId, message: "The slot does not contain a configured local model",
    })),
    Effect.flatMap((slot) => Schema.decodeUnknown(ModelIdSchema)(slot.selection.providerModelId).pipe(
      Effect.mapError(() => new ModelSlotMutationRejected({
        slotId,
        message: "The slot does not contain a canonical local model identity",
      })),
    )),
  )
  interface ActiveWarmDemand {
    readonly id: number
    readonly modelId: ModelId
    readonly fiber: Fiber.RuntimeFiber<unknown, IcnCommandError>
    readonly superseded: Deferred.Deferred<void>
  }
  let nextWarmDemandId = 0
  const activeWarmDemand = yield* Ref.make<Option.Option<ActiveWarmDemand>>(Option.none())
  const warmDemandGate = yield* Effect.makeSemaphore(1)
  const clearWarmDemand = (id: number) => Ref.update(
    activeWarmDemand,
    Option.filter((current) => current.id !== id),
  )
  const cancelActiveWarmDemand = (matching?: (modelId: ModelId) => boolean) =>
    warmDemandGate.withPermits(1)(Effect.gen(function* () {
      const current = yield* Ref.get(activeWarmDemand)
      if (Option.isNone(current)) return false
      if (matching !== undefined && !matching(current.value.modelId)) return false
      yield* Ref.set(activeWarmDemand, Option.none())
      yield* Deferred.succeed(current.value.superseded, undefined)
      yield* Fiber.interrupt(current.value.fiber)
      return true
    }))
  const demandOutcome = (
    fiber: Fiber.RuntimeFiber<unknown, IcnCommandError>,
    superseded: Deferred.Deferred<void>,
  ) => Fiber.await(fiber).pipe(
    Effect.flatMap(Exit.match({
      onSuccess: () => Effect.void,
      onFailure: (cause) => Effect.if(Deferred.isDone(superseded), {
        onTrue: () => Effect.void,
        onFalse: () => Cause.isInterruptedOnly(cause)
          ? Deferred.await(superseded)
          : Effect.failCause(cause),
      }),
    })),
  )
  const admitted = (modelId: ModelId) => instances.changes.pipe(
    Stream.filter(({ instances: current }) => current.some((instance) => instance.modelId === modelId
      && (instance.lifecycle._tag === "Loading" || instance.lifecycle._tag === "Ready"))),
    Stream.runHead,
  )
  /**
   * ICN's warm demand answers only once the Instance is Ready, which can take many minutes. ACN
   * issues that demand in its own lifetime rather than the caller's and acknowledges the load once
   * ICN admits it, or with the demand's own earlier outcome, so no caller holds a request open for
   * the duration of a load. A newer warm load cancels any in-flight warm demand for another model
   * so rapid switching never queues obsolete loads behind each other.
   */
  const requestLoad = (modelId: ModelId) => Effect.gen(function* () {
    const demand = yield* warmDemandGate.withPermits(1)(Effect.gen(function* () {
      const current = yield* Ref.get(activeWarmDemand)
      if (Option.isSome(current)) {
        if (current.value.modelId === modelId) return current.value
        yield* Ref.set(activeWarmDemand, Option.none())
        yield* Deferred.succeed(current.value.superseded, undefined)
        yield* Fiber.interrupt(current.value.fiber)
      }
      const id = ++nextWarmDemandId
      const superseded = yield* Deferred.make<void>()
      const fiber = yield* client.models.ensureModelInstance({ payload: { modelId } }).pipe(
        Effect.ensuring(clearWarmDemand(id)),
        Effect.forkIn(scope),
      )
      const next: ActiveWarmDemand = { id, modelId, fiber, superseded }
      yield* Ref.set(activeWarmDemand, Option.some(next))
      return next
    }))
    yield* Effect.raceFirst(demandOutcome(demand.fiber, demand.superseded), admitted(modelId))
    return {}
  })

  const stopModel = (modelId: ModelId) => Effect.gen(function* () {
    const cancelledDemand = yield* cancelActiveWarmDemand((current) => current === modelId)
    if (cancelledDemand) yield* (instances.refresh ?? Effect.void).pipe(Effect.ignore)
    const instance = (yield* instances.get).instances.findLast((candidate) => candidate.modelId === modelId
      && (candidate.lifecycle._tag === "Loading" || candidate.lifecycle._tag === "Ready" || candidate.lifecycle._tag === "Stopping"))
    if (instance !== undefined) yield* client.models.stopModelInstance({ path: { instance_id: instance.id } })
    return { stopped: instance !== undefined || cancelledDemand }
  }).pipe(Effect.mapError((cause) => modelCommandFailure("stop", cause)))

  return ModelCommands.of({
    sync: (modelId, context) => canonical(modelId).pipe(Effect.flatMap((id) => custom.sync(id, context))),
    downloadPart: (modelId, part) => canonical(modelId).pipe(Effect.flatMap((id) => custom.downloadPart(id, part))),
    cancelSync: (modelId) => canonical(modelId).pipe(Effect.flatMap(custom.cancelSync)),
    acknowledgeSyncFailure: (modelId) => canonical(modelId).pipe(Effect.flatMap(custom.acknowledgeSyncFailure)),
    remove: (modelId) => canonical(modelId).pipe(
      Effect.flatMap((id) => stopModel(id).pipe(Effect.zipRight(custom.remove(id)))),
    ),
    loadSlot: (slotId) => selectedLocalModel(slotId).pipe(
      Effect.flatMap(requestLoad),
      Effect.tap(() => slots.refresh),
      Effect.mapError((cause) => cause instanceof ModelSlotMutationRejected ? cause : modelCommandFailure("load", cause))),
    previewSlotLoad: (slotId) => selectedLocalModel(slotId).pipe(
      Effect.flatMap((modelId) => client.models.previewModelLoad({ path: { model_id: modelId } })),
      Effect.map(projectInferenceLoadPlan),
      Effect.mapError((cause) => cause instanceof ModelSlotMutationRejected ? cause : modelCommandFailure("preview", cause))),
    stopSlot: (slotId) => selectedLocalModel(slotId).pipe(Effect.flatMap(stopModel), Effect.as({})),
    loadModel: (modelId) => canonical(modelId).pipe(
      Effect.flatMap(runnable),
      Effect.flatMap((id) => requestLoad(id).pipe(Effect.mapError((cause) => modelCommandFailure("load", cause)))),
    ),
    stopModel: (modelId) => canonical(modelId).pipe(Effect.flatMap(onThisComputer), Effect.flatMap(stopModel)),
    stopActiveModel: Effect.gen(function* () {
      const cancelledDemand = yield* cancelActiveWarmDemand()
      if (cancelledDemand) yield* (instances.refresh ?? Effect.void).pipe(Effect.ignore)
      const { instances: current } = yield* instances.get
      const active = current.findLast((instance) =>
        instance.lifecycle._tag === "Loading" || instance.lifecycle._tag === "Ready" || instance.lifecycle._tag === "Stopping")
      if (active !== undefined) yield* client.models.stopModelInstance({ path: { instance_id: active.id } })
      return {}
    }).pipe(Effect.mapError((cause) => modelCommandFailure("stop", cause))),
  })
}))

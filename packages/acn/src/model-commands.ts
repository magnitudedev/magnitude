import { Context, Effect, Fiber, Layer, Option, Schema, Stream } from "effect"
import {
  ModelIdSchema,
  ModelSlotMutationRejected,
  ModelVersionNotRunnable,
  PRIMARY_SLOT_ID,
  LocalModelMutationFailed,
  canonicalLocalModelId,
  projectInferenceLoadPlan,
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
  readonly sync: (modelId: ModelId) => Effect.Effect<{ readonly outcome: LocalModelSyncOutcome }, LocalInferenceError | ModelVersionNotRunnable>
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

  const admitted = (modelId: ModelId) => instances.changes.pipe(
    Stream.filter(({ instances: current }) => current.some((instance) => instance.modelId === modelId
      && (instance.lifecycle._tag === "Loading" || instance.lifecycle._tag === "Ready"))),
    Stream.runHead,
  )

  const requestLoad = (modelId: ModelId) => Effect.gen(function* () {
    const demand = yield* client.models.ensureModelInstance({ payload: { modelId } }).pipe(Effect.forkIn(scope))
    yield* Effect.raceFirst(Fiber.join(demand), admitted(modelId))
    return {}
  })

  const stopModel = (modelId: ModelId) => Effect.gen(function* () {
    const instance = (yield* instances.get).instances.findLast((candidate) => candidate.modelId === modelId
      && (candidate.lifecycle._tag === "Loading" || candidate.lifecycle._tag === "Ready" || candidate.lifecycle._tag === "Stopping"))
    if (instance !== undefined) yield* client.models.stopModelInstance({ path: { instance_id: instance.id } })
    return { stopped: instance !== undefined }
  }).pipe(Effect.mapError((cause) => modelCommandFailure("stop", cause)))

  return ModelCommands.of({
    sync: (modelId) => canonical(modelId).pipe(Effect.flatMap(custom.sync)),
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
    stopActiveModel: instances.get.pipe(Effect.flatMap(({ instances: current }) => {
      const active = current.findLast((instance) =>
        instance.lifecycle._tag === "Loading" || instance.lifecycle._tag === "Ready" || instance.lifecycle._tag === "Stopping")
      return active === undefined ? Effect.succeed({}) : client.models.stopModelInstance({ path: { instance_id: active.id } }).pipe(Effect.as({}))
    }), Effect.mapError((cause) => modelCommandFailure("stop", cause))),
  })
}))

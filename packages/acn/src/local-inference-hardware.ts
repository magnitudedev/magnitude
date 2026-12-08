import { Context, Effect, Layer, Option, Schema, Scope, Stream } from "effect"
import {
  Models,
  inferenceAcceleratorDisplayName,
  LocalInferenceHardwareSchema,
  projectInferenceHardware,
  type LocalInferenceHardware as LocalInferenceHardwareState,
} from "@magnitudedev/acn-protocol"
import { IcnHardware, IcnInstances } from "@magnitudedev/icn"
import { AcnChanges } from "./changes"

export const acceleratorDisplayName = inferenceAcceleratorDisplayName
export const projectLocalInferenceHardware = projectInferenceHardware

const sameHardware = Schema.equivalence(LocalInferenceHardwareSchema)
const withoutFreeMemory = (state: LocalInferenceHardwareState): LocalInferenceHardwareState =>
  ({ ...state, memoryDomains: state.memoryDomains.map((domain) => ({ ...domain, availableBytes: Option.none() })) })

/**
 * Whether a client would see a different environment: free memory moves with every snapshot and no client follows it
 * live (a status read asks for it), so a change in it alone is no change to tell clients about.
 */
export const sameEnvironmentForClients = (previous: LocalInferenceHardwareState, next: LocalInferenceHardwareState): boolean =>
  sameHardware(withoutFreeMemory(previous), withoutFreeMemory(next))

export interface LocalInferenceHardwareApi {
  readonly state: Effect.Effect<LocalInferenceHardwareState>
  readonly changes: Stream.Stream<LocalInferenceHardwareState>
  readonly refresh: Effect.Effect<void>
}

export class LocalInferenceHardware extends Context.Tag("LocalInferenceHardware")<
  LocalInferenceHardware,
  LocalInferenceHardwareApi
>() {}

export const LocalInferenceHardwareLive: Layer.Layer<
  LocalInferenceHardware,
  never,
  IcnHardware | IcnInstances | AcnChanges
> = Layer.scoped(LocalInferenceHardware, Effect.gen(function* () {
  const hardware = yield* IcnHardware
  const instances = yield* IcnInstances
  const changes = yield* AcnChanges
  const scope = yield* Scope.Scope
  // The active device is a resident model's, so the projection reads instances with the hardware.
  const state = Effect.all([hardware.get, instances.get]).pipe(
    Effect.flatMap(([{ state }, current]) => projectLocalInferenceHardware(state, current)),
    Effect.orDie,
  )
  const projectedChanges = Stream.zipLatest(hardware.changes, instances.changes).pipe(
    Stream.mapEffect(([{ state }, current]) => projectLocalInferenceHardware(state, current).pipe(
      Effect.tapError((error) => Effect.logWarning("Unable to project local inference hardware").pipe(
        Effect.annotateLogs({ cause: error.message }),
      )),
      Effect.option,
    )),
    Stream.filterMap((state) => state),
  )
  yield* Effect.forkIn(projectedChanges.pipe(
    Stream.changesWith(sameEnvironmentForClients),
    Stream.runForEach(() => changes.publish({ operation: Models.getLocalEnvironment._tag })),
  ), scope)
  // Instance changes can immediately alter available memory. The hardware
  // projection owns invalidating and rebuilding its availability snapshot;
  // model-instance lifecycle consumers do not need to coordinate that concern.
  yield* Effect.forkIn(instances.changes.pipe(
    Stream.drop(1),
    Stream.runForEach(() => hardware.refresh.pipe(Effect.ignore)),
  ), scope)
  return LocalInferenceHardware.of({
    state,
    changes: projectedChanges,
    refresh: Effect.all([hardware.refresh, instances.refresh], { discard: true }).pipe(
      Effect.catchAll((error) => Effect.logWarning("Unable to refresh local inference hardware").pipe(
        Effect.annotateLogs({ cause: error instanceof Error ? error.message : String(error) }),
      )),
    ),
  })
}))

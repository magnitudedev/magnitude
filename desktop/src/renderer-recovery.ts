import { Effect, Ref, Schema } from "effect"
import { FSM } from "@magnitudedev/utils"

export type OpenRecoveryAction = "None" | "Reload" | "RecreateWindow"

class Operational extends Schema.TaggedClass<Operational>()("Operational", {
  retries: Schema.Number.pipe(Schema.int(), Schema.between(0, 3)),
}) {}
class Unresponsive extends Schema.TaggedClass<Unresponsive>()("Unresponsive", {}) {}
class Suspended extends Schema.TaggedClass<Suspended>()("Suspended", {}) {}
class GpuLost extends Schema.TaggedClass<GpuLost>()("GpuLost", {}) {}

type RecoveryState = Operational | Unresponsive | Suspended | GpuLost

const machine = FSM.defineFSM({ Operational, Unresponsive, Suspended, GpuLost }, {
  Operational: ["Unresponsive", "Suspended", "GpuLost"],
  Unresponsive: ["Operational", "Suspended", "GpuLost"],
  Suspended: ["Operational", "GpuLost"],
  GpuLost: ["Operational"],
} as const)

/**
 * Automatic window recovery is bounded; an explicit Open renews an exhausted budget,
 * or recreates a BrowserWindow whose renderer is hung or whose GPU swapchain was lost.
 */
export const makeRendererRecovery = Effect.gen(function* () {
  const state = yield* Ref.make<RecoveryState>(new Operational({ retries: 0 }))
  return {
    isOperational: Ref.get(state).pipe(Effect.map(current => current._tag === "Operational")),
    crashed: Ref.modify(state, (current): readonly [boolean, RecoveryState] => {
      switch (current._tag) {
        case "Suspended":
        case "GpuLost":
          return [false, current]
        case "Unresponsive":
          return [true, machine.transition(current, "Operational", { retries: 1 })]
        case "Operational":
          return current.retries === 3
            ? [false, machine.transition(current, "Suspended", {})]
            : [true, machine.hold(current, { retries: current.retries + 1 })]
      }
    }),
    loadFailed: Ref.update(state, (current): RecoveryState => {
      switch (current._tag) {
        case "Suspended":
        case "GpuLost":
          return current
        case "Unresponsive":
        case "Operational":
          return machine.transition(current, "Suspended", {})
      }
    }),
    unresponsive: Ref.update(state, (current): RecoveryState =>
      current._tag === "Operational" ? machine.transition(current, "Unresponsive", {}) : current),
    responsive: Ref.update(state, (current): RecoveryState =>
      current._tag === "Unresponsive" ? machine.transition(current, "Operational", { retries: 0 }) : current),
    gpuGone: Ref.update(state, (current): RecoveryState =>
      current._tag === "GpuLost" ? current : machine.transition(current, "GpuLost", {})),
    open: Ref.modify(state, (current): readonly [OpenRecoveryAction, RecoveryState] => {
      switch (current._tag) {
        case "Operational":
          return ["None", current]
        case "Suspended":
          return ["Reload", machine.transition(current, "Operational", { retries: 0 })]
        case "Unresponsive":
        case "GpuLost":
          return ["RecreateWindow", machine.transition(current, "Operational", { retries: 0 })]
      }
    }),
  }
})

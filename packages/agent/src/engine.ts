import { Effect, Option } from "effect"
import { Ambient, EventEngine, type EventSettlementError, isEventSettlementError } from "@magnitudedev/event-engine"
import type { AgentEvent } from "@magnitudedev/acn-protocol/schemas/agent-event"
import type { LivePhase, ResponseTimings, ResponseUsage } from "@magnitudedev/acn-protocol/schemas/model-call"
import type { StepId, ToolCallId, TurnId } from "@magnitudedev/acn-protocol/schemas/identifier"
import type { SessionStoreError } from "@magnitudedev/storage"

/** The agent engine family: one session's events, stored in the session's file. */
export const AgentEngine = EventEngine.define<AgentEvent, "_tag", SessionStoreError>({ discriminator: "_tag" })

/** What the running work shows that is live state only: never stored or replayed. */
export type Activity =
  | { readonly _tag: "phase"; readonly stepId: StepId; readonly phase: LivePhase }
  | { readonly _tag: "output"; readonly stepId: StepId; readonly part: "text" | "reasoning"; readonly delta: string; readonly at: number }
  | { readonly _tag: "tool_input"; readonly stepId: StepId; readonly name: string; readonly delta: string }
  | { readonly _tag: "tool_output"; readonly callId: ToolCallId; readonly tail: string }
  | { readonly _tag: "report"; readonly stepId: StepId; readonly usage: ResponseUsage; readonly timings: ResponseTimings }
  | { readonly _tag: "retry"; readonly at: number }
  | { readonly _tag: "compacting"; readonly active: boolean; readonly phase: Option.Option<LivePhase> }

/** The latest activity of the session's running work; none until it shows any. */
export const ActivityAmbient = Ambient.define<Option.Option<Activity>>({
  name: "Activity",
  initial: Option.none(),
})

/** A request for the turn's next step, after `delayMs` (a retry's backoff). */
export const StepRequested = AgentEngine.Signal.define<{ readonly turnId: TurnId; readonly delayMs: number }>({ name: "StepRequested" })

/** The turn went idle: its last step ended without continuing, or it was stopped. */
export const TurnIdle = AgentEngine.Signal.define<{ readonly turnId: TurnId }>({ name: "TurnIdle" })

/** A turn ended by itself (normal completion, failure, or tool-call cap) while messages were pending, so a new turn delivers them. */
export const DeliveryNeeded = AgentEngine.Signal.define<{ readonly reason: "pending_messages" }>({ name: "DeliveryNeeded" })

/** A recorded tool call's input is complete, so it can run. */
export const ToolCallReady = AgentEngine.Signal.define<{ readonly stepId: StepId; readonly callId: ToolCallId }>({ name: "ToolCallReady" })

/**
 * Settles an effect over the agent engine's state. Every projection read names a projection of the
 * agent engine, so a settlement error is a defect.
 */
export const settled = <A, E, R>(effect: Effect.Effect<A, E, R>) =>
  Effect.catchIf(effect, (error): error is Extract<E, EventSettlementError> => isEventSettlementError(error), Effect.die)

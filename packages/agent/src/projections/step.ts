import { Option, Schema } from "effect"
import { Projection } from "@magnitudedev/event-engine"
import { StepId, ToolCallId } from "@magnitudedev/acn-protocol/schemas/identifier"
import { AgentEngine, ToolCallReady } from "../engine"

export const StepCall = Schema.Struct({
  callId: ToolCallId,
  name: Schema.String,
  input: Schema.String,
  started: Schema.Boolean,
  ended: Schema.Boolean,
})
export type StepCall = typeof StepCall.Type

const RunningStep = Schema.Struct({
  stepId: StepId,
  calls: Schema.Array(StepCall),
})
export type RunningStep = typeof RunningStep.Type

export const StepState = Schema.Struct({ step: Schema.Option(RunningStep) })
export type StepState = typeof StepState.Type

const withStep = (state: StepState, stepId: StepId, change: (step: RunningStep) => RunningStep) =>
  Option.match(Option.filter(state.step, (step) => step.stepId === stepId), {
    onNone: () => Projection.keep,
    onSome: (step) => Projection.set<StepState>({ step: Option.some(change(step)) }),
  })

const withCall = (state: StepState, callId: ToolCallId, change: (call: StepCall) => StepCall) =>
  Option.match(Option.filter(state.step, (step) => step.calls.some((call) => call.callId === callId)), {
    onNone: () => Projection.keep,
    onSome: (step) => Projection.set<StepState>({ step: Option.some({ ...step, calls: step.calls.map((call) => call.callId === callId ? change(call) : call) }) }),
  })

/**
 * Pure durable projection of the currently open step and its tool calls (zero ambients).
 * Emits `ToolCallReady` as each `step_tool_call` is recorded.
 */
export const Step = AgentEngine.Projection.singleton({
  name: "Step",
  state: StepState,
  initial: { step: Option.none() } as StepState,
  emits: [ToolCallReady],
  handlers: (on) => [
    on.event("step_started", ({ event }) => Projection.set<StepState>({ step: Option.some({ stepId: event.stepId, calls: [] }) })),
    on.event("step_tool_call", ({ event, state, emit }) => {
      emit(ToolCallReady, { stepId: event.stepId, callId: event.callId })
      return withStep(state, event.stepId, (step) => ({
        ...step,
        calls: [...step.calls, { callId: event.callId, name: event.name, input: event.input, started: false, ended: false }],
      }))
    }),
    on.event("tool_call_started", ({ event, state }) => withCall(state, event.callId, (call) => ({ ...call, started: true }))),
    on.event("tool_call_ended", ({ event, state }) => withCall(state, event.callId, (call) => ({ ...call, ended: true }))),
    on.event("step_ended", () => Projection.set<StepState>({ step: Option.none() })),
  ],
})

/** The running step's calls that have no end yet, in the order they were recorded. */
export const unendedCalls = (state: StepState): ReadonlyArray<StepCall> =>
  Option.match(state.step, { onNone: () => [], onSome: (step) => step.calls.filter((call) => !call.ended) })

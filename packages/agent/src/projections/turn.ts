import { Array as Arr, Effect, Option, Schema } from "effect"
import { Projection, type ProjectionReader, type SignalEmitter } from "@magnitudedev/event-engine"
import { TurnSettings } from "@magnitudedev/acn-protocol/schemas/agent-event"
import { MessageId, StepId, TurnId } from "@magnitudedev/acn-protocol/schemas/identifier"
import { ResponseReasoningEffort } from "@magnitudedev/acn-protocol/schemas/model-call"
import { MAX_TOOL_CALLS_PER_TURN } from "@magnitudedev/acn-protocol/schemas/transcript"
import { AgentEngine, DeliveryNeeded, StepRequested, TurnIdle } from "../engine"
import { exceedsContext, MAX_CONSECUTIVE_FAILURES, retryable, retryDelayMs } from "../policy"
import { Window } from "./window"

const Running = Schema.TaggedStruct("running", {
  turnId: TurnId,
  reasoningEffort: Schema.Option(ResponseReasoningEffort),
  settings: TurnSettings,
  step: Schema.Option(StepId),
  stepCalls: Schema.Number,
  toolCalls: Schema.Number,
  failures: Schema.Number,
  steered: Schema.Boolean,
  awaitingCompaction: Schema.Boolean,
})
type Running = typeof Running.Type

export const TurnState = Schema.Struct({
  turn: Schema.Union(Schema.TaggedStruct("idle", {}), Running),
  pending: Schema.Array(MessageId),
})
export type TurnState = typeof TurnState.Type

const idle = { _tag: "idle" } as const

/** The running turn, if one runs. */
export const runningTurn = (state: TurnState): Option.Option<Running> =>
  state.turn._tag === "running" ? Option.some(state.turn) : Option.none()

/**
 * Whether a turn runs, its pending messages, and the continuation rule: after a step, take another
 * if it ended with tool calls, messages are pending, it failed retryably under the limit, or Send now
 * interrupted it; never after Stop; always under the turn's tool-call cap. While the Window has a
 * summary due, the next step waits for the compaction to end.
 */
export const Turn = AgentEngine.Projection.singleton({
  name: "Turn",
  state: TurnState,
  initial: { turn: idle, pending: [] } as TurnState,
  emits: [StepRequested, TurnIdle, DeliveryNeeded],
  reads: [Window],
  handlers: (on) => {
    type Emit = SignalEmitter<[typeof StepRequested, typeof TurnIdle, typeof DeliveryNeeded]>
    const requested = (state: TurnState, turn: Running, delayMs: number, emit: Emit, read: ProjectionReader) =>
      Effect.map(read.get(Window), (window) => {
        const awaitingCompaction = window.compaction !== "none"
        if (!awaitingCompaction) emit(StepRequested, { turnId: turn.turnId, delayMs })
        return Projection.set<TurnState>({ ...state, turn: { ...turn, awaitingCompaction } })
      })
    const stopped = (state: TurnState, turnId: TurnId, emit: Emit) => {
      emit(TurnIdle, { turnId })
      return Projection.set<TurnState>({ ...state, turn: idle })
    }
    const endedItself = (state: TurnState, turn: Running, emit: Emit) => {
      if (state.pending.length > 0) emit(DeliveryNeeded, { reasoningEffort: turn.reasoningEffort, settings: turn.settings })
      return stopped(state, turn.turnId, emit)
    }
    return [
      on.event("message_sent", ({ event, state }) => Projection.set<TurnState>({ ...state, pending: Arr.append(state.pending, event.messageId) })),
      on.event("messages_withdrawn", ({ event, state }) =>
        Projection.set<TurnState>({ ...state, pending: state.pending.filter((id) => !event.messageIds.includes(id)) })),
      on.event("turn_started", ({ event, state, emit, read }) => requested(state, {
        _tag: "running",
        turnId: event.turnId,
        reasoningEffort: event.reasoningEffort,
        settings: event.settings,
        step: Option.none(),
        stepCalls: 0,
        toolCalls: 0,
        failures: 0,
        steered: false,
        awaitingCompaction: false,
      }, 0, emit, read)),
      on.event("steered", ({ state }) => Option.match(runningTurn(state), {
        onNone: () => Projection.keep,
        onSome: (turn) => Projection.set<TurnState>({ ...state, turn: { ...turn, steered: true } }),
      })),
      on.event("step_started", ({ event, state }) => Option.match(runningTurn(state), {
        onNone: () => Projection.keep,
        onSome: (turn) => Projection.set<TurnState>({
          turn: { ...turn, step: Option.some(event.stepId), stepCalls: 0, steered: false },
          pending: [],
        }),
      })),
      on.event("step_tool_call", ({ state }) => Option.match(runningTurn(state), {
        onNone: () => Projection.keep,
        onSome: (turn) => Projection.set<TurnState>({ ...state, turn: { ...turn, stepCalls: turn.stepCalls + 1, toolCalls: turn.toolCalls + 1 } }),
      })),
      on.event("step_ended", ({ event, state, emit, read }) => Option.match(runningTurn(state), {
        onNone: () => Projection.keep,
        onSome: (turn) => {
          const ended: Running = { ...turn, step: Option.none() }
          const next = (delayMs: number, failures: number) => requested(state, { ...ended, failures }, delayMs, emit, read)
          switch (event.outcome._tag) {
            case "interrupted":
              return event.outcome.by === "steer" ? next(0, 0) : Projection.set<TurnState>({ ...state, turn: ended })
            case "failed": {
              const failure = event.outcome.failure
              const failures = turn.failures + 1
              // A conversation too long for the model is retried only once Window has a summary due to shorten it.
              return Effect.flatMap(read.get(Window), (window) =>
                retryable(failure) && failures < MAX_CONSECUTIVE_FAILURES && !(exceedsContext(failure) && window.compaction === "none")
                  ? next(retryDelayMs(failures), failures)
                  : Effect.succeed(endedItself(state, turn, emit)))
            }
            case "finished":
              if (turn.toolCalls >= MAX_TOOL_CALLS_PER_TURN) return endedItself(state, turn, emit)
              return turn.stepCalls > 0 || state.pending.length > 0 ? next(0, 0) : stopped(state, turn.turnId, emit)
          }
        },
      })),
      on.event("compaction_ended", ({ state, emit }) => Option.match(Option.filter(runningTurn(state), (turn) => turn.awaitingCompaction), {
        onNone: () => Projection.keep,
        onSome: (turn) => {
          emit(StepRequested, { turnId: turn.turnId, delayMs: 0 })
          return Projection.set<TurnState>({ ...state, turn: { ...turn, awaitingCompaction: false } })
        },
      })),
      on.event("turn_stopped", ({ event, state, emit }) => stopped(state, event.turnId, emit)),
    ]
  },
})

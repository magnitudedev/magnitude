import { Array as Arr, Option, Schema } from "effect"
import { Projection, type SignalEmitter } from "@magnitudedev/event-engine"
import { MessageId, StepId, TurnId } from "@magnitudedev/acn-protocol/schemas/identifier"
import { DEFAULT_MAX_TOOL_CALLS_PER_TURN, MaxToolCallsPerTurn } from "@magnitudedev/acn-protocol/schemas/transcript"
import { AgentEngine, DeliveryNeeded, StepRequested, TurnIdle } from "../engine"
import { exceedsContext, MAX_CONSECUTIVE_FAILURES, retryable, retryDelayMs } from "../policy"

const Running = Schema.TaggedStruct("running", {
  turnId: TurnId,
  step: Schema.Option(StepId),
  stepCalls: Schema.Number,
  toolCalls: Schema.Number,
  toolCallLimit: MaxToolCallsPerTurn,
  failures: Schema.Number,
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

/** Returns the configured tool-call cap if this running turn has reached it, or `None` otherwise. */
export const toolCallLimitHit = (turn: Running): Option.Option<number> =>
  turn.toolCallLimit !== null && turn.toolCalls >= turn.toolCallLimit
    ? Option.some(turn.toolCallLimit)
    : Option.none()

/**
 * Pure durable turn lifecycle projection (zero ambients, zero I/O).
 * - Transitions to `running` on `turn_started` and schedules `StepRequested`.
 * - Schedules continuation steps after `step_ended` (`completed` with tool calls/pending, `steered`,
 *   or retryable `failed` under the retry limit).
 * - Transitions to `idle` strictly on `turn_ended` (emitted by `TurnWorker` on completion/failure,
 *   `commands.stop` on user interrupt, or `recover` on shutdown).
 * - On `turn_ended` (`completed` / `failed`), if messages are still pending, emits `DeliveryNeeded`.
 * - On `turn_ended` (`interrupted { by: "user" }`), clears `pending` (withdrawn by user stop).
 * - On `turn_ended` (`interrupted { by: "shutdown" }`), preserves `pending` and does not auto-resume.
 */
export const Turn = AgentEngine.Projection.singleton({
  name: "Turn",
  state: TurnState,
  initial: { turn: idle, pending: [] } as TurnState,
  emits: [StepRequested, TurnIdle, DeliveryNeeded],
  handlers: (on) => {
    type Emit = SignalEmitter<[typeof StepRequested, typeof TurnIdle, typeof DeliveryNeeded]>
    const requestNext = (state: TurnState, turn: Running, delayMs: number, emit: Emit) => {
      emit(StepRequested, { turnId: turn.turnId, delayMs })
      return Projection.set<TurnState>({ ...state, turn })
    }
    return [
      on.event("message_sent", ({ event, state }) =>
        Projection.set<TurnState>({ ...state, pending: Arr.append(state.pending, event.messageId) }),
      ),
      on.event("message_withdrawn", ({ event, state }) =>
        Projection.set<TurnState>({ ...state, pending: state.pending.filter((id) => id !== event.messageId) }),
      ),
      on.event("turn_started", ({ event, state, emit }) =>
        requestNext(
          state,
          {
            _tag: "running",
            turnId: event.turnId,
            step: Option.none(),
            stepCalls: 0,
            toolCalls: 0,
            toolCallLimit: Option.getOrElse(event.maxToolCalls, () => DEFAULT_MAX_TOOL_CALLS_PER_TURN),
            failures: 0,
          },
          0,
          emit,
        ),
      ),
      on.event("step_started", ({ event, state }) =>
        Option.match(runningTurn(state), {
          onNone: () => Projection.keep,
          onSome: (turn) =>
            Projection.set<TurnState>({
              turn: { ...turn, step: Option.some(event.stepId), stepCalls: 0 },
              pending: [],
            }),
        }),
      ),
      on.event("step_tool_call", ({ state }) =>
        Option.match(runningTurn(state), {
          onNone: () => Projection.keep,
          onSome: (turn) =>
            Projection.set<TurnState>({
              ...state,
              turn: { ...turn, stepCalls: turn.stepCalls + 1, toolCalls: turn.toolCalls + 1 },
            }),
        }),
      ),
      on.event("step_ended", ({ event, state, emit }) =>
        Option.match(runningTurn(state), {
          onNone: () => Projection.keep,
          onSome: (turn) => {
            const ended: Running = { ...turn, step: Option.none() }
            switch (event.outcome._tag) {
              case "steered":
                return requestNext(state, { ...ended, failures: 0 }, 0, emit)
              case "interrupted":
                return Projection.set<TurnState>({ ...state, turn: ended })
              case "failed": {
                const failure = event.outcome.failure
                const failures = turn.failures + 1
                if (retryable(failure) && failures < MAX_CONSECUTIVE_FAILURES) {
                  // Context-exceeded goes straight to forced compaction without retry backoff delay.
                  const delayMs = exceedsContext(failure) ? 0 : retryDelayMs(failures)
                  return requestNext(state, { ...ended, failures }, delayMs, emit)
                }
                // Non-retryable or retry-exhausted: TurnWorker immediately emits `turn_ended { failed }`.
                return Projection.set<TurnState>({ ...state, turn: { ...ended, failures } })
              }
              case "completed": {
                if (Option.isSome(toolCallLimitHit(turn))) {
                  // Tool-call cap reached: TurnWorker immediately emits `turn_ended { completed { limit: "tool_calls" } }`.
                  return Projection.set<TurnState>({ ...state, turn: { ...ended, failures: 0 } })
                }
                if (turn.stepCalls > 0 || state.pending.length > 0) {
                  return requestNext(state, { ...ended, failures: 0 }, 0, emit)
                }
                // Normal completion: TurnWorker immediately emits `turn_ended { completed }`.
                return Projection.set<TurnState>({ ...state, turn: { ...ended, failures: 0 } })
              }
            }
          },
        }),
      ),
      // If a compaction was interrupted by SendNow while the turn stays running (no open step), schedule the next step immediately.
      on.event("compaction_ended", ({ event, state, emit }) =>
        event.outcome._tag === "interrupted"
          ? Option.match(Option.filter(runningTurn(state), (turn) => Option.isNone(turn.step)), {
              onNone: () => Projection.keep,
              onSome: (turn) => requestNext(state, turn, 0, emit),
            })
          : Projection.keep,
      ),
      on.event("turn_ended", ({ event, state, emit }) => {
        emit(TurnIdle, { turnId: event.turnId })
        const clearedPending = event.outcome._tag === "interrupted" && event.outcome.by === "user"
        const nextPending = clearedPending ? [] : state.pending
        if (event.outcome._tag !== "interrupted" && nextPending.length > 0) {
          emit(DeliveryNeeded, { reason: "pending_messages" })
        }
        return Projection.set<TurnState>({ turn: idle, pending: nextPending })
      }),
    ]
  },
})

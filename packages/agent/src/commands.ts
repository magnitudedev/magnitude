import { DateTime, Effect, Either, HashMap, HashSet, Option } from "effect"
import type { ProjectionReader, ProjectionReadError, Transaction } from "@magnitudedev/event-engine"
import type { AgentEvent, MaxToolCallsPerTurn, UserPart } from "@magnitudedev/acn-protocol/schemas/agent-event"
import { generateTurnId, type MessageId, type TurnId } from "@magnitudedev/acn-protocol/schemas/identifier"
import type { WithdrawnMessage } from "@magnitudedev/acn-protocol/schemas/session"
import { currentTitle, exists, Session, type SessionState } from "./projections/session"
import { Seen, type SeenState } from "./projections/seen"
import { Step, unendedCalls } from "./projections/step"
import { runningTurn, Turn, type TurnState } from "./projections/turn"
import { Window, type WindowState } from "./projections/window"
import { TurnWorker } from "./worker"

// The session commands as transaction bodies: each reads settled state, decides, and emits in one
// step under the engine's acceptance lock. A rejection commits nothing, and a command that already
// took effect, replayed, does nothing.

type Decision<Rejection, A = void> = Transaction<AgentEvent, Either.Either<A, Rejection>>

const accept = <A = void>(events: ReadonlyArray<AgentEvent>, value?: A): Decision<never, A> => ({ events, result: Either.right(value as A) })
const reject = <Rejection>(rejection: Rejection): Decision<Rejection, never> => ({ events: [], result: Either.left(rejection) })

export interface States {
  readonly seen: SeenState
  readonly session: SessionState
  readonly turn: TurnState
  readonly window: WindowState
}

export type Command<Rejection, A = void> = (read: ProjectionReader) => Effect.Effect<Decision<Rejection, A>, ProjectionReadError>

export const states = (read: ProjectionReader): Effect.Effect<States, ProjectionReadError> =>
  Effect.all({ seen: read.get(Seen), session: read.get(Session), turn: read.get(Turn), window: read.get(Window) })

export type Rejection = "no_such_message" | "not_pending" | "title_changed"

export interface SendInput {
  readonly messageId: MessageId
  readonly parts: ReadonlyArray<UserPart>
  readonly maxToolCalls?: MaxToolCallsPerTurn
  readonly onAccept?: Effect.Effect<void>
}

/** Whether this message was already sent: a replay finds its own effect. */
export const sent = (current: States, messageId: MessageId) => HashSet.has(current.seen.messages, messageId)

/**
 * Sends a message. A session that does not exist starts with `session_started`.
 * An idle session starts a new turn; a running turn takes the message as pending.
 * Returns `true` when this call accepted and emitted `message_sent`, or `false` on an idempotent replay.
 */
export const send = (input: SendInput): Command<never, boolean> => (read) => Effect.gen(function* () {
  const current = yield* states(read)
  if (sent(current, input.messageId)) return accept([], false)
  if (input.onAccept !== undefined) yield* input.onAccept
  const time = yield* DateTime.now
  const message: AgentEvent = { _tag: "message_sent", time, messageId: input.messageId, parts: input.parts }
  const turnStarted = Effect.map(generateTurnId, (turnId): AgentEvent => ({
    _tag: "turn_started",
    time,
    turnId,
    maxToolCalls: input.maxToolCalls !== undefined ? Option.some(input.maxToolCalls) : Option.none(),
  }))
  if (!exists(current.session)) {
    return accept([{ _tag: "session_started", time }, message, yield* turnStarted], true)
  }
  if (Option.isSome(runningTurn(current.turn))) return accept([message], true)
  return accept([message, yield* turnStarted], true)
})

const pendingMessage = (current: States, messageId: MessageId): Option.Option<WithdrawnMessage> =>
  Option.map(Option.fromNullable(current.seen.pending.find((message) => message.messageId === messageId)), (message) => ({
    parts: message.parts,
  }))

/** Takes a pending message back, returning its `parts` to the composer. Withdrawing it again returns them again. */
export const withdraw = (messageId: MessageId): Command<Rejection, WithdrawnMessage> => (read) => Effect.gen(function* () {
  const current = yield* states(read)
  if (!sent(current, messageId)) return reject<Rejection>("no_such_message")
  const again = HashMap.get(current.seen.withdrawn, messageId)
  if (Option.isSome(again)) return accept([], again.value)
  return yield* Option.match(pendingMessage(current, messageId), {
    onNone: () => Effect.succeed(reject<Rejection>("not_pending")),
    onSome: (message) => Effect.map(DateTime.now, (time) =>
      accept<WithdrawnMessage>([{ _tag: "message_withdrawn", time, messageId }], message)),
  })
})

/**
 * Stops the running turn identified by `turnId` and withdraws every pending message, returning them to the composer.
 * Idempotent by `turnId`: retried calls return the exact withdrawn set frozen at the stop transaction,
 * and late requests for an older `turnId` cannot affect a newer turn.
 */
export const stop = (turnId: TurnId): Command<never, ReadonlyArray<WithdrawnMessage>> => (read) => Effect.gen(function* () {
  const current = yield* states(read)
  const again = HashMap.get(current.seen.stops, turnId)
  if (Option.isSome(again)) return accept([], again.value)
  const turn = runningTurn(current.turn)
  if (Option.isNone(turn) || turn.value.turnId !== turnId) return accept<ReadonlyArray<WithdrawnMessage>>([], [])
  const time = yield* DateTime.now
  const pending = current.seen.pending
  return {
    events: [
      { _tag: "turn_ended", time, turnId, outcome: { _tag: "interrupted", by: "user" } },
    ],
    interrupts: [TurnWorker],
    result: Either.right(pending.map((message) => ({ parts: message.parts }))),
  }
})

/**
 * Steers the running turn so the next step delivers `messageId` immediately:
 * - When a step or compaction is open: commits zero events and interrupts `TurnWorker` while `Turn` stays `running`.
 * - When no step or compaction is open (e.g. `TurnWorker` sleeping in retry backoff): returns `"wake_backoff"`
 *   so the service cancels the backoff sleep cleanly without interrupting a step or emitting a bogus `step_ended`.
 */
export const sendNow = (messageId: MessageId): Command<Rejection, "noop" | "interrupted" | "wake_backoff"> => (read) => Effect.gen(function* () {
  const current = yield* states(read)
  if (!sent(current, messageId)) return reject<Rejection>("no_such_message")
  if (Option.isNone(pendingMessage(current, messageId))) return accept([], "noop")
  const turn = runningTurn(current.turn)
  if (Option.isNone(turn)) return accept([], "noop")
  if (Option.isNone(turn.value.step) && Option.isNone(current.window.summarizing)) {
    return accept([], "wake_backoff")
  }
  return { events: [], interrupts: [TurnWorker], result: Either.right("interrupted") }
})

/** Renames from the title the client saw, reading authoritative current title inside the transaction lock. */
export const rename = (input: { readonly from: string; readonly title: string }): Command<Rejection> => (read) => Effect.gen(function* () {
  const session = yield* read.get(Session)
  const current = currentTitle(session)
  if (current === input.title) return accept([])
  if (current !== input.from) return reject<Rejection>("title_changed")
  const time = yield* DateTime.now
  return accept([{ _tag: "session_renamed", time, title: input.title }])
})

/**
 * Recovery on open: closes EVERY open `compaction_started`, `tool_call_started`, `step_started`,
 * and `turn_started` regardless of `Turn` state (covering crashes after `StopTurn` committed
 * `turn_ended` before open children settled). Never auto-replays started tool calls and never
 * withdraws pending messages on shutdown.
 */
export const recover = ({ read, emit }: { readonly read: ProjectionReader; readonly emit: (event: AgentEvent) => Effect.Effect<void, any> }) =>
  Effect.gen(function* () {
    const [turnState, stepState, windowState] = yield* Effect.all([
      read.get(Turn),
      read.get(Step),
      read.get(Window),
    ])
    const openCompaction = windowState.summarizing
    const openStep = stepState.step
    const openTurn = runningTurn(turnState)
    if (Option.isNone(openCompaction) && Option.isNone(openStep) && Option.isNone(openTurn)) return false

    const time = yield* DateTime.now
    if (Option.isSome(openCompaction)) {
      yield* emit({
        _tag: "compaction_ended",
        time,
        compactionId: openCompaction.value,
        outcome: { _tag: "interrupted" },
        usage: Option.none(),
        timings: Option.none(),
      })
    }
    if (Option.isSome(openStep)) {
      const stepId = openStep.value.stepId
      for (const call of unendedCalls(stepState)) {
        yield* emit({
          _tag: "tool_call_ended",
          time,
          callId: call.callId,
          outcome: {
            _tag: "interrupted",
            content: Option.none(),
            details: Option.none(),
          },
        })
      }
      yield* emit({
        _tag: "step_ended",
        time,
        stepId,
        outcome: { _tag: "interrupted" },
        usage: Option.none(),
        timings: Option.none(),
      })
    }
    if (Option.isSome(openTurn)) {
      yield* emit({
        _tag: "turn_ended",
        time,
        turnId: openTurn.value.turnId,
        outcome: { _tag: "interrupted", by: "shutdown" },
      })
    }
    return true
  })

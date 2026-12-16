import { DateTime, Effect, Either, HashMap, HashSet, Option } from "effect"
import type { ProjectionReader, ProjectionReadError, Transaction } from "@magnitudedev/event-engine"
import type { AgentEvent, Attachment, AgentModelCapabilities, OfferedSkill, SessionContext, TurnSettings } from "@magnitudedev/acn-protocol/schemas/agent-event"
import { generateTurnId, type MessageId, type StopId } from "@magnitudedev/acn-protocol/schemas/identifier"
import type { ServingModelId } from "@magnitudedev/acn-protocol/schemas/serving-usage"
import type { WithdrawnMessage } from "@magnitudedev/acn-protocol/schemas/session"
import { exists, Session, skillsChange, type SessionState } from "./projections/session"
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
  readonly text: string
  readonly attachments: ReadonlyArray<Attachment>
  readonly model: ServingModelId
  readonly capabilities: AgentModelCapabilities
  readonly reasoningEffort: Option.Option<string>
  readonly settings: TurnSettings
  readonly context: SessionContext
  readonly skills: ReadonlyArray<OfferedSkill>
}

/** Whether this message was already sent: a replay finds its own effect. */
export const sent = (current: States, messageId: MessageId) => HashSet.has(current.seen.messages, messageId)

/**
 * Sends a message. A session that does not exist starts with it. An idle session starts a turn with
 * it, switching to the given model first if it differs; a running turn takes it as pending, delivered
 * at its next step, and the model applies to the next turn. A turn it starts first records the skills on offer if they changed.
 */
export const send = (input: SendInput): Command<never> => (read) => Effect.gen(function* () {
  const current = yield* states(read)
  if (sent(current, input.messageId)) return accept([])
  const time = yield* DateTime.now
  const message: AgentEvent = { _tag: "message_sent", time, messageId: input.messageId, text: input.text, attachments: input.attachments }
  const turnStarted = Effect.map(generateTurnId, (turnId): AgentEvent => ({
    _tag: "turn_started",
    time,
    turnId,
    messageId: input.messageId,
    reasoningEffort: input.reasoningEffort,
    settings: input.settings,
  }))
  const selected: AgentEvent = { _tag: "model_selected", time, model: input.model, capabilities: input.capabilities, cause: "user" }
  if (!exists(current.session)) {
    return accept([{ _tag: "session_started", time, context: input.context }, selected, message, ...skillsChange(current.session, input.skills, time), yield* turnStarted])
  }
  if (Option.isSome(runningTurn(current.turn))) return accept([message])
  const switching = !Option.contains(current.session.model, input.model)
  return accept([...(switching ? [selected] : []), message, ...skillsChange(current.session, input.skills, time), yield* turnStarted])
})

const pendingMessage = (current: States, messageId: MessageId): Option.Option<WithdrawnMessage> =>
  Option.map(Option.fromNullable(current.seen.pending.find((message) => message.messageId === messageId)), (message) => ({
    text: message.text,
    attachments: message.attachments,
  }))

/** Takes a pending message back, returning its text and attachments to the composer. Withdrawing it again returns them again. */
export const withdraw = (messageId: MessageId): Command<Rejection, WithdrawnMessage> => (read) => Effect.gen(function* () {
  const current = yield* states(read)
  if (!sent(current, messageId)) return reject<Rejection>("no_such_message")
  const again = HashMap.get(current.seen.withdrawn, messageId)
  if (Option.isSome(again)) return accept([], again.value)
  return yield* Option.match(pendingMessage(current, messageId), {
    onNone: () => Effect.succeed(reject<Rejection>("not_pending")),
    onSome: (message) => Effect.map(DateTime.now, (time) =>
      accept<WithdrawnMessage>([{ _tag: "messages_withdrawn", time, messageIds: [messageId], by: "user" }], message)),
  })
})

/**
 * Stops the running turn and withdraws every pending message, returned to the composer. The turn's
 * lane is interrupted in the same step; its handler records how the step and its calls ended.
 * Stopping an idle session does nothing, and a repeated Stop returns what it returned the first time.
 */
export const stop = (stopId: StopId): Command<never, ReadonlyArray<WithdrawnMessage>> => (read) => Effect.gen(function* () {
  const current = yield* states(read)
  const again = HashMap.get(current.seen.stops, stopId)
  if (Option.isSome(again)) return accept([], again.value)
  const turn = runningTurn(current.turn)
  if (Option.isNone(turn)) return accept<ReadonlyArray<WithdrawnMessage>>([], [])
  const time = yield* DateTime.now
  const pending = current.seen.pending
  return {
    events: [
      { _tag: "turn_stopped", time, turnId: turn.value.turnId, by: "user", stopId: Option.some(stopId) },
      ...(pending.length > 0
        ? [{ _tag: "messages_withdrawn", time, messageIds: pending.map((message) => message.messageId), by: "stop" } as AgentEvent]
        : []),
    ],
    interrupts: [TurnWorker],
    result: Either.right(pending.map((message) => ({ text: message.text, attachments: message.attachments }))),
  }
})

/** Ends the running step at once so the next step delivers this pending message. Sending it now again does nothing. */
export const sendNow = (messageId: MessageId): Command<Rejection> => (read) => Effect.gen(function* () {
  const current = yield* states(read)
  if (!sent(current, messageId)) return reject<Rejection>("no_such_message")
  if (HashSet.has(current.seen.steered, messageId)) return accept([])
  if (Option.isNone(pendingMessage(current, messageId))) return accept([])
  const turn = runningTurn(current.turn)
  if (Option.isNone(turn) || turn.value.steered) return accept([])
  const time = yield* DateTime.now
  const steered: AgentEvent = { _tag: "steered", time, messageId }
  return Option.isSome(turn.value.step)
    ? { events: [steered], interrupts: [TurnWorker], result: Either.void }
    : accept([steered])
})

/** Switches the session's model while it is idle; a running turn keeps its model, and the next send carries the new one. */
export const selectModel = (model: ServingModelId, capabilities: AgentModelCapabilities): Command<never> => (read) => Effect.gen(function* () {
  const current = yield* states(read)
  if (Option.isSome(runningTurn(current.turn)) || Option.contains(current.session.model, model)) return accept([])
  const time = yield* DateTime.now
  return accept([{ _tag: "model_selected", time, model, capabilities, cause: "user" }])
})

/** Renames from the title the client saw: renaming to the current title does nothing, and from a stale one is refused. */
export const rename = (input: { readonly from: string; readonly title: string; readonly current: string }): Command<Rejection> => () => Effect.gen(function* () {
  if (input.current === input.title) return accept([])
  if (input.current !== input.from) return reject<Rejection>("title_changed")
  const time = yield* DateTime.now
  return accept([{ _tag: "session_renamed", time, title: input.title }])
})

/**
 * Recovery on open: a turn found running belonged to a runtime that is gone. A summary in progress,
 * every recorded call without an end, and the step are ended as closed by shutdown, then the turn is
 * stopped. A clean quit and a crash end the same way, and the agent does not resume on its own.
 */
export const recover = ({ read, emit }: { readonly read: ProjectionReader; readonly emit: (event: AgentEvent) => Effect.Effect<void, any> }) =>
  Effect.gen(function* () {
    const current = yield* states(read)
    const turn = runningTurn(current.turn)
    if (Option.isNone(turn)) return false
    const time = yield* DateTime.now
    if (Option.isSome(current.window.summarizing)) {
      yield* emit({ _tag: "compaction_ended", time, compactionId: current.window.summarizing.value, outcome: { _tag: "interrupted" } })
    }
    if (Option.isSome(turn.value.step)) {
      const stepId = turn.value.step.value
      for (const call of unendedCalls(yield* read.get(Step))) {
        yield* emit({
          _tag: "tool_call_ended",
          time,
          callId: call.callId,
          outcome: {
            _tag: "interrupted",
            modelText: call.started ? "[Stopped: Magnitude closed before it finished.]" : "[Not run: Magnitude closed before it started.]",
            by: "shutdown",
            started: call.started,
          },
        })
      }
      yield* emit({ _tag: "step_ended", time, stepId, outcome: { _tag: "interrupted", by: "shutdown" }, usage: Option.none(), timings: Option.none() })
    }
    yield* emit({ _tag: "turn_stopped", time, turnId: turn.value.turnId, by: "shutdown", stopId: Option.none() })
    return true
  })

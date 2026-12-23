import { HashMap, HashSet, Option, Schema } from "effect"
import { Projection } from "@magnitudedev/event-engine"
import { UserPart } from "@magnitudedev/acn-protocol/schemas/agent-event"
import { MessageId, TurnId } from "@magnitudedev/acn-protocol/schemas/identifier"
import { WithdrawnMessage } from "@magnitudedev/acn-protocol/schemas/session"
import { AgentEngine } from "../engine"

const PendingMessage = Schema.Struct({ messageId: MessageId, parts: Schema.Array(UserPart) })
type PendingMessage = typeof PendingMessage.Type

export const SeenState = Schema.Struct({
  messages: Schema.HashSet(MessageId),
  pending: Schema.Array(PendingMessage),
  withdrawn: Schema.HashMap({ key: MessageId, value: WithdrawnMessage }),
  stops: Schema.HashMap({ key: TurnId, value: Schema.Array(WithdrawnMessage) }),
})
export type SeenState = typeof SeenState.Type

const returned = (message: PendingMessage): WithdrawnMessage => ({ parts: message.parts })

/**
 * Commands already taken, with what each returned, so a repeated command finds its own effect:
 * a sent message, a message the user withdrew, and a user Stop keyed by `turnId` with the exact
 * withdrawn pending message set frozen at the stop transaction.
 */
export const Seen = AgentEngine.Projection.singleton({
  name: "Seen",
  state: SeenState,
  initial: {
    messages: HashSet.empty(),
    pending: [],
    withdrawn: HashMap.empty(),
    stops: HashMap.empty(),
  } as SeenState,
  handlers: (on) => [
    on.event("message_sent", ({ event, state }) => Projection.set<SeenState>({
      ...state,
      messages: HashSet.add(state.messages, event.messageId),
      pending: [...state.pending, { messageId: event.messageId, parts: event.parts }],
    })),
    on.event("step_started", ({ state }) =>
      state.pending.length === 0 ? Projection.keep : Projection.set<SeenState>({ ...state, pending: [] }),
    ),
    on.event("message_withdrawn", ({ event, state }) => {
      const target = state.pending.find((message) => message.messageId === event.messageId)
      return Projection.set<SeenState>({
        ...state,
        pending: state.pending.filter((message) => message.messageId !== event.messageId),
        withdrawn: target === undefined
          ? state.withdrawn
          : HashMap.set(state.withdrawn, event.messageId, returned(target)),
      })
    }),
    // User Stop withdraws all pending messages and freezes the exact returned list under `turnId` for idempotent retries.
    // Shutdown recovery never withdraws pending messages.
    on.event("turn_ended", ({ event, state }) =>
      event.outcome._tag === "interrupted" && event.outcome.by === "user"
        ? Projection.set<SeenState>({
            ...state,
            pending: [],
            stops: HashMap.set(state.stops, event.turnId, state.pending.map(returned)),
          })
        : Projection.keep,
    ),
  ],
})

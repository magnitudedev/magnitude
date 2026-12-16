import { HashMap, HashSet, Option, Schema } from "effect"
import { Projection } from "@magnitudedev/event-engine"
import { Attachment } from "@magnitudedev/acn-protocol/schemas/agent-event"
import { MessageId, StopId } from "@magnitudedev/acn-protocol/schemas/identifier"
import { WithdrawnMessage } from "@magnitudedev/acn-protocol/schemas/session"
import { AgentEngine } from "../engine"

const PendingMessage = Schema.Struct({ messageId: MessageId, text: Schema.String, attachments: Schema.Array(Attachment) })
type PendingMessage = typeof PendingMessage.Type

export const SeenState = Schema.Struct({
  messages: Schema.HashSet(MessageId),
  pending: Schema.Array(PendingMessage),
  withdrawn: Schema.HashMap({ key: MessageId, value: WithdrawnMessage }),
  stops: Schema.HashMap({ key: StopId, value: Schema.Array(WithdrawnMessage) }),
  steered: Schema.HashSet(MessageId),
})
export type SeenState = typeof SeenState.Type

const returned = (message: PendingMessage): WithdrawnMessage => ({ text: message.text, attachments: message.attachments })

/**
 * The commands already taken, with what each returned, so a repeated command finds its own effect: a sent
 * message, a message the user withdrew, a Stop by its client id with the messages it returned, and a Send
 * now. It also holds the messages still pending, in order, since those are what Stop and withdrawal return.
 */
export const Seen = AgentEngine.Projection.singleton({
  name: "Seen",
  state: SeenState,
  initial: { messages: HashSet.empty(), pending: [], withdrawn: HashMap.empty(), stops: HashMap.empty(), steered: HashSet.empty() } as SeenState,
  handlers: (on) => [
    on.event("message_sent", ({ event, state }) => Projection.set<SeenState>({
      ...state,
      messages: HashSet.add(state.messages, event.messageId),
      pending: [...state.pending, { messageId: event.messageId, text: event.text, attachments: event.attachments }],
    })),
    on.event("step_started", ({ state }) => state.pending.length === 0 ? Projection.keep : Projection.set<SeenState>({ ...state, pending: [] })),
    on.event("messages_withdrawn", ({ event, state }) => Projection.set<SeenState>({
      ...state,
      pending: state.pending.filter((message) => !event.messageIds.includes(message.messageId)),
      withdrawn: event.by === "user"
        ? state.pending.filter((message) => event.messageIds.includes(message.messageId))
            .reduce((all, message) => HashMap.set(all, message.messageId, returned(message)), state.withdrawn)
        : state.withdrawn,
    })),
    // A Stop withdraws every pending message in the same step, so the messages it returned are those pending now.
    on.event("turn_stopped", ({ event, state }) => Option.match(event.stopId, {
      onNone: () => Projection.keep,
      onSome: (stopId) => Projection.set<SeenState>({ ...state, stops: HashMap.set(state.stops, stopId, state.pending.map(returned)) }),
    })),
    on.event("steered", ({ event, state }) => Projection.set<SeenState>({ ...state, steered: HashSet.add(state.steered, event.messageId) })),
  ],
})

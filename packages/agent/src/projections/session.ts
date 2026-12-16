import { type DateTime, HashMap, Option, Schema } from "effect"
import { Projection } from "@magnitudedev/event-engine"
import { Attachment, AgentModelCapabilities, OfferedSkill, SessionContext, type AgentEvent } from "@magnitudedev/acn-protocol/schemas/agent-event"
import { AttachmentId } from "@magnitudedev/acn-protocol/schemas/identifier"
import { ServingModelId } from "@magnitudedev/acn-protocol/schemas/serving-usage"
import { AgentEngine } from "../engine"

export const SessionState = Schema.Struct({
  context: Schema.Option(SessionContext),
  model: Schema.Option(ServingModelId),
  capabilities: Schema.Option(AgentModelCapabilities),
  title: Schema.Option(Schema.String),
  attachments: Schema.HashMap({ key: AttachmentId, value: Attachment }),
  skills: Schema.Array(OfferedSkill),
})
export type SessionState = typeof SessionState.Type

const sameSkills = (left: ReadonlyArray<OfferedSkill>, right: ReadonlyArray<OfferedSkill>) =>
  left.length === right.length && left.every((skill, index) => {
    const other = right[index]!
    return skill.name === other.name && skill.description === other.description && skill.path === other.path
  })

/** The event recording the skills on offer when they differ from those last offered, for the turn about to start. */
export const skillsChange = (state: SessionState, offered: ReadonlyArray<OfferedSkill>, time: DateTime.Utc): ReadonlyArray<AgentEvent> =>
  sameSkills(offered, state.skills) ? [] : [{ _tag: "skills_offered", time, skills: offered }]

/** The session's fixed context, its current model and capabilities, its title, its saved attachments and the skills last offered. */
export const Session = AgentEngine.Projection.singleton({
  name: "Session",
  state: SessionState,
  initial: {
    context: Option.none(),
    model: Option.none(),
    capabilities: Option.none(),
    title: Option.none(),
    attachments: HashMap.empty(),
    skills: [],
  } as SessionState,
  handlers: (on) => [
    on.event("session_started", ({ event, state }) => Projection.set<SessionState>({ ...state, context: Option.some(event.context) })),
    on.event("model_selected", ({ event, state }) => Projection.set<SessionState>({
      ...state,
      model: Option.some(event.model),
      capabilities: Option.some(event.capabilities),
    })),
    on.event("session_renamed", ({ event, state }) => Projection.set<SessionState>({ ...state, title: Option.some(event.title) })),
    on.event("skills_offered", ({ event, state }) => Projection.set<SessionState>({ ...state, skills: event.skills })),
    on.event("message_sent", ({ event, state }) => Projection.set<SessionState>({
      ...state,
      attachments: event.attachments.reduce((all, attachment) => Option.match(attachmentId(attachment), {
        onNone: () => all,
        onSome: (id) => HashMap.set(all, id, attachment),
      }), state.attachments),
    })),
  ],
})

/** Whether the session exists: its log begins with `session_started`. */
export const exists = (state: SessionState) => Option.isSome(state.context)

/** The saved file an attachment names, if it has one. */
export const attachmentId = (attachment: Attachment): Option.Option<AttachmentId> => {
  switch (attachment._tag) {
    case "image":
    case "mentioned_image":
      return Option.some(attachment.image.id)
    case "text_file":
    case "file":
      return Option.some(attachment.id)
    default:
      return Option.none()
  }
}

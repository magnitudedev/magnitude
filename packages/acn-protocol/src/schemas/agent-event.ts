import { Schema } from "effect"
import { ImageMediaType } from "./attachments"
import { Millis, optional, tagged, versioned } from "./codec"
import { AttachmentId, CompactionId, MessageId, StepId, StopId, ToolCallId, TurnId } from "./identifier"
import { ServingModelId } from "./serving-usage"
import { ResponseFailure, ResponseReasoningEffort, ResponseTimings, ResponseUsage } from "./model-call"
import { ToolDisplay } from "./tool-display"

// The observations an agent session's log is made of. These shapes are the stored format: a change
// that old events do not decode under is a new version of that event's type, listed in its stored
// schema below. Stored events constrain structure only; request limits are command policy.

const finite = Schema.Number.pipe(Schema.finite())
const integer = Schema.Number.pipe(Schema.int())
const envelope = { time: Millis }

export const SessionContext = Schema.Struct({
  homeDirectory: Schema.String,
  os: Schema.String,
  shell: Schema.String,
  date: Schema.String,
  systemPrompt: Schema.String,
  tools: Schema.String,
})
export type SessionContext = typeof SessionContext.Type

export const AgentModelCapabilities = Schema.Struct({
  vision: Schema.Boolean,
  tools: Schema.Boolean,
  reasoning: Schema.Boolean,
  contextLength: optional(Schema.NonNegativeInt),
})
export type AgentModelCapabilities = typeof AgentModelCapabilities.Type

/** The sampling settings a turn's steps are requested with. */
export const TurnSettings = Schema.Struct({
  temperature: optional(finite),
  maxOutputTokens: optional(integer),
  topP: optional(finite),
  topK: optional(integer),
  minP: optional(finite),
  repetitionPenalty: optional(finite),
  presencePenalty: optional(finite),
  frequencyPenalty: optional(finite),
  seed: optional(integer),
  stop: Schema.Array(Schema.String),
})
export type TurnSettings = typeof TurnSettings.Type

export const LineRange = Schema.Struct({ start: Schema.Int, end: Schema.Int })
export type LineRange = typeof LineRange.Type

/** A saved image: its bytes are `attachments/<id>.<ext>` in the session's folder. */
export const SavedImage = Schema.Struct({
  id: AttachmentId,
  name: Schema.String,
  mediaType: ImageMediaType,
  bytes: Schema.NonNegativeInt,
  width: Schema.NonNegativeInt,
  height: Schema.NonNegativeInt,
})
export type SavedImage = typeof SavedImage.Type

/** What a user message carries besides its text, captured when it was sent. */
export const Attachment = Schema.Union(
  tagged("image", { image: SavedImage }),
  tagged("text_file", { id: AttachmentId, name: Schema.String, bytes: Schema.NonNegativeInt, content: Schema.String }),
  tagged("file", { id: AttachmentId, name: Schema.String, mediaType: Schema.String, bytes: Schema.NonNegativeInt }),
  tagged("mentioned_file", { path: Schema.String, range: optional(LineRange), content: Schema.String, cut: Schema.Boolean }),
  tagged("mentioned_directory", { path: Schema.String, listing: Schema.String }),
  tagged("mentioned_image", { path: Schema.String, image: SavedImage }),
  tagged("mentioned_other", { path: Schema.String }),
  tagged("skill", { name: Schema.String, path: Schema.String, content: Schema.String }),
)
export type Attachment = typeof Attachment.Type

export const ToolOutputCut = Schema.Struct({
  path: Schema.String,
  shownLines: Schema.NonNegativeInt,
  totalLines: Schema.NonNegativeInt,
})
export type ToolOutputCut = typeof ToolOutputCut.Type

export const ToolCallOutcome = Schema.Union(
  tagged("success", {
    modelText: Schema.String,
    images: Schema.Array(SavedImage),
    display: ToolDisplay,
    cut: optional(ToolOutputCut),
  }),
  tagged("error", { modelText: Schema.String, message: Schema.String }),
  tagged("interrupted", {
    modelText: Schema.String,
    by: Schema.Literal("user", "steer", "shutdown"),
    started: Schema.Boolean,
  }),
)
export type ToolCallOutcome = typeof ToolCallOutcome.Type

export const StepOutcome = Schema.Union(
  tagged("finished", { finishReason: Schema.String }),
  tagged("failed", { failure: ResponseFailure }),
  tagged("interrupted", { by: Schema.Literal("user", "steer", "shutdown") }),
)
export type StepOutcome = typeof StepOutcome.Type

export const CompactionOutcome = Schema.Union(
  tagged("completed", { through: Schema.NonNegativeInt, summary: Schema.String, usage: optional(ResponseUsage) }),
  tagged("failed", { failure: ResponseFailure }),
  tagged("interrupted", {}),
)
export type CompactionOutcome = typeof CompactionOutcome.Type

export const SessionStarted = tagged("session_started", { ...envelope, context: SessionContext })
export type SessionStarted = typeof SessionStarted.Type

export const ModelSelected = tagged("model_selected", {
  ...envelope,
  model: ServingModelId,
  capabilities: AgentModelCapabilities,
  cause: Schema.Literal("user", "observed"),
})
export type ModelSelected = typeof ModelSelected.Type

/** A skill the agent may start, as it was offered: its name and description, and the folder holding its SKILL.md. */
export const OfferedSkill = Schema.Struct({ name: Schema.String, description: Schema.String, path: Schema.String })
export type OfferedSkill = typeof OfferedSkill.Type

/** The skills the agent may start from here on, recorded before a turn whenever they differ from those last offered. */
export const SkillsOffered = tagged("skills_offered", { ...envelope, skills: Schema.Array(OfferedSkill) })
export type SkillsOffered = typeof SkillsOffered.Type

export const SessionRenamed = tagged("session_renamed", { ...envelope, title: Schema.String })
export type SessionRenamed = typeof SessionRenamed.Type

export const MessageSent = tagged("message_sent", {
  ...envelope,
  messageId: MessageId,
  text: Schema.String,
  attachments: Schema.Array(Attachment),
})
export type MessageSent = typeof MessageSent.Type

export const MessagesWithdrawn = tagged("messages_withdrawn", {
  ...envelope,
  messageIds: Schema.Array(MessageId),
  by: Schema.Literal("user", "stop"),
})
export type MessagesWithdrawn = typeof MessagesWithdrawn.Type

export const TurnStarted = tagged("turn_started", {
  ...envelope,
  turnId: TurnId,
  messageId: MessageId,
  reasoningEffort: optional(ResponseReasoningEffort),
  settings: TurnSettings,
})
export type TurnStarted = typeof TurnStarted.Type

export const TurnStopped = tagged("turn_stopped", {
  ...envelope,
  turnId: TurnId,
  by: Schema.Literal("user", "shutdown"),
  stopId: optional(StopId),
})
export type TurnStopped = typeof TurnStopped.Type

export const Steered = tagged("steered", { ...envelope, messageId: MessageId })
export type Steered = typeof Steered.Type

export const StepStarted = tagged("step_started", { ...envelope, stepId: StepId, turnId: TurnId })
export type StepStarted = typeof StepStarted.Type

/** The deltas of one part, each exactly as received, with its arrival in ms after `time`. */
export const StepOutput = tagged("step_output", {
  ...envelope,
  stepId: StepId,
  part: Schema.Literal("text", "reasoning"),
  deltas: Schema.NonEmptyArray(Schema.String),
  at: Schema.NonEmptyArray(Schema.NonNegativeInt),
}).pipe(
  Schema.filter((event) =>
    event.at.length !== event.deltas.length
      ? "Every delta has exactly one arrival time"
      : event.at[0] === 0 || "The first delta arrives at the event's time"
  )
)
export type StepOutput = typeof StepOutput.Type

export const StepToolCall = tagged("step_tool_call", {
  ...envelope,
  stepId: StepId,
  callId: ToolCallId,
  name: Schema.String,
  input: Schema.String,
  engineCallId: optional(Schema.String),
})
export type StepToolCall = typeof StepToolCall.Type

export const StepEnded = tagged("step_ended", {
  ...envelope,
  stepId: StepId,
  outcome: StepOutcome,
  usage: optional(ResponseUsage),
  timings: optional(ResponseTimings),
})
export type StepEnded = typeof StepEnded.Type

export const ToolCallStarted = tagged("tool_call_started", { ...envelope, callId: ToolCallId })
export type ToolCallStarted = typeof ToolCallStarted.Type

export const ToolCallEnded = tagged("tool_call_ended", { ...envelope, callId: ToolCallId, outcome: ToolCallOutcome })
export type ToolCallEnded = typeof ToolCallEnded.Type

export const CompactionStarted = tagged("compaction_started", { ...envelope, compactionId: CompactionId })
export type CompactionStarted = typeof CompactionStarted.Type

export const CompactionEnded = tagged("compaction_ended", {
  ...envelope,
  compactionId: CompactionId,
  outcome: CompactionOutcome,
})
export type CompactionEnded = typeof CompactionEnded.Type

export const AgentEvent = Schema.Union(
  SessionStarted,
  ModelSelected,
  SessionRenamed,
  SkillsOffered,
  MessageSent,
  MessagesWithdrawn,
  TurnStarted,
  TurnStopped,
  Steered,
  StepStarted,
  StepOutput,
  StepToolCall,
  StepEnded,
  ToolCallStarted,
  ToolCallEnded,
  CompactionStarted,
  CompactionEnded,
)
export type AgentEvent = typeof AgentEvent.Type

export const StoredAgentEvents: {
  readonly [Type in AgentEvent["_tag"]]: Schema.Schema<Extract<AgentEvent, { _tag: Type }>, { readonly version: number; readonly value: unknown }>
} = {
  session_started: versioned({ version: 1, schema: SessionStarted }),
  model_selected: versioned({ version: 1, schema: ModelSelected }),
  session_renamed: versioned({ version: 1, schema: SessionRenamed }),
  skills_offered: versioned({ version: 1, schema: SkillsOffered }),
  message_sent: versioned({ version: 1, schema: MessageSent }),
  messages_withdrawn: versioned({ version: 1, schema: MessagesWithdrawn }),
  turn_started: versioned({ version: 1, schema: TurnStarted }),
  turn_stopped: versioned({ version: 1, schema: TurnStopped }),
  steered: versioned({ version: 1, schema: Steered }),
  step_started: versioned({ version: 1, schema: StepStarted }),
  step_output: versioned({ version: 1, schema: StepOutput }),
  step_tool_call: versioned({ version: 1, schema: StepToolCall }),
  step_ended: versioned({ version: 1, schema: StepEnded }),
  tool_call_started: versioned({ version: 1, schema: ToolCallStarted }),
  tool_call_ended: versioned({ version: 1, schema: ToolCallEnded }),
  compaction_started: versioned({ version: 1, schema: CompactionStarted }),
  compaction_ended: versioned({ version: 1, schema: CompactionEnded }),
}

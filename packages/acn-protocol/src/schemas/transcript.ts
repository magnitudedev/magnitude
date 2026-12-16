import { Schema } from "effect"
import { LivePhase } from "./model-call"
import { optional, tagged } from "./codec"
import { Attachment, CompactionOutcome, SavedImage, StepOutcome, ToolOutputCut } from "./agent-event"
import { CompactionId, MessageId, SessionId, StepId, ToolCallId, TurnId } from "./identifier"
import { ServingModelId } from "./serving-usage"
import { ResponseTimings, ResponseUsage } from "./model-call"
import { ToolDisplay } from "./tool-display"

// What a session's watchers see (spec 5.1): the transcript, its pending messages, and what is
// happening now. It is a fold of the session's log; clients never see raw events. It is sent as
// JSON patches over its decoded form, so it holds plain values only: times are epoch milliseconds.

const Millis = Schema.NonNegative

/** The most tool calls one turn takes before it pauses for the user. */
export const MAX_TOOL_CALLS_PER_TURN = 100

export const TimeSpan = Schema.Struct({ started: Millis, ended: Millis })
export type TimeSpan = typeof TimeSpan.Type

export const OutputPart = Schema.Struct({
  _tag: Schema.Literal("text", "reasoning"),
  text: Schema.String,
  time: TimeSpan,
})
export type OutputPart = typeof OutputPart.Type

export const ToolCallResult = Schema.Union(
  tagged("success", {
    display: ToolDisplay,
    preview: Schema.String,
    images: Schema.Array(SavedImage),
    cut: optional(ToolOutputCut),
  }),
  tagged("error", { message: Schema.String }),
  tagged("interrupted", { by: Schema.Literal("user", "steer", "shutdown"), started: Schema.Boolean }),
)
export type ToolCallResult = typeof ToolCallResult.Type

export const ToolCallEntry = Schema.Struct({
  id: ToolCallId,
  name: Schema.String,
  input: Schema.String,
  started: optional(Millis),
  end: optional(Schema.Struct({ time: Millis, result: ToolCallResult })),
})
export type ToolCallEntry = typeof ToolCallEntry.Type

export const StepEnd = Schema.Struct({
  time: Millis,
  outcome: StepOutcome,
  usage: optional(ResponseUsage),
  timings: optional(ResponseTimings),
})
export type StepEnd = typeof StepEnd.Type

export const UserEntry = tagged("user", {
  id: MessageId,
  time: Millis,
  text: Schema.String,
  attachments: Schema.Array(Attachment),
})
export type UserEntry = typeof UserEntry.Type

export const StepEntry = tagged("step", {
  id: StepId,
  turnId: TurnId,
  model: ServingModelId,
  started: Millis,
  parts: Schema.Array(OutputPart),
  toolCalls: Schema.Array(ToolCallEntry),
  end: optional(StepEnd),
})
export type StepEntry = typeof StepEntry.Type

export const CompactionEntry = tagged("compaction", {
  id: CompactionId,
  started: Millis,
  end: optional(Schema.Struct({ time: Millis, outcome: CompactionOutcome })),
})
export type CompactionEntry = typeof CompactionEntry.Type

export const ModelSwitchedEntry = tagged("model_switched", { time: Millis, model: ServingModelId })
export type ModelSwitchedEntry = typeof ModelSwitchedEntry.Type

export const NoticeEntry = tagged("notice", {
  time: Millis,
  turnId: TurnId,
  kind: Schema.Literal("stopped", "closed", "tool_limit", "failed"),
})
export type NoticeEntry = typeof NoticeEntry.Type

export const TranscriptEntry = Schema.Union(UserEntry, StepEntry, CompactionEntry, ModelSwitchedEntry, NoticeEntry)
export type TranscriptEntry = typeof TranscriptEntry.Type

export const PendingMessage = Schema.Struct({
  id: MessageId,
  time: Millis,
  text: Schema.String,
  attachments: Schema.Array(Attachment),
})
export type PendingMessage = typeof PendingMessage.Type

export const Transcript = Schema.Struct({
  entries: Schema.Array(TranscriptEntry),
  pending: Schema.Array(PendingMessage),
})
export type Transcript = typeof Transcript.Type

/** What is happening now: live state only, never stored or replayed. Text grows by appended chunks. */
export const LiveState = Schema.Struct({
  stepId: optional(StepId),
  phase: optional(LivePhase),
  text: Schema.Array(Schema.String),
  reasoning: Schema.Array(Schema.String),
  reasoningStarted: optional(Millis),
  toolInput: optional(Schema.Struct({ name: Schema.String, chunks: Schema.Array(Schema.String) })),
  toolOutput: optional(Schema.Struct({ callId: ToolCallId, tail: Schema.String })),
  retryAt: optional(Millis),
  compacting: Schema.Boolean,
  usage: optional(ResponseUsage),
  timings: optional(ResponseTimings),
})
export type LiveState = typeof LiveState.Type

export const ContextUsage = Schema.Struct({
  used: Schema.NonNegativeInt,
  limit: optional(Schema.NonNegativeInt),
})
export type ContextUsage = typeof ContextUsage.Type

export const SessionSummary = Schema.Struct({
  id: SessionId,
  title: Schema.String,
  time: Schema.Struct({ created: Millis, updated: Millis }),
  messageCount: Schema.NonNegativeInt,
  running: Schema.Boolean,
})
export type SessionSummary = typeof SessionSummary.Type

export const SessionView = Schema.Struct({
  session: SessionSummary,
  model: optional(ServingModelId),
  context: ContextUsage,
  transcript: Transcript,
  live: LiveState,
})
export type SessionView = typeof SessionView.Type

export const SessionPage = Schema.Struct({
  sessions: Schema.Array(SessionSummary),
  hasMore: Schema.Boolean,
})
export type SessionPage = typeof SessionPage.Type

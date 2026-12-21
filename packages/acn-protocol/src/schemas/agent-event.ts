import { Schema } from "effect"
import { Millis, optional, tagged, versioned } from "./codec"
import { BlobId, CompactionId, MessageId, StepId, ToolCallId, TurnId } from "./identifier"
import { ServingModelId } from "./serving-usage"
import { ModelFailure, ResponseReasoningEffort, ResponseTimings, ResponseUsage } from "./model-call"
import { ToolDetails } from "./tool-display"

// The 14 persisted observations an agent session's log is made of.
// Events store immutable facts once with zero duplication and zero baked prompt/UI prose.
// On disk (`codec.ts`), Effect `_tag` -> `"type"`, `Option` -> present/omitted key, `DateTime.Utc` -> epoch ms.

const finite = Schema.Number.pipe(Schema.finite())
const integer = Schema.Number.pipe(Schema.int())
const envelope = { time: Millis }

export const LineRange = Schema.Struct({ start: Schema.Int, end: Schema.Int })
export type LineRange = typeof LineRange.Type

/** One session-owned file stored at `sessions/<sessionId>/blobs/<id>`. */
export const StoredFile = Schema.Struct({
  id: BlobId,
  mediaType: Schema.String,
  bytes: Schema.NonNegativeInt,
  name: optional(Schema.String),
  width: optional(Schema.NonNegativeInt),
  height: optional(Schema.NonNegativeInt),
  durationMs: optional(Schema.NonNegativeInt),
  truncated: optional(Schema.Boolean),
})
export type StoredFile = typeof StoredFile.Type

/** Universal ordered payload used in tool outputs, file mention snapshots, and compaction summaries. */
export const ContentBlock = Schema.Union(
  tagged("text", {
    text: Schema.String,
    saved: optional(StoredFile),
    truncated: optional(Schema.Boolean),
  }),
  tagged("file", { file: StoredFile }),
)
export type ContentBlock = typeof ContentBlock.Type

export const FileSnapshot = Schema.Struct({
  content: Schema.Array(ContentBlock),
})
export type FileSnapshot = typeof FileSnapshot.Type

export const DirectorySnapshot = Schema.Struct({
  entries: Schema.Array(Schema.String),
  truncated: optional(Schema.Boolean),
})
export type DirectorySnapshot = typeof DirectorySnapshot.Type

export const SkillSnapshot = Schema.Struct({
  skillMd: Schema.String,
  skillMdTruncated: optional(Schema.Boolean),
  files: Schema.Array(Schema.String),
  filesTruncated: optional(Schema.Boolean),
})
export type SkillSnapshot = typeof SkillSnapshot.Type

/** Ordered parts of a user message: typed text, uploaded files, `@` mentions, and `$` skills. */
export const UserPart = Schema.Union(
  tagged("text", { text: Schema.String }),
  tagged("file", { file: StoredFile }),
  tagged("file_mention", { path: Schema.String, range: optional(LineRange), snapshot: optional(FileSnapshot) }),
  tagged("directory_mention", { path: Schema.String, snapshot: optional(DirectorySnapshot) }),
  tagged("skill", { name: Schema.String, path: Schema.String, snapshot: optional(SkillSnapshot) }),
)
export type UserPart = typeof UserPart.Type

/** Per-step model generation parameters; defaults encode cleanly as `{}`. */
export const GenerationParams = Schema.Struct({
  reasoningEffort: optional(ResponseReasoningEffort),
  temperature: optional(finite),
  maxOutputTokens: optional(integer),
  topP: optional(finite),
  topK: optional(integer),
  minP: optional(finite),
  repetitionPenalty: optional(finite),
  presencePenalty: optional(finite),
  frequencyPenalty: optional(finite),
  seed: optional(integer),
  stop: optional(Schema.Array(Schema.String)),
})
export type GenerationParams = typeof GenerationParams.Type

/** Unified outcome vocabulary for turn completion. */
export const TurnOutcome = Schema.Union(
  tagged("completed", { limit: optional(Schema.Literal("tool_calls")) }),
  tagged("failed", { reason: Schema.Literal("step_failed", "compaction_failed") }),
  tagged("interrupted", { by: Schema.Literal("user", "shutdown") }),
)
export type TurnOutcome = typeof TurnOutcome.Type

/** Unified outcome vocabulary for step completion. */
export const StepOutcome = Schema.Union(
  tagged("completed", { finishReason: Schema.String }),
  tagged("failed", { failure: ModelFailure }),
  tagged("interrupted", {}),
  tagged("steered", {}),
)
export type StepOutcome = typeof StepOutcome.Type

/** Unified outcome vocabulary for tool execution. */
export const ToolCallOutcome = Schema.Union(
  tagged("completed", {
    content: Schema.Array(ContentBlock),
    details: optional(ToolDetails),
  }),
  tagged("failed", {
    message: Schema.String,
    content: optional(Schema.Array(ContentBlock)),
    details: optional(ToolDetails),
  }),
  tagged("interrupted", {
    content: optional(Schema.Array(ContentBlock)),
    details: optional(ToolDetails),
  }),
)
export type ToolCallOutcome = typeof ToolCallOutcome.Type

/** Immutable logical boundary up through which a compaction summary replaces earlier conversation items. */
export const CompactionThrough = Schema.Union(
  tagged("step", { stepId: StepId }),
  tagged("message", { messageId: MessageId }),
)
export type CompactionThrough = typeof CompactionThrough.Type

/** Unified outcome vocabulary for compaction. */
export const CompactionOutcome = Schema.Union(
  tagged("completed", {
    through: CompactionThrough,
    summary: Schema.NonEmptyArray(ContentBlock),
  }),
  tagged("failed", { failure: ModelFailure }),
  tagged("interrupted", {}),
)
export type CompactionOutcome = typeof CompactionOutcome.Type

// --- Session (2) ---

export const SessionStarted = tagged("session_started", { ...envelope })
export type SessionStarted = typeof SessionStarted.Type

export const SessionRenamed = tagged("session_renamed", { ...envelope, title: Schema.String })
export type SessionRenamed = typeof SessionRenamed.Type

// --- User Input (2) ---

export const MessageSent = tagged("message_sent", {
  ...envelope,
  messageId: MessageId,
  parts: Schema.Array(UserPart),
})
export type MessageSent = typeof MessageSent.Type

export const MessageWithdrawn = tagged("message_withdrawn", {
  ...envelope,
  messageId: MessageId,
})
export type MessageWithdrawn = typeof MessageWithdrawn.Type

// --- Turn (2) ---

export const TurnStarted = tagged("turn_started", { ...envelope, turnId: TurnId })
export type TurnStarted = typeof TurnStarted.Type

export const TurnEnded = tagged("turn_ended", { ...envelope, turnId: TurnId, outcome: TurnOutcome })
export type TurnEnded = typeof TurnEnded.Type

// --- Step (4) ---

/**
 * Read only blocks new writes and shell commands immediately. A command already running
 * can finish. A grant of full access takes effect for steps generated after the grant.
 */
export const AgentMode = Schema.Literal("full", "read_only")
export type AgentMode = typeof AgentMode.Type

export const StepStarted = tagged("step_started", {
  ...envelope,
  stepId: StepId,
  turnId: TurnId,
  model: ServingModelId,
  params: GenerationParams,
  mode: AgentMode,
})
export type StepStarted = typeof StepStarted.Type

export const StepOutput = tagged("step_output", {
  ...envelope,
  stepId: StepId,
  part: Schema.Literal("text", "reasoning"),
  text: Schema.String,
  durationMs: optional(Schema.NonNegativeInt),
})
export type StepOutput = typeof StepOutput.Type

export const StepToolCall = tagged("step_tool_call", {
  ...envelope,
  stepId: StepId,
  callId: ToolCallId,
  name: Schema.String,
  input: Schema.String,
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

// --- Tool Execution (2) ---

export const ToolCallStarted = tagged("tool_call_started", { ...envelope, callId: ToolCallId })
export type ToolCallStarted = typeof ToolCallStarted.Type

export const ToolCallEnded = tagged("tool_call_ended", {
  ...envelope,
  callId: ToolCallId,
  outcome: ToolCallOutcome,
})
export type ToolCallEnded = typeof ToolCallEnded.Type

// --- Compaction (2) ---

export const CompactionStarted = tagged("compaction_started", { ...envelope, compactionId: CompactionId })
export type CompactionStarted = typeof CompactionStarted.Type

export const CompactionEnded = tagged("compaction_ended", {
  ...envelope,
  compactionId: CompactionId,
  outcome: CompactionOutcome,
  usage: optional(ResponseUsage),
  timings: optional(ResponseTimings),
})
export type CompactionEnded = typeof CompactionEnded.Type

export const AgentEvent = Schema.Union(
  SessionStarted,
  SessionRenamed,
  MessageSent,
  MessageWithdrawn,
  TurnStarted,
  TurnEnded,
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

export const StoredAgentEventVersions: { readonly [Type in AgentEvent["_tag"]]: number } = {
  session_started: 1,
  session_renamed: 1,
  message_sent: 1,
  message_withdrawn: 1,
  turn_started: 1,
  turn_ended: 1,
  step_started: 1,
  step_output: 1,
  step_tool_call: 1,
  step_ended: 1,
  tool_call_started: 1,
  tool_call_ended: 1,
  compaction_started: 1,
  compaction_ended: 1,
}

export const StoredAgentEvents: {
  readonly [Type in AgentEvent["_tag"]]: Schema.Schema<Extract<AgentEvent, { _tag: Type }>, { readonly version: number; readonly value: unknown }>
} = {
  session_started: versioned({ version: StoredAgentEventVersions.session_started, schema: SessionStarted }),
  session_renamed: versioned({ version: StoredAgentEventVersions.session_renamed, schema: SessionRenamed }),
  message_sent: versioned({ version: StoredAgentEventVersions.message_sent, schema: MessageSent }),
  message_withdrawn: versioned({ version: StoredAgentEventVersions.message_withdrawn, schema: MessageWithdrawn }),
  turn_started: versioned({ version: StoredAgentEventVersions.turn_started, schema: TurnStarted }),
  turn_ended: versioned({ version: StoredAgentEventVersions.turn_ended, schema: TurnEnded }),
  step_started: versioned({ version: StoredAgentEventVersions.step_started, schema: StepStarted }),
  step_output: versioned({ version: StoredAgentEventVersions.step_output, schema: StepOutput }),
  step_tool_call: versioned({ version: StoredAgentEventVersions.step_tool_call, schema: StepToolCall }),
  step_ended: versioned({ version: StoredAgentEventVersions.step_ended, schema: StepEnded }),
  tool_call_started: versioned({ version: StoredAgentEventVersions.tool_call_started, schema: ToolCallStarted }),
  tool_call_ended: versioned({ version: StoredAgentEventVersions.tool_call_ended, schema: ToolCallEnded }),
  compaction_started: versioned({ version: StoredAgentEventVersions.compaction_started, schema: CompactionStarted }),
  compaction_ended: versioned({ version: StoredAgentEventVersions.compaction_ended, schema: CompactionEnded }),
}

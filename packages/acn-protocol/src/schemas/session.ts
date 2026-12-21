import { Schema } from "effect"
import { JsonValueSchema } from "./json"
import { optional, tagged } from "./codec"
import { UserPart } from "./agent-event"
import { SessionId } from "./identifier"
import { SessionView } from "./transcript"
export { SessionConfig } from "./transcript"

// A session's watch stream and its errors. Each error owns its text, so the server and every client
// say the same thing.

const PatchPath = Schema.Array(Schema.Union(Schema.String, Schema.Number))

export const PatchOp = Schema.Union(
  Schema.Struct({ op: Schema.Literal("replace"), path: PatchPath, value: JsonValueSchema }),
  Schema.Struct({ op: Schema.Literal("add"), path: PatchPath, value: JsonValueSchema }),
  Schema.Struct({ op: Schema.Literal("remove"), path: PatchPath }),
  Schema.Struct({ op: Schema.Literal("move"), from: PatchPath, to: PatchPath }),
)
export type PatchOp = typeof PatchOp.Type

/** A watcher receives the view as it is, then one patch batch per settlement, until the session is removed. */
export const SessionWatchEvent = Schema.Union(
  tagged("state", { view: SessionView }),
  tagged("patch", { ops: Schema.Array(PatchOp) }),
  tagged("removed", {}),
)
export type SessionWatchEvent = typeof SessionWatchEvent.Type

/** What a withdrawn message gives back to the composer. */
export const WithdrawnMessage = Schema.Struct({
  parts: Schema.Array(UserPart),
})
export type WithdrawnMessage = typeof WithdrawnMessage.Type

export const ToolOutputPage = Schema.Struct({
  text: Schema.String,
  offset: Schema.NonNegativeInt,
  totalLines: Schema.NonNegativeInt,
})
export type ToolOutputPage = typeof ToolOutputPage.Type

export const BlobBytes = Schema.Struct({
  mediaType: Schema.String,
  data: Schema.String,
})
export type BlobBytes = typeof BlobBytes.Type

export class SessionNotFound extends Schema.TaggedError<SessionNotFound>()("SessionNotFound", {
  sessionId: SessionId,
}) {
  get message() {
    return "This conversation no longer exists."
  }
}

export const InvalidSessionReason = Schema.Literal(
  "model_unavailable",
  "model_without_tools",
  "reasoning_unsupported",
  "ids_in_use",
  "no_such_message",
  "not_pending",
  "title_changed",
  "config_changed",
  "blob_rejected",
  "no_such_output",
  "invalid_working_directory",
)
export type InvalidSessionReason = typeof InvalidSessionReason.Type

const invalidRequests: { readonly [Reason in InvalidSessionReason]: string } = {
  model_unavailable: "This model is unavailable. Choose an installed model.",
  model_without_tools: "This model cannot use tools, so it cannot run the agent. Choose another model.",
  reasoning_unsupported: "This model does not support that reasoning level.",
  ids_in_use: "These IDs were already used for other messages.",
  no_such_message: "This conversation has no such message.",
  not_pending: "This message was already delivered.",
  config_changed: "Chat settings changed elsewhere.",
  title_changed: "This conversation was renamed meanwhile. Rename it again from its current title.",
  blob_rejected: "A file could not be added to this message.",
  no_such_output: "This saved output is unavailable.",
  invalid_working_directory: "Choose an existing folder that Magnitude can access.",
}

export const SessionConfigAck = Schema.Struct({ sessionId: SessionId, revision: Schema.NonNegativeInt })
export type SessionConfigAck = typeof SessionConfigAck.Type

export class InvalidSessionRequest extends Schema.TaggedError<InvalidSessionRequest>()("InvalidSessionRequest", {
  reason: InvalidSessionReason,
  currentConfig: Schema.optional(SessionConfigAck),
  detail: optional(Schema.String),
}) {
  get message() {
    return invalidRequests[this.reason]
  }
}

export const SessionStorageFailure = Schema.Literal("unavailable", "unreadable", "unwritable", "newer_version", "unrecognized_format")
export type SessionStorageFailure = typeof SessionStorageFailure.Type

const storageFailures: { readonly [Failure in SessionStorageFailure]: string } = {
  unavailable: "Conversation history could not be read or saved. Check access to the Magnitude data folder.",
  unreadable: "Conversation history could not be read.",
  unwritable: "This change could not be saved to conversation history.",
  newer_version: "This conversation was saved by a newer Magnitude version. Update Magnitude to open it.",
  unrecognized_format: "This conversation's file is not in a format Magnitude recognizes.",
}

export class SessionStorageFailed extends Schema.TaggedError<SessionStorageFailed>()("SessionStorageFailed", {
  reason: SessionStorageFailure,
}) {
  get message() {
    return storageFailures[this.reason]
  }
}

export const ModelDefaultsFailure = Schema.Literal("unreadable", "unwritable")
export type ModelDefaultsFailure = typeof ModelDefaultsFailure.Type

const modelDefaultsFailures: { readonly [Failure in ModelDefaultsFailure]: string } = {
  unreadable: "Saved model defaults could not be read. Check access to the Magnitude configuration.",
  unwritable: "Model defaults could not be saved. Check access to the Magnitude configuration and try again.",
}

export class ModelDefaultsFailed extends Schema.TaggedError<ModelDefaultsFailed>()("ModelDefaultsFailed", {
  reason: ModelDefaultsFailure,
}) {
  get message() {
    return modelDefaultsFailures[this.reason]
  }
}

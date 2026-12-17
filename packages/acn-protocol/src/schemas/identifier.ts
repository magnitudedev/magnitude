import { Effect, Schema } from "effect"
import { createId } from "@magnitudedev/generate-id"

// IDs come from the repo's generator (cuid2, 12 characters) and carry no order: transcripts order
// by log position and sessions by activity. Stored IDs are checked for structure only, so the
// generator can change without invalidating stored events.

export const SessionId = Schema.NonEmptyString.pipe(Schema.brand("SessionId"))
export type SessionId = typeof SessionId.Type

/** A user message or a response, since a response is an assistant message. */
export const MessageId = Schema.NonEmptyString.pipe(Schema.brand("MessageId"))
export type MessageId = typeof MessageId.Type

export const TurnId = Schema.NonEmptyString.pipe(Schema.brand("TurnId"))
export type TurnId = typeof TurnId.Type

export const StepId = Schema.NonEmptyString.pipe(Schema.brand("StepId"))
export type StepId = typeof StepId.Type

export const ToolCallId = Schema.NonEmptyString.pipe(Schema.brand("ToolCallId"))
export type ToolCallId = typeof ToolCallId.Type

export const CompactionId = Schema.NonEmptyString.pipe(Schema.brand("CompactionId"))
export type CompactionId = typeof CompactionId.Type

/** An opaque ID for a session-owned file in `sessions/<sessionId>/blobs/<blobId>`. */
export const BlobId = Schema.NonEmptyString.pipe(Schema.brand("BlobId"))
export type BlobId = typeof BlobId.Type

export const generateSessionId: Effect.Effect<SessionId> = Effect.sync(() => SessionId.make(createId()))
export const generateMessageId: Effect.Effect<MessageId> = Effect.sync(() => MessageId.make(createId()))
export const generateTurnId: Effect.Effect<TurnId> = Effect.sync(() => TurnId.make(createId()))
export const generateStepId: Effect.Effect<StepId> = Effect.sync(() => StepId.make(createId()))
export const generateToolCallId: Effect.Effect<ToolCallId> = Effect.sync(() => ToolCallId.make(createId()))
export const generateCompactionId: Effect.Effect<CompactionId> = Effect.sync(() => CompactionId.make(createId()))
export const generateBlobId: Effect.Effect<BlobId> = Effect.sync(() => BlobId.make(createId()))

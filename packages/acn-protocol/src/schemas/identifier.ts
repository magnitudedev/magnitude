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

/** An image or document stored with a session message. */
export const AttachmentId = Schema.NonEmptyString.pipe(Schema.brand("AttachmentId"))
export type AttachmentId = typeof AttachmentId.Type

/** A client's Stop, so a repeated Stop finds its own effect instead of stopping a later turn. */
export const StopId = Schema.NonEmptyString.pipe(Schema.brand("StopId"))
export type StopId = typeof StopId.Type

export const generateSessionId: Effect.Effect<SessionId> = Effect.sync(() => SessionId.make(createId()))
export const generateMessageId: Effect.Effect<MessageId> = Effect.sync(() => MessageId.make(createId()))
export const generateStopId: Effect.Effect<StopId> = Effect.sync(() => StopId.make(createId()))
export const generateTurnId: Effect.Effect<TurnId> = Effect.sync(() => TurnId.make(createId()))
export const generateStepId: Effect.Effect<StepId> = Effect.sync(() => StepId.make(createId()))
export const generateToolCallId: Effect.Effect<ToolCallId> = Effect.sync(() => ToolCallId.make(createId()))
export const generateCompactionId: Effect.Effect<CompactionId> = Effect.sync(() => CompactionId.make(createId()))
export const generateAttachmentId: Effect.Effect<AttachmentId> = Effect.sync(() => AttachmentId.make(createId()))

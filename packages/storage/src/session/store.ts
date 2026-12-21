import type { PlatformError } from "@effect/platform/Error"
import { Context, Data, type Effect, Option, type ParseResult, Schema } from "effect"
import type { EventStore } from "@magnitudedev/event-engine"
import type { SessionConfig } from "@magnitudedev/acn-protocol/schemas/transcript"
import type { AgentEvent } from "@magnitudedev/acn-protocol/schemas/agent-event"
import { SessionId, TurnId } from "@magnitudedev/acn-protocol/schemas/identifier"
import { DirectoryPathSchema } from "@magnitudedev/acn-protocol/schemas/paths"
import type { SqliteCheckpointIncomplete, SqliteWalRefused } from "../sqlite/database"
import type { SqliteDriverError } from "../sqlite/driver"

/** A session's file could not be opened, read or written, or its folder could not be read or removed. */
export class SessionStoreUnavailable extends Data.TaggedError("SessionStoreUnavailable")<{
  readonly cause: SqliteDriverError | SqliteWalRefused | SqliteCheckpointIncomplete | PlatformError
}> {}

/** The schema version of a session file's format, the file's `user_version` (see `store-live.ts`). */
export const sessionStoreVersion = 2

export interface SessionFileFormat {
  readonly version: number
  readonly tables: ReadonlyArray<string>
}

export type SessionIncompatibility =
  | { readonly _tag: "NotADatabase" }
  | { readonly _tag: "NewerConfig" }
  | { readonly _tag: "Format"; readonly format: SessionFileFormat }
  | { readonly _tag: "NewerEvent"; readonly eventType: string; readonly version: number }

/** The file is not a session file of this format or an earlier one, or contains events from a newer version. */
export class SessionStoreIncompatible extends Data.TaggedError("SessionStoreIncompatible")<{
  readonly reason: SessionIncompatibility
}> {
  override get message(): string {
    switch (this.reason._tag) {
      case "NotADatabase":
        return "Not a session file: not a SQLite database"
      case "Format": {
        const { version, tables } = this.reason.format
        return `Not a session file of this format or an earlier one: version ${version}, tables ${tables.length === 0 ? "none" : tables.join(", ")}`
      }
      case "NewerConfig":
        return "Session contains settings from a newer Magnitude version"
      case "NewerEvent":
        return `Session contains an event from a newer Magnitude version: ${this.reason.eventType} v${this.reason.version}`
    }
  }

  get newer(): boolean {
    switch (this.reason._tag) {
      case "NotADatabase":
        return false
      case "Format":
        return this.reason.format.version > sessionStoreVersion
      case "NewerConfig":
      case "NewerEvent":
        return true
    }
  }
}

/** Stored data does not decode. */
export class SessionStoreCorrupt extends Data.TaggedError("SessionStoreCorrupt")<{
  readonly cause: ParseResult.ParseError
}> {}

/** A value to store does not encode: it breaks a refinement its type does not express. */
export class SessionStoreRejected extends Data.TaggedError("SessionStoreRejected")<{
  readonly cause: ParseResult.ParseError
}> {}

/** Another writer changed the selections before this transaction could commit. */
export class SessionConfigConflict extends Data.TaggedError("SessionConfigConflict")<{
  readonly current: SessionConfig
}> {}

const sessionStoreErrors = [SessionConfigConflict, SessionStoreUnavailable, SessionStoreIncompatible, SessionStoreCorrupt, SessionStoreRejected] as const

export type SessionStoreError = InstanceType<(typeof sessionStoreErrors)[number]>

export const isSessionStoreError = (value: unknown): value is SessionStoreError =>
  sessionStoreErrors.some((error) => value instanceof error)

/** A session's record: its identity, title, working folder, creation, and cached log metadata. */
export const SessionRecord = Schema.Struct({
  id: SessionId,
  title: Schema.String,
  cwd: DirectoryPathSchema,
  time: Schema.Struct({ created: Schema.DateTimeUtcFromNumber, updated: Schema.DateTimeUtcFromNumber }),
  messageCount: Schema.NonNegativeInt,
  replyId: Schema.optional(TurnId),
})
export type SessionRecord = typeof SessionRecord.Type

/**
 * Every session's log and record, one SQLite file each at `<storage root>/sessions/<id>/events.sqlite`,
 * beside the session's own files. A session's record is its file's one-row `meta` table, created by
 * the commit of its first event and updated in the transaction of every commit, so a session has a
 * record exactly while it has a log.
 */
export interface SessionStore {
  readonly session: (id: SessionId) => Pick<EventStore<AgentEvent, SessionStoreError>, "read"> & {
    readonly commit: (events: readonly AgentEvent[], send?: { readonly expectedRevision: number; readonly config: SessionConfig }) => Effect.Effect<void, SessionStoreError>
  }
  readonly getConfig: (id: SessionId) => Effect.Effect<SessionConfig, SessionStoreError>
  readonly setConfig: (id: SessionId, config: SessionConfig) => Effect.Effect<void, SessionStoreError>
  /** The session's folder, for the files it keeps beside its log. */
  readonly directory: (id: SessionId) => string
  readonly record: (id: SessionId) => Effect.Effect<Option.Option<SessionRecord>, SessionStoreError>
  /** Records by latest activity, most recent first. A session whose file cannot be read is left out and logged. */
  readonly page: (p: { readonly offset: number; readonly limit: number }) => Effect.Effect<ReadonlyArray<SessionRecord>, SessionStoreError>
  /** Closes the session's file and deletes its folder. Deleting a session that does not exist does nothing. */
  readonly delete: (id: SessionId) => Effect.Effect<void, SessionStoreError>
}
export const SessionStore = Context.GenericTag<SessionStore>("@magnitudedev/storage/SessionStore")

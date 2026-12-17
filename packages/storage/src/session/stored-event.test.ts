import { DateTime, Effect, Either, Option, Schema } from "effect"
import { describe, expect, it } from "vitest"
import type { AgentEvent } from "@magnitudedev/acn-protocol/schemas/agent-event"
import { MessageId } from "@magnitudedev/acn-protocol/schemas/identifier"
import { decodeStoredEventRow, StoredAgentEvent } from "./stored-event"

describe("StoredAgentEvent forward compatibility", () => {
  it("round-trips a known v1 event cleanly", async () => {
    const event: AgentEvent = {
      _tag: "message_sent",
      time: DateTime.unsafeMake(1700000000000),
      messageId: MessageId.make("m1"),
      parts: [{ _tag: "text", text: "Hello" }],
    }
    const row = await Effect.runPromise(Schema.encode(StoredAgentEvent)(event))
    expect(row.type).toBe("message_sent")
    expect(row.version).toBe(1)
    expect(row.created_at).toBe(1700000000000)

    const decoded = await Effect.runPromise(decodeStoredEventRow(row))
    expect(decoded).toEqual(event)
  })

  it("classifies unknown event types as read-only SessionStoreIncompatible (newer: true)", async () => {
    const result = await Effect.runPromise(
      Effect.either(
        decodeStoredEventRow({
          type: "future_event_type",
          version: 1,
          created_at: 1700000000000,
          data: JSON.stringify({ foo: "bar" }),
        }),
      ),
    )
    expect(Either.isLeft(result)).toBe(true)
    if (Either.isLeft(result)) {
      expect(result.left._tag).toBe("SessionStoreIncompatible")
      if (result.left._tag === "SessionStoreIncompatible") {
        expect(result.left.newer).toBe(true)
      }
    }
  })

  it("classifies schema versions newer than current as SessionStoreIncompatible (newer: true)", async () => {
    const result = await Effect.runPromise(
      Effect.either(
        decodeStoredEventRow({
          type: "session_started",
          version: 2,
          created_at: 1700000000000,
          data: JSON.stringify({ extraFutureField: true }),
        }),
      ),
    )
    expect(Either.isLeft(result)).toBe(true)
    if (Either.isLeft(result)) {
      expect(result.left._tag).toBe("SessionStoreIncompatible")
      if (result.left._tag === "SessionStoreIncompatible") {
        expect(result.left.newer).toBe(true)
      }
    }
  })

  it("rejects excess fields on known (type, version) as SessionStoreCorrupt", async () => {
    const result = await Effect.runPromise(
      Effect.either(
        decodeStoredEventRow({
          type: "session_started",
          version: 1,
          created_at: 1700000000000,
          data: JSON.stringify({ unexpectedField: "nope" }),
        }),
      ),
    )
    expect(Either.isLeft(result)).toBe(true)
    if (Either.isLeft(result)) {
      expect(result.left._tag).toBe("SessionStoreCorrupt")
    }
  })

  it("rejects malformed payloads for known (type, version) as SessionStoreCorrupt", async () => {
    const result = await Effect.runPromise(
      Effect.either(
        decodeStoredEventRow({
          type: "session_renamed",
          version: 1,
          created_at: 1700000000000,
          data: JSON.stringify({ title: 12345 }),
        }),
      ),
    )
    expect(Either.isLeft(result)).toBe(true)
    if (Either.isLeft(result)) {
      expect(result.left._tag).toBe("SessionStoreCorrupt")
    }
  })
})

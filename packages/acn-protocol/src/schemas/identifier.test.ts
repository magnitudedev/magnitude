import { Effect, Schema } from "effect"
import { describe, expect, it } from "vitest"
import { BlobId, generateBlobId, generateMessageId, generateSessionId, isSafePathSegment, MessageId, SessionId } from "./identifier"

const UNSAFE_SEGMENTS = [
  "",
  ".",
  "..",
  "../config.json",
  "..\\auth.json",
  "a/b",
  "a\\b",
  "/etc/passwd",
  "bad\0id",
  "line\nbreak",
  "C:evil",
  "name:stream",
]

describe("identifiers", () => {
  it("generates the repo's 12-character IDs", () => {
    const session = Effect.runSync(generateSessionId)
    const message = Effect.runSync(generateMessageId)
    const blob = Effect.runSync(generateBlobId)
    expect(session).toMatch(/^[a-z][0-9a-z]{11}$/)
    expect(message).toMatch(/^[a-z][0-9a-z]{11}$/)
    expect(blob).toMatch(/^[a-z][0-9a-z]{11}$/)
    expect(Schema.is(SessionId)(session)).toBe(true)
    expect(Schema.is(MessageId)(message)).toBe(true)
    expect(Schema.is(BlobId)(blob)).toBe(true)
  })

  it("accepts any non-empty ID, so stored IDs outlive a generator change", () => {
    expect(Schema.is(MessageId)("short")).toBe(true)
    expect(Schema.is(MessageId)("")).toBe(false)
    expect(Schema.is(SessionId)("session-1.v2")).toBe(true)
    expect(Schema.is(BlobId)("blob_1.v2")).toBe(true)
    expect(isSafePathSegment("session-1.v2")).toBe(true)
  })

  it("rejects traversal and unsafe path segments for SessionId and BlobId", () => {
    for (const unsafe of UNSAFE_SEGMENTS) {
      expect(isSafePathSegment(unsafe), `isSafePathSegment(${unsafe})`).toBe(false)
      expect(Schema.is(SessionId)(unsafe), `SessionId(${unsafe})`).toBe(false)
      expect(Schema.is(BlobId)(unsafe), `BlobId(${unsafe})`).toBe(false)
    }
  })

  it("does not repeat", () => {
    const ids = new Set(Array.from({ length: 1_000 }, () => Effect.runSync(generateMessageId)))
    expect(ids.size).toBe(1_000)
  })
})

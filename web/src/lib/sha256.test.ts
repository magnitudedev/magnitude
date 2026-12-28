import { createHash } from "node:crypto"
import { describe, expect, it } from "vitest"
import { sha256 } from "./sha256"

describe("sha256", () => {
  // The daemon compares this against its own node:crypto digest to detect a file changed on disk.
  it.each(["", "a\r\nb\r\n", "caf\u00e9 \u{1f680}", "x".repeat(100_000)])("matches the daemon's digest", (text) => {
    expect(sha256(text)).toBe(createHash("sha256").update(text, "utf8").digest("hex"))
  })
})

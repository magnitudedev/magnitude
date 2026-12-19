import { describe, expect, it } from "vitest"
import { Option } from "effect"
import { parseTimeString } from "../src/tools"

const at = (time: string, timezone: string, now: string) =>
  Option.getOrThrow(parseTimeString(time, timezone, new Date(now))).toISOString()

describe("parseTimeString", () => {
  it("resolves the wall clock in the given timezone, not the process timezone", () => {
    // Tokyo is UTC+9 all year: 14:00 there is 05:00Z.
    expect(at("14:00:00", "Asia/Tokyo", "2026-06-15T00:00:00Z")).toBe("2026-06-15T05:00:00.000Z")
    // Kolkata is UTC+5:30: 14:00 there is 08:30Z.
    expect(at("14:00:00", "Asia/Kolkata", "2026-06-15T00:00:00Z")).toBe("2026-06-15T08:30:00.000Z")
  })

  it("uses the offset in effect on that date", () => {
    // New York is UTC-5 in December and UTC-4 in July.
    expect(at("14:00:00", "America/New_York", "2026-12-19T12:00:00Z")).toBe("2026-12-19T19:00:00.000Z")
    expect(at("14:00:00", "America/New_York", "2026-07-15T12:00:00Z")).toBe("2026-07-15T18:00:00.000Z")
  })

  it("uses the date in the given timezone", () => {
    // 2026-06-15T20:00Z is already the 16th in Tokyo.
    expect(at("00:30:00", "Asia/Tokyo", "2026-06-15T20:00:00Z")).toBe("2026-06-15T15:30:00.000Z")
  })

  it("rejects malformed and out-of-range times", () => {
    expect(Option.isNone(parseTimeString("25:00:00", "UTC"))).toBe(true)
    expect(Option.isNone(parseTimeString("12:60:00", "UTC"))).toBe(true)
    expect(Option.isNone(parseTimeString("12:00", "UTC"))).toBe(true)
  })
})

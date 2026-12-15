import { describe, expect, it } from "bun:test"
import { formatContextArgument } from "./context-format"

describe("formatContextArgument", () => {
  it("uses k/m suffixes only for exact binary multiples and exact integers otherwise", () => {
    expect(formatContextArgument(4_096)).toBe("4k")
    expect(formatContextArgument(32_768)).toBe("32k")
    expect(formatContextArgument(65_536)).toBe("64k")
    expect(formatContextArgument(128_000)).toBe("125k")
    expect(formatContextArgument(131_072)).toBe("128k")
    expect(formatContextArgument(1_048_576)).toBe("1m")
    expect(formatContextArgument(2_097_152)).toBe("2m")

    expect(formatContextArgument(100_000)).toBe("100000")
    expect(formatContextArgument(131_000)).toBe("131000")
    expect(formatContextArgument(200_000)).toBe("200000")
    expect(formatContextArgument(1_000_000)).toBe("1000000")
    expect(formatContextArgument(0)).toBe("0")
  })
})

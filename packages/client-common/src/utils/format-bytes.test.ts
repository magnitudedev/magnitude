import { describe, expect, it } from "vitest"
import {
  formatContext,
  formatContextArgument,
  formatMemoryCapacity,
  formatMemorySize,
  formatStorageSize,
  formatTransferRate,
} from "./format-bytes"

describe("byte formatting", () => {
  it("formats memory in the same decimal units as storage", () => {
    expect(formatMemorySize(3.4 * 1000 ** 3)).toBe("3.4 GB")
    expect(formatMemorySize(16 * 1000 ** 3)).toBe("16 GB")
    expect(formatMemorySize(512 * 1000 ** 3)).toBe("512 GB")
    expect(formatMemorySize(768 * 1000 ** 2)).toBe("768 MB")
    expect(formatMemorySize(2 * 1000 ** 4)).toBe("2 TB")
    const bytes = 34.5 * 1024 ** 3
    expect(formatMemorySize(bytes)).toBe("37 GB")
    expect(formatMemorySize(bytes)).toBe(formatStorageSize(bytes))
  })

  it("rounds minimum requirements upward", () => {
    expect(formatMemorySize(2 * 1000 ** 3 + 1, { rounding: "up" })).toBe("2.1 GB")
  })

  it("formats storage sizes with adaptive decimal units", () => {
    expect(formatStorageSize(500)).toBe("500 B")
    expect(formatStorageSize(100_000)).toBe("100 KB")
    expect(formatStorageSize(12_500_000)).toBe("12.5 MB")
    expect(formatStorageSize(2.07 * 1024 ** 3)).toBe("2.22 GB")
    expect(formatStorageSize(750_000_000)).toBe("750 MB")
    expect(formatStorageSize(2_000_000_000_000)).toBe("2 TB")
    expect(formatStorageSize(3_000_000_000_000_000)).toBe("3 PB")
  })

  it("supports context-specific minimum precision from a selected unit", () => {
    const options = {
      minimumFractionDigits: { digits: 2 as const, fromUnit: "GB" as const },
    }
    expect(formatStorageSize(750_000_000, options)).toBe("750 MB")
    expect(formatStorageSize(999_999_999, options)).toBe("1.00 GB")
    expect(formatStorageSize(1_800_000_000, options)).toBe("1.80 GB")
    expect(formatStorageSize(20_000_000_000, options)).toBe("20.00 GB")
    expect(formatStorageSize(2_000_000_000_000, options)).toBe("2.00 TB")
  })

  it("promotes values that round across a unit boundary", () => {
    expect(formatStorageSize(999_999)).toBe("1 MB")
    expect(formatMemorySize(1000 ** 3 - 1, { rounding: "up" })).toBe("1 GB")
  })

  it("formats transfer rates with decimal megabytes", () => {
    expect(formatTransferRate(12_500_000)).toBe("13 MB/s")
  })

  it("formats memory capacity in the binary units hardware is sold in", () => {
    expect(formatMemoryCapacity(64 * 1024 ** 3)).toBe("64 GB")
    expect(formatMemoryCapacity(24 * 1024 ** 3)).toBe("24 GB")
    expect(formatMemoryCapacity(7.5 * 1024 ** 3)).toBe("7.5 GB")
    expect(formatMemoryCapacity(1024 ** 4)).toBe("1 TB")
  })

  it("formats context arguments with binary suffixes only for exact binary multiples (#589)", () => {
    expect(formatContext(32_768)).toBe("32K")
    expect(formatContextArgument(32_768)).toBe("32k")
    expect(formatContext(131_072)).toBe("128K")
    expect(formatContextArgument(131_072)).toBe("128k")
    expect(formatContext(1_048_576)).toBe("1M")
    expect(formatContextArgument(1_048_576)).toBe("1m")
    expect(formatContext(128_000)).toBe("125K")
    expect(formatContextArgument(128_000)).toBe("125k")

    // Non-binary rungs keep readable display labels while CLI args stay exact integers.
    expect(formatContext(131_000)).toBe("131K")
    expect(formatContextArgument(131_000)).toBe("131000")
    expect(formatContext(100_000)).toBe("100K")
    expect(formatContextArgument(100_000)).toBe("100000")
    expect(formatContext(1_000_000)).toBe("1000K")
    expect(formatContextArgument(1_000_000)).toBe("1000000")
  })
})

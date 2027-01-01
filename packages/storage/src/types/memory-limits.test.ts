import { describe, expect, it } from "vitest"
import { Option, Schema } from "effect"
import {
  MagnitudeConfigSchema,
  normalizeMemoryLimitsConfig,
  parseMemorySizeBytes,
} from "./config"

const GIB = 1024 ** 3
const MIB = 1024 ** 2

describe("memoryLimits config schema and helpers", () => {
  it("omits memoryLimits cleanly when automatic (100% no-op)", () => {
    expect(Option.isNone(normalizeMemoryLimitsConfig(undefined))).toBe(true)
    expect(Option.isNone(normalizeMemoryLimitsConfig({}))).toBe(true)
    expect(Option.isNone(normalizeMemoryLimitsConfig({ host: {}, vram: { reserveBytes: 0 }, devices: {} }))).toBe(true)

    const encoded = Schema.encodeSync(MagnitudeConfigSchema)({
      autoDownloadUpdates: Option.none(),
      pinnedVersion: Option.none(),
      appearance: Option.none(),
      accentHue: Option.none(),
      uiZoom: Option.none(),
      chatFontSize: Option.none(),
      modelsDirectory: Option.none(),
      devices: Option.none(),
      modelIdleTimeoutMinutes: Option.none(),
      memoryLimits: Option.none(),
      network: Option.none(),
      inference: Option.none(),
      models: Option.none(),
      defaultChatMode: Option.none(),
      maxToolCallsPerTurn: Option.none(),
      chatInstructions: Option.none(),
      chatSystemPrompt: Option.none(),
      chatModelDefaults: Option.none(),
      onboarding: Option.none(),
      recentMentions: Option.none(),
      skills: Option.none(),
    })
    expect("memoryLimits" in encoded).toBe(false)
  })

  it("round-trips flat host, vram, and per-device memoryLimits config", () => {
    const input = {
      memoryLimits: {
        host: { maxBytes: 44 * GIB },
        vram: { maxBytes: 16 * GIB },
        devices: {
          "uuid:8f1c3a00000000000000000000000001": { maxBytes: 12 * GIB, reserveBytes: 2 * GIB },
        },
      },
    }
    const decoded = Schema.decodeUnknownSync(MagnitudeConfigSchema)(input)
    expect(Option.isSome(decoded.memoryLimits)).toBe(true)
    if (Option.isSome(decoded.memoryLimits)) {
      expect(decoded.memoryLimits.value).toEqual(input.memoryLimits)
    }
    const encoded = Schema.encodeSync(MagnitudeConfigSchema)(decoded)
    expect(encoded.memoryLimits).toEqual(input.memoryLimits)
  })

  it("normalizes keys and strips empty device entries while preserving disabled GPU overrides", () => {
    const normalized = normalizeMemoryLimitsConfig({
      host: { maxBytes: 32 * GIB, reserveBytes: 0 },
      devices: {
        "uuid:b": { maxBytes: 8 * GIB },
        "uuid:a": {},
        "uuid:c": { reserveBytes: 2 * GIB },
      },
    })
    expect(Option.isSome(normalized)).toBe(true)
    expect(Option.getOrUndefined(normalized)).toEqual({
      host: { maxBytes: 32 * GIB },
      devices: {
        "uuid:b": { maxBytes: 8 * GIB },
        "uuid:c": { reserveBytes: 2 * GIB },
      },
    })
  })

  it("parses human memory sizes and raw byte counts", () => {
    expect(Option.getOrNull(parseMemorySizeBytes("44G"))).toBe(44 * GIB)
    expect(Option.getOrNull(parseMemorySizeBytes("16GiB"))).toBe(16 * GIB)
    expect(Option.getOrNull(parseMemorySizeBytes("1.5GB"))).toBe(Math.round(1.5 * GIB))
    expect(Option.getOrNull(parseMemorySizeBytes("512M"))).toBe(512 * MIB)
    expect(Option.getOrNull(parseMemorySizeBytes("47244640256"))).toBe(47244640256)
    expect(Option.getOrNull(parseMemorySizeBytes("0"))).toBe(0)
    expect(Option.isNone(parseMemorySizeBytes(""))).toBe(true)
    expect(Option.isNone(parseMemorySizeBytes("-4G"))).toBe(true)
    expect(Option.isNone(parseMemorySizeBytes("abc"))).toBe(true)
    expect(Option.isNone(parseMemorySizeBytes("12XB"))).toBe(true)
  })
})

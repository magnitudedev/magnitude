import { Option, Schema } from "effect"
import { describe, expect, it } from "vitest"
import {
  CHAT_FONT_SIZES,
  DEFAULT_CHAT_FONT_SIZE,
  DEFAULT_UI_ZOOM,
  MAX_UI_ZOOM,
  MIN_UI_ZOOM,
  MagnitudeConfigSchema,
  UI_ZOOM_LEVELS,
  formatUiZoomPercent,
  snapUiZoom,
  stepUiZoom,
} from "./config"

const decode = Schema.decodeUnknownSync(MagnitudeConfigSchema)
const decodeEither = Schema.decodeUnknownEither(MagnitudeConfigSchema)
const encode = Schema.encodeSync(MagnitudeConfigSchema)

describe("uiZoom and chatFontSize config schema", () => {
  it("omits uiZoom and chatFontSize when absent from config.json", () => {
    const parsed = decode({})
    expect(Option.isNone(parsed.uiZoom)).toBe(true)
    expect(Option.isNone(parsed.chatFontSize)).toBe(true)
    expect(encode(parsed)).toEqual({})
  })

  it("round-trips every discrete uiZoom level and chatFontSize preset", () => {
    for (const uiZoom of UI_ZOOM_LEVELS) {
      for (const chatFontSize of CHAT_FONT_SIZES) {
        const encoded = encode(decode({ appearance: "dark", uiZoom, chatFontSize }))
        expect(encoded).toEqual({ appearance: "dark", uiZoom, chatFontSize })
      }
    }
  })

  it("snaps hand-edited positive finite uiZoom values to the nearest supported step", () => {
    expect(Option.getOrUndefined(decode({ uiZoom: 1.24 }).uiZoom)).toBe(1.2)
    expect(Option.getOrUndefined(decode({ uiZoom: 1.26 }).uiZoom)).toBe(1.3)
    expect(Option.getOrUndefined(decode({ uiZoom: 0.4 }).uiZoom)).toBe(MIN_UI_ZOOM)
    expect(Option.getOrUndefined(decode({ uiZoom: 2.5 }).uiZoom)).toBe(MAX_UI_ZOOM)
    expect(snapUiZoom(Number.NaN)).toBe(DEFAULT_UI_ZOOM)
  })

  it("rejects non-numeric or non-positive uiZoom and unknown chatFontSize values", () => {
    for (const invalid of ["100%", 0, -1, null, true]) {
      expect(decodeEither({ uiZoom: invalid })._tag).toBe("Left")
    }
    for (const invalid of ["tiny", "huge", 16, null]) {
      expect(decodeEither({ chatFontSize: invalid })._tag).toBe("Left")
    }
  })

  it("steps uiZoom discretely with boundary clamping and formats percentages cleanly", () => {
    expect(DEFAULT_UI_ZOOM).toBe(1)
    expect(DEFAULT_CHAT_FONT_SIZE).toBe("default")
    expect(stepUiZoom(1, "in")).toBe(1.1)
    expect(stepUiZoom(1.1, "in")).toBe(1.2)
    expect(stepUiZoom(MAX_UI_ZOOM, "in")).toBe(MAX_UI_ZOOM)
    expect(stepUiZoom(1, "out")).toBe(0.9)
    expect(stepUiZoom(MIN_UI_ZOOM, "out")).toBe(MIN_UI_ZOOM)
    expect(UI_ZOOM_LEVELS.map(formatUiZoomPercent)).toEqual([
      "80%",
      "90%",
      "100%",
      "110%",
      "120%",
      "130%",
      "140%",
      "150%",
    ])
  })
})

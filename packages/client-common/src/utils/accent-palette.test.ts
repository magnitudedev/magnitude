import { describe, expect, it } from "vitest"
import { accentPalette, DEFAULT_ACCENT_HUE } from "./accent-palette"
import { blue, slate } from "./palette"

const luminance = (hex: string) => {
  const channel = (offset: number) => {
    const value = Number.parseInt(hex.slice(offset, offset + 2), 16) / 255
    return value <= 0.04045 ? value / 12.92 : ((value + 0.055) / 1.055) ** 2.4
  }
  return 0.2126 * channel(1) + 0.7152 * channel(3) + 0.0722 * channel(5)
}
const contrast = (first: string, second: string) => {
  const [low, high] = [luminance(first), luminance(second)].sort((a, b) => a - b)
  return (high! + 0.05) / (low! + 0.05)
}

describe("accentPalette", () => {
  it("is Magnitude's own palette until a hue is chosen", () => {
    expect(accentPalette(null)).toEqual({ blue, slate, text: slate })
    expect(DEFAULT_ACCENT_HUE).toBe(237)
  })

  it("keeps the contrast of every accent and neutral pair at every hue", () => {
    const original = [...Object.values(blue), ...Object.values(slate), "#ffffff"]
    let worst = 0
    for (let hue = 0; hue < 360; hue++) {
      const palette = accentPalette(hue)
      const shifted = [...Object.values(palette.blue), ...Object.values(palette.slate), "#ffffff"]
      expect(shifted.every(color => /^#[\da-f]{6}$/.test(color))).toBe(true)
      for (let first = 0; first < original.length; first++) {
        for (let second = first + 1; second < original.length; second++) {
          const before = contrast(original[first]!, original[second]!)
          const after = contrast(shifted[first]!, shifted[second]!)
          worst = Math.max(worst, Math.abs(after / before - 1))
        }
      }
    }
    // Only rounding to 8-bit channels remains.
    expect(worst).toBeLessThan(0.02)
  })

  it("keeps text readable and in order at every hue", () => {
    const order = Object.keys(slate).map(Number) as (keyof typeof slate)[]
    for (let hue = 0; hue < 360; hue++) {
      const { blue: accent, slate: neutral, text } = accentPalette(hue)
      for (const ground of ["#ffffff", neutral[50], neutral[100], neutral[200]]) {
        for (const shade of [700, 800, 900] as const) expect(contrast(text[shade], ground)).toBeGreaterThan(4.5)
      }
      for (const ground of [neutral[925], neutral[900], neutral[850], neutral[800], neutral[750]]) {
        for (const shade of [100, 200, 300] as const) expect(contrast(text[shade], ground)).toBeGreaterThan(4.5)
      }
      for (const ground of [accent[400], accent[500]]) expect(contrast(text[925], ground)).toBeGreaterThan(4.5)
      for (const shade of [50, 100, 200, 300, 400, 450, 500, 600, 925] as const) {
        expect(Math.abs(contrast(text[shade], "#ffffff") / contrast(slate[shade], "#ffffff") - 1)).toBeLessThan(0.02)
      }
      for (let index = 1; index < order.length; index++) {
        expect(luminance(text[order[index]!])).toBeLessThan(luminance(text[order[index - 1]!]))
      }
    }
  })

  it("tints near-white and near-black text more than backgrounds of the same shade", () => {
    const spread = (hex: string) => {
      const channels = [1, 3, 5].map(offset => Number.parseInt(hex.slice(offset, offset + 2), 16))
      return Math.max(...channels) - Math.min(...channels)
    }
    const { slate: neutral, text } = accentPalette(310)
    for (const shade of [100, 200, 300, 800, 900] as const) expect(spread(text[shade])).toBeGreaterThan(spread(neutral[shade]))
  })

  it("changes the accent and tints the neutrals", () => {
    const green = accentPalette(145)
    const channels = (hex: string) => [1, 3, 5].map(offset => Number.parseInt(hex.slice(offset, offset + 2), 16))
    for (const color of [green.blue[600], green.slate[800]]) {
      const [red, greenChannel, blueChannel] = channels(color)
      expect(greenChannel).toBeGreaterThan(red!)
      expect(greenChannel).toBeGreaterThan(blueChannel!)
    }
  })
})

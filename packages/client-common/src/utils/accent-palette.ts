import type { AccentPreference } from "@magnitudedev/sdk/desktop-host"
import { blue, slate } from "./palette"

type Rgb = readonly [red: number, green: number, blue: number]
type Scale<Shades> = { readonly [Shade in keyof Shades]: string }

export interface AccentPalette {
  readonly blue: Scale<typeof blue>
  readonly slate: Scale<typeof slate>
  /** The neutrals as text and icons use them. Thin strokes hide a tint that shows on a background, so theirs is stronger. */
  readonly text: Scale<typeof slate>
}

const RADIANS = Math.PI / 180
const SEARCH_STEPS = 20
/** How much of their chroma neutrals keep: at full strength, warm and green hues read as colored, not tinted. */
const NEUTRAL_TINT = 0.5
/** The chroma of neutral text, the same for every shade so that near-white and near-black text show the hue too. */
const TEXT_CHROMA = 0.1
/** How much of its contrast beyond the secondary shade dark text keeps: near-black has no room for a hue. */
const TEXT_EXTRA_CONTRAST = 0.25

const parseHex = (hex: string): Rgb => {
  const channel = (offset: number) => {
    const value = Number.parseInt(hex.slice(offset, offset + 2), 16) / 255
    return value <= 0.04045 ? value / 12.92 : ((value + 0.055) / 1.055) ** 2.4
  }
  return [channel(1), channel(3), channel(5)]
}

const formatHex = (color: Rgb): string => `#${color.map(channel => {
  const value = Math.min(1, Math.max(0, channel))
  const encoded = value <= 0.0031308 ? value * 12.92 : 1.055 * value ** (1 / 2.4) - 0.055
  return Math.round(encoded * 255).toString(16).padStart(2, "0")
}).join("")}`

/** WCAG relative luminance of a linear sRGB color. */
const luminance = ([red, green, blue]: Rgb): number => 0.2126 * red + 0.7152 * green + 0.0722 * blue

/** OKLab's two color axes; their length is the OKLCH chroma and their angle the hue. */
const oklabAxes = ([red, green, blue]: Rgb): readonly [a: number, b: number] => {
  const l = Math.cbrt(0.4122214708 * red + 0.5363325363 * green + 0.0514459929 * blue)
  const m = Math.cbrt(0.2119034982 * red + 0.6806995451 * green + 0.1073969566 * blue)
  const s = Math.cbrt(0.0883024619 * red + 0.2817188376 * green + 0.6299787005 * blue)
  return [
    1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s,
    0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s,
  ]
}

const fromOklch = (lightness: number, chroma: number, hue: number): Rgb => {
  const a = chroma * Math.cos(hue * RADIANS)
  const b = chroma * Math.sin(hue * RADIANS)
  const l = (lightness + 0.3963377774 * a + 0.2158037573 * b) ** 3
  const m = (lightness - 0.1055613458 * a - 0.0638541728 * b) ** 3
  const s = (lightness - 0.0894841775 * a - 1.291485548 * b) ** 3
  return [
    4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
    -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
    -0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s,
  ]
}

const inGamut = (color: Rgb): boolean => color.every(channel => channel >= 0 && channel <= 1)

/** The largest value in `[0, limit]` that `accepts`, which must hold from 0 up to some point. */
const largest = (limit: number, accepts: (value: number) => boolean): number => {
  if (accepts(limit)) return limit
  let low = 0
  let high = limit
  for (let step = 0; step < SEARCH_STEPS; step++) {
    const middle = (low + high) / 2
    if (accepts(middle)) low = middle
    else high = middle
  }
  return low
}

/** What a color becomes at another hue, from its own luminance and chroma. */
interface Tone {
  readonly luminance: number
  readonly chroma: number
}

/** Turns a color to `hue` at the chosen tone, with as much of its chroma as sRGB can show. */
const withHue = (hex: string, hue: number, choose: (own: Tone) => Tone): string => {
  const source = parseHex(hex)
  const { luminance: target, chroma } = choose({ luminance: luminance(source), chroma: Math.hypot(...oklabAxes(source)) })
  const at = (lightness: number): Rgb =>
    fromOklch(lightness, largest(chroma, value => inGamut(fromOklch(lightness, value, hue))), hue)
  return formatHex(at(largest(1, lightness => luminance(at(lightness)) <= target)))
}

const scaleWithHue = <Shades extends Readonly<Record<number, string>>>(shades: Shades, hue: number, choose: (own: Tone) => Tone) =>
  Object.fromEntries(Object.entries(shades).map(([shade, hex]) => [shade, withHue(hex, hue, choose)])) as Scale<Shades>

/** WCAG contrast of a luminance against white. */
const contrastOnWhite = (value: number): number => 1.05 / (value + 0.05)
const SECONDARY_CONTRAST = contrastOnWhite(luminance(parseHex(slate[600])))

/** Lightens text darker than the secondary shade towards it, keeping their order; other text keeps its luminance. */
const textTone = ({ luminance: own }: Tone): Tone => {
  const extra = contrastOnWhite(own) - SECONDARY_CONTRAST
  return { chroma: TEXT_CHROMA, luminance: extra > 0 ? 1.05 / (SECONDARY_CONTRAST + extra * TEXT_EXTRA_CONTRAST) - 0.05 : own }
}

const [defaultA, defaultB] = oklabAxes(parseHex(blue[500]))

/** The hue of Magnitude's own blue, where a hue control rests until the viewer picks one. */
export const DEFAULT_ACCENT_HUE = Math.round(Math.atan2(defaultB, defaultA) / RADIANS + 360) % 360

/**
 * The accent, neutral and text scales for a viewer's accent hue. Contrast depends only on luminance, which
 * every shade keeps except dark primary text, which gives up contrast it has to spare so that its hue shows.
 * The darkest shade colors text on filled buttons, has none to spare, and keeps its own.
 */
export const accentPalette = (accent: AccentPreference): AccentPalette =>
  accent === null ? { blue, slate, text: slate } : {
    blue: scaleWithHue(blue, accent, own => own),
    slate: scaleWithHue(slate, accent, own => ({ ...own, chroma: own.chroma * NEUTRAL_TINT })),
    text: {
      ...scaleWithHue(slate, accent, textTone),
      ...scaleWithHue({ 925: slate[925] }, accent, own => ({ ...own, chroma: TEXT_CHROMA })),
    },
  }

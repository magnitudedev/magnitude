import {
  accentPalette,
  green,
  indigo,
  orange,
  red,
  rose,
  violet,
} from "@magnitudedev/client-common"
import type { AccentPreference } from "@magnitudedev/sdk/desktop-host"

const fixedPalette = {
  green,
  rose,
  violet,
  indigo,
  orange,
  red,
} as const

export const paletteCssVars = (accent: AccentPreference): Readonly<Record<string, string>> =>
  Object.fromEntries(
    Object.entries({ ...accentPalette(accent), ...fixedPalette }).flatMap(([family, shades]) =>
      Object.entries(shades).map(([shade, value]) => [
        `--magnitude-${family}-${shade}`,
        value,
      ])
    )
  )

export const injectPaletteCssVars = (accent: AccentPreference): void => {
  const root = document.documentElement
  for (const [name, value] of Object.entries(paletteCssVars(accent))) {
    root.style.setProperty(name, value)
  }
}

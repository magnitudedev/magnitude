import type { BrowserWindowConstructorOptions } from "electron"
import { accentPalette } from "@magnitudedev/client-common"
import type { AccentPreference } from "@magnitudedev/sdk/desktop-host"

export const WINDOWS_TITLE_BAR_HEIGHT = 48

export const windowControlColors = (dark: boolean, accent: AccentPreference) => {
  const { slate, text } = accentPalette(accent)
  return {
    color: dark ? slate[925] : slate[50],
    symbolColor: dark ? text[200] : text[900],
  }
}

export const windowsTitleBarHeight = (zoom: number = 1) =>
  Math.max(32, Math.round(WINDOWS_TITLE_BAR_HEIGHT * zoom))

export const windowsTitleBarOverlay = (dark: boolean, zoom: number, accent: AccentPreference) => ({
  ...windowControlColors(dark, accent),
  height: windowsTitleBarHeight(zoom),
})

export const windowChrome = (platform: NodeJS.Platform, dark: boolean, zoom: number, accent: AccentPreference): BrowserWindowConstructorOptions =>
  platform === "darwin"
    ? { titleBarStyle: "hidden", trafficLightPosition: { x: 16, y: 18 } }
    : platform === "win32"
      ? { titleBarStyle: "hidden", titleBarOverlay: windowsTitleBarOverlay(dark, zoom, accent), autoHideMenuBar: true }
      : {}

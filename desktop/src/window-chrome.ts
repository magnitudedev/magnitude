import type { BrowserWindowConstructorOptions } from "electron"
import { slate } from "@magnitudedev/client-common"

export const WINDOWS_TITLE_BAR_HEIGHT = 48

export const windowControlColors = (dark: boolean) => ({
  color: dark ? slate[925] : slate[50],
  symbolColor: dark ? slate[200] : slate[900],
})

export const windowsTitleBarHeight = (zoom: number = 1) =>
  Math.max(32, Math.round(WINDOWS_TITLE_BAR_HEIGHT * zoom))

export const windowsTitleBarOverlay = (dark: boolean, zoom: number = 1) => ({
  ...windowControlColors(dark),
  height: windowsTitleBarHeight(zoom),
})

export const windowChrome = (platform: NodeJS.Platform, dark: boolean, zoom: number = 1): BrowserWindowConstructorOptions =>
  platform === "darwin"
    ? { titleBarStyle: "hidden", trafficLightPosition: { x: 16, y: 18 } }
    : platform === "win32"
      ? { titleBarStyle: "hidden", titleBarOverlay: windowsTitleBarOverlay(dark, zoom), autoHideMenuBar: true }
      : {}

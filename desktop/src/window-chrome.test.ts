import { expect, it } from "vitest"
import { windowChrome, windowControlColors, windowsTitleBarHeight, windowsTitleBarOverlay } from "./window-chrome"

it("retains native Mac traffic lights without a separate title bar", () => {
  expect(windowChrome("darwin", true)).toEqual({ titleBarStyle: "hidden", trafficLightPosition: { x: 16, y: 18 } })
})
it("reserves a Windows caption overlay that follows the theme and interface zoom", () => {
  for (const dark of [false, true]) expect(windowChrome("win32", dark)).toEqual({
    titleBarStyle: "hidden", titleBarOverlay: { ...windowControlColors(dark), height: 48 }, autoHideMenuBar: true,
  })
  expect(windowControlColors(true)).not.toEqual(windowControlColors(false))
  expect(windowsTitleBarHeight(0.8)).toBe(38)
  expect(windowsTitleBarHeight(1)).toBe(48)
  expect(windowsTitleBarHeight(1.2)).toBe(58)
  expect(windowsTitleBarHeight(1.5)).toBe(72)
  expect(windowChrome("win32", true, 1.2)).toEqual({
    titleBarStyle: "hidden",
    titleBarOverlay: windowsTitleBarOverlay(true, 1.2),
    autoHideMenuBar: true,
  })
})
it("preserves Linux window-manager decorations", () => {
  expect(windowChrome("linux", false)).toEqual({})
  expect(windowChrome("linux", true)).toEqual({})
})

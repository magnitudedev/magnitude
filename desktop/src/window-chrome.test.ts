import { expect, it } from "vitest"
import { windowChrome, windowControlColors, windowsTitleBarHeight, windowsTitleBarOverlay } from "./window-chrome"

it("retains native Mac traffic lights without a separate title bar", () => {
  expect(windowChrome("darwin", true, 1, null)).toEqual({ titleBarStyle: "hidden", trafficLightPosition: { x: 16, y: 18 } })
})
it("reserves a Windows caption overlay that follows the theme and interface zoom", () => {
  for (const dark of [false, true]) expect(windowChrome("win32", dark, 1, null)).toEqual({
    titleBarStyle: "hidden", titleBarOverlay: { ...windowControlColors(dark, null), height: 48 }, autoHideMenuBar: true,
  })
  expect(windowControlColors(true, null)).not.toEqual(windowControlColors(false, null))
  expect(windowsTitleBarHeight(0.8)).toBe(38)
  expect(windowsTitleBarHeight(1)).toBe(48)
  expect(windowsTitleBarHeight(1.2)).toBe(58)
  expect(windowsTitleBarHeight(1.5)).toBe(72)
  expect(windowChrome("win32", true, 1.2, null)).toEqual({
    titleBarStyle: "hidden",
    titleBarOverlay: windowsTitleBarOverlay(true, 1.2, null),
    autoHideMenuBar: true,
  })
})
it("tints the Windows caption overlay with the accent", () => {
  const overlay = windowsTitleBarOverlay(true, 1, 145)
  expect(overlay).toEqual({ ...windowControlColors(true, 145), height: 48 })
  expect(overlay.color).not.toBe(windowControlColors(true, null).color)
  expect(windowChrome("win32", true, 1, 145)).toMatchObject({ titleBarOverlay: overlay })
})
it("preserves Linux window-manager decorations", () => {
  expect(windowChrome("linux", false, 1, null)).toEqual({})
  expect(windowChrome("linux", true, 1, null)).toEqual({})
})

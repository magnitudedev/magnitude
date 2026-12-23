import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import {
  CHAT_WIDTH_CSS,
  DEFAULT_CHAT_WIDTH,
  DEFAULT_TREE_WIDTH,
  MAX_SIDEBAR_WIDTH,
  MIN_CHAT_WIDTH,
  MIN_SIDEBAR_WIDTH,
  getLayoutPreferences,
  isCustomLayout,
  maxSidebarWidth,
  panelWidth,
  reloadLayoutPreferencesForTest,
  resetWorkspaceLayout,
  setChatWidth,
  setPreferredPanelWidth,
  setSidebarWidth,
  setTreeWidth,
  sidebarWidthFor,
} from "./widths"

const createMemoryStorage = () => {
  const store = new Map<string, string>()
  return {
    getItem: (key: string) => store.get(key) ?? null,
    setItem: (key: string, value: string) => { store.set(key, value) },
    removeItem: (key: string) => { store.delete(key) },
    clear: () => { store.clear() },
  }
}

let storage: ReturnType<typeof createMemoryStorage>

beforeEach(() => {
  storage = createMemoryStorage()
  vi.stubGlobal("localStorage", storage)
  reloadLayoutPreferencesForTest()
})

afterEach(() => {
  vi.unstubAllGlobals()
  reloadLayoutPreferencesForTest()
})

describe("right panel layout", () => {
  it("uses the same default width for the picker and file, with room for Windows controls", () => {
    expect(panelWidth("files", 906, {}, 240)).toBe(444)
    expect(panelWidth("files", 906, {}, 240, 400)).toBe(500)
    expect(panelWidth("files", 1500, {}, 240)).toBe(560)
  })

  it("keeps chat readable after a resize and respects the panel minimum", () => {
    expect(panelWidth("files-tree", 800, { "files-tree": 920 }, 240)).toBe(800 - MIN_CHAT_WIDTH)
    expect(panelWidth("files", 800, { files: 320 }, 240, 400)).toBe(400)
  })
})

describe("left sidebar layout", () => {
  it("computes responsive defaults when no preferred width is saved", () => {
    expect(sidebarWidthFor(null, 900)).toBe(196)
    expect(sidebarWidthFor(null, 1000)).toBe(196)
    expect(sidebarWidthFor(null, 1200)).toBe(216)
    expect(sidebarWidthFor(null, 1440)).toBe(244)
  })

  it("clamps dragged sidebar width between minimum, maximum, and available chat space", () => {
    expect(maxSidebarWidth(1440)).toBe(MAX_SIDEBAR_WIDTH)
    expect(maxSidebarWidth(700)).toBe(700 - MIN_CHAT_WIDTH)
    expect(maxSidebarWidth(500)).toBe(MIN_SIDEBAR_WIDTH)

    expect(sidebarWidthFor(120, 1440)).toBe(MIN_SIDEBAR_WIDTH)
    expect(sidebarWidthFor(360, 1440)).toBe(360)
    expect(sidebarWidthFor(600, 1440)).toBe(MAX_SIDEBAR_WIDTH)
    expect(sidebarWidthFor(440, 700)).toBe(700 - MIN_CHAT_WIDTH)
  })
})

describe("persisted workspace layout preferences", () => {
  it("persists sidebar width, chat width, panel widths, and resets all layout values together", () => {
    expect(getLayoutPreferences()).toEqual({
      panelWidths: {},
      treeWidth: DEFAULT_TREE_WIDTH,
      sidebarWidth: null,
      chatWidth: DEFAULT_CHAT_WIDTH,
    })
    expect(isCustomLayout(getLayoutPreferences())).toBe(false)
    expect(CHAT_WIDTH_CSS).toEqual({ standard: "760px", wide: "980px", full: "100%" })

    setSidebarWidth(362.4)
    setChatWidth("wide")
    setPreferredPanelWidth("files", 520)
    setTreeWidth(280)

    expect(getLayoutPreferences()).toEqual({
      panelWidths: { files: 520 },
      treeWidth: 280,
      sidebarWidth: 362,
      chatWidth: "wide",
    })
    expect(isCustomLayout(getLayoutPreferences())).toBe(true)

    // Simulate reload from localStorage
    reloadLayoutPreferencesForTest()
    expect(getLayoutPreferences()).toEqual({
      panelWidths: { files: 520 },
      treeWidth: 280,
      sidebarWidth: 362,
      chatWidth: "wide",
    })
    expect(isCustomLayout(getLayoutPreferences())).toBe(true)

    resetWorkspaceLayout()
    expect(getLayoutPreferences()).toEqual({
      panelWidths: {},
      treeWidth: DEFAULT_TREE_WIDTH,
      sidebarWidth: null,
      chatWidth: "standard",
    })
    expect(isCustomLayout(getLayoutPreferences())).toBe(false)
    expect(storage.getItem("magnitude.sidebarWidth")).toBeNull()
    expect(storage.getItem("magnitude.chatWidth")).toBeNull()
  })

  it("ignores invalid or out-of-range persisted values", () => {
    storage.setItem("magnitude.sidebarWidth", "9999")
    storage.setItem("magnitude.chatWidth", JSON.stringify("ultra"))
    reloadLayoutPreferencesForTest()

    expect(getLayoutPreferences()).toEqual({
      panelWidths: {},
      treeWidth: DEFAULT_TREE_WIDTH,
      sidebarWidth: null,
      chatWidth: "standard",
    })
    expect(isCustomLayout(getLayoutPreferences())).toBe(false)
  })
})

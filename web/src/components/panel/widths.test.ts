import { describe, expect, it } from "vitest"
import { MIN_CHAT_WIDTH, panelWidth } from "./widths"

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

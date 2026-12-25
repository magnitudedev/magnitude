import { describe, expect, it } from "vitest"
import { renameKey, submitsChatMessage } from "./keyboard"

/** Enter and Escape as an input method sends them: while composing, and after composing in browsers that only mark the key code. */
const composing = [[true, 13], [false, 229]] as const

describe("Keys in chat text fields", () => {
  it("sends a message on Enter, but not on Shift-Enter or while an input method composes", () => {
    expect(submitsChatMessage("Enter", false, false, 13)).toBe(true)
    expect(submitsChatMessage("Enter", true, false, 13)).toBe(false)
    for (const [isComposing, keyCode] of composing) expect(submitsChatMessage("Enter", false, isComposing, keyCode)).toBe(false)
  })

  it("saves or drops a chat name on Enter or Escape, but leaves both keys to an input method that composes", () => {
    expect(renameKey("Enter", false, 13)).toBe("save")
    expect(renameKey("Escape", false, 27)).toBe("cancel")
    expect(renameKey("a", false, 65)).toBeUndefined()
    for (const [isComposing, keyCode] of composing) {
      expect(renameKey("Enter", isComposing, keyCode)).toBeUndefined()
      expect(renameKey("Escape", isComposing, keyCode)).toBeUndefined()
    }
  })
})

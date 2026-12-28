import { describe, expect, it } from "vitest"
import { MESSAGE_CHARS, PASTE_TOO_LONG, clipboardImageFiles, noticeAfterEdit, pasteTooLong, shouldInterceptDrop } from "./paste"

describe("pasting into a message", () => {
  it("refuses a paste that would overrun the message, such as 2,347,627 characters, rather than cutting it", () => {
    expect(pasteTooLong("", 0, 0, "x".repeat(2_347_627))).toBe(true)
    expect(PASTE_TOO_LONG).toContain("1,048,576")
  })

  it("counts the text already there, less what the paste replaces", () => {
    const text = "y".repeat(1000)
    expect(pasteTooLong(text, 1000, 1000, "x".repeat(MESSAGE_CHARS - 999))).toBe(true)
    expect(pasteTooLong(text, 0, 1000, "x".repeat(MESSAGE_CHARS))).toBe(false)
    expect(pasteTooLong(text, 1000, 1000, "x".repeat(MESSAGE_CHARS - 1000))).toBe(false)
  })

  it("extracts clipboard images from files first and falls back to DataTransferItemList", () => {
    const png = new File(["png"], "clip.png", { type: "image/png" })
    const txt = new File(["txt"], "note.txt", { type: "text/plain" })
    expect(clipboardImageFiles({ files: [txt, png], items: [] })).toEqual([png])
    expect(clipboardImageFiles({
      files: [],
      items: [
        { kind: "string", type: "text/plain", getAsFile: () => null },
        { kind: "file", type: "image/png", getAsFile: () => png },
      ],
    })).toEqual([png])
  })
})

describe("dragging into the composer", () => {
  it("intercepts file drops while leaving plain text drops to the textarea", () => {
    const png = new File(["png"], "photo.png", { type: "image/png" })
    expect(shouldInterceptDrop({ files: [] })).toBe(false)
    expect(shouldInterceptDrop(null)).toBe(false)
    expect(shouldInterceptDrop({ files: [png] })).toBe(true)
  })
})

describe("the refused-paste notice", () => {
  it("clears once the message is edited or a paste that fits lands, and leaves other notices alone", () => {
    expect(noticeAfterEdit(PASTE_TOO_LONG)).toBeNull()
    expect(noticeAfterEdit("Couldn’t copy to the clipboard.")).toBe("Couldn’t copy to the clipboard.")
    expect(noticeAfterEdit(null)).toBeNull()
  })
})

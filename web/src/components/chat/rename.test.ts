import { Option } from "effect"
import { describe, expect, it } from "vitest"
import { SessionId } from "@magnitudedev/sdk"
import { renameOf } from "./rename"

describe("Renaming a chat", () => {
  it("renames from the title the chat had when editing began, whatever its row shows at save", () => {
    const sessionId = SessionId.make("chat")
    // Editing begins at "First"; the row then refreshes to a title renamed elsewhere.
    const edit = { sessionId, from: "First" }
    expect(renameOf(edit, "  Mine ")).toEqual(Option.some({ sessionId, from: "First", title: "Mine" }))
    expect(renameOf(edit, "   ")).toEqual(Option.none())
  })
})

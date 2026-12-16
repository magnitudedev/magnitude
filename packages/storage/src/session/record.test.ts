import { describe, expect, it } from "vitest"
import { titleOf } from "./record"

describe("session titles", () => {
  it("keep a short message whole, with its whitespace collapsed", () => {
    expect(titleOf("  Rename the\n\nphotos  ")).toBe("Rename the photos")
  })

  it("cut a long message at a word and mark the cut", () => {
    const title = titleOf("Use the read tool on /Users/trg/MagnitudeAgentTest/Q4 planning.pdf and list the attendees please.")
    expect(title).toBe("Use the read tool on /Users/trg/MagnitudeAgentTest/Q4 planning.pdf and list…")
    expect([...title].length).toBeLessThanOrEqual(80)
  })

  it("cut a long word that has no space to break at", () => {
    expect([...titleOf("x".repeat(200))].length).toBe(80)
  })
})

import { Option } from "effect"
import { describe, expect, it } from "vitest"
import { BlobId } from "@magnitudedev/acn-protocol/schemas/identifier"
import { titleFromParts, titleOf } from "./record"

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

  it("derives readable titles from UserPart arrays", () => {
    expect(
      titleFromParts([
        { _tag: "text", text: "Review" },
        { _tag: "file_mention", path: "/Users/trg/repo/src/index.ts", range: Option.none(), snapshot: Option.none() },
      ]),
    ).toBe("Review @index.ts")
    expect(
      titleFromParts([
        {
          _tag: "file",
          file: {
            id: BlobId.make("b1"),
            mediaType: "application/pdf",
            bytes: 1024,
            name: Option.some("Q4 planning.pdf"),
            width: Option.none(),
            height: Option.none(),
            durationMs: Option.none(),
            truncated: Option.none(),
          },
        },
      ]),
    ).toBe("Q4 planning.pdf")
  })
})

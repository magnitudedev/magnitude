import { Option } from "effect"
import { describe, expect, it } from "vitest"
import { type PendingUpload, uploadProblem } from "./draft"

const pending = (bytes: number): PendingUpload => ({
  key: `${bytes}:${Math.random()}`,
  name: "file.bin",
  upload: { type: "raw_file", data: "A".repeat(Math.ceil((bytes * 4) / 3)), filename: "file.bin", mediaType: "application/octet-stream" },
  previewUrl: Option.none(),
})

const MB = 1024 * 1024

describe("attaching files", () => {
  it("accepts a file within every limit", () => {
    expect(uploadProblem([], { name: "notes.txt", size: 2_000, image: false })).toEqual(Option.none())
  })

  it("names an image over 8 MB and says why it was not attached", () => {
    expect(uploadProblem([], { name: "huge.png", size: 9 * MB, image: true })).toEqual(Option.some("huge.png is larger than 8 MB, the most an image can be, so it was not attached."))
  })

  it("refuses a twenty-first file and anything past 25 MB together", () => {
    const twenty = Array.from({ length: 20 }, () => pending(1_000))
    expect(Option.isSome(uploadProblem(twenty, { name: "one-more.txt", size: 10, image: false }))).toBe(true)
    expect(uploadProblem([pending(20 * MB)], { name: "report.pdf", size: 6 * MB, image: false })).toEqual(Option.some("Attachments to one message can total up to 25 MB, so report.pdf was not attached."))
  })

  it("counts files that are still being read toward the limits", () => {
    const reading = [{ key: "a", name: "video.mov", size: 20 * MB }]
    expect(Option.isSome(uploadProblem(reading, { name: "report.pdf", size: 6 * MB, image: false }))).toBe(true)
    expect(Option.isNone(uploadProblem(reading, { name: "report.pdf", size: 5 * MB, image: false }))).toBe(true)
  })
})

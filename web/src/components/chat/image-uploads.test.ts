import { describe, expect, it } from "vitest"
import { MAX_IMAGE_EDGE, TOO_MANY_IMAGES, exceedsImageCount, imageFilesFrom, scaledSize } from "./image-uploads"

const file = (type: string, name = "image") => new File([new Uint8Array([1])], name, { type })

describe("choosing images for a message", () => {
  it("takes the images among dropped or pasted files and leaves everything else to the text field", () => {
    const chosen = imageFilesFrom([
      file("image/png", "screenshot.png"),
      file("application/pdf", "notes.pdf"),
      file("image/jpeg", "photo.jpg"),
      file("text/plain", "log.txt"),
      file("image/webp", "chart.webp"),
    ])
    expect(chosen.map((each) => each.name)).toEqual(["screenshot.png", "photo.jpg", "chart.webp"])
  })

  it("counts against the images the draft already holds, so one message never carries more than it can", () => {
    expect(exceedsImageCount(0, 4)).toBe(false)
    expect(exceedsImageCount(1, 4)).toBe(true)
    expect(exceedsImageCount(3, 2)).toBe(true)
    expect(TOO_MANY_IMAGES).toContain("4")
  })
})

describe("scaling an image to send", () => {
  it("keeps an image that already fits at its own size", () => {
    expect(scaledSize({ width: 800, height: 600 })).toEqual({ width: 800, height: 600 })
    expect(scaledSize({ width: 1024, height: 1024 })).toEqual({ width: 1024, height: 1024 })
  })

  it("scales the longest edge of a larger one, keeping its shape", () => {
    expect(scaledSize({ width: 4000, height: 3000 })).toEqual({ width: MAX_IMAGE_EDGE, height: 768 })
    expect(scaledSize({ width: 1080, height: 2400 })).toEqual({ width: 461, height: MAX_IMAGE_EDGE })
  })

  it("never scales an edge away: a very wide image keeps a pixel of height", () => {
    expect(scaledSize({ width: 20000, height: 4 })).toEqual({ width: MAX_IMAGE_EDGE, height: 1 })
  })
})

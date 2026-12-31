import { describe, expect, it } from "vitest"
import { Schema } from "effect"
import {
  ImageMediaType,
  isViewableImageMediaType,
  MAX_TEXT_FILE_UPLOAD_BYTES,
  RawMessageUpload,
  RawMessageUploads,
  VIEWABLE_IMAGE_MEDIA_TYPES,
} from "./attachments"

describe("RawMessageUpload", () => {
  it("decodes text-file snapshots through the message upload union", () => {
    expect(Schema.decodeUnknownSync(RawMessageUpload)({
      type: "raw_text_file",
      filename: "notes.md",
      data: Buffer.from("# Notes\n").toString("base64"),
    })).toEqual({
      type: "raw_text_file",
      filename: "notes.md",
      data: "IyBOb3Rlcwo=",
    })
  })

  it("rejects payload strings that cannot represent the bounded text size", () => {
    const maximumBase64Length = Math.ceil(MAX_TEXT_FILE_UPLOAD_BYTES / 3) * 4
    expect(() => Schema.decodeUnknownSync(RawMessageUpload)({
      type: "raw_text_file",
      filename: "large.txt",
      data: "A".repeat(maximumBase64Length + 1),
    })).toThrow()
  })

  it("rejects more than 20 uploads at the wire boundary", () => {
    expect(() => Schema.decodeUnknownSync(RawMessageUploads)(
      Array.from({ length: 21 }, (_, index) => ({
        type: "raw_text_file",
        filename: `${index}.txt`,
        data: "YQ==",
      })),
    )).toThrow()
  })

  it("shares viewable image media types while keeping ImageMediaType backward-compatible with image/gif", () => {
    expect(VIEWABLE_IMAGE_MEDIA_TYPES).toEqual(["image/png", "image/jpeg", "image/webp"])
    for (const mime of VIEWABLE_IMAGE_MEDIA_TYPES) {
      expect(isViewableImageMediaType(mime)).toBe(true)
      expect(Schema.is(ImageMediaType)(mime)).toBe(true)
    }
    expect(isViewableImageMediaType("image/gif")).toBe(false)
    expect(isViewableImageMediaType("image/svg+xml")).toBe(false)
    expect(Schema.is(ImageMediaType)("image/gif")).toBe(true)
  })
})

import { renderToStaticMarkup } from "react-dom/server"
import { Option } from "effect"
import { describe, expect, it } from "vitest"
import { MAX_FILE_UPLOAD_BYTES, MAX_IMAGE_FILE_UPLOAD_BYTES, MAX_MESSAGE_UPLOAD_COUNT, MAX_TEXT_FILE_UPLOAD_BYTES } from "@magnitudedev/sdk"
import { type PendingUpload, uploadProblem } from "@magnitudedev/client-common"
import { classifyFile, ComposerUploadChips } from "./attachments"

describe("Chat attachments UI helpers", () => {
  it("classifies supported images (PNG/JPEG/WebP), PDFs, text/code files, and rejects GIF and unsupported binaries", () => {
    expect(classifyFile({ name: "photo.png", type: "image/png" })).toBe("image")
    expect(classifyFile({ name: "photo.jpg", type: "image/jpeg" })).toBe("image")
    expect(classifyFile({ name: "shot.webp", type: "" })).toBe("image")
    expect(classifyFile({ name: "anim.gif", type: "image/gif" })).toBe("unsupported")
    expect(classifyFile({ name: "report.pdf", type: "application/pdf" })).toBe("pdf")
    expect(classifyFile({ name: "report.PDF", type: "" })).toBe("pdf")
    expect(classifyFile({ name: "index.ts", type: "" })).toBe("text")
    expect(classifyFile({ name: "notes.md", type: "text/markdown" })).toBe("text")
    expect(classifyFile({ name: "Dockerfile", type: "" })).toBe("text")
    expect(classifyFile({ name: "archive.zip", type: "application/zip" })).toBe("unsupported")
    expect(classifyFile({ name: "contract.docx", type: "application/vnd.openxmlformats-officedocument.wordprocessingml.document" })).toBe("unsupported")
  })

  it("enforces exact size and count limits without base64 padding off-by-two false rejections", () => {
    expect(uploadProblem([], { name: "exact.pdf", size: MAX_FILE_UPLOAD_BYTES, kind: "pdf" })).toEqual(Option.none())
    expect(Option.isSome(uploadProblem([], { name: "too-big.pdf", size: MAX_FILE_UPLOAD_BYTES + 1, kind: "pdf" }))).toBe(true)
    expect(Option.isSome(uploadProblem([], { name: "huge.png", size: MAX_IMAGE_FILE_UPLOAD_BYTES + 1, kind: "image" }))).toBe(true)
    expect(Option.isSome(uploadProblem([], { name: "big.txt", size: MAX_TEXT_FILE_UPLOAD_BYTES + 1, kind: "text" }))).toBe(true)

    const full: PendingUpload[] = Array.from({ length: MAX_MESSAGE_UPLOAD_COUNT }, (_, i) => ({
      key: `k-${i}`,
      name: `f-${i}.txt`,
      upload: { type: "raw_text_file", filename: `f-${i}.txt`, data: "YQ==" },
      previewUrl: Option.none(),
    }))
    expect(Option.isSome(uploadProblem(full, { name: "extra.txt", size: 10, kind: "text" }))).toBe(true)
  })

  it("renders composer chips with image thumbnail and remove controls", () => {
    const uploads: ReadonlyArray<PendingUpload> = [
      {
        key: "img-1",
        name: "diagram.png",
        upload: { type: "raw_image_file", filename: "diagram.png", mediaType: "image/png", width: 100, height: 100, data: "YQ==" },
        previewUrl: Option.some("blob:http://localhost/diagram"),
      },
      {
        key: "pdf-1",
        name: "spec.pdf",
        upload: { type: "raw_file", filename: "spec.pdf", mediaType: "application/pdf", data: "YQ==" },
        previewUrl: Option.none(),
      },
    ]
    const html = renderToStaticMarkup(<ComposerUploadChips uploads={uploads} onRemove={() => {}} />)
    expect(html).toContain('class="chat-chip-thumb"')
    expect(html).toContain('src="blob:http://localhost/diagram"')
    expect(html).toContain("diagram.png")
    expect(html).toContain("spec.pdf")
    expect(html).toContain('aria-label="Remove diagram.png"')
    expect(html).toContain('aria-label="Remove spec.pdf"')
  })
})

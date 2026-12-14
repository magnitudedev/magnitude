import { renderToStaticMarkup } from "react-dom/server"
import { Option } from "effect"
import { describe, expect, it } from "vitest"
import { MAX_FILE_UPLOAD_BYTES, MAX_IMAGE_FILE_UPLOAD_BYTES, MAX_MESSAGE_UPLOAD_COUNT, MAX_TEXT_FILE_UPLOAD_BYTES } from "@magnitudedev/sdk"
import { type PendingUpload, type PreparingUpload, uploadProblem } from "@magnitudedev/client-common"
import { classifyFile, ComposerUploadChips, revokeUploadPreviews, stageChatFiles } from "./attachments"

const deferredFile = (name: string) => {
  let resolve!: (bytes: ArrayBuffer) => void
  let reject!: (error: Error) => void
  const reading = new Promise<ArrayBuffer>((yes, no) => { resolve = yes; reject = no })
  const file = new File(["a"], name, { type: "text/plain" })
  Object.defineProperty(file, "arrayBuffer", { value: () => reading })
  return { file, resolve: () => resolve(new Uint8Array([97]).buffer), reject: () => reject(new Error("read failed")) }
}

describe("Chat attachments UI helpers", () => {
  it("skips preparation accounting when no files are provided", async () => {
    let calls = 0
    await stageChatFiles([], {
      pasted: false,
      preparingList: () => [],
      startPreparing: () => { calls += 1 },
      finishPreparing: () => { calls += 1 },
      uploads: () => [],
      add: () => {},
      notice: () => {},
    })
    expect(calls).toBe(0)
  })

  it("shows preparing entries immediately and transitions each file from preparing to staged across concurrent batches", async () => {
    const first = deferredFile("first.txt")
    const second = deferredFile("second.txt")
    const uploads: PendingUpload[] = []
    let preparing: ReadonlyArray<PreparingUpload> = []
    const callbacks = {
      pasted: false,
      preparingList: () => preparing,
      startPreparing: (entry: PreparingUpload) => { preparing = [...preparing, entry] },
      finishPreparing: (key: string) => { preparing = preparing.filter((item) => item.key !== key) },
      uploads: () => uploads,
      add: (added: ReadonlyArray<PendingUpload>) => { uploads.push(...added) },
      notice: (_message: string) => {},
    }
    const readingFirst = stageChatFiles([first.file], callbacks)
    const readingSecond = stageChatFiles([second.file], callbacks)
    expect(preparing.map((item) => item.name)).toEqual(["first.txt", "second.txt"])
    expect(uploads).toHaveLength(0)
    first.resolve()
    await readingFirst
    expect(preparing.map((item) => item.name)).toEqual(["second.txt"])
    expect(uploads.map((upload) => upload.name)).toEqual(["first.txt"])
    second.resolve()
    await readingSecond
    expect(preparing).toEqual([])
    expect(uploads.map((upload) => upload.name)).toEqual(["first.txt", "second.txt"])
  })

  it("finishes a multi-file batch after a failed read and removes the failed preparing chip", async () => {
    const first = deferredFile("unreadable.txt")
    const second = deferredFile("readable.txt")
    const uploads: PendingUpload[] = []
    const notices: string[] = []
    let preparing: ReadonlyArray<PreparingUpload> = []
    const staged = stageChatFiles([first.file, second.file], {
      pasted: false,
      preparingList: () => preparing,
      startPreparing: (entry) => { preparing = [...preparing, entry] },
      finishPreparing: (key) => { preparing = preparing.filter((item) => item.key !== key) },
      uploads: () => uploads,
      add: (added) => { uploads.push(...added) },
      notice: (message) => { notices.push(message) },
    })
    expect(preparing.map((item) => item.name)).toEqual(["unreadable.txt", "readable.txt"])
    first.reject()
    await Promise.resolve()
    second.resolve()
    await staged
    expect(preparing).toEqual([])
    expect(uploads.map((upload) => upload.name)).toEqual(["readable.txt"])
    expect(notices).toEqual(["unreadable.txt could not be read."])
  })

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

  it("renders preparing chips with filename and loading state without a remove control", () => {
    const preparing: ReadonlyArray<PreparingUpload> = [
      { key: "prep-1", name: "architecture-overview.pdf", size: 2048, kind: "pdf" },
    ]
    const html = renderToStaticMarkup(
      <ComposerUploadChips uploads={[]} preparing={preparing} onRemove={() => {}} />
    )
    expect(html).toContain('aria-busy="true"')
    expect(html).toContain("architecture-overview.pdf")
    expect(html).toContain("animate-spin")
    expect(html).not.toContain('aria-label="Remove architecture-overview.pdf"')
  })

  it("renders carried-over data-URL image thumbnails and only revokes blob URLs", () => {
    const revoked: string[] = []
    const originalRevoke = URL.revokeObjectURL
    URL.revokeObjectURL = (url: string) => { revoked.push(url) }
    try {
      const uploads: ReadonlyArray<PendingUpload> = [
        {
          key: "img-carry",
          name: "chart.png",
          upload: { type: "raw_image_file", filename: "chart.png", mediaType: "image/png", width: 100, height: 100, data: "YQ==" },
          previewUrl: Option.some("data:image/png;base64,YQ=="),
        },
        {
          key: "img-blob",
          name: "local.png",
          upload: { type: "raw_image_file", filename: "local.png", mediaType: "image/png", width: 100, height: 100, data: "YQ==" },
          previewUrl: Option.some("blob:http://localhost/local"),
        },
        {
          key: "pdf-carry",
          name: "report.pdf",
          upload: { type: "raw_text_file", filename: "report.pdf", data: "YQ==" },
          previewUrl: Option.none(),
        },
      ]
      const html = renderToStaticMarkup(<ComposerUploadChips uploads={uploads} onRemove={() => {}} />)
      expect(html).toContain('src="data:image/png;base64,YQ=="')
      expect(html).toContain("report.pdf")
      revokeUploadPreviews(uploads)
      expect(revoked).toEqual(["blob:http://localhost/local"])
    } finally {
      URL.revokeObjectURL = originalRevoke
    }
  })
})

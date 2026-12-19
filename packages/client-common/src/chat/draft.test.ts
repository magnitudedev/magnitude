import { describe, expect, it } from "vitest"
import { Registry } from "@effect-atom/atom-react"
import { Effect, Option, Schema } from "effect"
import {
  AttachmentId,
  ChatAssistantMessage,
  ChatMessage,
  ChatUserMessage,
  MAX_MESSAGE_UPLOAD_BYTES,
  MAX_TEXT_FILE_UPLOAD_BYTES,
  MessageId,
  ServingModelId,
  SessionId,
} from "@magnitudedev/sdk"
import {
  carryoverChatTurnToNewDraft,
  type ChatDraft,
  chatComposerText,
  chatComposerUploads,
  chatDraft,
  chatUploadPreparations,
  chatRequest,
  chatRequestSettings,
  chatRetry,
  chatSend,
  completeChatSubmission,
  defaultResponseSettings,
  type PendingUpload,
  type PreparingUpload,
  storedAttachmentToPendingUpload,
  uploadProblem,
} from "./draft"

const id = MessageId.make("response")
const draft: ChatDraft = { text: "Submitted text", uploads: [], settings: {}, submitted: null }
const failed = Schema.decodeUnknownSync(ChatAssistantMessage)({
  type: "assistant",
  id,
  model: "qwen3-8b",
  settings: { systemPrompt: "", stop: [] },
  started: 0,
  content: [],
  end: { time: 1, outcome: { type: "failed", error: { type: "unreachable", message: "Closed" } } },
})
const completed = Schema.decodeUnknownSync(ChatAssistantMessage)({
  type: "assistant",
  id,
  model: "qwen3-8b",
  settings: { systemPrompt: "", stop: [] },
  started: 0,
  content: [],
  end: { time: 1, outcome: { type: "finished", finishReason: "stop" } },
})
const request = { model: ServingModelId.make("qwen3-8b"), reasoningEffort: Option.none(), settings: defaultResponseSettings }
const chatId = SessionId.make("chat")

describe("Chat draft lifecycle", () => {
  it("keeps in-progress attachment reads isolated to their original chat and counts them toward limits", () => {
    const registry = Registry.make()
    const first = chatUploadPreparations(SessionId.make("first"))
    const second = chatUploadPreparations(SessionId.make("second"))
    const entry: PreparingUpload = {
      key: "prep-1",
      name: "architecture-overview.pdf",
      size: 1024,
      kind: "pdf",
    }
    registry.set(first, [entry])
    expect(registry.get(first)).toEqual([entry])
    expect(registry.get(second)).toEqual([])
    expect(Option.isNone(uploadProblem(registry.get(first), { name: "notes.txt", size: 64, kind: "text" }))).toBe(true)
    const almostFull: PreparingUpload = {
      key: "prep-big",
      name: "huge.pdf",
      size: MAX_MESSAGE_UPLOAD_BYTES,
      kind: "pdf",
    }
    expect(Option.isSome(uploadProblem([almostFull], { name: "extra.pdf", size: 1, kind: "pdf" }))).toBe(true)
    registry.set(first, [])
    expect(registry.get(first)).toEqual([])
  })
  it("clears only the submitted text and restores it after a failed response", () => {
    const next = completeChatSubmission(draft, draft.text, id, false)
    expect(next.text).toBe("")
    expect(chatComposerText(next, failed)).toBe(draft.text)
    expect(chatComposerText(next, completed)).toBe("")
  })
  it("preserves text typed while the send is pending", () => {
    const next = completeChatSubmission({ ...draft, text: "Next message" }, draft.text, id, false)
    expect(next.text).toBe("Next message")
    expect(chatComposerText(next, failed)).toBe("Next message")
  })
  it("does not erase the next draft when retrying a response", () => {
    expect(completeChatSubmission(draft, "Previous question", id, true).text).toBe(draft.text)
  })
  it("does not restore the input of a response that outgrew the context, which can't succeed in that chat", () => {
    const overflowed = Schema.decodeUnknownSync(ChatAssistantMessage)({
      type: "assistant", id, model: "qwen3-8b", settings: { systemPrompt: "", stop: [] }, started: 0, content: [],
      end: { time: 1, outcome: { type: "failed", error: { type: "inference", code: "context_length_exceeded", message: "prompt is too long" } } },
    })
    const next = completeChatSubmission(draft, draft.text, id, false)
    expect(chatComposerText(next, overflowed)).toBe("")
  })
  it("does not restore an unrelated failed response", () => {
    expect(
      chatComposerText({ ...draft, text: "", submitted: { id: MessageId.make("other"), text: "Other", uploads: [] } }, failed)
    ).toBe("")
  })
  it("clears and restores submitted uploads after a failed response", () => {
    const upload: PendingUpload = {
      key: "note-1",
      name: "note.txt",
      upload: { type: "raw_text_file", filename: "note.txt", data: "aGVsbG8=" },
      previewUrl: Option.none(),
    }
    const withUpload: ChatDraft = { ...draft, text: "", uploads: [upload] }
    const next = completeChatSubmission(withUpload, "", id, false, [upload])
    expect(next.uploads).toEqual([])
    expect(chatComposerUploads(next, failed)).toEqual([upload])
    expect(chatComposerUploads(next, completed)).toEqual([])
  })

  it("carries over text, image, and PDF uploads into a new chat synchronously from submitted state (#582)", async () => {
    const registry = Registry.make()
    const imageUpload: PendingUpload = {
      key: "img-1",
      name: "diagram.png",
      upload: { type: "raw_image_file", filename: "diagram.png", mediaType: "image/png", width: 320, height: 240, data: "iVBORw0KGgo=" },
      previewUrl: Option.some("blob:http://localhost/diagram"),
    }
    const pdfUpload: PendingUpload = {
      key: "pdf-1",
      name: "spec.pdf",
      upload: { type: "raw_file", filename: "spec.pdf", mediaType: "application/pdf", data: "JVBERi0xLjQK" },
      previewUrl: Option.none(),
    }
    const submittedDraft = completeChatSubmission(
      { text: "Explain these", uploads: [imageUpload, pdfUpload], settings: {}, submitted: null },
      "Explain these",
      id,
      false,
      [imageUpload, pdfUpload],
    )
    const asked = Schema.decodeUnknownSync(ChatUserMessage)({
      type: "user",
      id: "msg-1",
      text: "Explain these",
      time: 0,
      attachments: [
        { type: "image", image: { id: "att-img", name: "diagram.png", mediaType: "image/png", bytes: 8, width: 320, height: 240 } },
        { type: "file", id: "att-pdf", name: "spec.pdf", mediaType: "application/pdf", bytes: 9, pageCount: 2, truncated: false },
      ],
    })

    let readCalls = 0
    await carryoverChatTurnToNewDraft(
      registry,
      { model: Option.some(ServingModelId.make("qwen3-8b")) },
      { chatId, sourceDraft: submittedDraft, asked, responseId: id },
      async () => {
        readCalls += 1
        return undefined
      },
    )

    expect(readCalls).toBe(0)
    const next = registry.get(chatDraft(null))
    expect(next.text).toBe("Explain these")
    expect(next.uploads).toHaveLength(2)
    expect(next.uploads[0]?.upload).toEqual(imageUpload.upload)
    // Uses self-contained data URL preview rather than aliasing the source draft's blob URL.
    expect(next.uploads[0]?.previewUrl).toEqual(Option.some("data:image/png;base64,iVBORw0KGgo="))
    expect(next.uploads[1]?.upload).toEqual(pdfUpload.upload)
    expect(next.uploads[1]?.previewUrl).toEqual(Option.none())
    expect(registry.get(chatUploadPreparations(null))).toEqual([])
  })

  it("carries over an image-only message (empty text) into a non-empty new chat draft (#582)", async () => {
    const registry = Registry.make()
    const imageUpload: PendingUpload = {
      key: "img-only",
      name: "screenshot.png",
      upload: { type: "raw_image_file", filename: "screenshot.png", mediaType: "image/png", width: 640, height: 480, data: "iVBORw0KGgo=" },
      previewUrl: Option.some("blob:http://localhost/screenshot"),
    }
    const submittedDraft = completeChatSubmission(
      { text: "", uploads: [imageUpload], settings: {}, submitted: null },
      "",
      id,
      false,
      [imageUpload],
    )
    const asked = Schema.decodeUnknownSync(ChatUserMessage)({
      type: "user",
      id: "msg-img-only",
      text: "",
      time: 0,
      attachments: [
        { type: "image", image: { id: "att-img-only", name: "screenshot.png", mediaType: "image/png", bytes: 8, width: 640, height: 480 } },
      ],
    })

    await carryoverChatTurnToNewDraft(
      registry,
      { model: Option.some(ServingModelId.make("qwen3-8b")) },
      { chatId, sourceDraft: submittedDraft, asked, responseId: id },
      async () => undefined,
    )

    const next = registry.get(chatDraft(null))
    expect(next.text).toBe("")
    expect(next.uploads).toHaveLength(1)
    expect(next.uploads[0]?.name).toBe("screenshot.png")
    expect(next.uploads[0]?.previewUrl).toEqual(Option.some("data:image/png;base64,iVBORw0KGgo="))
  })

  it("reloads stored image, text, and PDF attachments into a new chat when submitted state is absent (#582)", async () => {
    const registry = Registry.make()
    const asked = Schema.decodeUnknownSync(ChatUserMessage)({
      type: "user",
      id: "msg-reloaded",
      text: "Check all three",
      time: 0,
      attachments: [
        { type: "image", image: { id: "att-img", name: "chart.png", mediaType: "image/png", bytes: 8, width: 100, height: 80 } },
        { type: "text_file", id: "att-txt", name: "notes.md", bytes: 12, truncated: false },
        { type: "file", id: "att-pdf", name: "report.pdf", mediaType: "application/pdf", bytes: 4096, pageCount: 3, truncated: false },
      ],
    })
    let releaseRead!: () => void
    const gate = new Promise<void>((resolve) => { releaseRead = resolve })

    const carryover = carryoverChatTurnToNewDraft(
      registry,
      { model: Option.some(ServingModelId.make("qwen3-8b")) },
      { chatId, sourceDraft: { text: "", uploads: [], settings: {}, submitted: null }, asked, responseId: id },
      async (_chatId, attachmentId) => {
        await gate
        if (attachmentId === AttachmentId.make("att-img")) {
          return { mediaType: "image/png", data: Option.some("iVBORw0KGgo="), text: Option.none() }
        }
        if (attachmentId === AttachmentId.make("att-txt")) {
          return { mediaType: "text/plain", data: Option.none(), text: Option.some("hello notes") }
        }
        return { mediaType: "application/pdf", data: Option.none(), text: Option.some("--- Page 1 of 3 ---\nPDF body") }
      },
    )

    // Preparing placeholders appear immediately before the reads finish.
    expect(registry.get(chatDraft(null)).text).toBe("Check all three")
    expect(registry.get(chatUploadPreparations(null)).map((item) => item.name)).toEqual([
      "chart.png",
      "notes.md",
      "report.pdf",
    ])

    // User edits draft text while attachments finish loading; edits must be preserved.
    registry.set(chatDraft(null), { ...registry.get(chatDraft(null)), text: "Check all three (updated)" })
    releaseRead()
    await carryover

    const next = registry.get(chatDraft(null))
    expect(next.text).toBe("Check all three (updated)")
    expect(registry.get(chatUploadPreparations(null))).toEqual([])
    expect(next.uploads.map((u) => [u.name, u.upload.type])).toEqual([
      ["chart.png", "raw_image_file"],
      ["notes.md", "raw_text_file"],
      ["report.pdf", "raw_text_file"],
    ])
    expect(next.uploads[0]?.previewUrl).toEqual(Option.some("data:image/png;base64,iVBORw0KGgo="))
    expect(atob(next.uploads[1]!.upload.data)).toBe("hello notes")
    expect(atob(next.uploads[2]!.upload.data)).toBe("--- Page 1 of 3 ---\nPDF body")
  })

  it("cancels in-flight attachment carryover if the user resets to an empty new chat", async () => {
    const registry = Registry.make()
    const asked = Schema.decodeUnknownSync(ChatUserMessage)({
      type: "user",
      id: "msg-cancel",
      text: "",
      time: 0,
      attachments: [
        { type: "image", image: { id: "att-slow", name: "slow.png", mediaType: "image/png", bytes: 8, width: 10, height: 10 } },
      ],
    })
    let releaseRead!: () => void
    const gate = new Promise<void>((resolve) => { releaseRead = resolve })

    const carryover = carryoverChatTurnToNewDraft(
      registry,
      {},
      { chatId, sourceDraft: { text: "", uploads: [], settings: {}, submitted: null }, asked, responseId: id },
      async () => {
        await gate
        return { mediaType: "image/png", data: Option.some("iVBORw0KGgo="), text: Option.none() }
      },
    )

    expect(registry.get(chatUploadPreparations(null))).toHaveLength(1)
    // Simulate clicking "+ New chat" while the carryover fetch is still in flight.
    registry.set(chatUploadPreparations(null), [])
    registry.set(chatDraft(null), { text: "", uploads: [], settings: {}, submitted: null })
    releaseRead()
    await carryover

    expect(registry.get(chatDraft(null)).uploads).toEqual([])
    expect(registry.get(chatUploadPreparations(null))).toEqual([])
  })

  it("truncates oversized UTF-8 stored text cleanly on a codepoint boundary", () => {
    // 4-byte emoji repeated past MAX_TEXT_FILE_UPLOAD_BYTES
    const hugeEmojiText = "😀".repeat(Math.ceil(MAX_TEXT_FILE_UPLOAD_BYTES / 4) + 10)
    const pending = storedAttachmentToPendingUpload(
      { _tag: "text_file", id: AttachmentId.make("att-utf8"), name: "emoji.txt", bytes: 600_000, truncated: false },
      { mediaType: "text/plain", data: Option.none(), text: Option.some(hugeEmojiText) },
      "k-utf8",
    )
    expect(Option.isSome(pending)).toBe(true)
    if (Option.isSome(pending)) {
      const decodedBytes = Uint8Array.from(atob(pending.value.upload.data), (c) => c.charCodeAt(0))
      expect(decodedBytes.byteLength).toBeLessThanOrEqual(MAX_TEXT_FILE_UPLOAD_BYTES)
      expect(decodedBytes.byteLength % 4).toBe(0)
      expect(() => new TextDecoder("utf-8", { fatal: true }).decode(decodedBytes)).not.toThrow()
    }
  })
})

describe("Upload limits", () => {
  it("refuses unsupported types, oversized images/text/PDFs, and excess counts", () => {
    expect(Option.isSome(uploadProblem([], { name: "archive.zip", size: 100, kind: "unsupported" }))).toBe(true)
    expect(Option.isSome(uploadProblem([], { name: "huge.png", size: 9 * 1024 * 1024, kind: "image" }))).toBe(true)
    expect(Option.isSome(uploadProblem([], { name: "huge.txt", size: 600 * 1024, kind: "text" }))).toBe(true)
    expect(Option.isSome(uploadProblem([], { name: "huge.pdf", size: 26 * 1024 * 1024, kind: "pdf" }))).toBe(true)
    expect(Option.isNone(uploadProblem([], { name: "ok.pdf", size: 2 * 1024 * 1024, kind: "pdf" }))).toBe(true)
  })
})

describe("Chat requests", () => {
  it("gives every send and retry new IDs", () => {
    const first = Effect.runSync(chatSend(chatId, "Hi", request))
    const second = Effect.runSync(chatSend(chatId, "Hi", request))
    expect(new Set([first.messageId, first.responseId, second.messageId, second.responseId]).size).toBe(4)
    const retry = Effect.runSync(chatRetry(chatId, first.responseId, request))
    expect(retry.replaces).toBe(first.responseId)
    expect(retry.responseId).not.toBe(first.responseId)
  })

  it("starts from the transcript's latest response's settings, else the defaults", () => {
    expect(chatRequestSettings([])).toEqual({ ...defaultResponseSettings, model: Option.none(), reasoningEffort: Option.none() })
    const messages = Schema.decodeUnknownSync(Schema.Array(ChatMessage))([
      { type: "user", id: "message-1", text: "Hi", attachments: [], time: 0 },
      { type: "assistant", id, model: "qwen3-8b", reasoningEffort: "high", settings: { systemPrompt: "Be brief.", temperature: 0.5, stop: ["END"] }, started: 0, content: [] },
      { type: "user", id: "message-2", text: "Again", attachments: [], time: 1 },
    ])
    const settings = chatRequestSettings(messages)
    expect(settings.model).toEqual(Option.some("qwen3-8b"))
    expect(settings.reasoningEffort).toEqual(Option.some("high"))
    expect(settings.systemPrompt).toBe("Be brief.")
    expect(settings.temperature).toEqual(Option.some(0.5))
    expect(settings.stop).toEqual(["END"])
  })

  it("makes a request only once a model is chosen", () => {
    const settings = chatRequestSettings([])
    expect(chatRequest(settings)).toEqual(Option.none())
    expect(chatRequest({ ...settings, model: Option.some(request.model) })).toEqual(Option.some(request))
  })
})

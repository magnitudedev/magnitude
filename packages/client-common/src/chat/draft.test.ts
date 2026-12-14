import { describe, expect, it } from "vitest"
import { Registry } from "@effect-atom/atom-react"
import { Effect, Option, Schema } from "effect"
import { ChatAssistantMessage, ChatMessage, ChatMessagePayload, ChatUserMessage, MAX_MESSAGE_UPLOAD_BYTES, MessageId, ServingModelId, SessionId } from "@magnitudedev/sdk"
import {
  type ChatDraft,
  chatComposerText,
  chatComposerUploads,
  chatUploadPreparations,
  chatRequest,
  chatRequestSettings,
  chatRetry,
  chatSend,
  completeChatSubmission,
  defaultResponseSettings,
  hasPendingImageUpload,
  newChatDraft,
  type PendingUpload,
  type PreparingUpload,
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
  it("restores an attachment-only message from the transcript as a sendable draft", () => {
    const message = Schema.decodeUnknownSync(ChatUserMessage)({
      type: "user", id: "message-1", text: "", time: 0,
      attachments: [
        { type: "image", image: { id: "photo", name: "photo.png", mediaType: "image/png", bytes: 100, width: 1, height: 1 } },
        { type: "file", id: "report", name: "report.pdf", mediaType: "application/pdf", bytes: MAX_MESSAGE_UPLOAD_BYTES - 100, truncated: false },
      ],
    })
    const recovered = newChatDraft({}, { chatId, message })
    expect(recovered.uploads.map(({ name }) => name)).toEqual(["photo.png", "report.pdf"])
    expect(hasPendingImageUpload(recovered.uploads)).toBe(true)
    expect(Option.isSome(uploadProblem(recovered.uploads, { name: "extra.txt", size: 1, kind: "text" }))).toBe(true)

    const target = SessionId.make("new-chat")
    const sent = Effect.runSync(chatSend(target, recovered.text, request, recovered.uploads.map(({ upload }) => upload)))
    expect(Schema.encodeSync(ChatMessagePayload)(sent)).toMatchObject({
      chatId: target,
      text: "",
      uploads: ["photo", "report"].map((attachmentId) => ({ type: "saved_attachment", chatId, messageId: message.id, attachmentId })),
    })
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

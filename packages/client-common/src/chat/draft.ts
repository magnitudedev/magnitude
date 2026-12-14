import { Atom } from "@effect-atom/atom-react"
import { Effect, Option, Schema } from "effect"
import {
  type ChatAssistantMessage,
  type ChatAttachment,
  chatAttachmentFile,
  type ChatMessagePayload,
  type ChatMessageUpload,
  type ChatMessage,
  type ChatRetryPayload,
  type ChatUserMessage,
  generateMessageId,
  latestResponse,
  MAX_FILE_UPLOAD_BYTES,
  MAX_IMAGE_FILE_UPLOAD_BYTES,
  MAX_MESSAGE_UPLOAD_BYTES,
  MAX_MESSAGE_UPLOAD_COUNT,
  MAX_TEXT_FILE_UPLOAD_BYTES,
  type MessageId,
  type RawMessageUpload,
  RequestedResponseSettings,
  type ResponseReasoningEffort,
  responseExceedsContext,
  responseStatus,
  type SavedChatAttachmentReference,
  type ServingModelId,
  type SessionId,
} from "@magnitudedev/sdk"

/** What the next request asks for: a model, its reasoning level and the sampling settings. */
export type ChatRequestSettings = RequestedResponseSettings & {
  readonly model: Option.Option<ServingModelId>
  readonly reasoningEffort: Option.Option<ResponseReasoningEffort>
}

/** A request as sent: its model chosen. */
export interface ChatRequest {
  readonly model: ServingModelId
  readonly reasoningEffort: Option.Option<ResponseReasoningEffort>
  readonly settings: RequestedResponseSettings
}

/** A file chosen in the composer, waiting to be sent. */
export type PendingUpload = {
  readonly key: string
  readonly name: string
  readonly previewUrl: Option.Option<string>
} & (
  | { readonly upload: RawMessageUpload }
  | { readonly upload: SavedChatAttachmentReference; readonly attachment: ChatAttachment }
)

export type UploadKind = "image" | "text" | "pdf" | "unsupported"

/** A file currently being read before it joins the composer's staged uploads. */
export interface PreparingUpload {
  readonly key: string
  readonly name: string
  readonly size: number
  readonly kind: UploadKind
}

const megabytes = (bytes: number) => `${Math.round(bytes / (1024 * 1024))} MB`
const kilobytes = (bytes: number) => `${Math.round(bytes / 1024)} KB`
const base64DecodedBytes = (data: string) => {
  const padding = data.endsWith("==") ? 2 : data.endsWith("=") ? 1 : 0
  return Math.max(0, Math.floor((data.length * 3) / 4) - padding)
}
const uploadBytes = (item: PendingUpload | PreparingUpload) =>
  "attachment" in item ? chatAttachmentFile(item.attachment).bytes
    : "upload" in item ? base64DecodedBytes(item.upload.data) : item.size

/** Why a file cannot join a message's attachments, if it cannot: unsupported type, too many files, too large a file, or too much together. */
export const uploadProblem = (
  current: ReadonlyArray<PendingUpload | PreparingUpload>,
  file: { readonly name: string; readonly size: number; readonly kind: UploadKind },
): Option.Option<string> => {
  if (file.kind === "unsupported") {
    return Option.some(`${file.name} is not a supported file type. Attach PNG, JPEG, or WebP images, PDFs, or plain text/code files.`)
  }
  if (current.length >= MAX_MESSAGE_UPLOAD_COUNT) {
    return Option.some(`A message can carry up to ${MAX_MESSAGE_UPLOAD_COUNT} files, so ${file.name} was not attached.`)
  }
  if (file.kind === "image" && file.size > MAX_IMAGE_FILE_UPLOAD_BYTES) {
    return Option.some(`${file.name} is larger than ${megabytes(MAX_IMAGE_FILE_UPLOAD_BYTES)}, the most an image can be, so it was not attached.`)
  }
  if (file.kind === "text" && file.size > MAX_TEXT_FILE_UPLOAD_BYTES) {
    return Option.some(`${file.name} is larger than ${kilobytes(MAX_TEXT_FILE_UPLOAD_BYTES)}, the most a text file can be, so it was not attached.`)
  }
  if (file.kind === "pdf" && file.size > MAX_FILE_UPLOAD_BYTES) {
    return Option.some(`${file.name} is larger than ${megabytes(MAX_FILE_UPLOAD_BYTES)}, the most a PDF can be, so it was not attached.`)
  }
  if (current.reduce((sum, pending) => sum + uploadBytes(pending), 0) + file.size > MAX_MESSAGE_UPLOAD_BYTES) {
    return Option.some(`Attachments to one message can total up to ${megabytes(MAX_MESSAGE_UPLOAD_BYTES)}, so ${file.name} was not attached.`)
  }
  return Option.none()
}

export const pendingUploadKind = (pending: PendingUpload): Exclude<UploadKind, "unsupported"> => {
  if ("attachment" in pending) {
    switch (pending.attachment._tag) {
      case "image": return "image"
      case "text_file": return "text"
      case "file": return "pdf"
    }
  }
  switch (pending.upload.type) {
    case "raw_image_clipboard":
    case "raw_image_file": return "image"
    case "raw_text_file": return "text"
    case "raw_file": return "pdf"
  }
}

export const hasPendingImageUpload = (uploads: ReadonlyArray<PendingUpload>): boolean =>
  uploads.some((pending) => pendingUploadKind(pending) === "image")

export interface ChatDraft {
  readonly text: string
  readonly uploads: ReadonlyArray<PendingUpload>
  /** The settings chosen for the next request, over the chat's own. */
  readonly settings: Partial<ChatRequestSettings>
  /** The latest submission: its response, text, and uploads. */
  readonly submitted: {
    readonly id: MessageId
    readonly text: string
    readonly uploads: ReadonlyArray<PendingUpload>
  } | null
}

/** Start with the failed message when opening a new chat after a context limit error. */
export const newChatDraft = (
  settings: ChatDraft["settings"],
  source?: { readonly chatId: SessionId; readonly message: ChatUserMessage },
): ChatDraft => ({
  text: source?.message.text ?? "",
  uploads: source?.message.attachments.map((attachment): PendingUpload => {
    const file = chatAttachmentFile(attachment)
    return {
      key: file.id,
      name: file.name,
      previewUrl: Option.none(),
      attachment,
      upload: { type: "saved_attachment", chatId: source.chatId, messageId: source.message.id, attachmentId: file.id },
    }
  }) ?? [],
  settings,
  submitted: null,
})

export const defaultResponseSettings = Schema.decodeUnknownSync(RequestedResponseSettings)({
  systemPrompt: "You are a helpful assistant chatting inside Magnitude, an app that runs AI models on the user's hardware.",
  stop: [],
})

/** The settings a chat's next request starts from: those of its transcript's latest response, else the defaults. */
export const chatRequestSettings = (messages: ReadonlyArray<ChatMessage>): ChatRequestSettings =>
  Option.match(latestResponse(messages), {
    onNone: () => ({ ...defaultResponseSettings, model: Option.none(), reasoningEffort: Option.none() }),
    onSome: (response) => ({ ...response.settings, model: Option.some(response.model), reasoningEffort: response.reasoningEffort }),
  })

/** The request these settings make, once a model is chosen. */
export const chatRequest = ({ model, reasoningEffort, ...settings }: ChatRequestSettings): Option.Option<ChatRequest> =>
  Option.map(model, (chosen) => ({ model: chosen, reasoningEffort, settings }))

/** Presentation drafts survive navigation without copying the watched chat. */
export const selectedChat = Atom.keepAlive(Atom.make<SessionId | null>(null))
export const chatDraft = Atom.family((id: SessionId | null) =>
  Atom.keepAlive(Atom.make<ChatDraft>({ text: "", uploads: [], settings: {}, submitted: null }))
)
/** File reads in progress for a chat's composer, including reads started before navigating away. */
export const chatUploadPreparations = Atom.family((id: SessionId | null) =>
  Atom.keepAlive(Atom.make<ReadonlyArray<PreparingUpload>>([]))
)

/** Sends text and optional uploads as a new message, with new IDs for the message and its response. */
export const chatSend = (
  chatId: SessionId,
  text: string,
  request: ChatRequest,
  uploads: ReadonlyArray<ChatMessageUpload> = [],
): Effect.Effect<ChatMessagePayload> =>
  Effect.map(Effect.all([generateMessageId, generateMessageId]), ([messageId, responseId]) => ({
    chatId,
    messageId,
    responseId,
    text,
    uploads,
    ...request,
  }))

/** Requests a new response in place of the latest one. */
export const chatRetry = (
  chatId: SessionId,
  replaces: MessageId,
  request: ChatRequest
): Effect.Effect<ChatRetryPayload> =>
  Effect.map(generateMessageId, (responseId) => ({ chatId, responseId, replaces, ...request }))

export const completeChatSubmission = (
  draft: ChatDraft,
  text: string,
  id: MessageId,
  retry: boolean,
  uploads: ReadonlyArray<PendingUpload> = [],
): ChatDraft => {
  const sameUploads =
    draft.uploads.length === uploads.length &&
    draft.uploads.every((item, index) => item.key === uploads[index]?.key)
  return {
    ...draft,
    text: !retry && draft.text === text ? "" : draft.text,
    uploads: !retry && sameUploads ? [] : draft.uploads,
    submitted: { id, text, uploads },
  }
}

const restoresFailed = (draft: ChatDraft, last: ChatAssistantMessage | undefined): boolean =>
  draft.text === "" &&
  draft.uploads.length === 0 &&
  last !== undefined &&
  responseStatus(last) === "failed" &&
  !responseExceedsContext(last) &&
  last.id === draft.submitted?.id

/**
 * A failed response restores its captured input only while the next draft is still empty, so it can be edited and sent
 * again. One that outgrew the context is not: sending into the same chat can't succeed, so the input goes to the new
 * chat its response offers instead.
 */
export const chatComposerText = (draft: ChatDraft, last: ChatAssistantMessage | undefined): string =>
  draft.text || (restoresFailed(draft, last) ? draft.submitted!.text : "")

export const chatComposerUploads = (
  draft: ChatDraft,
  last: ChatAssistantMessage | undefined,
): ReadonlyArray<PendingUpload> =>
  draft.uploads.length > 0 ? draft.uploads : restoresFailed(draft, last) ? draft.submitted!.uploads : []

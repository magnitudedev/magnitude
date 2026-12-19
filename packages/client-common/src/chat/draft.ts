import { Atom, Registry } from "@effect-atom/atom-react"
import { QueryClient } from "@magnitudedev/effect-query"
import { Effect, Option, Schema } from "effect"
import {
  type AttachmentId,
  type ChatAssistantMessage,
  type ChatAttachment,
  type ChatAttachmentContent,
  type ChatMessagePayload,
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
  type ServingModelId,
  type SessionId,
} from "@magnitudedev/sdk"
import type { AgentClient } from "../state/agent-client"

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
export interface PendingUpload {
  readonly key: string
  readonly name: string
  readonly upload: RawMessageUpload
  readonly previewUrl: Option.Option<string>
}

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
  "upload" in item ? base64DecodedBytes(item.upload.data) : item.size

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

export const hasPendingImageUpload = (uploads: ReadonlyArray<PendingUpload>): boolean =>
  uploads.some((pending) => pending.upload.type === "raw_image_clipboard" || pending.upload.type === "raw_image_file")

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
  uploads: ReadonlyArray<RawMessageUpload> = [],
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

const utf8BytesToBase64 = (bytes: Uint8Array): string => {
  let binary = ""
  for (let i = 0; i < bytes.length; i += 0x8000) {
    binary += String.fromCharCode(...bytes.subarray(i, i + 0x8000))
  }
  return btoa(binary)
}

const textToUploadBase64 = (text: string): string => {
  const encoded = new TextEncoder().encode(text)
  if (encoded.byteLength <= MAX_TEXT_FILE_UPLOAD_BYTES) {
    return utf8BytesToBase64(encoded)
  }
  // Back off from any split UTF-8 continuation bytes (10xxxxxx) so truncated text stays valid UTF-8.
  let end = MAX_TEXT_FILE_UPLOAD_BYTES
  while (end > 0 && (encoded[end]! & 0xc0) === 0x80) {
    end -= 1
  }
  return utf8BytesToBase64(encoded.subarray(0, end))
}

const carryoverPreviewUrl = (upload: RawMessageUpload): Option.Option<string> =>
  upload.type === "raw_image_file" || upload.type === "raw_image_clipboard"
    ? Option.some(`data:${upload.mediaType};base64,${upload.data}`)
    : Option.none()

/**
 * Clones a submitted upload for the new-chat composer with a fresh key and a self-contained data URL
 * preview so revoking previews on one draft can never break another.
 */
export const clonePendingUploadForNewDraft = (
  pending: PendingUpload,
  key: string,
): PendingUpload => ({
  key,
  name: pending.name,
  upload: pending.upload,
  previewUrl: carryoverPreviewUrl(pending.upload),
})

/**
 * Returns the exact in-memory uploads originally submitted for `responseId` when they are still
 * present and complete on `draft.submitted`; otherwise `Option.none()` so callers fall back to
 * reloading stored attachments from the chat store.
 */
export const carryoverSubmittedUploads = (
  draft: ChatDraft,
  responseId: MessageId,
  attachmentCount: number,
  keyPrefix = `carryover:${responseId}`,
): Option.Option<ReadonlyArray<PendingUpload>> => {
  if (attachmentCount === 0) return Option.some([])
  if (
    draft.submitted !== null &&
    draft.submitted.id === responseId &&
    draft.submitted.uploads.length === attachmentCount
  ) {
    return Option.some(
      draft.submitted.uploads.map((item, idx) =>
        clonePendingUploadForNewDraft(item, `${keyPrefix}:${idx}`),
      ),
    )
  }
  return Option.none()
}

export const preparingUploadForAttachment = (
  attachment: ChatAttachment,
  key: string,
): PreparingUpload => {
  switch (attachment._tag) {
    case "image":
      return { key, name: attachment.image.name, size: attachment.image.bytes, kind: "image" }
    case "text_file":
      return { key, name: attachment.name, size: attachment.bytes, kind: "text" }
    case "file":
      return {
        key,
        name: attachment.name,
        size: attachment.bytes,
        kind: attachment.mediaType.toLowerCase() === "application/pdf" || attachment.name.toLowerCase().endsWith(".pdf")
          ? "pdf"
          : "text",
      }
  }
}

/**
 * Reconstructs a composer `PendingUpload` from a saved transcript attachment and its stored payload.
 * Images and raw files preserve their binary bytes; text files and extracted-text PDFs are carried
 * over as UTF-8 text uploads so the new chat can resend them cleanly.
 */
export const storedAttachmentToPendingUpload = (
  attachment: ChatAttachment,
  content: ChatAttachmentContent,
  key: string,
): Option.Option<PendingUpload> => {
  switch (attachment._tag) {
    case "image": {
      if (Option.isNone(content.data)) return Option.none()
      const upload: RawMessageUpload = {
        type: "raw_image_file",
        data: content.data.value,
        filename: attachment.image.name,
        mediaType: attachment.image.mediaType,
        width: attachment.image.width,
        height: attachment.image.height,
      }
      return Option.some({
        key,
        name: attachment.image.name,
        upload,
        previewUrl: carryoverPreviewUrl(upload),
      })
    }
    case "text_file": {
      if (Option.isNone(content.text)) return Option.none()
      return Option.some({
        key,
        name: attachment.name,
        upload: {
          type: "raw_text_file",
          data: textToUploadBase64(content.text.value),
          filename: attachment.name,
        },
        previewUrl: Option.none(),
      })
    }
    case "file": {
      if (Option.isSome(content.data)) {
        return Option.some({
          key,
          name: attachment.name,
          upload: {
            type: "raw_file",
            data: content.data.value,
            filename: attachment.name,
            mediaType: attachment.mediaType,
          },
          previewUrl: Option.none(),
        })
      }
      if (Option.isSome(content.text)) {
        return Option.some({
          key,
          name: attachment.name,
          upload: {
            type: "raw_text_file",
            data: textToUploadBase64(content.text.value),
            filename: attachment.name,
          },
          previewUrl: Option.none(),
        })
      }
      return Option.none()
    }
  }
}

export interface ChatTurnCarryover {
  readonly chatId: SessionId
  readonly sourceDraft: ChatDraft
  readonly asked: ChatUserMessage
  readonly responseId: MessageId
}

export const readStoredChatAttachment = (
  registry: Registry.Registry,
  client: AgentClient,
  chatId: SessionId,
  attachmentId: AttachmentId,
): Promise<ChatAttachmentContent | undefined> =>
  Effect.runPromise(
    Registry.getResult(registry, client.runtime.atom(QueryClient.QueryClient)).pipe(
      Effect.flatMap((queryClient) =>
        queryClient.ensure(client.Chat.ReadChatAttachment({ chatId, attachmentId })),
      ),
    ),
  ).catch(() => undefined)

/**
 * Prepares the new-chat composer draft (`chatDraft(null)`) from a failed turn whose chat outgrew
 * its context, carrying over both message text and attachments.
 */
export const carryoverChatTurnToNewDraft = async (
  registry: Registry.Registry,
  settings: Partial<ChatRequestSettings>,
  carryover: ChatTurnCarryover,
  readAttachment: (
    chatId: SessionId,
    attachmentId: AttachmentId,
  ) => Promise<ChatAttachmentContent | undefined>,
): Promise<void> => {
  const newDraftAtom = chatDraft(null)
  const newPreparationAtom = chatUploadPreparations(null)
  const attachments = carryover.asked.attachments
  const stamp = `${Date.now()}:${Math.random()}`
  const immediate = carryoverSubmittedUploads(
    carryover.sourceDraft,
    carryover.responseId,
    attachments.length,
    `carryover:${carryover.responseId}:${stamp}`,
  )

  registry.set(newPreparationAtom, [])
  registry.set(newDraftAtom, {
    text: carryover.asked.text,
    uploads: Option.getOrElse(immediate, () => []),
    settings,
    submitted: null,
  })

  if (Option.isSome(immediate) || attachments.length === 0) return

  const planned = attachments.map((attachment, idx) => {
    const attachmentId = attachment._tag === "image" ? attachment.image.id : attachment.id
    const key = `carryover:${attachmentId}:${idx}:${stamp}`
    return { attachment, attachmentId, entry: preparingUploadForAttachment(attachment, key) }
  })
  registry.set(newPreparationAtom, planned.map((item) => item.entry))

  try {
    const loaded = await Promise.all(
      planned.map(async (item) => ({
        ...item,
        content: await readAttachment(carryover.chatId, item.attachmentId).catch(() => undefined),
      })),
    )
    const activeKeys = new Set(registry.get(newPreparationAtom).map((item) => item.key))
    const recovered: PendingUpload[] = []
    const finishedKeys = new Set<string>()
    for (const { attachment, entry, content } of loaded) {
      if (!activeKeys.has(entry.key)) continue
      finishedKeys.add(entry.key)
      if (content === undefined) continue
      const upload = storedAttachmentToPendingUpload(attachment, content, entry.key)
      if (Option.isSome(upload)) recovered.push(upload.value)
    }
    if (recovered.length > 0) {
      const latest = registry.get(newDraftAtom)
      registry.set(newDraftAtom, {
        ...latest,
        uploads: [...latest.uploads, ...recovered],
        submitted: null,
      })
    }
    if (finishedKeys.size > 0) {
      registry.set(
        newPreparationAtom,
        registry.get(newPreparationAtom).filter((item) => !finishedKeys.has(item.key)),
      )
    }
  } catch {
    const plannedKeys = new Set(planned.map((item) => item.entry.key))
    registry.set(
      newPreparationAtom,
      registry.get(newPreparationAtom).filter((item) => !plannedKeys.has(item.key)),
    )
  }
}

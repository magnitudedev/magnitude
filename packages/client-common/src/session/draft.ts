import { Atom } from "@effect-atom/atom-react"
import { Effect, Option, Schema } from "effect"
import {
  type Attachment,
  type AttachmentId,
  generateMessageId,
  MAX_FILE_UPLOAD_BYTES,
  MAX_IMAGE_FILE_UPLOAD_BYTES,
  MAX_MESSAGE_UPLOAD_BYTES,
  MAX_MESSAGE_UPLOAD_COUNT,
  type RawMentionOccurrence,
  type RawMessageUpload,
  RequestedTurnSettings,
  type ResponseReasoningEffort,
  type SendMessagePayload,
  type ServingModelId,
  type SessionId,
  type WithdrawnMessage,
} from "@magnitudedev/sdk"

/** What the next message asks for: a model, its reasoning level and the sampling settings. */
export type SessionRequestSettings = RequestedTurnSettings & {
  readonly model: Option.Option<ServingModelId>
  readonly reasoningEffort: Option.Option<ResponseReasoningEffort>
}

/** A file chosen in the composer, waiting to be sent. */
export interface PendingUpload {
  readonly key: string
  readonly name: string
  readonly upload: RawMessageUpload
  readonly previewUrl: Option.Option<string>
}

const megabytes = (bytes: number) => `${Math.round(bytes / (1024 * 1024))} MB`
const uploadBytes = (pending: PendingUpload) => Math.floor((pending.upload.data.length * 3) / 4)

/** Why a file cannot join a message's attachments, if it cannot: too many files, too large a file, or too much together. */
export const uploadProblem = (
  current: ReadonlyArray<PendingUpload>,
  file: { readonly name: string; readonly size: number; readonly image: boolean },
): Option.Option<string> => {
  if (current.length >= MAX_MESSAGE_UPLOAD_COUNT) return Option.some(`A message can carry up to ${MAX_MESSAGE_UPLOAD_COUNT} files, so ${file.name} was not attached.`)
  const limit = file.image ? MAX_IMAGE_FILE_UPLOAD_BYTES : MAX_FILE_UPLOAD_BYTES
  if (file.size > limit) return Option.some(`${file.name} is larger than ${megabytes(limit)}, the most ${file.image ? "an image" : "a file"} can be, so it was not attached.`)
  if (current.reduce((sum, pending) => sum + uploadBytes(pending), 0) + file.size > MAX_MESSAGE_UPLOAD_BYTES) {
    return Option.some(`Attachments to one message can total up to ${megabytes(MAX_MESSAGE_UPLOAD_BYTES)}, so ${file.name} was not attached.`)
  }
  return Option.none()
}

export interface SessionDraft {
  readonly text: string
  readonly settings: Partial<SessionRequestSettings>
  readonly uploads: ReadonlyArray<PendingUpload>
  readonly saved: ReadonlyArray<Attachment>
  readonly mentions: ReadonlyArray<RawMentionOccurrence>
}

export const emptyDraft: SessionDraft = { text: "", settings: {}, uploads: [], saved: [], mentions: [] }

export const defaultTurnSettings = Schema.decodeUnknownSync(RequestedTurnSettings)({ stop: [] })

/** The settings a session's next message starts from. */
export const sessionRequestSettings = (model: Option.Option<ServingModelId>): SessionRequestSettings => ({
  ...defaultTurnSettings,
  model,
  reasoningEffort: Option.none(),
})

/** The open conversation, or none for a new one. Presentation state that survives navigation. */
export const selectedSession = Atom.keepAlive(Atom.make<SessionId | null>(null))

/** Each conversation's composer draft, kept while the user moves between conversations. */
export const sessionDraft = Atom.family((id: SessionId | null) => Atom.keepAlive(Atom.make<SessionDraft>(emptyDraft)))

const savedId = (attachment: Attachment): Option.Option<AttachmentId> => {
  switch (attachment._tag) {
    case "image":
    case "mentioned_image":
      return Option.some(attachment.image.id)
    case "text_file":
    case "file":
      return Option.some(attachment.id)
    default:
      return Option.none()
  }
}

/** The message this draft sends, with a new ID. */
export const sessionSend = (
  sessionId: SessionId,
  draft: SessionDraft,
  request: { readonly model: ServingModelId; readonly reasoningEffort: Option.Option<ResponseReasoningEffort>; readonly settings: RequestedTurnSettings },
): Effect.Effect<SendMessagePayload> =>
  Effect.map(generateMessageId, (messageId) => ({
    sessionId,
    messageId,
    text: draft.text,
    uploads: draft.uploads.map((pending) => pending.upload),
    savedAttachments: draft.saved.flatMap((attachment) => Option.toArray(savedId(attachment))),
    mentions: draft.mentions,
    model: request.model,
    reasoningEffort: request.reasoningEffort,
    settings: request.settings,
  }))

/** Whether any staged upload is an image (used to gate/warn on non-vision models). */
export const hasPendingImageUpload = (uploads: ReadonlyArray<PendingUpload>): boolean =>
  uploads.some((pending) => pending.upload.type === "raw_image_file" || pending.upload.type === "raw_image_clipboard")

/** Whether a draft has anything to send. */
export const draftSendable = (draft: SessionDraft) =>
  draft.text.trim().length > 0 || draft.uploads.length > 0 || draft.saved.length > 0

/** Messages returned to the composer: their text joins the draft's, their attachments its saved ones. */
export const restoreToDraft = (draft: SessionDraft, returned: ReadonlyArray<WithdrawnMessage>): SessionDraft => ({
  ...draft,
  text: [...returned.map((message) => message.text), ...(draft.text.length > 0 ? [draft.text] : [])].join("\n\n"),
  saved: [...returned.flatMap((message) => message.attachments.filter((attachment) => Option.isSome(savedId(attachment)))), ...draft.saved],
})

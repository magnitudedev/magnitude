import { englishPresentation, type PresentationText } from "../utils/presentation-text"
import { Atom } from "@effect-atom/atom-react"
import { Effect, Option, Schema } from "effect"
import {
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
  type AgentMode,
  type SessionConfig,
  type ServingModelId,
  type SessionId,
  type StoredFile,
  type UserPart,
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

/** A file being read before it joins the composer's uploads. */
export interface PreparingUpload {
  readonly pasted?: boolean
  readonly key: string
  readonly name: string
  readonly size: number
}

const megabytes = (bytes: number) => `${Math.round(bytes / (1024 * 1024))} MB`
const uploadBytes = (item: PendingUpload | PreparingUpload) => "upload" in item ? Math.floor((item.upload.data.length * 3) / 4) : item.size

/** Why a file cannot join a message's attachments, if it cannot: too many files, too large a file, or too much together. */
export const uploadProblem = (
  current: ReadonlyArray<PendingUpload | PreparingUpload>,
  file: { readonly name: string; readonly size: number; readonly image: boolean },
  text: PresentationText = englishPresentation,
): Option.Option<string> => {
  if (current.length >= MAX_MESSAGE_UPLOAD_COUNT) return Option.some(text("A message can carry up to {count} files, so {name} was not attached.", { count: MAX_MESSAGE_UPLOAD_COUNT, name: file.name }))
  const limit = file.image ? MAX_IMAGE_FILE_UPLOAD_BYTES : MAX_FILE_UPLOAD_BYTES
  if (file.size > limit) return Option.some(text(file.image ? "{name} is larger than {limit}, the most an image can be, so it was not attached." : "{name} is larger than {limit}, the most a file can be, so it was not attached.", { name: file.name, limit: megabytes(limit) }))
  if (current.reduce((sum, item) => sum + uploadBytes(item), 0) + file.size > MAX_MESSAGE_UPLOAD_BYTES) {
    return Option.some(text("Attachments to one message can total up to {limit}, so {name} was not attached.", { limit: megabytes(MAX_MESSAGE_UPLOAD_BYTES), name: file.name }))
  }
  return Option.none()
}

export interface SessionDraft {
  readonly text: string
  /** An unselected mode follows the user's default until this draft becomes a chat. */
  readonly settings: Pick<SessionConfig, "model" | "reasoningEffort"> & { readonly mode?: AgentMode }
  /** Working folder chosen for a new chat before its first message is sent. */
  readonly cwd?: string
  readonly uploads: ReadonlyArray<PendingUpload>
  readonly saved: ReadonlyArray<StoredFile>
  readonly mentions: ReadonlyArray<RawMentionOccurrence>
}

export const emptyDraft: SessionDraft = { text: "", settings: { model: Option.none(), reasoningEffort: Option.none() }, uploads: [], saved: [], mentions: [] }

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

/** The files being read for each conversation's draft, also after the user moves to another conversation. */
export const preparingUploads = Atom.family((id: SessionId | null) => Atom.keepAlive(Atom.make<ReadonlyArray<PreparingUpload>>([])))

/** The message this draft sends, with a new ID. */
export const sessionSend = (
  sessionId: SessionId,
  draft: SessionDraft,
  request: { readonly mode: AgentMode; readonly cwd?: string; readonly model: ServingModelId; readonly reasoningEffort: Option.Option<ResponseReasoningEffort>; readonly settings: RequestedTurnSettings },
): Effect.Effect<SendMessagePayload> =>
  Effect.map(generateMessageId, (messageId) => ({
    sessionId,
    messageId,
    text: draft.text,
    uploads: draft.uploads.map((pending) => pending.upload),
    savedBlobs: draft.saved.map((file) => file.id),
    mentions: draft.mentions,
    mode: request.mode,
    cwd: Option.fromNullable(request.cwd ?? draft.cwd),
    model: request.model,
    reasoningEffort: request.reasoningEffort,
    settings: request.settings,
  }))

/** Whether any staged upload is an image (used to gate/warn on non-vision models). */
export const hasPendingImageUpload = (uploads: ReadonlyArray<PendingUpload>): boolean =>
  uploads.some((pending) => pending.upload.type === "raw_image_file" || pending.upload.type === "raw_image_clipboard")

/** Whether a draft has anything to send, and all of it: a message never leaves without a file that is still being read. */
export const draftSendable = (draft: SessionDraft, preparing: ReadonlyArray<PreparingUpload>) =>
  preparing.length === 0 && (draft.text.trim().length > 0 || draft.uploads.length > 0 || draft.saved.length > 0 || draft.mentions.length > 0)

const formatMentionToken = (part: Extract<UserPart, { _tag: "file_mention" | "directory_mention" | "skill" }>): string => {
  switch (part._tag) {
    case "file_mention":
      return Option.match(part.range, {
        onNone: () => `@${part.path}`,
        onSome: (range) => `@${part.path}:${range.start}-${range.end}`,
      })
    case "directory_mention":
      return `@${part.path}`
    case "skill":
      return `$${part.name}`
  }
}

let nextMentionSeq = 1
const nextMentionOccurrenceId = (): string => `restored:${nextMentionSeq++}`

/**
 * Merges two drafts (`prefix` before `suffix`) in one routine:
 * - Joins non-empty text with `\n\n` and shifts every inline mention range in `suffix` by the prefix offset.
 * - Guarantees every mention `occurrenceId` in the merged draft is unique across repeated restorations.
 */
export const mergeDrafts = (prefix: SessionDraft, suffix: SessionDraft): SessionDraft => {
  const hasPrefix = prefix.text.length > 0
  const hasSuffix = suffix.text.length > 0
  const text = hasPrefix && hasSuffix ? `${prefix.text}\n\n${suffix.text}` : hasPrefix ? prefix.text : suffix.text
  const offset = hasPrefix && hasSuffix ? prefix.text.length + 2 : 0

  const usedIds = new Set<string>()
  const mentions: RawMentionOccurrence[] = []
  for (const occurrence of prefix.mentions) {
    const occurrenceId = usedIds.has(occurrence.occurrenceId) ? nextMentionOccurrenceId() : occurrence.occurrenceId
    usedIds.add(occurrenceId)
    mentions.push(occurrenceId === occurrence.occurrenceId ? occurrence : { ...occurrence, occurrenceId })
  }
  for (const occurrence of suffix.mentions) {
    const occurrenceId = usedIds.has(occurrence.occurrenceId) ? nextMentionOccurrenceId() : occurrence.occurrenceId
    usedIds.add(occurrenceId)
    const placement = occurrence.placement._tag === "inline" && offset > 0
      ? { _tag: "inline" as const, start: occurrence.placement.start + offset, end: occurrence.placement.end + offset }
      : occurrence.placement
    mentions.push({ ...occurrence, occurrenceId, placement })
  }

  const cwd = suffix.cwd ?? prefix.cwd
  return {
    settings: suffix.settings,
    ...(cwd !== undefined ? { cwd } : {}),
    text,
    uploads: [...prefix.uploads, ...suffix.uploads],
    saved: [...prefix.saved, ...suffix.saved],
    mentions,
  }
}

/** Losslessly reconstructs composer text, inline mentions, and saved blobs from withdrawn `UserPart[]` messages. */
export const restoreToDraft = (draft: SessionDraft, returned: ReadonlyArray<WithdrawnMessage>): SessionDraft => {
  let text = ""
  const mentions: RawMentionOccurrence[] = []
  const saved: StoredFile[] = []

  returned.forEach((message, messageIndex) => {
    if (messageIndex > 0 && text.length > 0) text += "\n\n"
    for (const part of message.parts) {
      switch (part._tag) {
        case "text":
          text += part.text
          break
        case "file":
          saved.push(part.file)
          break
        case "file_mention": {
          const token = formatMentionToken(part)
          const start = text.length
          text += token
          const end = text.length
          mentions.push({
            occurrenceId: nextMentionOccurrenceId(),
            attachment: Option.match(part.range, {
              onNone: () => ({ type: "mention_file" as const, path: part.path }),
              onSome: (range) => ({ type: "mention_file_range" as const, path: part.path, startLine: range.start, endLine: range.end }),
            }),
            placement: { _tag: "inline", start, end },
          })
          break
        }
        case "directory_mention": {
          const token = formatMentionToken(part)
          const start = text.length
          text += token
          const end = text.length
          mentions.push({
            occurrenceId: nextMentionOccurrenceId(),
            attachment: { type: "mention_directory", path: part.path },
            placement: { _tag: "inline", start, end },
          })
          break
        }
        case "skill": {
          const token = formatMentionToken(part)
          const start = text.length
          text += token
          const end = text.length
          mentions.push({
            occurrenceId: nextMentionOccurrenceId(),
            attachment: { type: "mention_skill", path: part.path, name: part.name },
            placement: { _tag: "inline", start, end },
          })
          break
        }
      }
    }
  })

  return mergeDrafts({ ...emptyDraft, text, saved, mentions }, draft)
}

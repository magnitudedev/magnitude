import { Atom } from "@effect-atom/atom-react"
import { Effect, Option, Schema } from "effect"
import {
  type ChatAssistantMessage,
  type ChatImageUpload,
  type ChatMessagePayload,
  type ChatMessage,
  type ChatRetryPayload,
  generateMessageId,
  latestResponse,
  type MessageId,
  RequestedResponseSettings,
  type ResponseReasoningEffort,
  responseExceedsContext,
  responseStatus,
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

export interface ChatDraft {
  readonly text: string
  /** The images the next message carries, as the composer scaled them, in the order they were added. */
  readonly uploads: readonly ChatImageUpload[]
  /** The settings chosen for the next request, over the chat's own. */
  readonly settings: Partial<ChatRequestSettings>
  /** The latest submission: its response and the text it sent. */
  readonly submitted: {
    readonly id: MessageId
    readonly text: string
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

/** Sends text, and any images with it, as a new message, with new IDs for the message and its response. */
export const chatSend = (
  chatId: SessionId,
  text: string,
  request: ChatRequest,
  uploads: readonly ChatImageUpload[] = []
): Effect.Effect<ChatMessagePayload> =>
  Effect.map(Effect.all([generateMessageId, generateMessageId]), ([messageId, responseId]) => ({
    chatId,
    messageId,
    responseId,
    text,
    uploads: Option.some(uploads),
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
  retry: boolean
): ChatDraft => ({
  ...draft,
  text: !retry && draft.text === text ? "" : draft.text,
  // The images were sent with it, so the next message starts without them.
  uploads: retry ? draft.uploads : [],
  submitted: { id, text },
})

/**
 * A failed response restores its captured input only while the next draft is still empty, so it can be edited and sent
 * again. One that outgrew the context is not: sending into the same chat can't succeed, so the input goes to the new
 * chat its response offers instead.
 */
export const chatComposerText = (draft: ChatDraft, last: ChatAssistantMessage | undefined): string =>
  draft.text ||
  (last !== undefined && responseStatus(last) === "failed" && !responseExceedsContext(last) && last.id === draft.submitted?.id ? draft.submitted.text : "")

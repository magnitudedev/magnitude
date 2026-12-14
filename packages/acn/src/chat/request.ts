import { type Effect, Option, type ParseResult, Schema } from "effect"
import * as Native from "@magnitudedev/icn-protocol/schemas"
import type {
  AttachmentId,
  ChatAssistantMessage,
  ChatAttachment,
  ChatMessage,
  ResponseStarted,
  SavedImage,
} from "@magnitudedev/acn-protocol"
import type { StoredChatAttachment } from "@magnitudedev/storage"

// The engine request for a response (spec section 6), from the transcript before it and its
// `response_started`.

type Part = Native.ChatContentPartRequestEncoded

const MAX_IMAGES = 16
const IMAGES_AFTER_DROP = 8
/**
 * Cap total raw image bytes carried in a single inference request (~26.7 MiB base64) so the
 * JSON body stays safely beneath `magnitude-inference`'s 32 MiB `MAX_HTTP_BODY_BYTES` ceiling.
 */
export const MAX_REQUEST_IMAGE_BYTES = 20 * 1024 * 1024

/** How many of the oldest images are shown only by their anchor line: dropped in batches so the prefix cache moves rarely. */
export const droppedImages = (total: number) =>
  total <= MAX_IMAGES ? 0 : IMAGES_AFTER_DROP * Math.floor((total - (IMAGES_AFTER_DROP + 1)) / IMAGES_AFTER_DROP)

/**
 * Selects the oldest images to omit by count (`MAX_IMAGES`) and total raw byte budget (`MAX_REQUEST_IMAGE_BYTES`),
 * always preserving at least the newest image when a single image fits the per-image limit.
 */
export const droppedImageIds = (images: ReadonlyArray<SavedImage>): ReadonlySet<AttachmentId> => {
  let dropCount = droppedImages(images.length)
  let totalBytes = 0
  for (let i = images.length - 1; i >= dropCount; i -= 1) {
    const next = images[i]!
    if (totalBytes + next.bytes > MAX_REQUEST_IMAGE_BYTES && i < images.length - 1) {
      dropCount = i + 1
      break
    }
    totalBytes += next.bytes
  }
  return new Set(images.slice(0, dropCount).map((image) => image.id))
}

const field = <K extends string, A>(key: K, value: Option.Option<A>) =>
  Option.match(value, { onNone: () => ({}), onSome: (present) => ({ [key]: present }) as { readonly [P in K]: A } })

const partsOf = (message: ChatAssistantMessage, tag: "text" | "reasoning") =>
  message.content.flatMap((part) => (part._tag === tag ? [part.text] : [])).join("")

/**
 * Replaces lone UTF-16 surrogates (e.g. from text cut mid-emoji) with U+FFFD so the engine never
 * refuses a request carrying them.
 */
const wellFormed = <A>(value: A): A => {
  if (typeof value === "string") return value.toWellFormed() as A
  if (Array.isArray(value)) return value.map(wellFormed) as A
  if (value !== null && typeof value === "object") {
    return Object.fromEntries(Object.entries(value).map(([key, inner]) => [key, wellFormed(inner)])) as A
  }
  return value
}

export interface BuildRequestContext {
  readonly vision?: boolean
  readonly attachments?: ReadonlyMap<AttachmentId, StoredChatAttachment>
}

export const attachmentIdOf = (attachment: ChatAttachment): AttachmentId =>
  attachment._tag === "image" ? attachment.image.id : attachment.id

export const historyAttachmentIds = (history: readonly ChatMessage[]): ReadonlyArray<AttachmentId> => {
  const ids = new Set<AttachmentId>()
  for (const message of history) {
    if (message._tag !== "user") continue
    for (const attachment of message.attachments) ids.add(attachmentIdOf(attachment))
  }
  return [...ids]
}

export const historyHasImages = (history: readonly ChatMessage[]): boolean =>
  history.some(
    (message) => message._tag === "user" && message.attachments.some((attachment) => attachment._tag === "image"),
  )

export const buildRequest = (
  history: readonly ChatMessage[],
  started: ResponseStarted,
  context: BuildRequestContext = {},
): Effect.Effect<Native.ChatCompletionRequest, ParseResult.ParseError> => {
  const { settings } = started
  const vision = context.vision ?? false
  const stored = context.attachments ?? new Map<AttachmentId, StoredChatAttachment>()
  const images: Array<SavedImage> = history.flatMap((message) =>
    message._tag === "user"
      ? message.attachments.flatMap((attachment) => (attachment._tag === "image" ? [attachment.image] : []))
      : [],
  )
  const dropped = droppedImageIds(images)

  const imageParts = (image: SavedImage): ReadonlyArray<Part> => {
    const anchor = `[Image: ${image.name}, ${image.width}x${image.height}]`
    if (!vision) return [{ type: "text", text: `${anchor}\n[This model cannot view images.]` }]
    if (dropped.has(image.id)) return [{ type: "text", text: `${anchor}\n[Older image omitted to save space.]` }]
    const payload = stored.get(image.id)
    const bytes = payload ? Option.getOrUndefined(payload.bytes) : undefined
    if (bytes === undefined) return [{ type: "text", text: `${anchor}\n[The image data is missing.]` }]
    return [
      { type: "text", text: anchor },
      { type: "image_url", image_url: { url: `data:${image.mediaType};base64,${Buffer.from(bytes).toString("base64")}` } },
    ]
  }

  const attachmentParts = (attachment: ChatAttachment): ReadonlyArray<Part> => {
    switch (attachment._tag) {
      case "image":
        return imageParts(attachment.image)
      case "text_file": {
        const payload = stored.get(attachment.id)
        const content = payload ? Option.getOrUndefined(payload.text) : undefined
        const header = `[Attached file: ${attachment.name}${attachment.truncated ? " (truncated)" : ""}]`
        return [
          {
            type: "text",
            text:
              content === undefined
                ? `${header}\n[The file content is missing.]`
                : `${header}\n${content}\n[End of ${attachment.name}]`,
          },
        ]
      }
      case "file": {
        const payload = stored.get(attachment.id)
        const content = payload ? Option.getOrUndefined(payload.text) : undefined
        const pages = Option.match(attachment.pageCount, {
          onNone: () => "",
          onSome: (count) => `, ${count} ${count === 1 ? "page" : "pages"}`,
        })
        const kind = attachment.mediaType === "application/pdf" ? "Attached PDF" : "Attached file"
        const header = `[${kind}: ${attachment.name}${pages}${attachment.truncated ? ", truncated" : ""}]`
        return [
          {
            type: "text",
            text:
              content === undefined
                ? `${header}\n[The document text is missing.]`
                : `${header}\n${content}\n[End of ${attachment.name}]`,
          },
        ]
      }
    }
  }

  return Schema.decode(Native.ChatCompletionRequest)(
    wellFormed({
      model: started.model,
      stream: true,
      timings_per_token: true,
      messages: [
        { role: "system", content: settings.systemPrompt },
        // Preserve reasoning_content across turns so the engine's prefix cache stays append-only.
        // Only responses with neither text nor reasoning (e.g. failed before any output) are omitted.
        ...history.flatMap((message): readonly Native.ChatMessageRequestEncoded[] => {
          if (message._tag === "user") {
            if (message.attachments.length === 0) return [{ role: "user", content: message.text }]
            const parts: Array<Part> = [
              ...message.attachments.flatMap(attachmentParts),
              ...(message.text.length > 0 ? [{ type: "text" as const, text: message.text }] : []),
            ]
            return [{ role: "user", content: parts }]
          }
          const text = partsOf(message, "text")
          const reasoning = partsOf(message, "reasoning")
          if (text.length === 0 && reasoning.length === 0) return []
          return [
            {
              role: "assistant",
              content: text.length > 0 ? text : null,
              ...(reasoning.length > 0 ? { reasoning_content: reasoning } : {}),
            },
          ]
        }),
      ],
      ...field("reasoning_effort", started.reasoningEffort),
      ...field("temperature", settings.temperature),
      ...field("max_tokens", settings.maxOutputTokens),
      ...field("top_p", settings.topP),
      ...field("top_k", settings.topK),
      ...field("min_p", settings.minP),
      ...field("repetition_penalty", settings.repetitionPenalty),
      ...field("presence_penalty", settings.presencePenalty),
      ...field("frequency_penalty", settings.frequencyPenalty),
      ...field("seed", settings.seed),
      ...(settings.stop.length > 0 ? { stop: settings.stop } : {}),
    }),
  )
}

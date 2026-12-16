import { FileSystem } from "@effect/platform/FileSystem"
import { Path } from "@effect/platform/Path"
import { Effect, Option, type ParseResult, Schema } from "effect"
import * as Native from "@magnitudedev/icn-protocol/schemas"
import { canonicalExtensionForImageMediaType } from "@magnitudedev/acn-protocol/schemas/attachments"
import type { Attachment, AgentModelCapabilities, SavedImage, SessionContext, TurnSettings } from "@magnitudedev/acn-protocol/schemas/agent-event"
import type { ServingModelId } from "@magnitudedev/acn-protocol/schemas/serving-usage"
import { environmentMessage, PLAIN_SYSTEM_PROMPT, SUMMARY_PREAMBLE } from "./prompt"
import { visibleEntries, type WindowEntry, type WindowState } from "./projections/window"

// The one deterministic request builder (spec 4.1 property 5): the Window, the session's fixed
// context and the turn's settings give the request, and the same log gives the same bytes.

type Part = Native.ChatContentPartRequestEncoded
type Message = Native.ChatMessageRequestEncoded

const offeredTools = (rendered: string) =>
  JSON.parse(rendered) as ReadonlyArray<{ readonly function: { readonly name: string } }>

export interface RequestInput {
  readonly context: SessionContext
  readonly model: ServingModelId
  readonly capabilities: AgentModelCapabilities
  readonly window: WindowState
  readonly reasoningEffort: Option.Option<string>
  readonly settings: TurnSettings
  readonly sessionDirectory: string
  readonly extra: ReadonlyArray<Message>
  readonly tools: boolean
}

const MAX_IMAGES = 16
const IMAGES_AFTER_DROP = 8
/**
 * Cap total raw image bytes carried in a single inference request (~26.7 MiB base64) so the
 * JSON body stays safely beneath `magnitude-inference`'s 32 MiB `MAX_HTTP_BODY_BYTES` ceiling.
 */
export const MAX_REQUEST_IMAGE_BYTES = 20 * 1024 * 1024

/** How many of the oldest images are shown only by their anchor line: dropped in batches, so the cache moves rarely. */
export const droppedImages = (total: number) => total <= MAX_IMAGES ? 0 : IMAGES_AFTER_DROP * Math.floor((total - (IMAGES_AFTER_DROP + 1)) / IMAGES_AFTER_DROP)

/**
 * Selects the oldest images to omit by count (`MAX_IMAGES`) and total raw byte budget (`MAX_REQUEST_IMAGE_BYTES`),
 * always preserving at least the newest image when a single image fits the per-image limit.
 */
export const droppedImageIds = (images: ReadonlyArray<SavedImage>): ReadonlySet<SavedImage["id"]> => {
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

export const imagePath = (path: Path, sessionDirectory: string, image: SavedImage) =>
  path.join(sessionDirectory, "attachments", `${image.id}.${canonicalExtensionForImageMediaType(image.mediaType)}`)

const field = <K extends string, A>(key: K, value: Option.Option<A>) =>
  Option.match(value, { onNone: () => ({}), onSome: (present) => ({ [key]: present }) as { readonly [P in K]: A } })

const reminder = (text: string) => `<system-reminder>\n${text}\n</system-reminder>`

export const buildRequest = (input: RequestInput): Effect.Effect<Native.ChatCompletionRequest, ParseResult.ParseError, FileSystem | Path> => Effect.gen(function* () {
  const fs = yield* FileSystem
  const path = yield* Path
  const entries = visibleEntries(input.window)
  const images = entries.flatMap(imagesOf)
  const dropped = droppedImageIds(images)

  const imagePart = (image: SavedImage) => Effect.gen(function* () {
    const anchor = `[Image: ${image.name}, saved at ${imagePath(path, input.sessionDirectory, image)}, ${image.width}x${image.height}]`
    if (!input.capabilities.vision) return [{ type: "text", text: `${anchor}\n[This model cannot view images.]` }] as Part[]
    if (dropped.has(image.id)) return [{ type: "text", text: `${anchor}\n[Older image left out to save space; read the file to see it again.]` }] as Part[]
    const bytes = yield* fs.readFile(imagePath(path, input.sessionDirectory, image)).pipe(Effect.option)
    return Option.match(bytes, {
      onNone: () => [{ type: "text", text: `${anchor}\n[The image file is missing.]` }] as Part[],
      onSome: (data) => [
        { type: "text", text: anchor },
        { type: "image_url", image_url: { url: `data:${image.mediaType};base64,${Buffer.from(data).toString("base64")}` } },
      ] as Part[],
    })
  })

  const attachmentParts = (attachment: Attachment) => Effect.gen(function* () {
    switch (attachment._tag) {
      case "image":
        return yield* imagePart(attachment.image)
      case "mentioned_image":
        return yield* imagePart(attachment.image)
      case "text_file":
        return [{ type: "text", text: `[Attached file: ${attachment.name}. Its content is below; it is not saved on the computer.]\n${attachment.content}\n[End of ${attachment.name}]` }] as Part[]
      case "file":
        return [{ type: "text", text: `[Attached file: ${attachment.name}, saved at ${path.join(input.sessionDirectory, "attachments", attachment.id + path.extname(attachment.name))}]` }] as Part[]
      case "mentioned_file":
        return [{ type: "text", text: `[Mentioned file: ${attachment.path}${Option.match(attachment.range, { onNone: () => "", onSome: (range) => ` lines ${range.start}-${range.end}` })}]\n${attachment.content}${attachment.cut ? "\n[File cut; read it for the rest]" : ""}` }] as Part[]
      case "mentioned_directory":
        return [{ type: "text", text: `[Mentioned folder: ${attachment.path}]\n${attachment.listing}` }] as Part[]
      case "mentioned_other":
        return [{ type: "text", text: `[Mentioned file: ${attachment.path}]` }] as Part[]
      case "skill":
        return [{ type: "text", text: `[Skill: ${attachment.name}, from ${attachment.path}. The user picked this skill for this message: follow its instructions below.]\n${attachment.content}\n[End of skill ${attachment.name}]` }] as Part[]
    }
  })

  const render = (entry: WindowEntry): Effect.Effect<Message> => {
    switch (entry._tag) {
      case "user":
        return entry.attachments.length === 0
          ? Effect.succeed<Message>({ role: "user", content: entry.text })
          : Effect.map(Effect.forEach(entry.attachments, attachmentParts), (parts): Message => ({
              role: "user",
              // Attachments come before the words that refer to them, as documents read best ahead of the question.
              content: [...parts.flat(), ...(entry.text.length > 0 ? [{ type: "text", text: entry.text } as Part] : [])],
            }))
      case "assistant":
        return Effect.succeed<Message>({
          role: "assistant",
          content: entry.text.length > 0 ? entry.text : null,
          ...(entry.reasoning.length > 0 && entry.model === input.model ? { reasoning_content: entry.reasoning } : {}),
          ...(entry.toolCalls.length > 0
            ? { tool_calls: entry.toolCalls.map((call) => ({ id: call.callId, type: "function" as const, function: { name: call.name, arguments: call.input } })) }
            : {}),
        })
      case "tool":
        return entry.images.length === 0
          ? Effect.succeed<Message>({ role: "tool", tool_call_id: entry.callId, content: entry.modelText })
          : Effect.map(Effect.forEach(entry.images, imagePart), (parts): Message => ({
              role: "tool",
              tool_call_id: entry.callId,
              content: [{ type: "text", text: entry.modelText }, ...parts.flat()],
            }))
      case "note":
        return Effect.succeed<Message>({ role: "user", content: reminder(entry.text) })
    }
  }

  const history = yield* Effect.forEach(entries, render)
  // A summary that replaced the latest skill list is followed by it, so the skills on offer stay known.
  const summary: Message[] = Option.match(input.window.summary, {
    onNone: () => [],
    onSome: ({ text, through }) => [
      { role: "user", content: `${SUMMARY_PREAMBLE}\n\n${text}` },
      ...Option.match(Option.filter(input.window.skills, (skills) => skills.index < through), {
        onNone: (): Message[] => [],
        onSome: (skills): Message[] => [{ role: "user", content: reminder(skills.text) }],
      }),
    ],
  })
  const { settings } = input
  return yield* Schema.decode(Native.ChatCompletionRequest)({
    model: input.model,
    stream: true,
    timings_per_token: true,
    messages: wellFormed([
      { role: "system", content: input.capabilities.tools ? input.context.systemPrompt : PLAIN_SYSTEM_PROMPT },
      { role: "user", content: environmentMessage(input.context) },
      ...summary,
      ...history,
      ...input.extra,
    ]),
    ...(input.tools && input.capabilities.tools ? { tools: offeredTools(input.context.tools) } : {}),
    ...field("reasoning_effort", input.reasoningEffort),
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
  } as never)
})

/**
 * Messages with every half of a character split in two (a lone UTF-16 surrogate, as a page or file cut mid-emoji can
 * leave) written as U+FFFD: the engine refuses a request carrying one, which would fail every later step too.
 */
const wellFormed = <A>(value: A): A => {
  if (typeof value === "string") return value.toWellFormed() as A
  if (Array.isArray(value)) return value.map(wellFormed) as A
  if (value !== null && typeof value === "object") return Object.fromEntries(Object.entries(value).map(([key, inner]) => [key, wellFormed(inner)])) as A
  return value
}

const imagesOf = (entry: WindowEntry): ReadonlyArray<SavedImage> => {
  switch (entry._tag) {
    case "user":
      return entry.attachments.flatMap((attachment) => attachment._tag === "image" || attachment._tag === "mentioned_image" ? [attachment.image] : [])
    case "tool":
      return entry.images
    default:
      return []
  }
}

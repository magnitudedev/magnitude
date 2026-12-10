import { type Effect, Option, type ParseResult, Schema } from "effect"
import * as Native from "@magnitudedev/icn-protocol/schemas"
import type { ChatAssistantMessage, ChatMessage, ResponseStarted } from "@magnitudedev/acn-protocol"

// The engine request for a response (spec section 6), from the transcript before it and its
// `response_started`.

const field = <K extends string, A>(key: K, value: Option.Option<A>) =>
  Option.match(value, { onNone: () => ({}), onSome: (present) => ({ [key]: present }) as { readonly [P in K]: A } })

const partsOf = (message: ChatAssistantMessage, tag: "text" | "reasoning") =>
  message.content.flatMap((part) => (part._tag === tag ? [part.text] : [])).join("")

export const buildRequest = (
  history: readonly ChatMessage[],
  started: ResponseStarted
): Effect.Effect<Native.ChatCompletionRequest, ParseResult.ParseError> => {
  const { settings } = started
  return Schema.decode(Native.ChatCompletionRequest)({
    model: started.model,
    stream: true,
    timings_per_token: true,
    messages: [
      { role: "system", content: settings.systemPrompt },
      // Preserve reasoning_content across turns so the engine's prefix cache stays append-only.
      // Only responses with neither text nor reasoning (e.g. failed before any output) are omitted.
      ...history.flatMap((message): readonly Native.ChatMessageRequestEncoded[] => {
        if (message._tag === "user") {
          if (Option.isNone(message.audio)) return [{ role: "user", content: message.text }]
          const content: Native.ChatContentPartRequestEncoded[] = [{
            type: "input_audio",
            input_audio: { data: message.audio.value.data, format: "wav" },
          }]
          if (message.text.length > 0) content.push({ type: "text", text: message.text })
          return [{ role: "user", content }]
        }
        const text = partsOf(message, "text")
        const reasoning = partsOf(message, "reasoning")
        if (text.length === 0 && reasoning.length === 0) return []
        return [{
          role: "assistant",
          content: text.length > 0 ? text : null,
          ...(reasoning.length > 0 ? { reasoning_content: reasoning } : {}),
        }]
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
  })
}

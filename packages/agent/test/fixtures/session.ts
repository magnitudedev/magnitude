import { BunContext } from "@effect/platform-bun"
import { Effect, Layer, Option, Ref, Schedule, Schema, Stream } from "effect"
import * as Native from "@magnitudedev/icn-protocol/schemas"
import type { OfferedSkill } from "../../src/services"
import { MessageId, SessionId } from "@magnitudedev/acn-protocol/schemas/identifier"
import { ServingModelId } from "@magnitudedev/acn-protocol/schemas/serving-usage"
import { GlobalStorage, makeGlobalStorage, SessionStoreLive } from "@magnitudedev/storage"
import { BunSqliteDriverLayer } from "@magnitudedev/storage/sqlite/bun"
import { AgentInference, AgentSkills, InferenceObserver, SessionListObserver, Sessions, SessionsLive } from "../../src"

// A session run against a scripted model: each request the agent makes is recorded and answered with the next script.

export const model = ServingModelId.make("test-model")

export const chunk = (delta: Record<string, unknown>, finish?: string) => Schema.decodeUnknownSync(Native.ChatCompletionChunk)({
  id: "c", object: "chat.completion.chunk", created: 0, model: "test-model",
  choices: [{ index: 0, delta, ...(finish === undefined ? {} : { finish_reason: finish }) }],
})

/** A model's reply that calls one tool. */
export const callTool = (id: string, name: string, input: unknown) => [
  chunk({ role: "assistant", tool_calls: [{ index: 0, id, type: "function", function: { name, arguments: JSON.stringify(input) } }] }),
  chunk({}, "tool_calls"),
]

/** A model's reply in plain text. */
export const answer = (text: string) => [chunk({ role: "assistant", content: text }), chunk({}, "stop")]

const models = (vision: boolean, contextLength: number) => Schema.decodeUnknownSync(Native.OpenAiModelsResponse)({
  object: "list",
  data: [{
    id: "test-model", object: "model", created: 0, owned_by: "local", name: "Test", description: "",
    context_length: contextLength, supported_parameters: ["tools", "tool_choice"],
    architecture: { input_modalities: vision ? ["text", "image"] : ["text"], output_modalities: ["text"] },
    top_provider: { context_length: contextLength, is_moderated: false, max_completion_tokens: 4096 },
  }],
})

const settings = { temperature: Option.none(), maxOutputTokens: Option.none(), topP: Option.none(), topK: Option.none(), minP: Option.none(), repetitionPenalty: Option.none(), presencePenalty: Option.none(), frequencyPenalty: Option.none(), seed: Option.none(), stop: [] }

export type Message = { readonly role: string; readonly content: unknown }

/** A message's text; an assistant's or a tool's content may be absent, so it is an `Option`. */
export const textOf = (message: Message) => {
  const content = Option.isOption(message.content) ? Option.getOrNull(message.content) : message.content
  return typeof content === "string" ? content : JSON.stringify(content)
}

export interface Turn {
  readonly text: string
  readonly requests: number
  readonly mentions?: ReadonlyArray<unknown>
}

/** A model's reply, or how it answers the request it gets. */
export type Script = ReadonlyArray<Native.ChatCompletionChunk> | ((request: Native.ChatCompletionRequest) => ReadonlyArray<Native.ChatCompletionChunk>)

export interface Conversation {
  readonly root: string
  readonly turns: ReadonlyArray<Turn>
  readonly scripts: ReadonlyArray<Script>
  readonly skills?: Ref.Ref<ReadonlyArray<OfferedSkill>>
  readonly vision?: boolean
  readonly before?: (turn: number) => Effect.Effect<void>
  readonly contextLength?: number
  readonly summary?: ReadonlyArray<Native.ChatCompletionChunk>
}

/** Whether a request asks the model to summarize the conversation for compaction. */
export const asksForSummary = (request: Native.ChatCompletionRequest) => JSON.stringify(request.messages.at(-1) ?? "").includes("Write a summary of it so far")

/** Sends each turn to one session, waiting until the model has been asked the turn's number of requests, and returns every request. */
export const converse = async (conversation: Conversation): Promise<ReadonlyArray<Native.ChatCompletionRequest>> => {
  const { root, turns, scripts } = conversation
  const requests = Ref.unsafeMake<ReadonlyArray<Native.ChatCompletionRequest>>([])
  let call = 0
  const inference = AgentInference.of({
    models: Effect.succeed(models(conversation.vision ?? false, conversation.contextLength ?? 32768)),
    generate: (request) => Stream.unwrap(Effect.map(Ref.update(requests, (all) => [...all, request]), () => {
      if (conversation.summary !== undefined && asksForSummary(request)) return Stream.fromIterable(conversation.summary)
      const script = scripts[Math.min(call, scripts.length - 1)]!
      call += 1
      return Stream.fromIterable(typeof script === "function" ? script(request) : script)
    })),
  })
  const skills = conversation.skills ?? Ref.unsafeMake<ReadonlyArray<OfferedSkill>>([])
  const layer = SessionsLive.pipe(Layer.provide(Layer.mergeAll(
    SessionStoreLive.pipe(Layer.provide(Layer.mergeAll(Layer.succeed(GlobalStorage, makeGlobalStorage({ root })), BunSqliteDriverLayer, BunContext.layer))),
    Layer.succeed(AgentInference, inference),
    Layer.succeed(InferenceObserver, { hold: Effect.void, record: () => Effect.void }),
    Layer.succeed(SessionListObserver, { changed: Effect.void }),
    Layer.succeed(AgentSkills, { offered: Ref.get(skills) }),
    BunContext.layer,
  )))
  const sessionId = SessionId.make("s1")
  await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
    const sessions = yield* Sessions
    for (const [index, turn] of turns.entries()) {
      yield* (conversation.before ?? (() => Effect.void))(index)
      yield* sessions.send({
        sessionId, messageId: MessageId.make(`m${index}`), text: turn.text, uploads: [], savedBlobs: [], mentions: (turn.mentions ?? []) as never,
        model, mode: "full", cwd: Option.none(), reasoningEffort: Option.none(), settings,
      })
      yield* Ref.get(requests).pipe(
        Effect.repeat({ until: (all) => all.length >= turn.requests, schedule: Schedule.spaced("20 millis") }),
        Effect.timeout("5 seconds"),
        Effect.catchAll(() => Effect.void),
      )
      yield* Effect.sleep("300 millis")
    }
  }).pipe(Effect.provide(layer))))
  return Ref.get(requests).pipe(Effect.runSync)
}

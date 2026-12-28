import { mkdtemp } from "node:fs/promises"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { BunContext } from "@effect/platform-bun"
import { Duration, Effect, Layer, Option, Ref, Schema, Stream } from "effect"
import { describe, expect, it } from "vitest"
import * as Native from "@magnitudedev/icn-protocol/schemas"
import { DEFAULT_MAX_TOOL_CALLS_PER_TURN } from "@magnitudedev/acn-protocol/schemas/agent-event"
import { MessageId, SessionId } from "@magnitudedev/acn-protocol/schemas/identifier"
import { ServingModelId } from "@magnitudedev/acn-protocol/schemas/serving-usage"
import { SessionView as SessionViewSchema, type SessionView } from "@magnitudedev/acn-protocol/schemas/transcript"
import { GlobalStorage, makeGlobalStorage, SessionStoreLive } from "@magnitudedev/storage"
import { BunSqliteDriverLayer } from "@magnitudedev/storage/sqlite/bun"
import { applyDecodedPatch, compilePatchMap } from "@magnitudedev/utils/patch"
import {
  AgentInference,
  AgentSettings,
  AgentSkills,
  buildSystemPrompt,
  EMPTY_AGENT_PROMPT_SETTINGS,
  InferenceObserver,
  PLAIN_SYSTEM_PROMPT,
  SessionListObserver,
  Sessions,
  SessionsLive,
  SYSTEM_PROMPT,
  type AgentPromptSettings,
} from "../src"

const toolModel = ServingModelId.make("tool-model")
const plainModel = ServingModelId.make("plain-model")
const sessionId = SessionId.make("system-prompt-test")
const compiled = compilePatchMap(SessionViewSchema)

const chunk = (delta: Record<string, unknown>, finish?: string) =>
  Schema.decodeUnknownSync(Native.ChatCompletionChunk)({
    id: "c",
    object: "chat.completion.chunk",
    created: 0,
    model: "tool-model",
    choices: [{ index: 0, delta, ...(finish === undefined ? {} : { finish_reason: finish }) }],
    ...(finish === undefined
      ? {}
      : {
          timings: {
            cache_n: 0,
            prompt_n: 10,
            prompt_ms: 1,
            predicted_n: 5,
            predicted_ms: 1,
            sampler_ms: 0,
            parser_ms: 0,
            prompt_per_second: 1,
            prompt_per_token_ms: 1,
            predicted_per_second: 1,
            predicted_per_token_ms: 1,
            time_to_first_token_ms: 1,
          },
        }),
  })

const modelsResponse = Schema.decodeUnknownSync(Native.OpenAiModelsResponse)({
  object: "list",
  data: [
    {
      id: "tool-model",
      object: "model",
      created: 0,
      owned_by: "local",
      name: "tool-model",
      description: "",
      context_length: 131_072,
      supported_parameters: ["tools"],
      architecture: { input_modalities: ["text"], output_modalities: ["text"] },
      top_provider: { context_length: 131_072, is_moderated: false, max_completion_tokens: 4096 },
    },
    {
      id: "plain-model",
      object: "model",
      created: 0,
      owned_by: "local",
      name: "plain-model",
      description: "",
      context_length: 131_072,
      supported_parameters: [],
      architecture: { input_modalities: ["text"], output_modalities: ["text"] },
      top_provider: { context_length: 131_072, is_moderated: false, max_completion_tokens: 4096 },
    },
  ],
})

const emptySettings = {
  temperature: Option.none(),
  maxOutputTokens: Option.none(),
  topP: Option.none(),
  topK: Option.none(),
  minP: Option.none(),
  repetitionPenalty: Option.none(),
  presencePenalty: Option.none(),
  frequencyPenalty: Option.none(),
  seed: Option.none(),
  stop: [],
}

const until = (predicate: (view: SessionView) => boolean, within: Duration.DurationInput = "15 seconds") =>
  Effect.flatMap(Sessions, (sessions) =>
    sessions.watch(sessionId).pipe(
      Stream.mapAccumEffect(Option.none<SessionView>(), (state, event) =>
        Effect.gen(function* () {
          const next = event._tag === "state"
            ? event.view
            : event._tag === "patch"
            ? ((yield* applyDecodedPatch(Option.getOrThrow(state) as never, event.ops as never, compiled as never)) as SessionView)
            : Option.getOrThrow(state)
          return [Option.some(next), next] as const
        }),
      ),
      Stream.filter(predicate),
      Stream.take(1),
      Stream.runHead,
      Effect.map(Option.getOrThrow),
      Effect.timeout(within),
    ),
  )

const send = (messageId: string, text: string, model: ServingModelId = toolModel) =>
  Effect.flatMap(Sessions, (sessions) =>
    sessions.send({
      sessionId,
      messageId: MessageId.make(messageId),
      text,
      uploads: [],
      savedBlobs: [],
      mentions: [],
      cwd: Option.none(),
      model,
      reasoningEffort: Option.none(),
      mode: "full",
      settings: emptySettings,
    }),
  )

describe("buildSystemPrompt", () => {
  it("uses built-in SYSTEM_PROMPT or PLAIN_SYSTEM_PROMPT based on tools capability when unset", () => {
    expect(buildSystemPrompt({ tools: true, ...EMPTY_AGENT_PROMPT_SETTINGS })).toBe(SYSTEM_PROMPT)
    expect(buildSystemPrompt({ tools: false, ...EMPTY_AGENT_PROMPT_SETTINGS })).toBe(PLAIN_SYSTEM_PROMPT)
  })

  it("appends normalized custom instructions in a dedicated section", () => {
    expect(
      buildSystemPrompt({
        tools: true,
        systemPrompt: Option.none(),
        instructions: Option.some("  Always reply in haiku.  "),
      }),
    ).toBe(`${SYSTEM_PROMPT}\n\nAdditional instructions from the user:\nAlways reply in haiku.`)

    expect(
      buildSystemPrompt({
        tools: false,
        systemPrompt: Option.none(),
        instructions: Option.some("Prefer bullet points."),
      }),
    ).toBe(`${PLAIN_SYSTEM_PROMPT}\n\nAdditional instructions from the user:\nPrefer bullet points.`)
  })

  it("replaces built-in base prompt with chatSystemPrompt and still appends chatInstructions", () => {
    expect(
      buildSystemPrompt({
        tools: true,
        systemPrompt: Option.some("Custom base prompt."),
        instructions: Option.none(),
      }),
    ).toBe("Custom base prompt.")

    expect(
      buildSystemPrompt({
        tools: true,
        systemPrompt: Option.some("Custom base prompt."),
        instructions: Option.some("Extra user note."),
      }),
    ).toBe("Custom base prompt.\n\nAdditional instructions from the user:\nExtra user note.")

    // Whitespace-only values fall back cleanly.
    expect(
      buildSystemPrompt({
        tools: true,
        systemPrompt: Option.some("   "),
        instructions: Option.some("\n\t "),
      }),
    ).toBe(SYSTEM_PROMPT)
  })
})

describe("live AgentSettings.prompt integration", () => {
  it("applies live prompt changes on subsequent messages across built-in, custom instructions, and base override", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-prompt-agent-"))
    const capturedSystemPrompts: string[] = []
    const promptRef = Ref.unsafeMake<AgentPromptSettings>(EMPTY_AGENT_PROMPT_SETTINGS)

    const inference = AgentInference.of({
      models: Effect.succeed(modelsResponse),
      generate: (request) =>
        Stream.unwrap(
          Effect.sync(() => {
            const first = request.messages[0]
            capturedSystemPrompts.push(typeof first?.content === "string" ? first.content : "")
            return Stream.fromIterable([chunk({ content: "ok" }), chunk({}, "stop")])
          }),
        ),
    })

    const deps = Layer.mergeAll(
      SessionStoreLive.pipe(
        Layer.provide(Layer.mergeAll(Layer.succeed(GlobalStorage, makeGlobalStorage({ root })), BunSqliteDriverLayer, BunContext.layer)),
      ),
      Layer.succeed(AgentInference, inference),
      Layer.succeed(InferenceObserver, { hold: Effect.void, record: () => Effect.void }),
      Layer.succeed(SessionListObserver, { changed: Effect.void }),
      Layer.succeed(AgentSkills, { offered: Effect.succeed([]) }),
      Layer.succeed(AgentSettings, {
        maxToolCallsPerTurn: Effect.succeed(DEFAULT_MAX_TOOL_CALLS_PER_TURN),
        prompt: Ref.get(promptRef),
      }),
      BunContext.layer,
    )
    const layer = SessionsLive.pipe(Layer.provide(deps))

    await Effect.runPromise(
      Effect.gen(function* () {
        // 1. Built-in default (tools model)
        yield* send("m1", "first")
        yield* until((v) => v.session.messageCount === 1 && !v.session.running)

        // 2. Add custom instructions -> applies on next message
        yield* Ref.set(promptRef, {
          systemPrompt: Option.none(),
          instructions: Option.some("Answer in French."),
        })
        yield* send("m2", "second")
        yield* until((v) => v.session.messageCount === 2 && !v.session.running)

        // 3. Plain model (no tools) -> PLAIN_SYSTEM_PROMPT + custom instructions
        yield* send("m3", "third", plainModel)
        yield* until((v) => v.session.messageCount === 3 && !v.session.running)

        // 4. Add base system prompt override + keep custom instructions
        yield* Ref.set(promptRef, {
          systemPrompt: Option.some("You are an SQLite expert."),
          instructions: Option.some("Answer in French."),
        })
        yield* send("m4", "fourth", toolModel)
        yield* until((v) => v.session.messageCount === 4 && !v.session.running)

        // 5. Clear custom instructions, keep base system prompt override
        yield* Ref.set(promptRef, {
          systemPrompt: Option.some("You are an SQLite expert."),
          instructions: Option.none(),
        })
        yield* send("m5", "fifth", toolModel)
        yield* until((v) => v.session.messageCount === 5 && !v.session.running)
      }).pipe(Effect.provide(layer)),
    )

    expect(capturedSystemPrompts).toEqual([
      SYSTEM_PROMPT,
      `${SYSTEM_PROMPT}\n\nAdditional instructions from the user:\nAnswer in French.`,
      `${PLAIN_SYSTEM_PROMPT}\n\nAdditional instructions from the user:\nAnswer in French.`,
      "You are an SQLite expert.\n\nAdditional instructions from the user:\nAnswer in French.",
      "You are an SQLite expert.",
    ])
  })

  it("reflects custom instructions in the pre-first-step context meter estimate", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-prompt-meter-"))
    const largeInstructions = "a".repeat(9_000)

    const measureInitialContext = async (prompt: AgentPromptSettings) => {
      const subRoot = await mkdtemp(join(root, "run-"))
      const inference = AgentInference.of({
        models: Effect.succeed(modelsResponse),
        // Hold open long enough to observe the pre-first-step view (before timings report arrives).
        generate: () => Stream.never,
      })
      const deps = Layer.mergeAll(
        SessionStoreLive.pipe(
          Layer.provide(Layer.mergeAll(Layer.succeed(GlobalStorage, makeGlobalStorage({ root: subRoot })), BunSqliteDriverLayer, BunContext.layer)),
        ),
        Layer.succeed(AgentInference, inference),
        Layer.succeed(InferenceObserver, { hold: Effect.void, record: () => Effect.void }),
        Layer.succeed(SessionListObserver, { changed: Effect.void }),
        Layer.succeed(AgentSkills, { offered: Effect.succeed([]) }),
        Layer.succeed(AgentSettings, {
          maxToolCallsPerTurn: Effect.succeed(DEFAULT_MAX_TOOL_CALLS_PER_TURN),
          prompt: Effect.succeed(prompt),
        }),
        BunContext.layer,
      )
      const layer = SessionsLive.pipe(Layer.provide(deps))
      return Effect.runPromise(
        Effect.scoped(
          Effect.gen(function* () {
            yield* send("m1", "hi")
            const view = yield* until((v) => v.session.running)
            const sessions = yield* Sessions
            yield* sessions.closeAll
            return view.context.used
          }).pipe(Effect.provide(layer)),
        ),
      )
    }

    const baseUsed = await measureInitialContext(EMPTY_AGENT_PROMPT_SETTINGS)
    const customUsed = await measureInitialContext({
      systemPrompt: Option.none(),
      instructions: Option.some(largeInstructions),
    })
    // 9,000 chars / 3 chars-per-token = ~3,000 additional estimated prefix tokens.
    expect(customUsed - baseUsed).toBeGreaterThanOrEqual(2_900)
  })
})

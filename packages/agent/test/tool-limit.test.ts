import { mkdtemp } from "node:fs/promises"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { BunContext } from "@effect/platform-bun"
import { Duration, Effect, Layer, Option, Schema, Stream } from "effect"
import { describe, expect, it } from "vitest"
import * as Native from "@magnitudedev/icn-protocol/schemas"
import {
  DEFAULT_MAX_TOOL_CALLS_PER_TURN,
  StoredAgentEvents,
  type MaxToolCallsPerTurn,
} from "@magnitudedev/acn-protocol/schemas/agent-event"
import { MessageId, SessionId, TurnId } from "@magnitudedev/acn-protocol/schemas/identifier"
import { ServingModelId } from "@magnitudedev/acn-protocol/schemas/serving-usage"
import { SessionView as SessionViewSchema, type NoticeEntry, type SessionView } from "@magnitudedev/acn-protocol/schemas/transcript"
import { GlobalStorage, MagnitudeConfigSchema, makeGlobalStorage, SessionStoreLive } from "@magnitudedev/storage"
import { BunSqliteDriverLayer } from "@magnitudedev/storage/sqlite/bun"
import { applyDecodedPatch, compilePatchMap } from "@magnitudedev/utils/patch"
import {
  AgentInference,
  AgentSettings,
  AgentSkills,
  EMPTY_AGENT_PROMPT_SETTINGS,
  InferenceObserver,
  SessionListObserver,
  Sessions,
  SessionsLive,
} from "../src"

const model = ServingModelId.make("test-model")
const sessionId = SessionId.make("tool-limit")
const compiled = compilePatchMap(SessionViewSchema)

const chunk = (delta: Record<string, unknown>, finish?: string) =>
  Schema.decodeUnknownSync(Native.ChatCompletionChunk)({
    id: "c",
    object: "chat.completion.chunk",
    created: 0,
    model: "test-model",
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
      id: "test-model",
      object: "model",
      created: 0,
      owned_by: "local",
      name: "test-model",
      description: "",
      context_length: 131_072,
      supported_parameters: ["tools"],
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

const send = (messageId: string, text: string) =>
  Effect.flatMap(Sessions, (sessions) =>
    sessions.send({
      sessionId,
      messageId: MessageId.make(messageId),
      text,
      uploads: [],
      savedBlobs: [],
      mentions: [],
      model,
      mode: "full",
      cwd: Option.none(),
      reasoningEffort: Option.none(),
      settings: emptySettings,
    }),
  )

const makeHarness = async (options: {
  readonly maxToolCallsPerTurn?: MaxToolCallsPerTurn
  readonly callsPerStep: number
  readonly answerAfterSteps?: number
}) => {
  const root = await mkdtemp(join(tmpdir(), "magnitude-tool-limit-"))
  const emptyDir = await mkdtemp(join(tmpdir(), "magnitude-tool-limit-empty-"))
  let stepIndex = 0

  const inference = AgentInference.of({
    models: Effect.succeed(modelsResponse),
    generate: () =>
      Stream.unwrap(
        Effect.sync(() => {
          stepIndex += 1
          if (options.answerAfterSteps !== undefined && stepIndex > options.answerAfterSteps) {
            return Stream.fromIterable([chunk({ content: "All done." }), chunk({}, "stop")])
          }
          const calls = Array.from({ length: options.callsPerStep }, (_, index) => ({
            index,
            id: `c-${stepIndex}-${index}`,
            type: "function" as const,
            function: {
              name: "glob",
              arguments: JSON.stringify({ pattern: "*.nothing", path: emptyDir }),
            },
          }))
          return Stream.fromIterable([chunk({ tool_calls: calls }), chunk({}, "tool_calls")])
        }),
      ),
  })

  const baseDeps = Layer.mergeAll(
    SessionStoreLive.pipe(
      Layer.provide(Layer.mergeAll(Layer.succeed(GlobalStorage, makeGlobalStorage({ root })), BunSqliteDriverLayer, BunContext.layer)),
    ),
    Layer.succeed(AgentInference, inference),
    Layer.succeed(InferenceObserver, { hold: Effect.void, record: () => Effect.void }),
    Layer.succeed(SessionListObserver, { changed: Effect.void }),
    Layer.succeed(AgentSkills, { offered: Effect.succeed([]) }),
    BunContext.layer,
  )

  const deps = options.maxToolCallsPerTurn !== undefined
    ? Layer.merge(
        baseDeps,
        Layer.succeed(AgentSettings, {
          maxToolCallsPerTurn: Effect.succeed(options.maxToolCallsPerTurn),
          prompt: Effect.succeed(EMPTY_AGENT_PROMPT_SETTINGS),
        }),
      )
    : baseDeps

  return { layer: SessionsLive.pipe(Layer.provide(deps)) }
}

describe("#886 configurable maxToolCallsPerTurn", () => {
  it("decodes maxToolCallsPerTurn in MagnitudeConfigSchema and preserves backward compatibility for v1 turn events", () => {
    const withLimit = Schema.decodeUnknownSync(MagnitudeConfigSchema)({ maxToolCallsPerTurn: 250 })
    expect(withLimit.maxToolCallsPerTurn).toEqual(Option.some(250))

    const unlimited = Schema.decodeUnknownSync(MagnitudeConfigSchema)({ maxToolCallsPerTurn: null })
    expect(unlimited.maxToolCallsPerTurn).toEqual(Option.some(null))

    const v1Started = Schema.decodeUnknownSync(StoredAgentEvents.turn_started)({
      version: 1,
      value: { type: "turn_started", time: 1_000, turnId: TurnId.make("t1") },
    })
    expect(v1Started.maxToolCalls).toEqual(Option.none())

    const v1Ended = Schema.decodeUnknownSync(StoredAgentEvents.turn_ended)({
      version: 1,
      value: { type: "turn_ended", time: 2_000, turnId: TurnId.make("t1"), outcome: { type: "completed", limit: "tool_calls" } },
    })
    expect(v1Ended.outcome._tag === "completed" && Option.isNone(v1Ended.outcome.toolCallLimit)).toBe(true)

    const v2Ended = Schema.decodeUnknownSync(StoredAgentEvents.turn_ended)({
      version: 2,
      value: {
        type: "turn_ended",
        time: 3_000,
        turnId: TurnId.make("t2"),
        outcome: { type: "completed", limit: "tool_calls", toolCallLimit: 250 },
      },
    })
    expect(v2Ended.outcome._tag === "completed" ? v2Ended.outcome.toolCallLimit : Option.none()).toEqual(Option.some(250))
  })

  it("pauses at custom limit 5 with toolCallLimit=5 in transcript notice and resumes on follow-up", async () => {
    const { layer } = await makeHarness({ maxToolCallsPerTurn: 5, callsPerStep: 1 })
    const view = await Effect.runPromise(
      Effect.scoped(
        Effect.gen(function* () {
          yield* send("m1", "Search five times")
          const paused = yield* until(
            (v) => !v.session.running && v.transcript.entries.some((e) => e._tag === "notice" && e.kind === "tool_limit"),
          )
          const notice = paused.transcript.entries.find(
            (e): e is NoticeEntry => e._tag === "notice" && e.kind === "tool_limit",
          )
          expect(notice?.toolCallLimit).toEqual(Option.some(5))
          expect(paused.transcript.entries.filter((e) => e._tag === "step")).toHaveLength(5)
          yield* send("m2", "Continue")
          return yield* until(
            (v) => !v.session.running && v.transcript.entries.filter((e) => e._tag === "notice" && e.kind === "tool_limit").length === 2,
          )
        }).pipe(Effect.provide(layer)),
      ),
    )
    expect(view.transcript.entries.filter((e) => e._tag === "step")).toHaveLength(10)
  })

  it("pauses at custom limit 250 with toolCallLimit=250 in transcript notice", async () => {
    const { layer } = await makeHarness({ maxToolCallsPerTurn: 250, callsPerStep: 25 })
    const paused = await Effect.runPromise(
      Effect.scoped(
        Effect.gen(function* () {
          yield* send("m1", "Run 250 tool calls")
          return yield* until(
            (v) => !v.session.running && v.transcript.entries.some((e) => e._tag === "notice" && e.kind === "tool_limit"),
            "20 seconds",
          )
        }).pipe(Effect.provide(layer)),
      ),
    )
    const steps = paused.transcript.entries.filter((e) => e._tag === "step")
    const totalCalls = steps.reduce((sum, step) => sum + (step._tag === "step" ? step.toolCalls.length : 0), 0)
    const notice = paused.transcript.entries.find(
      (e): e is NoticeEntry => e._tag === "notice" && e.kind === "tool_limit",
    )
    expect(totalCalls).toBe(250)
    expect(notice?.toolCallLimit).toEqual(Option.some(250))
  }, 20_000)

  it("defaults to 100 tool calls when AgentSettings is not provided", async () => {
    const { layer } = await makeHarness({ callsPerStep: 25 })
    const paused = await Effect.runPromise(
      Effect.scoped(
        Effect.gen(function* () {
          yield* send("m1", "Run with default cap")
          return yield* until(
            (v) => !v.session.running && v.transcript.entries.some((e) => e._tag === "notice" && e.kind === "tool_limit"),
          )
        }).pipe(Effect.provide(layer)),
      ),
    )
    const steps = paused.transcript.entries.filter((e) => e._tag === "step")
    const totalCalls = steps.reduce((sum, step) => sum + (step._tag === "step" ? step.toolCalls.length : 0), 0)
    const notice = paused.transcript.entries.find(
      (e): e is NoticeEntry => e._tag === "notice" && e.kind === "tool_limit",
    )
    expect(totalCalls).toBe(DEFAULT_MAX_TOOL_CALLS_PER_TURN)
    expect(notice?.toolCallLimit).toEqual(Option.some(DEFAULT_MAX_TOOL_CALLS_PER_TURN))
  })

  it("does not pause when maxToolCallsPerTurn is null (unlimited)", async () => {
    const { layer } = await makeHarness({ maxToolCallsPerTurn: null, callsPerStep: 25, answerAfterSteps: 5 })
    const finished = await Effect.runPromise(
      Effect.scoped(
        Effect.gen(function* () {
          yield* send("m1", "Run past 100 without pausing")
          return yield* until(
            (v) => !v.session.running && v.transcript.entries.filter((e) => e._tag === "step").length === 6,
          )
        }).pipe(Effect.provide(layer)),
      ),
    )
    const steps = finished.transcript.entries.filter((e) => e._tag === "step")
    const totalCalls = steps.reduce((sum, step) => sum + (step._tag === "step" ? step.toolCalls.length : 0), 0)
    expect(totalCalls).toBe(125)
    expect(finished.transcript.entries.some((e) => e._tag === "notice" && e.kind === "tool_limit")).toBe(false)
  })
})

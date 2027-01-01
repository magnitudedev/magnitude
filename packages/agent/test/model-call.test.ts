import { Effect, Layer, Option, Schema, Stream } from "effect"
import { describe, expect, it } from "vitest"
import * as Native from "@magnitudedev/icn-protocol/schemas"
import { ServingModelId } from "@magnitudedev/acn-protocol/schemas/serving-usage"
import { AgentInference, InferenceObserver } from "../src"
import { callModel, reportOf } from "../src/model-call"
import type { ModelCallUsage } from "../src/services"

const model = ServingModelId.make("test-model")

const makeTimings = (overrides: Partial<Native.Timings> = {}): Native.Timings => ({
  cache_n: 0,
  prompt_n: 100,
  prompt_ms: 25,
  predicted_n: 20,
  predicted_ms: 500,
  sampler_ms: 0,
  parser_ms: 0,
  prompt_per_second: 4000,
  prompt_per_token_ms: 0.25,
  predicted_per_second: 40,
  predicted_per_token_ms: 25,
  time_to_first_token_ms: 25,
  draft_n: Option.none(),
  draft_n_accepted: Option.none(),
  ...overrides,
})

const makeChunk = (delta: Record<string, unknown>, finish?: string, timings?: Record<string, unknown>) =>
  Schema.decodeUnknownSync(Native.ChatCompletionChunk)({
    id: "c",
    object: "chat.completion.chunk",
    created: 0,
    model: "test-model",
    choices: [{ index: 0, delta, ...(finish === undefined ? {} : { finish_reason: finish }) }],
    ...(timings === undefined ? {} : { timings }),
  })

const noopHooks = {
  phase: () => Effect.void,
  delta: () => Effect.void,
  toolInput: () => Effect.void,
  report: () => Effect.void,
  flush: () => Effect.void,
  interrupted: () => Effect.void,
}

const request = Schema.decodeUnknownSync(Native.ChatCompletionRequest)({
  model: "test-model",
  messages: [{ role: "user", content: "hi" }],
  stream: true,
})

const runCall = async (chunks: ReadonlyArray<Native.ChatCompletionChunk>) => {
  const recorded: ModelCallUsage[] = []
  const layer = Layer.mergeAll(
    Layer.succeed(AgentInference, AgentInference.of({
      models: Effect.die("unused"),
      generate: () => Stream.fromIterable(chunks),
    })),
    Layer.succeed(InferenceObserver, {
      hold: Effect.void,
      record: (call) => Effect.sync(() => { recorded.push(call) }),
    }),
  )
  const outcome = await Effect.runPromise(
    callModel(request, { id: "step:1", model }, noopHooks).pipe(Effect.provide(layer)),
  )
  return { outcome, recorded }
}

describe("model-call usage reporting", () => {
  it("reports cachedTokens as 0 rather than missing on cold turns", () => {
    const report = reportOf(makeTimings({ cache_n: 0, prompt_n: 64 }))
    expect(report.usage.inputTokens).toBe(64)
    expect(report.usage.cachedTokens).toEqual(Option.some(0))
  })

  it("records cached: 0 on cold turns and generationMs: null for 1-token responses with decodeMs === 0", async () => {
    const { outcome, recorded } = await runCall([
      makeChunk({ content: "ok" }),
      makeChunk({}, "stop", {
        cache_n: 0,
        prompt_n: 42,
        prompt_ms: 12,
        predicted_n: 1,
        predicted_ms: 0,
        sampler_ms: 0,
        parser_ms: 0,
        prompt_per_second: 3500,
        prompt_per_token_ms: 0.28,
        predicted_per_second: 0,
        predicted_per_token_ms: 0,
        time_to_first_token_ms: 12,
      }),
    ])

    expect(outcome._tag).toBe("finished")
    expect(recorded).toHaveLength(1)
    expect(recorded[0]).toMatchObject({
      id: "step:1",
      model,
      input: 42,
      cached: 0,
      output: 1,
      generationMs: null,
      complete: true,
    })
  })

  it("records positive cached count and generationMs on warm multi-token turns", async () => {
    const { outcome, recorded } = await runCall([
      makeChunk({ content: "hello world" }),
      makeChunk({}, "stop", {
        cache_n: 30,
        prompt_n: 12,
        prompt_ms: 5,
        predicted_n: 10,
        predicted_ms: 250,
        sampler_ms: 0,
        parser_ms: 0,
        prompt_per_second: 2400,
        prompt_per_token_ms: 0.4,
        predicted_per_second: 40,
        predicted_per_token_ms: 25,
        time_to_first_token_ms: 5,
      }),
    ])

    expect(outcome._tag).toBe("finished")
    expect(recorded).toHaveLength(1)
    expect(recorded[0]).toMatchObject({
      input: 42,
      cached: 30,
      output: 10,
      generationMs: 250,
      complete: true,
    })
  })
})

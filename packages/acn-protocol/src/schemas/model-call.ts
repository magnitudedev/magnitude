import { Option, Schema } from "effect"
import { ModelLoadDetails } from "@magnitudedev/icn-protocol/schemas"
import { optional, tagged } from "./codec"

// What one model call reports: how it failed, what the engine counted and measured, and its live
// phase while it runs.

const finite = Schema.Number.pipe(Schema.finite())

/** A reasoning level as requested: the model declares which it offers, so any value is structurally valid. */
export const ResponseReasoningEffort = Schema.String
export type ResponseReasoningEffort = typeof ResponseReasoningEffort.Type

/** Why a model call failed: each way one fails, with what it tells. */
export const ResponseFailure = Schema.Union(
  tagged("inference", { code: Schema.String, message: Schema.String, param: optional(Schema.String), retryable: Schema.Boolean }),
  tagged("unreachable", { message: Schema.String }),
  tagged("rejected", { message: Schema.String }),
  tagged("storage", { message: Schema.String }),
  tagged("protocol", { message: Schema.String })
)
export type ResponseFailure = typeof ResponseFailure.Type

/** What the engine counted of a call: the prompt's tokens, those found in the cache, those generated, and drafts. */
export const ResponseUsage = Schema.Struct({
  promptTokens: Schema.NonNegativeInt,
  cachedTokens: Schema.NonNegativeInt,
  completionTokens: Schema.NonNegativeInt,
  draftTokens: optional(Schema.NonNegativeInt),
  draftAcceptedTokens: optional(Schema.NonNegativeInt),
})
export type ResponseUsage = typeof ResponseUsage.Type

/** How long the engine spent on a call. */
export const ResponseTimings = Schema.Struct({
  promptMs: finite,
  predictedMs: finite,
  samplerMs: finite,
  parserMs: finite,
  timeToFirstTokenMs: finite,
})
export type ResponseTimings = typeof ResponseTimings.Type

/**
 * Decode speed, as the engine reports it: `responses` responses generated `tokens` in all over `ms` of decoding, and
 * each one's first token comes from its prompt's pass, so decode made the rest. None where decode made nothing, as in
 * a response of one token.
 */
export const decodeRate = (tokens: number, ms: number, responses = 1): Option.Option<number> => {
  const decoded = tokens - responses
  return decoded > 0 ? rate(decoded, ms) : Option.none()
}

export const ModelLoadingStage = Schema.Literal("queued", "preparing", "compiling", "optimizing", "initializing", "loading_weights", "finalizing")
export type ModelLoadingStage = typeof ModelLoadingStage.Type

export const ResponsePhase = Schema.Union(
  tagged("queued", {}),
  tagged("preparing", {}),
  tagged("model_loading", { stage: ModelLoadingStage }),
  tagged("prefill", {}),
  tagged("generating", {})
)
export type ResponsePhase = typeof ResponsePhase.Type

/** How far through its phase a running call is, as the engine last reported it. */
export const LiveProgress = Schema.Union(
  tagged("model_loading", { details: ModelLoadDetails }),
  tagged("prefill", {
    completedTokens: Schema.NonNegativeInt,
    totalTokens: Schema.NonNegativeInt,
    cachedTokens: Schema.NonNegativeInt,
  })
)
export type LiveProgress = typeof LiveProgress.Type

export const LivePhase = Schema.Struct({
  phase: ResponsePhase,
  progress: optional(LiveProgress),
})
export type LivePhase = typeof LivePhase.Type

export interface EngineReport {
  readonly usage: Option.Option<ResponseUsage>
  readonly timings: Option.Option<ResponseTimings>
}

export interface EngineMetrics {
  readonly generationMs: Option.Option<number>
  readonly tokensPerSecond: Option.Option<number>
  readonly prefillTokensPerSecond: Option.Option<number>
  readonly inputTokens: Option.Option<number>
  readonly cachedTokens: Option.Option<number>
  readonly outputTokens: Option.Option<number>
}

const rate = (tokens: number, ms: number) => (ms > 0 ? Option.some((tokens / ms) * 1000) : Option.none<number>())

/** Output tokens a second, from the engine's report. */
export const tokensPerSecond = ({ usage, timings }: EngineReport) =>
  Option.flatMap(Option.all([usage, timings]), ([u, t]) => rate(u.completionTokens, t.predictedMs))

export const engineMetrics = (report: EngineReport): EngineMetrics => {
  const { usage, timings } = report
  return {
    generationMs: Option.filter(Option.map(timings, (t) => t.predictedMs), (ms) => ms > 0),
    tokensPerSecond: tokensPerSecond(report),
    prefillTokensPerSecond: Option.flatMap(Option.all([usage, timings]), ([u, t]) => rate(u.promptTokens - u.cachedTokens, t.promptMs)),
    inputTokens: Option.map(usage, (u) => u.promptTokens),
    cachedTokens: Option.map(usage, (u) => u.cachedTokens),
    outputTokens: Option.map(usage, (u) => u.completionTokens),
  }
}

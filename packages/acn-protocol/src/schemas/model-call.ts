import { Option, Schema } from "effect"
import { ModelLoadDetails } from "@magnitudedev/icn-protocol/schemas"
import { optional, tagged } from "./codec"

// What one model call reports: how it failed, what the engine counted and measured, and its live
// phase while it runs.

const finite = Schema.Number.pipe(Schema.finite())

/** A reasoning level as requested: the model declares which it offers, so any value is structurally valid. */
export const ResponseReasoningEffort = Schema.String
export type ResponseReasoningEffort = typeof ResponseReasoningEffort.Type

export const ModelFailureType = Schema.Literal(
  "context_exceeded",
  "model_unavailable",
  "rate_limit",
  "auth",
  "transport",
  "invalid_request",
  "invalid_response",
  "server",
  "unknown",
)
export type ModelFailureType = typeof ModelFailureType.Type

/** Flat, provider-agnostic failure recorded on a failed model call (step or compaction). */
export const ModelFailure = Schema.Struct({
  type: ModelFailureType,
  message: Schema.String,
  retryable: Schema.Boolean,
})
export type ModelFailure = typeof ModelFailure.Type

/** Unified token usage for a model call (subset semantics: cached/cacheWrite inside inputTokens, reasoning inside outputTokens). */
export const ResponseUsage = Schema.Struct({
  inputTokens: Schema.NonNegativeInt,
  outputTokens: Schema.NonNegativeInt,
  cachedTokens: optional(Schema.NonNegativeInt),
  cacheWriteTokens: optional(Schema.NonNegativeInt),
  reasoningTokens: optional(Schema.NonNegativeInt),
  draftTokens: optional(Schema.NonNegativeInt),
  acceptedDraftTokens: optional(Schema.NonNegativeInt),
})
export type ResponseUsage = typeof ResponseUsage.Type

/** Optional engine timing breakdown for a model call. */
export const ResponseTimings = Schema.Struct({
  prefillMs: optional(finite),
  decodeMs: optional(finite),
  timeToFirstTokenMs: optional(finite),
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
  tagged("generating", {}),
)
export type ResponsePhase = typeof ResponsePhase.Type

/** How far through its phase a running call is, as the engine last reported it. */
export const LiveProgress = Schema.Union(
  tagged("model_loading", { details: ModelLoadDetails }),
  tagged("prefill", {
    completedTokens: Schema.NonNegativeInt,
    totalTokens: Schema.NonNegativeInt,
    cachedTokens: Schema.NonNegativeInt,
  }),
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
  Option.flatMap(
    Option.all([usage, Option.flatMap(timings, (t) => t.decodeMs)]),
    ([u, decodeMs]) => rate(u.outputTokens, decodeMs),
  )

export const engineMetrics = (report: EngineReport): EngineMetrics => {
  const { usage, timings } = report
  const decodeMs = Option.flatMap(timings, (t) => t.decodeMs)
  const prefillMs = Option.flatMap(timings, (t) => t.prefillMs)
  return {
    generationMs: Option.filter(decodeMs, (ms) => ms > 0),
    tokensPerSecond: tokensPerSecond(report),
    prefillTokensPerSecond: Option.flatMap(
      Option.all([usage, prefillMs]),
      ([u, ms]) => rate(u.inputTokens - Option.getOrElse(u.cachedTokens, () => 0), ms),
    ),
    inputTokens: Option.map(usage, (u) => u.inputTokens),
    cachedTokens: Option.flatMap(usage, (u) => u.cachedTokens),
    outputTokens: Option.map(usage, (u) => u.outputTokens),
  }
}

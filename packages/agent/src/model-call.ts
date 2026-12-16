import { Array as Arr, Clock, Duration, Effect, Option, Queue, Stream, Take } from "effect"
import type * as Native from "@magnitudedev/icn-protocol/schemas"
import type { LivePhase, LiveProgress, ResponsePhase } from "@magnitudedev/acn-protocol/schemas/model-call"
import type { ResponseFailure, ResponseTimings, ResponseUsage } from "@magnitudedev/acn-protocol/schemas/model-call"
import type { ServingModelId } from "@magnitudedev/acn-protocol/schemas/serving-usage"
import { AgentInference, InferenceFailed } from "./inference"
import { InferenceObserver } from "./services"

// One streamed model call: its phases and output reach the live state as they arrive, its output is
// grouped for the log, and its tool calls are assembled from their deltas.

const groupSpan = 1000

export interface Report {
  readonly usage: ResponseUsage
  readonly timings: ResponseTimings
}

export interface AssembledCall {
  readonly engineId: Option.Option<string>
  readonly name: string
  readonly input: string
}

export interface Group {
  readonly part: "text" | "reasoning"
  readonly started: number
  readonly deltas: Arr.NonEmptyArray<string>
  readonly at: Arr.NonEmptyArray<number>
}

export interface CallHooks<E> {
  readonly phase: (phase: LivePhase) => Effect.Effect<void, E>
  readonly delta: (part: "text" | "reasoning", delta: string, at: number) => Effect.Effect<void, E>
  readonly toolInput: (name: string, delta: string) => Effect.Effect<void, E>
  readonly report: (report: Report) => Effect.Effect<void, E>
  readonly flush: (group: Group) => Effect.Effect<void, E>
  readonly interrupted: (completeCalls: ReadonlyArray<AssembledCall>) => Effect.Effect<void, E>
}

export interface CallResult {
  readonly finishReason: Option.Option<string>
  readonly report: Option.Option<Report>
  readonly calls: ReadonlyArray<AssembledCall>
  readonly text: string
  readonly firstOutputMs: Option.Option<number>
}

export type CallOutcome =
  | { readonly _tag: "finished"; readonly result: CallResult }
  | { readonly _tag: "failed"; readonly failure: ResponseFailure; readonly result: CallResult }

const phaseOf = (progress: Native.ChatCompletionProgress): ResponsePhase => {
  switch (progress.phase) {
    case "model_loading":
      return { _tag: "model_loading", stage: progress.stage }
    case "queued":
      return { _tag: "queued" }
    case "preparing":
      return { _tag: "preparing" }
    case "prefill":
      return { _tag: "prefill" }
    case "generating":
      return { _tag: "generating" }
  }
}

const progressOf = (progress: Native.ChatCompletionProgress): Option.Option<LiveProgress> => {
  switch (progress.phase) {
    case "model_loading":
      return Option.map(progress.details, (details) => ({ _tag: "model_loading", details }))
    case "prefill":
      return Option.some({ _tag: "prefill", completedTokens: progress.completed_tokens, totalTokens: progress.total_tokens, cachedTokens: progress.cached_tokens })
    default:
      return Option.none()
  }
}

export const reportOf = (timings: Native.Timings): Report => ({
  usage: {
    promptTokens: timings.prompt_n + timings.cache_n,
    cachedTokens: timings.cache_n,
    completionTokens: timings.predicted_n,
    draftTokens: timings.draft_n,
    draftAcceptedTokens: timings.draft_n_accepted,
  },
  timings: {
    promptMs: timings.prompt_ms,
    predictedMs: timings.predicted_ms,
    samplerMs: timings.sampler_ms,
    parserMs: timings.parser_ms,
    timeToFirstTokenMs: timings.time_to_first_token_ms,
  },
})

/** Streams one request. Output groups are flushed through the hooks; the caller records the end. An interrupted call hands over the tool calls already complete. */
export const callModel = <E>(request: Native.ChatCompletionRequest, usage: { readonly id: string; readonly model: ServingModelId }, hooks: CallHooks<E>) => Effect.gen(function* () {
  const inference = yield* AgentInference
  const observer = yield* InferenceObserver
  const started = yield* Clock.currentTimeMillis
  let group: Option.Option<Group> = Option.none()
  let finishReason: Option.Option<string> = Option.none()
  let report: Option.Option<Report> = Option.none()
  let firstOutput: Option.Option<number> = Option.none()
  let text = ""
  const calls: { engineId: Option.Option<string>; name: string; input: string }[] = []

  const flush = Effect.suspend(() => Option.match(group, {
    onNone: () => Effect.void,
    onSome: (open) => Effect.zipRight(Effect.uninterruptible(hooks.flush(open)), Effect.sync(() => { group = Option.none() })),
  }))

  const output = (part: "text" | "reasoning", delta: string, now: number) => Effect.gen(function* () {
    if (Option.exists(group, (open) => open.part !== part || now - open.started >= groupSpan)) yield* flush
    group = Option.some(Option.match(group, {
      onNone: (): Group => ({ part, started: now, deltas: [delta], at: [0] }),
      onSome: (open): Group => ({ ...open, deltas: [...open.deltas, delta], at: [...open.at, now - open.started] }),
    }))
    firstOutput = Option.orElse(firstOutput, () => Option.some(now - started))
    if (part === "text") text += delta
    yield* hooks.delta(part, delta, now)
  })

  const consume = (chunk: Native.ChatCompletionChunk) => Effect.gen(function* () {
    const now = yield* Clock.currentTimeMillis
    if (Option.isSome(chunk.progress)) yield* hooks.phase({ phase: phaseOf(chunk.progress.value), progress: progressOf(chunk.progress.value) })
    if (Option.isSome(chunk.timings)) {
      const reported = reportOf(chunk.timings.value)
      report = Option.some(reported)
      yield* hooks.report(reported)
    }
    const choice = chunk.choices.find((candidate) => candidate.index === 0)
    if (choice === undefined) return
    const reasoning = Option.filter(choice.delta.reasoning_content, (value) => value.length > 0)
    if (Option.isSome(reasoning)) yield* output("reasoning", reasoning.value, now)
    const content = Option.filter(Option.flatMap(choice.delta.content, Option.fromNullable), (value) => value.length > 0)
    if (Option.isSome(content)) yield* output("text", content.value, now)
    for (const delta of Option.getOrElse(choice.delta.tool_calls, () => [])) {
      const call = calls[delta.index] ?? (calls[delta.index] = { engineId: Option.none(), name: "", input: "" })
      if (Option.isSome(delta.id)) call.engineId = delta.id
      const fn = Option.getOrUndefined(delta.function)
      if (fn !== undefined) {
        if (Option.isSome(fn.name)) call.name += fn.name.value
        if (Option.isSome(fn.arguments)) {
          call.input += fn.arguments.value
          yield* hooks.toolInput(call.name, fn.arguments.value)
        }
      }
    }
    if (Option.isSome(choice.finish_reason)) finishReason = choice.finish_reason
  })

  const assembled = () => calls.filter((call) => call !== undefined && call.name.length > 0)
  const result = (): CallResult => ({ finishReason, report, calls: assembled(), text, firstOutputMs: firstOutput })
  // A call is complete once a later call has begun or the response has finished; the one still arriving is not.
  const completeCalls = () => Option.isSome(finishReason) ? assembled() : assembled().filter((call) => calls.indexOf(call) < calls.length - 1)

  const outcome = yield* Effect.scoped(Effect.gen(function* () {
    yield* observer.hold
    const chunks = yield* Stream.toQueue(inference.generate(request))
    let streaming = true
    while (streaming) {
      const next = yield* Option.match(group, {
        onNone: () => Effect.map(Queue.take(chunks), Option.some),
        onSome: (open) => Effect.flatMap(Clock.currentTimeMillis, (now) =>
          Queue.take(chunks).pipe(Effect.timeoutOption(Duration.millis(Math.max(0, groupSpan - (now - open.started)))))),
      })
      if (Option.isNone(next)) {
        yield* flush
        continue
      }
      streaming = yield* Take.match(next.value, {
        onEnd: () => Effect.succeed(false),
        onFailure: Effect.failCause,
        onSuccess: (received) => Effect.as(Effect.forEach(received, consume, { discard: true }), true),
      })
    }
    yield* flush
    return Option.isSome(finishReason)
      ? { _tag: "finished", result: result() } as CallOutcome
      : { _tag: "failed", failure: { _tag: "unreachable", message: "The inference stream ended before the response finished." }, result: result() } as CallOutcome
  })).pipe(
    Effect.catchIf((error): error is InferenceFailed => error instanceof InferenceFailed, (failed) => Effect.as(flush, { _tag: "failed", failure: failed.error, result: result() } as CallOutcome)),
    Effect.onInterrupt(() => Effect.ignore(Effect.zipRight(flush, Effect.uninterruptible(hooks.interrupted(completeCalls()))))),
  )
  const completedAt = yield* Clock.currentTimeMillis
  yield* observer.record({
    id: usage.id,
    model: usage.model,
    completedAt,
    input: Option.getOrNull(Option.map(report, (r) => r.usage.promptTokens)),
    cached: Option.getOrNull(Option.map(report, (r) => r.usage.cachedTokens)),
    output: Option.getOrNull(Option.map(report, (r) => r.usage.completionTokens)),
    generationMs: Option.getOrNull(Option.map(report, (r) => r.timings.predictedMs)),
    firstTokenMs: Option.getOrNull(firstOutput),
    complete: outcome._tag === "finished",
  })
  return outcome
})

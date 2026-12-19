import { Context, Deferred, Duration, Effect, Layer, Option, Ref, type Scope } from "effect"

export interface InferenceDrainResult {
  readonly drained: boolean
  readonly remaining: number
}

/**
 * Inference requests from harnesses and other devices that are still running. A request counts
 * from admission until its response body ends, errors or is cancelled, so a model load and a streamed
 * generation keep the service busy throughout. The application owner installs updates only at zero,
 * and cooperative shutdowns stop admitting new inference requests and drain in-flight ones here.
 */
export interface InferenceActivityApi {
  readonly count: Effect.Effect<number>
  /** Counts the request for the lifetime of the surrounding scope. */
  readonly hold: Effect.Effect<void, never, Scope.Scope>
  /** Counts a request until the returned idempotent `finish` is called. */
  readonly begin: Effect.Effect<() => void>
  /**
   * Atomically admits a new request only while the service is not draining.
   * Returns `Option.none()` once draining has begun.
   */
  readonly tryBegin: Effect.Effect<Option.Option<() => void>>
  /**
   * Atomically holds a scoped request/connection only while the service is not draining.
   * Returns `false` once draining has begun.
   */
  readonly tryHold: Effect.Effect<boolean, never, Scope.Scope>
  /**
   * Closes admission (`tryBegin`/`tryHold`) and waits until all active requests finish
   * or `timeout` elapses. Idempotent.
   */
  readonly drain: (timeout: Duration.DurationInput) => Effect.Effect<InferenceDrainResult>
}
export class InferenceActivity extends Context.Tag("InferenceActivity")<InferenceActivity, InferenceActivityApi>() {}

interface ActivityState {
  readonly active: number
  readonly draining: boolean
}

export const makeInferenceActivity = Effect.gen(function* () {
  const state = yield* Ref.make<ActivityState>({ active: 0, draining: false })
  const drained = yield* Deferred.make<void>()

  const increment = Ref.update(state, current => ({ ...current, active: current.active + 1 }))
  const decrement = Ref.modify(state, current => {
    const active = Math.max(0, current.active - 1)
    return [current.draining && active === 0, { ...current, active }] as const
  }).pipe(
    Effect.flatMap(done => done ? Deferred.succeed(drained, undefined).pipe(Effect.asVoid) : Effect.void),
  )

  const makeFinish = () => {
    let finished = false
    // Stream callbacks run outside any fiber; updating the Ref and completing the Deferred need no services.
    return () => {
      if (!finished) {
        finished = true
        Effect.runSync(decrement)
      }
    }
  }

  const admitIfOpen = Ref.modify(state, current =>
    current.draining
      ? [false, current] as const
      : [true, { ...current, active: current.active + 1 }] as const,
  )

  const drain = (timeout: Duration.DurationInput) => Effect.gen(function* () {
    const alreadyIdle = yield* Ref.modify(state, current => [
      current.active === 0,
      { ...current, draining: true },
    ] as const)
    if (alreadyIdle) {
      yield* Deferred.succeed(drained, undefined)
      return { drained: true, remaining: 0 }
    }
    const completed = yield* Deferred.await(drained).pipe(Effect.timeoutOption(timeout))
    const remaining = yield* Ref.get(state).pipe(Effect.map(current => current.active))
    return { drained: Option.isSome(completed) || remaining === 0, remaining }
  })

  return InferenceActivity.of({
    count: Ref.get(state).pipe(Effect.map(current => current.active)),
    hold: Effect.acquireRelease(increment, () => decrement),
    begin: increment.pipe(Effect.map(() => makeFinish())),
    tryBegin: admitIfOpen.pipe(Effect.map(admitted => admitted ? Option.some(makeFinish()) : Option.none())),
    tryHold: Effect.acquireRelease(admitIfOpen, admitted => admitted ? decrement : Effect.void),
    drain,
  })
})

/** Calls `finish` once the body is consumed, errors or is cancelled; a bodiless response finishes at once. */
export const finishWithBody = (response: Response, finish: () => void): Response => {
  if (response.body === null) { finish(); return response }
  const reader = response.body.getReader()
  return new Response(new ReadableStream<Uint8Array>({
    pull: async controller => {
      try {
        const chunk = await reader.read()
        if (chunk.done) { controller.close(); finish() } else controller.enqueue(chunk.value)
      } catch (error) { controller.error(error); finish() }
    },
    cancel: async reason => {
      try { await reader.cancel(reason) } finally { finish() }
    },
  }), { status: response.status, statusText: response.statusText, headers: response.headers })
}

export const InferenceActivityLive = Layer.effect(InferenceActivity, makeInferenceActivity)

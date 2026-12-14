import { Deferred, Duration, Effect, Fiber, Option } from "effect"
import { describe, expect, it } from "vitest"
import { finishWithBody, makeInferenceActivity } from "./inference-activity"

const run = <A>(effect: Effect.Effect<A>) => Effect.runPromise(effect)

describe("inference activity", () => {
  it("counts a streamed request until its body is fully read", async () => {
    const activity = await run(makeInferenceActivity)
    const finish = await run(activity.begin)
    expect(await run(activity.count)).toBe(1)
    const stream = new ReadableStream<Uint8Array>({ start: controller => { controller.enqueue(new TextEncoder().encode("token")); controller.close() } })
    const response = finishWithBody(new Response(stream, { status: 200, headers: { "content-type": "text/event-stream" } }), finish)
    expect(response.headers.get("content-type")).toBe("text/event-stream")
    expect(await run(activity.count)).toBe(1)
    expect(await response.text()).toBe("token")
    expect(await run(activity.count)).toBe(0)
  })
  it("stops counting when the client cancels the body", async () => {
    const activity = await run(makeInferenceActivity)
    const response = finishWithBody(new Response(new ReadableStream({ pull: () => new Promise(() => {}) })), await run(activity.begin))
    await response.body!.cancel()
    expect(await run(activity.count)).toBe(0)
  })
  it("finishes a bodiless response at once and never counts below zero", async () => {
    const activity = await run(makeInferenceActivity)
    const finish = await run(activity.begin)
    finishWithBody(new Response(null, { status: 204 }), finish)
    finish()
    expect(await run(activity.count)).toBe(0)
  })
  it("counts a held connection for its scope", async () => {
    const activity = await run(makeInferenceActivity)
    await run(Effect.scoped(activity.hold.pipe(Effect.zipRight(activity.count), Effect.tap(count => Effect.sync(() => expect(count).toBe(1))))))
    expect(await run(activity.count)).toBe(0)
  })
  it("drains immediately when idle and refuses new admission afterward", async () => {
    const activity = await run(makeInferenceActivity)
    expect(await run(activity.drain(Duration.seconds(1)))).toEqual({ drained: true, remaining: 0 })
    expect(Option.isNone(await run(activity.tryBegin))).toBe(true)
    expect(await run(Effect.scoped(activity.tryHold))).toBe(false)
    expect(await run(activity.count)).toBe(0)
  })
  it("waits for already-admitted requests to finish while refusing new ones", async () => {
    await run(Effect.scoped(Effect.gen(function* () {
      const activity = yield* makeInferenceActivity
      const admitted = yield* activity.tryBegin
      expect(Option.isSome(admitted)).toBe(true)
      const releaseHold = yield* Deferred.make<void>()
      const holdAcquired = yield* Deferred.make<void>()
      yield* Effect.scoped(Effect.gen(function* () {
        expect(yield* activity.tryHold).toBe(true)
        yield* Deferred.succeed(holdAcquired, undefined)
        yield* Deferred.await(releaseHold)
      })).pipe(Effect.forkScoped)
      yield* Deferred.await(holdAcquired)
      expect(yield* activity.count).toBe(2)

      const draining = yield* activity.drain(Duration.seconds(5)).pipe(Effect.forkScoped)
      yield* Effect.sleep("10 millis")
      expect(Option.isNone(yield* Fiber.poll(draining))).toBe(true)
      // New admission is closed immediately once drain begins.
      expect(Option.isNone(yield* activity.tryBegin)).toBe(true)
      expect(yield* Effect.scoped(activity.tryHold)).toBe(false)

      if (Option.isSome(admitted)) admitted.value()
      yield* Effect.sleep("10 millis")
      expect(Option.isNone(yield* Fiber.poll(draining))).toBe(true)

      yield* Deferred.succeed(releaseHold, undefined)
      expect(yield* Fiber.join(draining)).toEqual({ drained: true, remaining: 0 })
    })))
  })
  it("bounds draining when an in-flight request exceeds the drain timeout", async () => {
    const activity = await run(makeInferenceActivity)
    const admitted = await run(activity.tryBegin)
    expect(Option.isSome(admitted)).toBe(true)
    const result = await run(activity.drain(Duration.millis(50)))
    expect(result).toEqual({ drained: false, remaining: 1 })
    if (Option.isSome(admitted)) admitted.value()
    expect(await run(activity.count)).toBe(0)
  })
})

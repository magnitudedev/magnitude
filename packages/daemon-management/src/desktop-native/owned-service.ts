import { Starting, Ready, Failed, CleanupFailed, Stopping, Stopped, OwnedServiceState } from "@magnitudedev/sdk/desktop-host"
import { type ApplicationOwnerState, type MagnitudeHealthResponse, type OwnerReply, type OwnerRequest } from "@magnitudedev/acn-protocol"
import { FSM } from "@magnitudedev/utils"
import { Cause, Clock, Deferred, Duration, Effect, Exit, Fiber, Option, Queue, Ref, Schema, Stream, SubscriptionRef } from "effect"
import { OwnedChildSpawner, type OwnedChild, type OwnedChildCommand } from "./owned-child"

const states = { Starting, Ready, Failed, CleanupFailed, Stopping, Stopped }
const machine = FSM.defineFSM(states, {
  Starting: ["Ready", "Failed", "CleanupFailed", "Stopping"],
  Ready: ["Starting", "Failed", "CleanupFailed", "Stopping"],
  Failed: ["Starting", "Stopping", "CleanupFailed"],
  CleanupFailed: ["Stopping"],
  Stopping: ["Stopped", "CleanupFailed"],
  Stopped: [],
} as const)
export { OwnedServiceState } from "@magnitudedev/sdk/desktop-host"

export class ServiceChildExited extends Schema.TaggedError<ServiceChildExited>()("ServiceChildExited", {
  code: Schema.Number, diagnostic: Schema.String,
}) { override get message() { return `Magnitude service exited unexpectedly (exit code ${this.code}).` } }
export class ServiceChildProtocolFailed extends Schema.TaggedError<ServiceChildProtocolFailed>()("ServiceChildProtocolFailed", {
  message: Schema.String,
}) {}
/** The service stopped for a reason starting it again cannot fix, so it is not restarted. */
export class ServiceStartupRefused extends Schema.TaggedError<ServiceStartupRefused>()("ServiceStartupRefused", {
  message: Schema.String,
}) {}
export class ServiceStartupTimedOut extends Schema.TaggedError<ServiceStartupTimedOut>()("ServiceStartupTimedOut", {}) {
  override get message() { return "Service startup timed out" }
}
export class OwnedServiceUnavailable extends Schema.TaggedError<OwnedServiceUnavailable>()("OwnedServiceUnavailable", {
  message: Schema.String,
}) {}

/** What the owning application answers for over the owned-control channel. */
export interface OwnerAgent {
  readonly state: Stream.Stream<ApplicationOwnerState>
  /** `afterReply` runs once the reply is sent, for requests that end or restart the service. */
  readonly handle: (request: OwnerRequest) => Effect.Effect<{ readonly reply: OwnerReply; readonly afterReply: Effect.Effect<void> }>
}

export interface OwnedServiceShutdownTiming {
  /** How long to wait after sending `Shutdown` for the child to acknowledge `Stopping` or exit. */
  readonly ackTimeout?: Duration.DurationInput
  /** How long to wait after acknowledgement for the child to drain in-flight inference and exit. */
  readonly drainTimeout?: Duration.DurationInput
}

const STARTUP_SILENCE_LIMIT_MILLIS = 5 * 60_000
export const OWNED_SERVICE_SHUTDOWN_ACK_TIMEOUT = Duration.seconds(2)
export const OWNED_SERVICE_SHUTDOWN_DRAIN_TIMEOUT = Duration.seconds(40)

interface ActiveAttempt {
  readonly child: OwnedChild
  readonly admitted: Ref.Ref<boolean>
  readonly stoppingAcknowledged: Deferred.Deferred<void>
}

/**
 * Awaits `effect` up to `timeout` from inside an uninterruptible shutdown region.
 * Using `Effect.timeoutOption` directly inside `Effect.uninterruptible` cannot interrupt
 * the inner effect when the timer fires; racing two interruptible fibers into a `Deferred`
 * keeps the outer shutdown uninterruptible while bounding the wait cleanly.
 */
const waitBounded = <A>(effect: Effect.Effect<A>, timeout: Duration.DurationInput): Effect.Effect<Option.Option<A>> =>
  Effect.gen(function* () {
    const done = yield* Deferred.make<Option.Option<A>>()
    const worker = yield* Effect.interruptible(effect).pipe(
      Effect.flatMap(value => Deferred.succeed(done, Option.some(value))),
      Effect.forkDaemon,
    )
    const timer = yield* Effect.interruptible(Effect.sleep(timeout)).pipe(
      Effect.zipRight(Deferred.succeed(done, Option.none<A>())),
      Effect.forkDaemon,
    )
    const result = yield* Deferred.await(done)
    yield* Fiber.interruptFork(worker)
    yield* Fiber.interruptFork(timer)
    return result
  })

/** One application-scoped supervisor; observers and renderer lifetimes do not own it. */
export const makeOwnedService = (
  command: OwnedChildCommand,
  rpcVersion: number,
  owner: OwnerAgent,
  shutdownTiming?: OwnedServiceShutdownTiming,
) => Effect.gen(function* () {
  const spawner = yield* OwnedChildSpawner
  const ackTimeout = shutdownTiming?.ackTimeout ?? OWNED_SERVICE_SHUTDOWN_ACK_TIMEOUT
  const drainTimeout = shutdownTiming?.drainTimeout ?? OWNED_SERVICE_SHUTDOWN_DRAIN_TIMEOUT
  const status = yield* SubscriptionRef.make<OwnedServiceState>(new Starting({ attempt: 0, health: Option.none() }))
  const active = yield* Ref.make(Option.none<ActiveAttempt>())
  const cleanupFailure = yield* Ref.make(Option.none<string>())
  const retry = yield* Queue.sliding<void>(1)
  const transition = yield* Effect.makeSemaphore(1)
  const quitLock = yield* Effect.makeSemaphore(1)
  const change = (f: (state: OwnedServiceState) => OwnedServiceState) => transition.withPermits(1)(SubscriptionRef.update(status, f))
  const terminal = (state: OwnedServiceState) => state._tag === "Stopping" || state._tag === "Stopped" || state._tag === "CleanupFailed"

  const retire = (child: OwnedChild) => child.stop.pipe(
    Effect.tap(() => Ref.set(active, Option.none())),
    Effect.catchAll(error => Ref.set(cleanupFailure, Option.some(error.message))),
  )
  const attempt = (number: number, readyAt: Ref.Ref<Option.Option<number>>) => Effect.scoped(Effect.gen(function* () {
    const child = yield* spawner.spawn(command)
    const admitted = yield* Ref.make(false)
    const stoppingAcknowledged = yield* Deferred.make<void>()
    yield* Ref.set(active, Option.some({ child, admitted, stoppingAcknowledged }))
    yield* Effect.addFinalizer(() => retire(child))
    const instance = yield* Ref.make(Option.none<string>())
    const ready = yield* Deferred.make<void>()
    const stoppingDetail = yield* Ref.make(Option.none<string>())
    const permanentFailure = yield* Ref.make(false)
    const lastStartupReport = yield* Ref.make(yield* Clock.currentTimeMillis)
    const observe = child.events.pipe(Stream.runForEach(event => Effect.gen(function* () {
      if (event._tag === "Booted") {
        if (event.pid !== child.identity.pid || (yield* Ref.get(admitted))) {
          return yield* new ServiceChildProtocolFailed({ message: "Unexpected service bootstrap identity" })
        }
        yield* Ref.set(admitted, true)
        yield* child.send({ _tag: "Start" })
        yield* owner.state.pipe(Stream.runForEach(state => child.send({ _tag: "OwnerState", state })), Effect.ignore, Effect.forkScoped)
        return
      }
      if (event._tag === "OwnerRequest") {
        if (!(yield* Ref.get(admitted))) return yield* new ServiceChildProtocolFailed({ message: "Owner request before service admission" })
        yield* owner.handle(event.request).pipe(
          Effect.flatMap(({ reply, afterReply }) => child.send({ _tag: "OwnerResponse", id: event.id, reply }).pipe(Effect.ignore, Effect.zipRight(afterReply))),
          Effect.forkScoped,
        )
        return
      }
      const health = event.health
      const currentId = yield* Ref.get(instance)
      if (!(yield* Ref.get(admitted)) || health.pid !== child.identity.pid || health.rpcVersion !== rpcVersion ||
          (Option.isSome(currentId) && currentId.value !== health.id)) {
        return yield* new ServiceChildProtocolFailed({ message: "Service health does not match its owned process or RPC contract" })
      }
      yield* Ref.set(instance, Option.some(health.id))
      if (health.state._tag === "Ready") {
        if (!(yield* Deferred.isDone(ready))) yield* Ref.set(readyAt, Option.some(yield* Clock.currentTimeMillis))
        yield* change(state => terminal(state) ? state : state._tag === "Ready"
          ? machine.hold(state, { health }) : state._tag === "Starting"
            ? machine.transition(state, "Ready", { health }) : state)
        yield* Deferred.succeed(ready, undefined)
      } else if (health.state._tag === "Stopping") {
        const stopping = health.state
        const message = Option.getOrElse(stopping.safeDetail, () =>
          stopping.reason === "startup-failed" ? "Magnitude service could not start."
            : stopping.reason === "icn-exited" ? "The inference engine stopped unexpectedly."
            : "Magnitude service stopped unexpectedly.")
        // Retain the observed result before acknowledgement permits child exit.
        yield* Ref.set(stoppingDetail, Option.some(message))
        yield* child.send({ _tag: "StoppingObserved" }).pipe(Effect.ignore)
        yield* Deferred.succeed(stoppingAcknowledged, undefined)
        if ((yield* SubscriptionRef.get(status))._tag === "Stopping") {
          // Owner-initiated cooperative shutdown: keep the attempt scope alive while the child
          // drains in-flight requests and exits cleanly, rather than calling `child.stop` early.
          return
        }
        const permanent = Option.getOrElse(stopping.permanent, () => false)
        yield* Ref.set(permanentFailure, permanent)
        return yield* permanent ? new ServiceStartupRefused({ message }) : new ServiceChildProtocolFailed({ message })
      } else if (health.state._tag === "Starting") {
        yield* Ref.set(lastStartupReport, yield* Clock.currentTimeMillis)
        yield* change(state => state._tag === "Starting" ? machine.hold(state, { attempt: number, health: Option.some(health) }) : state)
      }
    })), Effect.zipRight(Effect.fail(new ServiceChildProtocolFailed({ message: "Service control stream ended" }))))
    // A long engine download or a wait to retry it keeps reporting; only silence means startup is stuck.
    const startupSilence = Effect.gen(function* () {
      for (;;) {
        const silent = (yield* Clock.currentTimeMillis) - (yield* Ref.get(lastStartupReport))
        if (silent >= STARTUP_SILENCE_LIMIT_MILLIS) return yield* new ServiceStartupTimedOut({})
        yield* Effect.sleep(Duration.millis(STARTUP_SILENCE_LIMIT_MILLIS - silent))
      }
    })
    const startupDeadline = Effect.raceFirst(Deferred.await(ready), startupSilence).pipe(
      Effect.zipRight(Effect.never),
    )
    return yield* Effect.raceFirst(observe, Effect.raceFirst(
      child.exit.pipe(Effect.flatMap(code => Effect.gen(function* () {
        const detail = yield* Ref.get(stoppingDetail)
        if (Option.isSome(detail)) return yield* (yield* Ref.get(permanentFailure))
          ? new ServiceStartupRefused({ message: detail.value }) : new ServiceChildProtocolFailed({ message: detail.value })
        return yield* new ServiceChildExited({ code, diagnostic: yield* child.diagnosticTail })
      }))),
      startupDeadline,
    )).pipe(Effect.tapErrorCause(cause => Cause.isInterruptedOnly(cause) || command.output === "Foreground" ? Effect.void :
      SubscriptionRef.get(status).pipe(Effect.flatMap(current => current._tag === "Stopping" ? Effect.void :
        child.diagnosticTail.pipe(Effect.flatMap(diagnostic => diagnostic
          ? Effect.logError("Magnitude service diagnostics", diagnostic) : Effect.void))))))
  }))

  const worker = yield* Effect.gen(function* () {
    let failures = 0
    for (;;) {
      const readyAt = yield* Ref.make(Option.none<number>())
      const result = yield* attempt(failures, readyAt).pipe(Effect.exit)
      if (Exit.isFailure(result) && Cause.isInterruptedOnly(result.cause)) return yield* Effect.interrupt
      if ((yield* SubscriptionRef.get(status))._tag === "Stopping") return
      const cleanup = yield* Ref.get(cleanupFailure)
      if (Option.isSome(cleanup)) {
        yield* change(state => terminal(state) ? state : machine.transition(state, "CleanupFailed", { message: cleanup.value }))
        return
      }
      const now = yield* Clock.currentTimeMillis
      const lastReady = yield* Ref.get(readyAt)
      if (Option.isSome(lastReady) && now - lastReady.value >= 30_000) failures = 0
      const refused = Exit.isFailure(result) && Option.exists(Cause.failureOption(result.cause), failure => failure instanceof ServiceStartupRefused)
      if (failures >= 3 || refused) {
        const failure = Exit.isFailure(result) ? Cause.failureOption(result.cause) : Option.none()
        // An expected failure's message is the Failed state's; only a defect needs its cause logged.
        if (Exit.isFailure(result) && Option.isNone(failure)) yield* Effect.logError(result.cause)
        const message = Option.isSome(failure) && failure.value.message
          ? failure.value.message : "Magnitude service stopped unexpectedly."
        yield* change(state => terminal(state) ? state : machine.transition(state, "Failed", { message }))
        yield* Queue.take(retry)
        failures = 0
      } else {
        failures += 1
        yield* change(state => terminal(state) ? state : state._tag === "Starting"
          ? machine.hold(state, { attempt: failures, health: Option.none() })
          : machine.transition(state, "Starting", { attempt: failures, health: Option.none() }))
        yield* Effect.sleep(`${2 ** (failures - 1)} seconds`)
      }
      yield* change(state => terminal(state) ? state : state._tag === "Starting"
        ? machine.hold(state, { attempt: failures, health: Option.none() })
        : machine.transition(state, "Starting", { attempt: failures, health: Option.none() }))
    }
  }).pipe(Effect.forkScoped)

  const shutdown = quitLock.withPermits(1)(Effect.gen(function* () {
    const current = yield* SubscriptionRef.get(status)
    if (current._tag === "Stopped") return
    yield* change(state => state._tag === "Stopped" || state._tag === "Stopping" ? state : machine.transition(state, "Stopping", {}))
    const currentAttempt = yield* Ref.get(active)
    // Send cooperative shutdown and give an admitted child a bounded window to acknowledge
    // `Stopping` and drain active inference requests before interrupting the supervisor worker.
    if (Option.isSome(currentAttempt)) {
      const { child, admitted, stoppingAcknowledged } = currentAttempt.value
      yield* child.send({ _tag: "Shutdown" }).pipe(Effect.ignore)
      if (yield* Ref.get(admitted)) {
        const exited = child.exit.pipe(Effect.as("exited" as const), Effect.orElseSucceed(() => "exited" as const))
        const acknowledged = Deferred.await(stoppingAcknowledged).pipe(Effect.as("acknowledged" as const))
        const initial = yield* waitBounded(Effect.raceFirst(exited, acknowledged), ackTimeout)
        if (Option.isSome(initial) && initial.value === "acknowledged") {
          yield* waitBounded(exited, drainTimeout)
        }
      }
    }
    yield* Fiber.interrupt(worker)
    const remaining = yield* Ref.get(active)
    if (Option.isSome(remaining)) {
      yield* remaining.value.child.stop.pipe(Effect.mapError(error => new OwnedServiceUnavailable({ message: error.message })))
      yield* Ref.set(active, Option.none())
    }
    yield* change(state => state._tag === "Stopping" ? machine.transition(state, "Stopped", {}) : state)
  }).pipe(
    Effect.tapError(error => change(state => state._tag === "Stopping" ? machine.transition(state, "CleanupFailed", { message: error.message }) : state)),
    Effect.uninterruptible,
  ))
  yield* Effect.addFinalizer(() => shutdown.pipe(Effect.catchAll(Effect.logError)))
  const awaitReady = status.changes.pipe(Stream.filter(state => state._tag !== "Starting"), Stream.take(1), Stream.runHead,
    Effect.flatMap(Option.match({
      onNone: () => Effect.fail(new OwnedServiceUnavailable({ message: "Application service observation ended" })),
      onSome: state => state._tag === "Ready" ? Effect.succeed(state.health) : Effect.fail(new OwnedServiceUnavailable({
        message: state._tag === "Failed" || state._tag === "CleanupFailed" ? state.message : "Application is stopping",
      })),
    })))
  return {
    state: SubscriptionRef.get(status), changes: status.changes, awaitReady, shutdown,
    retry: transition.withPermits(1)(Effect.gen(function* () {
      if ((yield* SubscriptionRef.get(status))._tag === "Failed") yield* Queue.offer(retry, undefined)
    })),
  }
})

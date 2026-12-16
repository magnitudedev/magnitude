import { createRequire } from "node:module"
import { dirname, join } from "node:path"
import { createReadStream, createWriteStream } from "node:fs"
import { Duplex } from "node:stream"
import { Socket } from "node:net"
import { DesktopChildEvent, DesktopOwnerCommand } from "@magnitudedev/acn-protocol/desktop-control"
import { receiveJsonLines, sendJsonLine, JsonLineChannelFailed } from "@magnitudedev/utils/json-line-channel"
import { Deferred, Effect, Option, Ref, Schema, Stream, SubscriptionRef, type Scope } from "effect"
import type { ApplicationOwnerState, MagnitudeHealthResponse, OwnerReply, OwnerRequest } from "@magnitudedev/acn-protocol"

export class AcnOwnerUnavailable extends Schema.TaggedError<AcnOwnerUnavailable>()("AcnOwnerUnavailable", {
  message: Schema.String,
}) {}

export interface AcnOwnerControl {
  readonly awaitStart: Effect.Effect<void, JsonLineChannelFailed>
  readonly awaitShutdown: Effect.Effect<void, JsonLineChannelFailed>
  readonly reportHealth: (health: MagnitudeHealthResponse) => Effect.Effect<void, JsonLineChannelFailed>
  /** The owner's latest self-report, once it has sent one. */
  readonly ownerState: Stream.Stream<ApplicationOwnerState>
  /** Asks the owner to act; the owner replies before acting on requests that end this process. */
  readonly request: (request: OwnerRequest) => Effect.Effect<OwnerReply, JsonLineChannelFailed>
}

/** Installed before any application/engine scope. fd 0 is exclusively native-owned. */
export const installOwnerGuard = Effect.try({
  try: () => {
    const addon = process.env.MAGNITUDE_NATIVE_HOST ?? join(dirname(process.execPath), "desktop-host.node")
    const native = createRequire(import.meta.url)(addon) as { guardParent: (fd: number) => void }
    native.guardParent(0)
  },
  catch: error => new AcnOwnerUnavailable({ message: `Magnitude must be launched by its desktop owner: ${String(error)}` }),
})

const openOwnerChannel = process.platform === "win32" ? Effect.gen(function* () {
  const name = yield* Schema.decodeUnknown(Schema.String.pipe(Schema.maxLength(240), Schema.pattern(/^\\\\\.\\pipe\\magnitude-child-[0-9a-f-]+$/)))(process.env.MAGNITUDE_OWNER_PIPE).pipe(
    Effect.mapError(() => new AcnOwnerUnavailable({ message: "Missing the private control pipe of the process that owns the service." })),
  )
  return yield* Effect.acquireRelease(Effect.async<Socket, AcnOwnerUnavailable>(resume => {
    const client = new Socket()
    client.on("error", () => resume(Effect.fail(new AcnOwnerUnavailable({ message: "Could not connect to the process that owns the service." }))))
    client.once("connect", () => resume(Effect.succeed(client)))
    client.connect(name)
    return Effect.sync(() => client.destroy())
  }).pipe(Effect.timeoutFail({ duration: "10 seconds", onTimeout: () => new AcnOwnerUnavailable({ message: "The connection to the process that owns the service timed out." }) })),
  client => Effect.sync(() => client.destroy()))
}) : Effect.acquireRelease(Effect.try({
    // Bun cannot wrap an inherited descriptor with net.Socket; its fs streams support it.
    // Attach a baseline error listener so destroying the Duplex during teardown never turns
    // Bun's internal duplexify `AbortError` (or EPIPE after peer close) into an uncaught exception.
    try: () => {
      const socket = Duplex.from({
        readable: createReadStream("", { fd: 3, autoClose: false }),
        writable: createWriteStream("", { fd: 3, autoClose: false }),
      })
      socket.on("error", () => {})
      return socket
    },
    catch: error => new AcnOwnerUnavailable({ message: `Missing inherited desktop control channel: ${String(error)}` }),
    // Destroying Bun's fs streams closes the descriptor despite `autoClose: false`.
  }), socket => Effect.sync(() => socket.destroy()))

export const makeAcnOwnerControl: Effect.Effect<AcnOwnerControl, AcnOwnerUnavailable | JsonLineChannelFailed, Scope.Scope> = Effect.gen(function* () {
  const socket = yield* openOwnerChannel
  const started = yield* Deferred.make<void, JsonLineChannelFailed>()
  const shutdown = yield* Deferred.make<void, JsonLineChannelFailed>()
  const stoppingObserved = yield* Deferred.make<void, JsonLineChannelFailed>()
  const ownerState = yield* SubscriptionRef.make(Option.none<ApplicationOwnerState>())
  const pending = yield* Ref.make(new Map<number, Deferred.Deferred<OwnerReply, JsonLineChannelFailed>>())
  const nextRequest = yield* Ref.make(0)
  const failPending = (error: JsonLineChannelFailed) => Ref.getAndSet(pending, new Map()).pipe(
    Effect.flatMap(waiting => Effect.forEach(waiting.values(), deferred => Deferred.fail(deferred, error), { discard: true })))
  yield* receiveJsonLines(socket, DesktopOwnerCommand).pipe(
    Stream.runForEach(command => command._tag === "OwnerState"
      ? SubscriptionRef.set(ownerState, Option.some(command.state))
      : command._tag === "OwnerResponse"
      ? Ref.modify(pending, waiting => {
          const deferred = waiting.get(command.id)
          const rest = new Map(waiting)
          rest.delete(command.id)
          return [deferred, rest] as const
        }).pipe(Effect.flatMap(deferred => deferred === undefined ? Effect.void : Deferred.succeed(deferred, command.reply).pipe(Effect.asVoid)))
      : command._tag === "StoppingObserved"
      ? Deferred.succeed(stoppingObserved, undefined).pipe(Effect.asVoid)
      : command._tag === "Shutdown"
      ? Effect.all([Deferred.succeed(shutdown, undefined), Deferred.fail(started, new JsonLineChannelFailed({ message: "The process that owns the service stopped before authorizing startup" }))]).pipe(Effect.asVoid)
      : Effect.gen(function* () {
          if (yield* Deferred.isDone(started)) return yield* new JsonLineChannelFailed({ message: "Duplicate owner Start" })
          yield* Deferred.succeed(started, undefined)
        })),
    Effect.zipRight(Effect.fail(new JsonLineChannelFailed({ message: "The connection to the process that owns the service closed" }))),
    Effect.catchAll(error => Effect.all([Deferred.fail(started, error), Deferred.fail(shutdown, error), Deferred.fail(stoppingObserved, error), failPending(error)])),
    Effect.forkScoped,
  )
  yield* sendJsonLine(socket, DesktopChildEvent, { _tag: "Booted", pid: process.pid })
  return {
    awaitStart: Deferred.await(started).pipe(Effect.timeoutFail({ duration: "30 seconds", onTimeout: () => new JsonLineChannelFailed({ message: "The process that owns the service did not authorize startup" }) })),
    awaitShutdown: Deferred.await(shutdown),
    reportHealth: health => sendJsonLine(socket, DesktopChildEvent, { _tag: "Health", health }).pipe(
      Effect.zipRight(health.state._tag === "Stopping" ? Deferred.await(stoppingObserved).pipe(
        Effect.timeoutFail({ duration: "2 seconds", onTimeout: () => new JsonLineChannelFailed({ message: "The process that owns the service did not acknowledge its final status." }) }),
      ) : Effect.void),
    ),
    ownerState: ownerState.changes.pipe(Stream.filterMap(state => state)),
    request: request => Effect.gen(function* () {
      const id = yield* Ref.getAndUpdate(nextRequest, value => value + 1)
      const reply = yield* Deferred.make<OwnerReply, JsonLineChannelFailed>()
      yield* Ref.update(pending, waiting => new Map(waiting).set(id, reply))
      yield* sendJsonLine(socket, DesktopChildEvent, { _tag: "OwnerRequest", id, request }).pipe(
        Effect.tapError(() => Ref.update(pending, waiting => { const rest = new Map(waiting); rest.delete(id); return rest })))
      return yield* Deferred.await(reply)
    }),
  }
})

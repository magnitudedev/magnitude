import type { Duplex } from "node:stream"
import { createServer, Socket } from "node:net"
import { lstat, unlink, chmod } from "node:fs/promises"
import { Deferred, Effect, Option, Schema, Stream } from "effect"
import { receiveJsonLines, sendJsonLine } from "@magnitudedev/utils/json-line-channel"
import { ApplicationIntent, ApplicationRequest, ApplicationSnapshot, ApplicationLoginRequest, ApplicationLoginReply, LoginStartupFailed, type LoginStartupAction, type LoginStartupState } from "@magnitudedev/sdk/desktop-host"
import { ApplicationUpdateRequest, ApplicationUpdateReply, type ApplicationUpdateAction, type ApplicationUpdateControlFailed, type ApplicationUpdateState } from "@magnitudedev/sdk/desktop-host"
export { ApplicationIntent, ApplicationRequest, ApplicationSnapshot } from "@magnitudedev/sdk/desktop-host"

export class ApplicationControlFailed extends Schema.TaggedError<ApplicationControlFailed>()("ApplicationControlFailed", { message: Schema.String }) {}
export class ApplicationControlClosed extends Schema.TaggedError<ApplicationControlClosed>()("ApplicationControlClosed", {}) {
  override get message() { return "Application closed without a response" }
}
/**
 * Magnitude's data folder can't be used (too deep for a Unix socket, or one it can't prepare or lock), which
 * reinstalling can't fix. `reason` says so to people, naming the folder; `message` adds the system's error for logs.
 */
export class DataFolderUnusable extends Schema.TaggedError<DataFolderUnusable>()("DataFolderUnusable", { reason: Schema.String, message: Schema.String }) {}
export class ApplicationControlUnavailable extends Schema.TaggedError<ApplicationControlUnavailable>()("ApplicationControlUnavailable", { message: Schema.String }) {}
const failure = (error: unknown) => new ApplicationControlFailed({ message: String(error) })

const validateUnixControlPath = (path: string) => Effect.gen(function* () {
  const maximumBytes = process.platform === "darwin" ? 103 : 107
  if (!path.includes("\0") && Buffer.byteLength(path, "utf8") <= maximumBytes) return
  const reason = `The application control path ${path} is invalid or exceeds ${maximumBytes} UTF-8 bytes. Use a shorter application state directory.`
  return yield* new DataFolderUnusable({ reason, message: reason })
})

/** Call only while holding the native lifetime lock, in a private current-user directory.
 * The lock must outlive this server. Unlinking a stale socket never changes the lock inode.
 */
export interface ApplicationUpdateControlResult {
  readonly state: ApplicationUpdateState
  readonly restarting?: boolean
}

export interface ApplicationControlOptions {
  readonly snapshot: Effect.Effect<ApplicationSnapshot>
  readonly dispatch: (intent: ApplicationIntent) => Effect.Effect<void>
  readonly login: (action: LoginStartupAction) => Effect.Effect<LoginStartupState, LoginStartupFailed>
  readonly update: (action: ApplicationUpdateAction, targetVersion?: Option.Option<string>) => Effect.Effect<{ readonly state: ApplicationUpdateState; readonly afterReply: Effect.Effect<void>; readonly restarting?: boolean }, ApplicationUpdateControlFailed>
}

/** The server profile admits every local account to its control socket, as loopback HTTP already does. */
export const serveApplicationControl = (path: string, options: ApplicationControlOptions) => Effect.gen(function* () {
  if (process.platform === "win32") return yield* new ApplicationControlFailed({ message: "Windows application control requires the named-pipe ACL adapter" })
  yield* validateUnixControlPath(path)
  yield* Effect.tryPromise({ try: async () => {
    const existing = await lstat(path).catch(error => { if (error.code === "ENOENT") return null; throw error })
    if (existing !== null) {
      if (!existing.isSocket() || existing.uid !== process.getuid!()) throw new Error("Unsafe application control endpoint")
      await unlink(path)
    }
  }, catch: failure })
  const listening = yield* Deferred.make<void, ApplicationControlFailed>()
  const connections = Stream.asyncScoped<Socket, ApplicationControlFailed>(emit => Effect.acquireRelease(
    Effect.async<{ server: ReturnType<typeof createServer>; sockets: Set<Socket> }, ApplicationControlFailed>(resume => {
      const sockets = new Set<Socket>()
      const server = createServer(socket => {
        // Slow or malicious local clients cannot create an unbounded queue of open handles.
        if (sockets.size >= 16) { socket.destroy(); return }
        sockets.add(socket)
        socket.on("error", () => {})
        socket.once("close", () => sockets.delete(socket))
        socket.setTimeout(20000, () => socket.destroy())
        void emit.single(socket)
      })
      server.on("error", error => { resume(Effect.fail(failure(error))); void emit.fail(failure(error)) })
      server.listen(path, () => resume(Effect.succeed({ server, sockets })))
      return Effect.sync(() => { for (const socket of sockets) socket.destroy(); server.close() })
    }),
    ({ server, sockets }) => Effect.promise(async () => {
      for (const socket of sockets) socket.destroy()
      await new Promise<void>(resolve => server.close(() => resolve()))
      await unlink(path).catch(error => { if (error.code !== "ENOENT") throw error })
    }),
  ).pipe(Effect.tap(() => Effect.tryPromise({ try: () => chmod(path, 0o600), catch: failure })), Effect.tap(() => Deferred.succeed(listening, undefined))))
  const worker = yield* serveApplicationRequests(connections.pipe(Stream.tapError(error => Deferred.fail(listening, error))), options)
  yield* Deferred.await(listening)
  return worker
})

/** Shared framing, dispatch, and per-request cleanup for both native transport adapters. */
export const serveApplicationRequests = <E, R>(connections: Stream.Stream<Duplex, E, R>, options: ApplicationControlOptions) =>
  connections.pipe(Stream.mapEffect(socket => Effect.scoped(Effect.gen(function* () {
    yield* Effect.addFinalizer(() => Effect.sync(() => socket.destroy()))
    const request = yield* receiveJsonLines(socket, Schema.Union(ApplicationRequest, ApplicationLoginRequest, ApplicationUpdateRequest)).pipe(Stream.take(1), Stream.runHead)
    if (Option.isNone(request)) return
    if ("update" in request.value) {
      const result = yield* options.update(request.value.update, request.value.targetVersion).pipe(Effect.either)
      yield* sendJsonLine(
        socket,
        ApplicationUpdateReply,
        result._tag === "Left"
          ? result.left
          : {
              _tag: "Update",
              state: result.right.state,
              ...(result.right.restarting !== undefined ? { restarting: result.right.restarting } : {}),
            },
      )
      if (result._tag === "Right") yield* result.right.afterReply
      return
    }
    if ("login" in request.value) {
      const reply = yield* options.login(request.value.login).pipe(Effect.map(state => ({ _tag: "LoginStartup" as const, state })), Effect.catchAll(Effect.succeed))
      yield* sendJsonLine(socket, ApplicationLoginReply, reply)
      return
    }
    // Reply before Quit tears down the server and before ShowWindow does any UI work.
    yield* sendJsonLine(socket, ApplicationSnapshot, yield* options.snapshot)
    yield* options.dispatch(request.value.intent)
  })).pipe(Effect.timeout("20 seconds"), Effect.catchAll(() => Effect.void)), { concurrency: 16 }), Stream.runDrain, Effect.forkScoped)

const exchange = <Q, QI, A, AI>(path: string, requestSchema: Schema.Schema<Q, QI>, request: Q, replySchema: Schema.Schema<A, AI>, timeout = 20000) => Effect.scoped(Effect.gen(function* () {
  if (process.platform !== "win32") yield* validateUnixControlPath(path)
  const socket = yield* Effect.acquireRelease(
    Effect.async<Socket, ApplicationControlFailed | ApplicationControlUnavailable>(resume => {
      const client = new Socket()
      client.on("error", error => resume(Effect.fail("code" in error && (error.code === "ENOENT" || error.code === "ECONNREFUSED")
        ? new ApplicationControlUnavailable({ message: "Magnitude desktop is not running" })
        : failure(error))))
      client.once("connect", () => resume(Effect.succeed(client)))
      client.connect(path)
      return Effect.sync(() => client.destroy())
    }),
    client => Effect.sync(() => client.destroy()),
  )
  // An owner that exits during the exchange resets the connection instead of ending it: like a
  // clean close, it went away without replying. Malformed replies remain failures.
  let reset = false
  socket.on("error", error => { if ("code" in error && (error.code === "ECONNRESET" || error.code === "EPIPE")) reset = true })
  const departed = <E>(error: E) => reset ? new ApplicationControlClosed() : error
  // Start reading before sending so immediate replies are retained by the stream.
  const response = yield* receiveJsonLines(socket, replySchema).pipe(Stream.take(1), Stream.runHead, Effect.mapError(departed), Effect.forkScoped)
  yield* sendJsonLine(socket, requestSchema, request).pipe(Effect.mapError(departed))
  const value = yield* response.await.pipe(Effect.flatten)
  return yield* Option.match(value, { onNone: () => Effect.fail(new ApplicationControlClosed()), onSome: Effect.succeed })
})).pipe(Effect.catchTag("JsonLineChannelFailed", error => Effect.fail(new ApplicationControlFailed({ message: error.message }))), Effect.timeoutFail({ duration: timeout, onTimeout: () => new ApplicationControlFailed({ message: "Application control request timed out" }) }))

export const requestApplication = (path: string, intent: ApplicationIntent) => exchange(path, ApplicationRequest, { version: 1 as const, intent }, ApplicationSnapshot)
export const requestLoginStartup = (path: string, login: LoginStartupAction) => exchange(path, ApplicationLoginRequest, { version: 1 as const, login }, ApplicationLoginReply).pipe(
  Effect.flatMap(reply => reply._tag === "LoginStartupFailed" ? Effect.fail(reply) : Effect.succeed(reply.state)),
)
export const requestApplicationUpdate = (
  path: string,
  update: ApplicationUpdateAction,
  targetVersion: Option.Option<string> = Option.none(),
): Effect.Effect<ApplicationUpdateControlResult, ApplicationControlFailed | ApplicationControlUnavailable | ApplicationControlClosed | DataFolderUnusable | ApplicationUpdateControlFailed> =>
  exchange(path, ApplicationUpdateRequest, { version: 1 as const, update, targetVersion }, ApplicationUpdateReply, 20000).pipe(
    Effect.flatMap(reply => reply._tag === "ApplicationUpdateControlFailed"
      ? Effect.fail(reply)
      : Effect.succeed({
          state: reply.state,
          ...(reply.restarting !== undefined ? { restarting: reply.restarting } : {}),
        })),
  )

import { BunSqliteDriverLayer } from "@magnitudedev/storage/sqlite/bun"
import { AgentInferenceLive, Sessions, SessionsLive } from "@magnitudedev/agent"
import { AgentInferenceObserverLive, AgentSessionListObserverLive, AgentSettingsLive, AgentSkillsLive } from "./agent-host"
import { skillCatalogLayer } from "./skills/service"
import { ModelDefaultsStoreLive } from "./model-defaults"
import {
  BunHttpServer,
  BunFileSystem,
  BunPath,
  BunCommandExecutor,
} from "@effect/platform-bun"
import { Error as PlatformError, FetchHttpClient, FileSystem, HttpServerResponse, Socket as PlatformSocket } from "@effect/platform"
import { createPrivateKey, X509Certificate } from "node:crypto"
import { connect, createServer } from "node:net"
import { join } from "node:path"
import * as HttpLayerRouter from "@effect/platform/HttpLayerRouter"
import * as HttpServer from "@effect/platform/HttpServer"
import * as HttpServerRequest from "@effect/platform/HttpServerRequest"
import { RpcSerialization, RpcServer } from "@effect/rpc"
import {
  Console,
  Context,
  Cause,
  Data,
  Deferred,
  Duration,
  Effect,
  Either,
  Exit,
  Layer,
  Option,
  Queue,
  Runtime,
  Schema,
  Scope,
  Stream,
} from "effect"
import {
  SessionStoreLive,
  StorageLive,
  GlobalStorage,
  makeGlobalStorage,
  VersionLive,
  MagnitudeConfigSchema,
  readStructuredFile,
  resolveNetworkAccess,
  generateApiKey,
  makeConfigStorage,
  admitsRequestHost,
  authorizesRemoteInference,
  LOOPBACK_BIND,
  LOOPBACK_ONLY,
  ALL_INTERFACES_BIND,
  DEFAULT_SERVICE_PORT,
  formatPortAccessDeniedMessage,
  resolveServicePort,
  type NetworkAccess,
  type NetworkAccessConfig,
  type NetworkTls,
} from "@magnitudedev/storage"
import type { JsonLineChannelFailed } from "@magnitudedev/utils/json-line-channel"
import {
  MagnitudeHealthResponseSchema,
  AcnRpcGroup,
  RemoteAcnRpcGroup,
  type AcnStoppingReason,
} from "@magnitudedev/acn-protocol"
import { IcnHardware, IcnInstances, IcnProcess, ReleaseIcnInstallationError } from "@magnitudedev/icn"
import { AcnBoundaryLive } from "./boundary/acn"
import { defaultDataDir } from "./data-dir"
import { ServingUsage, ServingUsageLive } from "./serving-usage"
import { InferenceActivity, InferenceActivityLive, finishWithBody, type InferenceActivityApi } from "./inference-activity"
import { makeUsageFetch, makeUsageWebSocket } from "./serving-usage-observer"
import { prepareDebugTelemetry, stripDebugTelemetry, makeInferenceDebug, readInferenceLogTail, type InferenceDebug } from "./inference-debug"
import type { InferenceFetch } from "./inference-gateway"
import { makeAcnIcn } from "./icn"
import { LocalModelSourcesLive } from "./local-model-sources"
import { LocalModelsLive } from "./local-models"
import { ModelCatalogLive } from "./model-catalog"
import { RecommendationsLive } from "./recommendations"
import { ModelCommandsLive } from "./model-commands"
import { LocalProviderOfferingsLive } from "./local-provider-offerings"
import type { AcnOwnerControl } from "./owned-control"
import { LocalInferenceHardwareLive } from "./local-inference-hardware"
import { CustomModelsLive } from "./custom-models"
import { CustomModelReconcilerLive } from "./custom-model-reconciler"
import { HuggingFaceAccountLive, HuggingFaceOAuthConfigLive } from "./hugging-face-account"
import { CustomModelCommandsLive } from "./custom-model-commands"
import { ModelLocationsLive } from "./model-locations"
import { FileMentionSearcherLive } from "./file-mention-searcher"
import { FileSystemManagerLive } from "./file-system-manager"
import { ACN_VERSION } from "./version"
import { TracingLayer } from "./tracing"
import {
  ACN_INSTANCE_ID,
  makeHealthResponse,
} from "./identity"
import { AcnHost, ServerSettingsLive, type AcnHostApi } from "./server-settings"
import { containerNetworkConfig, readContainerInstallation, type ContainerInstallation } from "./container"
import { AcnHarnessConnectionsLive } from "./harness-connections"
import { AcnOwner } from "./application-owner"
import { isServicePath, resolveWebAppSource, serveWebApp } from "./web-app"
import { fileSessionStore, installRemoteAccessRoutes, isLocalCaller, isSameOrigin, makeRemoteAccess, memorySessionStore, REMOTE_SESSIONS_FILE, type RemoteAccessApi } from "./remote-access"
import { AcnChangesLive } from "./changes"
import { AcnSubscriptions, AcnSubscriptionsLive } from "./acn-subscriptions"
import { makeAcnSubscriptionProtocol } from "./acn-subscription-protocol"
import {
  AcnServiceLifecycle,
  makeAcnServiceLifecycle,
  type AcnServiceLifecycleApi,
} from "./service-lifecycle"
import {
  type InferenceProxyTarget,
  makeAnthropicGateway,
  makeCodexGateway,
  makeHermesGateway,
  codexWebSocketTarget,
  proxyLocalAnthropicInferenceRequest,
  proxyOpenAiInferenceRequest,
} from "./inference-gateway"

export interface AcnServerOptions {
  readonly debug?: boolean
  readonly dataDir?: string
  readonly port?: number
  readonly drainTimeout?: Duration.DurationInput
}

export const ACN_PUBLIC_PORT = DEFAULT_SERVICE_PORT
export const ACN_INFERENCE_DRAIN_TIMEOUT = Duration.seconds(30)

class InferenceProxyFailed extends Data.TaggedError("InferenceProxyFailed")<{
  readonly cause: unknown
}> {}

/** ACN stopped for a reason it has already logged; its supervisor restarts it. */
export class AcnRestartRequired extends Data.TaggedError("AcnRestartRequired")<{
  readonly reason: "fatal" | "icn-exited" | "startup-failed"
  readonly message: string
}> {}

/** The HTTP server could not bind its configured address or port, classified via OS socket errors. */
export class AcnServerBindError extends Data.TaggedError("AcnServerBindError")<{
  readonly hostname: string
  readonly port: number
  readonly code: Option.Option<string>
  readonly message: string
  readonly cause: unknown
}> {}

export class AcnNetworkTlsError extends Data.TaggedError("AcnNetworkTlsError")<{
  readonly message: string
}> {}

const CORS_ALLOWED_HEADERS =
  "Accept, Authorization, Content-Type, Content-Length, x-magnitude-debug, Magnitude-Include-Progress, anthropic-version, anthropic-beta, x-api-key, x-magnitude-acn-id, traceparent, tracestate, baggage, b3, x-b3-traceid, x-b3-spanid, x-b3-parentspanid, x-b3-sampled, x-b3-flags"
const LOCAL_HTTP_ORIGIN =
  /^https?:\/\/(?:localhost|127\.0\.0\.1|\[::1\])(?::\d+)?$/

const closeScope = (scope: Scope.CloseableScope) =>
  Scope.close(scope, Exit.void).pipe(
    Effect.disconnect,
    Effect.timeoutOption(Duration.seconds(5)),
    Effect.asVoid,
  )

const isCooperativeStopReason = (reason: AcnStoppingReason): boolean =>
  reason !== "icn-exited" && reason !== "fatal" && reason !== "startup-failed"

const boundedShutdownStep = (
  effect: Effect.Effect<unknown, unknown>,
  timeout: Duration.DurationInput = Duration.seconds(5),
) => effect.pipe(
  Effect.disconnect,
  Effect.timeoutOption(timeout),
  Effect.asVoid,
)

export const acnStartupFailureDetail = (cause: Cause.Cause<unknown>): string => {
  const failure = Cause.failureOption(cause)
  // A platform failure (such as reading the exit code of an engine killed by a signal) names its command line, so
  // it stays in the log.
  if (Option.isSome(failure) && failure.value instanceof Error && !PlatformError.isPlatformError(failure.value)) {
    const message = failure.value.message.split(/\r?\n/, 1)[0]?.trim()
    if (message) return message.slice(0, 500)
  }
  return "Magnitude service could not start. See diagnostics for details."
}

/** A failed engine download says everything in its message; its stack frames would only bury it. */
const logStartupFailure = (cause: Cause.Cause<unknown>) => Option.match(Cause.failureOption(cause), {
  onSome: failure => failure instanceof ReleaseIcnInstallationError && failure.stage === "acquire"
    ? Effect.logError(`ACN application startup failed: ${failure.message}`)
    : Effect.logError("ACN application startup failed", cause),
  onNone: () => Effect.logError("ACN application startup failed", cause),
})

const DESKTOP_APP_ORIGIN = "magnitude://app"

function isAllowedCorsOrigin(origin: string): boolean {
  return LOCAL_HTTP_ORIGIN.test(origin) || origin === DESKTOP_APP_ORIGIN
}

function corsHeadersFor(
  request: HttpServerRequest.HttpServerRequest
): Record<string, string> | null {
  const origin = request.headers.origin
  if (!origin || !isAllowedCorsOrigin(origin)) return null

  return {
    "access-control-allow-origin": origin,
    "access-control-allow-methods": "GET, POST, PUT, DELETE, OPTIONS",
    "access-control-allow-headers": CORS_ALLOWED_HEADERS,
    "access-control-expose-headers": "request-id, x-request-id",
    "access-control-max-age": "86400",
    vary: "Origin",
  }
}

function withCors(
  response: HttpServerResponse.HttpServerResponse,
  request: HttpServerRequest.HttpServerRequest
) {
  const headers = corsHeadersFor(request)
  return headers ? HttpServerResponse.setHeaders(response, headers) : response
}

const disallowedCorsResponse = HttpServerResponse.empty({ status: 403 })
const encodeHealthResponse = Schema.encode(MagnitudeHealthResponseSchema)

// OPTIONS preflight handler — catches all OPTIONS requests.
const OptionsRouteHandler = (request: HttpServerRequest.HttpServerRequest) => {
  const headers = corsHeadersFor(request)
  if (!headers) return Effect.succeed(disallowedCorsResponse)
  return Effect.succeed(
    HttpServerResponse.setHeaders(
      HttpServerResponse.empty({ status: 204 }),
      headers
    )
  )
}

const AcnProcessHandlersLive = Layer.scopedDiscard(
  Effect.gen(function* () {
    const lifecycle = yield* AcnServiceLifecycle
    const runtime = yield* Effect.runtime<never>()

    const uncaughtExceptionHandler = (error: Error) => {
      Runtime.runPromise(
        runtime,
        Effect.gen(function* () {
          yield* Effect.logError("Uncaught exception in ACN process").pipe(
            Effect.annotateLogs({ error: error.stack ?? String(error) })
          )
          yield* lifecycle.beginStopping({
            reason: "fatal",
            detail: "Magnitude service encountered an unexpected error. See diagnostics for details.",
          })
        })
      ).catch(() => undefined)
    }

    const unhandledRejectionHandler = (reason: unknown) => {
      Runtime.runPromise(
        runtime,
        Effect.gen(function* () {
          const message =
            reason instanceof Error
              ? reason.stack ?? String(reason)
              : String(reason)
          yield* Effect.logError(
            "Unhandled promise rejection in ACN process"
          ).pipe(Effect.annotateLogs({ reason: message }))
          yield* lifecycle.beginStopping({
            reason: "fatal",
            detail: "Magnitude service encountered an unexpected error. See diagnostics for details.",
          })
        })
      ).catch(() => undefined)
    }

    const requestSignalShutdown = (signal: NodeJS.Signals) => {
      Runtime.runPromise(
        runtime,
        lifecycle.beginStopping({ reason: "signal", detail: signal })
      ).catch(() => undefined)
    }
    const sigintHandler = () => requestSignalShutdown("SIGINT")
    const sigtermHandler = () => requestSignalShutdown("SIGTERM")
    const processEvents = process as unknown as NodeJS.EventEmitter

    processEvents.on("uncaughtException", uncaughtExceptionHandler)
    processEvents.on("unhandledRejection", unhandledRejectionHandler)
    processEvents.on("SIGINT", sigintHandler)
    processEvents.on("SIGTERM", sigtermHandler)

    yield* Effect.addFinalizer(() =>
      Effect.sync(() => {
        processEvents.removeListener("uncaughtException", uncaughtExceptionHandler)
        processEvents.removeListener("unhandledRejection", unhandledRejectionHandler)
        processEvents.removeListener("SIGINT", sigintHandler)
        processEvents.removeListener("SIGTERM", sigtermHandler)
      })
    )
  })
)

/** A handler's defect fails only its own request; it never ends the server and every other client's requests and subscriptions. */
export const acnRpcServerOptions = { disableFatalDefects: true } as const

const AcnServicesLayer = (dataDir: string) => {
  const storageLayer = StorageLive.pipe(Layer.provide(VersionLive(ACN_VERSION)))
  const withSubscriptions = Layer.provideMerge(
    AcnSubscriptionsLive,
    Layer.provideMerge(FileSystemManagerLive, storageLayer),
  )
  const withChanges = Layer.provideMerge(AcnChangesLive, withSubscriptions)
  const withHuggingFace = Layer.provideMerge(
    HuggingFaceAccountLive.pipe(Layer.provide(HuggingFaceOAuthConfigLive)),
    withChanges,
  )
  const localServices = addLocalInferenceServices(withHuggingFace, dataDir)
  const withUsage = Layer.provideMerge(Layer.merge(ServingUsageLive, InferenceActivityLive), localServices)
  const withSkills = Layer.provideMerge(skillCatalogLayer(dataDir), withUsage)
  const withInference = Layer.provideMerge(
    Layer.mergeAll(AgentInferenceLive, AgentInferenceObserverLive, AgentSessionListObserverLive, AgentSkillsLive, AgentSettingsLive(dataDir)),
    withSkills,
  )
  const withSessions = Layer.provideMerge(
    SessionsLive.pipe(Layer.provide(SessionStoreLive.pipe(Layer.provide(BunSqliteDriverLayer)))),
    withInference,
  )
  const withModelCatalog = Layer.provideMerge(Layer.merge(ModelCatalogLive, RecommendationsLive), withSessions)
  const withCustomModelReconciliation = Layer.provideMerge(CustomModelReconcilerLive, withModelCatalog)
  const withCustomModelCommands = Layer.provideMerge(CustomModelCommandsLive, withCustomModelReconciliation)
  const withModelCommands = Layer.provideMerge(ModelCommandsLive, withCustomModelCommands)
  return Layer.provideMerge(FileMentionSearcherLive, withModelCommands)
}

const addLocalInferenceServices = <A, E, R>(
  base: Layer.Layer<A, E, R>,
  dataDir: string
) => {
  const withIcn = Layer.provideMerge(makeAcnIcn(dataDir), base)
  const withHardware = Layer.provideMerge(
    LocalInferenceHardwareLive,
    withIcn
  )
  const withCustomModels = Layer.provideMerge(
    Layer.mergeAll(CustomModelsLive, ModelLocationsLive),
    withHardware,
  )
  const withCatalogAdapter = Layer.provideMerge(LocalModelSourcesLive, withCustomModels)
  const withLocalModels = Layer.provideMerge(LocalModelsLive, withCatalogAdapter)
  return Layer.provideMerge(LocalProviderOfferingsLive, withLocalModels)
}

/**
 * The listener binds once, so network access is read from config.json here at startup; a change
 * applies at the next service start. Anything unreadable means loopback only.
 */
/** Services that answer for the machine running this ACN: its settings and its harness configuration. */
const withServerOwnedServices = <A, E, R>(base: Layer.Layer<A, E, R>, host: AcnHostApi, owner: AcnOwnerControl) =>
  Layer.mergeAll(ServerSettingsLive, ModelDefaultsStoreLive, AcnHarnessConnectionsLive, Layer.succeed(AcnOwner, owner)).pipe(
    Layer.provideMerge(base),
    Layer.provide(Layer.succeed(AcnHost, host)),
  )

/**
 * A container needs a key without a `network` block of its own, since it turns network access on at
 * runtime. Its key is saved in a block that leaves network access off, so the directory, which may be a
 * native installation's, never turns network access on outside the container.
 */
const keyOnlyNetwork = (): NetworkAccessConfig => ({ enabled: false, requireApiKey: true, allowedHosts: [] })

/**
 * Network access turned on in config.json by hand has no key, and without one every remote request is
 * refused. The service makes the key then, as Settings does, and says where it is without printing it,
 * except in a container, whose network access is always on and whose output is where people look.
 */
const ensureNetworkKey = (dataDir: string, network: NetworkAccess, container: Option.Option<ContainerInstallation>) => {
  if (!network.enabled || (!network.requireApiKey && !network.remoteApp) || Option.isSome(network.apiKey)) return Effect.succeed(network)
  const storage = makeGlobalStorage({ root: dataDir })
  const apiKey = generateApiKey()
  return makeConfigStorage().pipe(
    Effect.provideService(GlobalStorage, storage), Effect.provide(BunPath.layer),
    Effect.flatMap(config => config.update(current => ({ ...current,
      network: Option.some({ ...Option.getOrElse(current.network, keyOnlyNetwork), apiKey }) }))),
    Effect.as({ ...network, apiKey: Option.some(apiKey) }),
    // A container's output is its log, which only those who can already run commands in it read.
    Effect.tap(() => Option.isSome(container)
      ? Console.error([`Network access is on, with this key: ${apiKey}`,
        "Send it as a bearer token from other containers and devices, or sign in with it in the browser app.",
        `It is saved as network.apiKey in ${storage.paths.configFile}; read it again with \`docker exec <container> cat ${storage.paths.configFile}\`,`,
        "or set your own with the MAGNITUDE_NETWORK_KEY environment variable."].join("\n"))
      : Effect.logWarning(`Network access was on without a key, so Magnitude made one and saved it as network.apiKey in ${storage.paths.configFile}. `
      + "Other computers need it: find it in Settings → Network access in the app on this computer, or as network.apiKey in that file.")),
    Effect.catchAll(error => Effect.logWarning("Network access is on without a key, and a key could not be saved, so other computers can't connect. "
      + "Turn network access on in Settings → Network access, or add a network.apiKey to config.json.").pipe(
      Effect.annotateLogs({ cause: String(error) }), Effect.as(network))),
  )
}

export const readNetworkAccess = (dataDir: string, container: Option.Option<ContainerInstallation> = Option.none()) =>
  readStructuredFile(makeGlobalStorage({ root: dataDir }).paths.configFile, MagnitudeConfigSchema.pick("network")).pipe(
    Effect.flatMap((result) => result._tag === "Invalid"
      ? Effect.logWarning(`Invalid network settings in ${result.error.path}; listening on ${LOOPBACK_BIND} only until you fix config.json and restart.`).pipe(
          Effect.annotateLogs({ cause: result.error.reason }),
          Effect.as(LOOPBACK_ONLY),
        )
      : Effect.succeed(resolveNetworkAccess(containerNetworkConfig(container, result._tag === "Missing" ? Option.none() : result.value.network)))),
    Effect.tapError((error) => Effect.logWarning("Could not read network access from config.json; listening on loopback only").pipe(
      Effect.annotateLogs({ cause: error.message }),
    )),
    Effect.orElseSucceed(() => LOOPBACK_ONLY),
    Effect.flatMap((network) => ensureNetworkKey(dataDir, network, container)),
    Effect.tap((network) => Option.isSome(network.warning) ? Effect.logWarning(network.warning.value) : Effect.void),
    Effect.tap((network) => Effect.logInfo("Network access resolved").pipe(
      Effect.annotateLogs({ bind: network.bind, requireApiKey: network.requireApiKey, remoteApp: network.remoteApp }),
    )),
  )

const makeAcnBaseInfrastructure = (
  options: AcnServerOptions,
  lifecycle: AcnServiceLifecycleApi,
) => {
  const dataDir = options.dataDir ?? defaultDataDir()
  return Layer.mergeAll(
    Layer.succeed(AcnServiceLifecycle, lifecycle),
    Layer.succeed(
      GlobalStorage,
      GlobalStorage.of(makeGlobalStorage({ root: dataDir }))
    ),
    BunFileSystem.layer,
    BunCommandExecutor.layer.pipe(Layer.provide(BunFileSystem.layer)),
    BunPath.layer,
    FetchHttpClient.layer,
    HttpLayerRouter.layer,
    RpcSerialization.layerNdjson,
    TracingLayer
  )
}

export const proxyInferenceWebRequest = async (
  source: Request,
  icn: InferenceProxyTarget,
  fetchTarget: InferenceFetch = fetch,
  signal: AbortSignal = source.signal,
): Promise<Response> => {
  return proxyOpenAiInferenceRequest(source, icn, fetchTarget, signal)
}

const makeCodexWebSocketProxy = (
  request: HttpServerRequest.HttpServerRequest,
  source: Request,
  icn: InferenceProxyTarget,
  usage: ServingUsage | undefined,
) => Effect.scoped(Effect.gen(function* () {
  const incoming = yield* request.upgrade
  type ClientEvent =
    | { readonly _tag: "Message"; readonly message: string | Uint8Array }
    | { readonly _tag: "Closed" }
  const messages = yield* Queue.unbounded<ClientEvent>()
  yield* incoming.runRaw((message) => Queue.offer(messages, { _tag: "Message", message })).pipe(
    Effect.onExit(() => Queue.offer(messages, { _tag: "Closed" })),
    Effect.forkScoped,
  )
  const incomingWriter = yield* incoming.writer
  const BunWebSocket = WebSocket as unknown as new (
    url: string | URL,
    options: { readonly headers: Readonly<Record<string, string>> },
  ) => WebSocket
  let active: {
    readonly key: string
    readonly observer: ReturnType<typeof makeUsageWebSocket> | undefined
    readonly scope: Scope.CloseableScope
    readonly writer: (
      chunk: Uint8Array | string | PlatformSocket.CloseEvent,
    ) => Effect.Effect<void, PlatformSocket.SocketError>
  } | undefined
  while (true) {
    const event = yield* Queue.take(messages)
    if (event._tag === "Closed") break
    const target = codexWebSocketTarget(event.message, source.headers, icn)
    if (target._tag === "Invalid") {
      yield* incomingWriter(new PlatformSocket.CloseEvent(1008, target.message))
      break
    }
    const key = `${target.route}:${target.url.href}`
    if (active?.key !== key) {
      if (active !== undefined) yield* Scope.close(active.scope, Exit.void)
      const outgoingScope = yield* Scope.make()
      yield* Effect.addFinalizer(() => Scope.close(outgoingScope, Exit.void))
      const outgoing = yield* PlatformSocket.fromWebSocket(Effect.acquireRelease(
        Effect.sync(() => new BunWebSocket(target.url, {
          headers: Object.fromEntries(target.headers.entries()),
        })),
        (socket) => Effect.sync(() => socket.close(1000)),
      )).pipe(Scope.extend(outgoingScope))
      const writer = yield* outgoing.writer
      const observer = target.route === "local" && usage ? makeUsageWebSocket(usage) : undefined
      if (observer) yield* Scope.addFinalizer(outgoingScope, observer.close())
      yield* outgoing.runRaw((message) => (observer?.received(message) ?? Effect.void).pipe(
        Effect.zipRight(incomingWriter(message)),
      )).pipe(
        Effect.onExit((exit) => Exit.isInterrupted(exit)
          ? Effect.void
          : incomingWriter(new PlatformSocket.CloseEvent(
            1011,
            "Upstream WebSocket closed",
          )).pipe(Effect.ignore)),
        Effect.forkIn(outgoingScope),
      )
      active = { key, scope: outgoingScope, writer, observer }
    }
    yield* (active.observer?.sent(target.firstMessage) ?? Effect.void)
    const sent = yield* active.writer(target.firstMessage).pipe(Effect.either)
    if (sent._tag === "Left") {
      yield* incomingWriter(new PlatformSocket.CloseEvent(
        1011,
        "Unable to write to upstream WebSocket",
      )).pipe(Effect.ignore)
      break
    }
  }
  return HttpServerResponse.empty()
})).pipe(
  Effect.catchAllCause((cause) => Effect.logDebug(
    "Codex WebSocket proxy closed",
    Cause.pretty(cause),
  ).pipe(Effect.as(HttpServerResponse.empty()))),
)

const inferenceServiceUnavailableResponse = (
  protocol: "openai" | "anthropic" | "codex" | "hermes" | "claude-code",
  state: "Starting" | "Stopping",
) => {
  const requestId = `req_acn_${state.toLowerCase()}_${Date.now()}`
  const message = state === "Starting"
    ? "Local inference service is starting"
    : "Local inference service is restarting"
  const body = protocol === "anthropic" || protocol === "claude-code"
    ? {
        type: "error",
        error: {
          type: "overloaded_error",
          message,
        },
        request_id: requestId,
      }
    : {
        error: {
          message,
          type: "server_error",
          param: null,
          code: "service_unavailable",
        },
      }
  return HttpServerResponse.json(body, {
    status: 503,
    headers: { "request-id": requestId, "retry-after": "1" },
  }).pipe(Effect.orDie)
}

// Do not treat a reverse proxy's loopback socket as proof of local operation.
// Forwarded requests may use inference normally, but their prompt diagnostics
// are not available to the local capture or exposed back through that proxy.
const isDirectDebugCaller = (request: HttpServerRequest.HttpServerRequest, network: NetworkAccess) =>
  isLocalCaller(request, network) && ["forwarded", "x-forwarded-for", "x-forwarded-host", "x-forwarded-proto", "x-real-ip"].every(
    name => request.headers[name] === undefined,
  )

const makeInferenceProxy = (
  protocol: "openai" | "anthropic" | "codex" | "hermes" | "claude-code",
  network: NetworkAccess,
  lifecycle: AcnServiceLifecycleApi,
  debug: InferenceDebug,
) => (request: HttpServerRequest.HttpServerRequest) => Effect.gen(function* () {
  // The wildcard proxy route is also the most specific OPTIONS route. Handle
  // browser preflight locally instead of forwarding it to an ICN operation.
  if (request.method === "OPTIONS") return yield* OptionsRouteHandler(request)
  const source = request.source
  if (!(source instanceof Request)) {
    return HttpServerResponse.text("Unsupported request transport", { status: 500 })
  }
  if (!isLocalCaller(request, network) && !authorizesRemoteInference({
    authorization: request.headers.authorization,
    "x-api-key": request.headers["x-api-key"],
  }, network)) {
    return HttpServerResponse.unsafeJson({ error: {
      message: "A Magnitude API key is required from other devices. Copy it from Settings → Network access and send it as a Bearer token.",
      type: "authentication_error",
    } }, { status: 401, headers: { "www-authenticate": "Bearer realm=\"magnitude\"" } })
  }
  const current = yield* lifecycle.runtimeState
  if (current._tag !== "Ready") {
    return yield* inferenceServiceUnavailableResponse(protocol, current._tag)
  }
  const { icn, fetchTarget = fetch, usage, activity } = current.inference
  if (protocol === "codex" && source.headers.get("upgrade")?.toLowerCase() === "websocket") {
    const upgradeOrigin = source.headers.get("origin")
    if (upgradeOrigin !== null && !isAllowedCorsOrigin(upgradeOrigin)) {
      return HttpServerResponse.empty({ status: 403 })
    }
    const proxy = makeCodexWebSocketProxy(request, source, icn, usage)
    if (activity === undefined) return yield* proxy
    return yield* Effect.scoped(Effect.gen(function* () {
      const admitted = yield* activity.tryHold
      if (!admitted) return yield* inferenceServiceUnavailableResponse(protocol, "Stopping")
      return yield* proxy
    }))
  }
  // A request counts as activity from admission until its response body ends.
  let finish: () => void = () => {}
  if (activity !== undefined) {
    const admitted = yield* activity.tryBegin
    if (Option.isNone(admitted)) return yield* inferenceServiceUnavailableResponse(protocol, "Stopping")
    finish = admitted.value
  }
  const observed = isDirectDebugCaller(request, network) ? debug.begin(source) : undefined
  const route: Effect.Effect<Either.Either<Response, unknown>> = protocol === "claude-code"
    ? makeAnthropicGateway(icn, fetchTarget).route(source).pipe(Effect.either)
    : protocol === "codex"
      ? makeCodexGateway(icn, fetchTarget).route(source).pipe(Effect.either)
      : protocol === "hermes"
        ? makeHermesGateway(icn, fetchTarget).route(source).pipe(Effect.either)
        : Effect.tryPromise({
          try: (signal) => protocol === "openai"
            ? (async () => {
                  const telemetry = observed ? await prepareDebugTelemetry(source) : null
                  const result = await proxyInferenceWebRequest(telemetry?.request ?? source, icn, fetchTarget, signal)
                  return telemetry ? stripDebugTelemetry(observed!.observe(result), telemetry) : result
                })()
            : proxyLocalAnthropicInferenceRequest(source, icn, fetchTarget, signal),
          catch: (cause) => new InferenceProxyFailed({ cause }),
        }).pipe(Effect.either)
  const response = yield* route.pipe(Effect.onInterrupt(() => Effect.sync(() => {
    observed?.finish("cancelled")
    finish()
  })))
  if (response._tag === "Right") {
    return HttpServerResponse.fromWeb(finishWithBody(protocol === "openai" ? response.right : observed?.observe(response.right) ?? response.right, finish))
  }
  observed?.finish("error")
  finish()
  yield* Effect.logError("Inference gateway failed", response.left)
  const requestId = `req_acn_gateway_${Date.now()}`
  const body = protocol === "anthropic" || protocol === "claude-code"
    ? {
        type: "error",
        error: {
          type: "api_error",
          message: "Local inference gateway unavailable",
        },
        request_id: requestId,
      }
    : {
        error: {
          message: "Local inference gateway unavailable",
          type: "server_error",
          param: null,
          code: "gateway_unavailable",
        },
      }
  return yield* HttpServerResponse.json(body, {
    status: 502,
    headers: { "request-id": requestId },
  }).pipe(Effect.orDie)
})

const ROOT_BODY = [
  "Magnitude local service.",
  "",
  "OpenAI-compatible API:     /inference/v1",
  "Anthropic-compatible API:  /inference/anthropic",
  "Available models:          /inference/v1/models",
  "",
  "Documentation: https://docs.magnitude.dev/integrations/other-agents",
  "",
].join("\n")

const REMOTE_WEB_APP_FORBIDDEN_BODY = [
  "Magnitude inference service.",
  "",
  "OpenAI-compatible API:     /inference/v1",
  "Anthropic-compatible API:  /inference/anthropic",
  "",
  "The Magnitude web interface is disabled for remote devices.",
  "Enable Remote web interface in Settings → Network (or set network.remoteApp: true in config.json), or use an SSH tunnel.",
  "Documentation: https://docs.magnitude.dev/api/network-access",
  "",
].join("\n")

const invalidHostMessage = (network: NetworkAccess, container: boolean) => network.enabled
  ? `Invalid Host header. Magnitude accepts local names, IP addresses, host.docker.internal, *.ts.net, and names listed under network.allowedHosts in config.json${container ? ", and any name from a request that sends the network access key" : ""}.`
  : "Invalid Host header. Network access is off; turn it on in Magnitude Settings to reach this service from other devices."

/**
 * Registers the complete ACN HTTP route table once before serving.
 * RPC and inference handlers read the atomically published runtime state from `lifecycle`, so
 * callers see structured HTTP 503 with `Retry-After: 1` during `Starting` and `Stopping` and
 * atomic readiness on `becomeReady` without mutating the router after bind.
 */
export const installAcnRoutes = (
  router: HttpLayerRouter.HttpRouter,
  lifecycle: AcnServiceLifecycleApi,
  remote: RemoteAccessApi,
  container = false,
  dataDir = defaultDataDir(),
) => Effect.gen(function* () {
  const network = remote.network
  const debug = makeInferenceDebug()
  yield* router.addGlobalMiddleware((responseEffect) => Effect.gen(function* () {
    const request = yield* HttpServerRequest.HttpServerRequest
    if (!admitsRequestHost({ host: request.headers.host, authorization: request.headers.authorization,
      "x-api-key": request.headers["x-api-key"] }, network, container)) {
      return HttpServerResponse.text(invalidHostMessage(network, container), { status: 421 })
    }
    return withCors(yield* responseEffect, request)
  }))
  yield* router.add("OPTIONS", "/*", OptionsRouteHandler)
  // The browser app is served even while the service starts, so it can show that state.
  // Unless remoteApp is enabled (opt-in on native, always on in containers), remote callers cannot load the app.
  const fs = yield* FileSystem.FileSystem
  const webApp = yield* resolveWebAppSource
  const webAppRoute = Effect.gen(function* () {
    const request = yield* HttpServerRequest.HttpServerRequest
    if (!isLocalCaller(request, network) && !remote.allowRemoteApp) {
      const pathname = new URL(request.url, "http://localhost").pathname
      if (isServicePath(pathname)) return HttpServerResponse.text("Not found", { status: 404 })
      return HttpServerResponse.text(REMOTE_WEB_APP_FORBIDDEN_BODY, { status: 403 })
    }
    return yield* serveWebApp(webApp, fs)
  })
  yield* router.add("GET", "/", webAppRoute)
  yield* router.add("GET", "/*", webAppRoute)
  yield* router.add("GET", "/inference", Effect.succeed(HttpServerResponse.text(ROOT_BODY)))
  yield* installRemoteAccessRoutes(router, remote)
  // Debug prompt contents belong only to the local operator, never a remote
  // authenticated inference client. Browser origins must belong to this app.
  const permitsDebug = (request: HttpServerRequest.HttpServerRequest) =>
    isDirectDebugCaller(request, network) && request.headers["x-magnitude-debug"] === "1" &&
    (request.headers.origin === undefined || request.headers.origin === DESKTOP_APP_ORIGIN || isSameOrigin(request))
  const serviceActive = lifecycle.runtimeState.pipe(Effect.flatMap(current =>
    current._tag === "Ready" ? current.inference.activity?.count ?? Effect.succeed(null) : Effect.succeed(null),
  ))
  const debugResponse = (payload: unknown) => HttpServerResponse.unsafeJson(payload, {
    headers: { "cache-control": "no-store" },
  })
  yield* router.add("GET", "/api/inference-debug", Effect.gen(function* () {
    const request = yield* HttpServerRequest.HttpServerRequest
    if (!permitsDebug(request)) return HttpServerResponse.empty({ status: 403 })
    const snapshot = debug.snapshot()
    const log = yield* Effect.promise(() => readInferenceLogTail(join(dataDir, "logs", "inference.log")))
    return debugResponse({ ...snapshot, serviceActive: yield* serviceActive, engineLog: log })
  }))
  yield* router.add("GET", "/api/inference-debug/body", Effect.gen(function* () {
    const request = yield* HttpServerRequest.HttpServerRequest
    if (!permitsDebug(request)) return HttpServerResponse.empty({ status: 403 })
    const id = new URL(request.url, "http://localhost").searchParams.get("id")
    return debugResponse({ body: id === null ? null : debug.body(id) })
  }))
  for (const [action, run] of [["start", debug.start], ["stop", debug.stop], ["clear", debug.clear]] as const) {
    yield* router.add("POST", `/api/inference-debug/${action}`, Effect.gen(function* () {
      const request = yield* HttpServerRequest.HttpServerRequest
      if (!permitsDebug(request)) return HttpServerResponse.empty({ status: 403 })
      run()
      return debugResponse({ ...debug.snapshot(), serviceActive: yield* serviceActive })
    }))
  }
  yield* router.add("GET", "/health", Effect.gen(function* () {
    const request = yield* HttpServerRequest.HttpServerRequest
    const state = yield* lifecycle.state
    const status = state._tag === "Ready" ? 200 : 503
    // Anonymous remote callers learn readiness only; the instance identity fences RPC clients.
    if ((yield* remote.access(request)) === "Anonymous") {
      return HttpServerResponse.unsafeJson({ service: "magnitude-acn", version: ACN_VERSION, state: { _tag: state._tag } }, { status })
    }
    const body = yield* encodeHealthResponse(makeHealthResponse(ACN_VERSION, state))
    return yield* HttpServerResponse.json(body, { status })
  }).pipe(Effect.orDie))
  yield* router.add("POST", "/rpc", Effect.gen(function* () {
    const request = yield* HttpServerRequest.HttpServerRequest
    const access = yield* remote.access(request)
    if (access === "Local") {
      return request.headers["x-magnitude-acn-id"] === ACN_INSTANCE_ID
        ? yield* lifecycle.dispatchRpc("Local")
        : HttpServerResponse.empty({ status: 409 })
    }
    if (!remote.allowRemoteApp) {
      return HttpServerResponse.text(
        "Magnitude application control is disabled for remote devices. Enable Remote web interface in Settings → Network, or use an SSH tunnel.",
        { status: 403 },
      )
    }
    if (access === "Anonymous") {
      return HttpServerResponse.text("Sign in to Magnitude with the Network access key to control it from another device.", { status: 401 })
    }
    if (!isSameOrigin(request)) {
      return HttpServerResponse.text("Magnitude application control accepts requests only from its own pages.", { status: 403 })
    }
    return request.headers["x-magnitude-acn-id"] === ACN_INSTANCE_ID
      ? yield* lifecycle.dispatchRpc("Remote")
      : HttpServerResponse.empty({ status: 409 })
  }))
  yield* router.prefixed("/inference/v1/proxies/codex").add(
    "*", "/*", makeInferenceProxy("codex", network, lifecycle, debug),
  )
  yield* router.prefixed("/inference/v1/proxies/hermes").add(
    "*", "/*", makeInferenceProxy("hermes", network, lifecycle, debug),
  )
  yield* router.prefixed("/inference/v1").add(
    "*", "/*", makeInferenceProxy("openai", network, lifecycle, debug),
  )
  yield* router.prefixed("/inference/anthropic/proxies/claude-code").add(
    "*", "/*", makeInferenceProxy("claude-code", network, lifecycle, debug),
  )
  yield* router.prefixed("/inference/anthropic").add(
    "*", "/*", makeInferenceProxy("anthropic", network, lifecycle, debug),
  )
})

/** All interfaces, IPv6 as well as IPv4, unless the host can't listen on IPv6 (a kernel booted without it). */
const allInterfacesListenAddress = Effect.try(() => Bun.serve({ hostname: "::", port: 0, fetch: () => new Response() }).stop(true)).pipe(
  Effect.as("::"),
  Effect.orElseSucceed(() => ALL_INTERFACES_BIND),
)

const socketErrorCode = (error: unknown): Option.Option<string> =>
  typeof error === "object" && error !== null && "code" in error && typeof error.code === "string"
    ? Option.some(error.code)
    : Option.none()

/** Probes a host/port via `node:net` to get the real OS listen error code (`Bun.serve` collapses all failures to `EADDRINUSE`). */
const probeSocketBindError = (hostname: string, port: number): Effect.Effect<Option.Option<string>> =>
  Effect.scoped(Effect.gen(function* () {
    const server = yield* Effect.acquireRelease(
      Effect.sync(() => createServer(socket => socket.destroy())),
      server => Effect.async<void>(resume => {
        if (!server.listening) {
          resume(Effect.void)
          return
        }
        server.close(() => resume(Effect.void))
      }),
    )
    return yield* Effect.async<Option.Option<string>>(resume => {
      const failed = (error: unknown) => resume(Effect.succeed(socketErrorCode(error)))
      server.once("error", failed)
      server.once("listening", () => resume(Effect.succeed(Option.none())))
      try {
        server.listen({ host: hostname, port, exclusive: true })
      } catch (error) {
        failed(error)
      }
    })
  }))

const probePortAccepts = (hostname: string, port: number): Effect.Effect<boolean> =>
  Effect.async<boolean>(resume => {
    const targetHost = hostname === ALL_INTERFACES_BIND || hostname === "::" ? LOOPBACK_BIND : hostname
    const socket = connect({ host: targetHost, port })
    const settle = (accepted: boolean) => { socket.destroy(); resume(Effect.succeed(accepted)) }
    socket.setTimeout(1000, () => settle(false))
    socket.once("connect", () => settle(true))
    socket.once("error", () => settle(false))
    return Effect.sync(() => socket.destroy())
  })

/** When dual-stack `::` failed to bind, probe IPv4 explicitly to catch IPv4-only excludedportrange or conflicts. */
const probeDualStackFallback = (hostname: string, port: number): Effect.Effect<Option.Option<string>> =>
  hostname === "::" && port > 0
    ? probeSocketBindError(ALL_INTERFACES_BIND, port).pipe(
        Effect.flatMap(v4All => Option.isSome(v4All)
          ? Effect.succeed(v4All)
          : probeSocketBindError(LOOPBACK_BIND, port)),
      )
    : Effect.succeed(Option.none())

/**
 * Classifies why `Bun.serve` could not bind `hostname:port`. Probing port 0 first separates an
 * address missing from local interfaces (`EADDRNOTAVAIL`) from port conflicts even when another
 * listener holds `port` on loopback (including Windows `SO_EXCLUSIVEADDRUSE`).
 */
const diagnoseBindError = (hostname: string, port: number): Effect.Effect<Option.Option<string>> =>
  probeSocketBindError(hostname, 0).pipe(
    Effect.flatMap(addressProbe => Option.contains(addressProbe, "EADDRNOTAVAIL")
      ? Effect.succeed(addressProbe)
      : port === 0
        ? Effect.succeed(addressProbe)
        : probeSocketBindError(hostname, port).pipe(
            Effect.flatMap(portProbe => Option.isSome(portProbe)
              ? Effect.succeed(portProbe)
              : probeDualStackFallback(hostname, port).pipe(
                  Effect.map(fallback => Option.orElse(fallback, () => addressProbe)),
                )),
          )),
  )

export const formatBindError = (
  hostname: string,
  port: number,
  code: Option.Option<string>,
  cause: unknown,
  options?: { readonly platform?: NodeJS.Platform; readonly accepts?: boolean },
): string => {
  const endpoint = `${hostname.includes(":") ? `[${hostname}]` : hostname}:${port}`
  const platform = options?.platform ?? process.platform
  if (Option.contains(code, "EADDRNOTAVAIL")) {
    return `Cannot bind to ${endpoint}: address is not available on any local network interface.`
  }
  if (Option.contains(code, "EADDRINUSE")) {
    return `Cannot bind to ${endpoint}: port ${port} is already in use. Stop the program using it, or set MAGNITUDE_PORT or network.port in config.json.`
  }
  if (Option.contains(code, "EACCES")) {
    if (platform === "win32" && options?.accepts === true) {
      return `Cannot bind to ${endpoint}: port ${port} is already in use (another process holds it exclusively). Stop it, or set MAGNITUDE_PORT or network.port in config.json.`
    }
    return formatPortAccessDeniedMessage(endpoint, port, platform)
  }
  const detail = Option.getOrElse(code, () => cause instanceof Error ? cause.message : String(cause))
  return `Cannot bind to ${endpoint}: ${detail}`
}

export interface NetworkTlsPem {
  readonly cert: string
  readonly key: string
}

const readPem = <A>(field: keyof NetworkTls, path: string, parse: (pem: string) => A) =>
  Effect.tryPromise({
    try: () => Bun.file(path).text().then(pem => ({ pem, parsed: parse(pem) })),
    catch: error => new AcnNetworkTlsError({
      message: `Cannot use network.tls ${field} "${path}": ${error instanceof Error ? error.message : String(error)}`,
    }),
  })

export const readNetworkTls = (tls: NetworkTls): Effect.Effect<NetworkTlsPem, AcnNetworkTlsError> =>
  Effect.gen(function* () {
    const certificate = yield* readPem("certificate", tls.certificate, pem => new X509Certificate(pem))
    const key = yield* readPem("key", tls.key, pem => createPrivateKey(pem))
    if (!certificate.parsed.checkPrivateKey(key.parsed)) {
      return yield* new AcnNetworkTlsError({
        message: `Cannot use network.tls: key "${tls.key}" does not belong to certificate "${tls.certificate}"`,
      })
    }
    return { cert: certificate.pem, key: key.pem }
  })

export const bindHttpServer = (hostname: string, port: number, scope: Scope.Scope, tls: Option.Option<NetworkTlsPem> = Option.none()) =>
  Layer.buildWithScope(
    BunHttpServer.layer({
      port,
      hostname,
      idleTimeout: 0,
      ...Option.match(tls, {
        onNone: () => ({}),
        onSome: pem => ({ tls: pem }),
      }),
    }),
    scope,
  ).pipe(
    Effect.catchAllCause(cause => {
      if (Cause.isInterruptedOnly(cause)) return Effect.failCause(cause)
      const defect = Cause.squash(cause)
      return diagnoseBindError(hostname, port).pipe(
        Effect.flatMap(code =>
          (Option.contains(code, "EACCES") && process.platform === "win32" && port > 0
            ? probePortAccepts(hostname, port)
            : Effect.succeed(false)
          ).pipe(
            Effect.flatMap(accepts => Effect.fail(new AcnServerBindError({
              hostname,
              port,
              code,
              message: formatBindError(hostname, port, code, defect, { accepts }),
              cause: defect,
            }))),
          )),
      )
    }),
  )

const unavailableBindWarning = (bind: string) =>
  `Configured network.bind "${bind}" is not available on this computer. Listening on ${LOOPBACK_BIND} only until you choose an available address and restart.`

const unusableTlsWarning = (error: AcnNetworkTlsError) =>
  `${error.message}. Listening on ${LOOPBACK_BIND} only until you fix network.tls and restart.`

export const loopbackFallback = (network: NetworkAccess, warning: string): NetworkAccess => ({
  ...network,
  enabled: false,
  remoteApp: false,
  bind: LOOPBACK_BIND,
  tls: Option.none(),
  warning: Option.some(warning),
})

export const launchAcnServer = (options: AcnServerOptions, owner: AcnOwnerControl) =>
  Effect.scoped(Effect.gen(function* () {
    const dataDir = options.dataDir ?? defaultDataDir()
    yield* owner.awaitStart

    const lifecycle = yield* makeAcnServiceLifecycle()
    const healthReportingFinished = yield* Deferred.make<void, JsonLineChannelFailed>()
    // Owner communication outlives application acquisition and its failed scopes.
    // Register this first so application teardown can await its terminal write.
    yield* lifecycle.changes.pipe(
      Stream.takeUntil(state => state._tag === "Stopping"),
      Stream.runForEach(state => owner.reportHealth(makeHealthResponse(ACN_VERSION, state))),
      Effect.tapError(error => Effect.logError("ACN could not report its health to its owner").pipe(
        Effect.annotateLogs({ cause: error.message }),
        Effect.zipRight(lifecycle.beginStopping({ reason: "fatal" })),
      )),
      Effect.intoDeferred(healthReportingFinished),
      Effect.forkScoped,
    )
    // Separate scopes enforce teardown order by construction: HTTP listeners always close
    // before backend services (which own `IcnProcess`), so an in-flight or newly arriving
    // inference request can never hit a shutting-down engine and emit HTTP 502.
    const httpScope = yield* Scope.make()
    const servicesScope = yield* Scope.make()
    const baseScope = yield* Scope.make()
    const closeHttpScope = yield* Effect.cached(closeScope(httpScope))
    const closeServerScopes = yield* Effect.cached(lifecycle.state.pipe(
      Effect.flatMap(state => state._tag === "Stopping"
        ? healthReportingFinished.pipe(Effect.timeoutOption("2 seconds"), Effect.catchAll(Effect.logError), Effect.asVoid)
        : Effect.void),
      Effect.ensuring(
        closeHttpScope.pipe(
          Effect.ensuring(closeScope(servicesScope)),
          Effect.ensuring(closeScope(baseScope)),
        ),
      ),
    ))
    yield* Effect.addFinalizer(() => closeServerScopes)
    const container = yield* readContainerInstallation().pipe(Effect.provide(BunFileSystem.layer))
    const inContainer = Option.isSome(container)
    const network = yield* readNetworkAccess(dataDir, container).pipe(Effect.provide(BunFileSystem.layer))
    const requestedPort = options.port ?? resolveServicePort({ dataDirectory: dataDir })
    // Loopback always listens; all-interfaces subsumes it, any other address is added beside it.
    const primaryBind = network.bind === ALL_INTERFACES_BIND ? yield* allInterfacesListenAddress : LOOPBACK_BIND
    const baseInfrastructure = yield* Layer.buildWithScope(
      makeAcnBaseInfrastructure(options, lifecycle),
      baseScope,
    )
    const reportBindFailure = (error: AcnServerBindError) =>
      lifecycle.beginStopping({
        reason: "startup-failed",
        detail: error.message,
        permanent: Option.contains(error.code, "EACCES")
          || Option.contains(error.code, "EADDRINUSE")
          || Option.contains(error.code, "EADDRNOTAVAIL"),
      }).pipe(
        Effect.zipRight(Effect.logError(error.message)),
        Effect.zipRight(closeServerScopes),
        Effect.zipRight(Effect.fail(error)),
      )
    const primaryHttp = yield* bindHttpServer(primaryBind, requestedPort, httpScope).pipe(
      Effect.catchTag("AcnServerBindError", reportBindFailure),
    )
    const router = Context.get(baseInfrastructure, HttpLayerRouter.HttpRouter)
    const server = Context.get(primaryHttp, HttpServer.HttpServer)
    const boundPort = server.address._tag === "TcpAddress" ? server.address.port : requestedPort
    let activeNetwork: NetworkAccess = network
    let additionalHttp = Option.none<Context.Context<HttpServer.HttpServer>>()
    if (network.enabled && network.bind !== ALL_INTERFACES_BIND && network.bind !== primaryBind) {
      const fallBackToLoopback = (warning: string) => {
        activeNetwork = loopbackFallback(network, warning)
        return Effect.logWarning(warning).pipe(
          Effect.annotateLogs({ configuredBind: network.bind, fallbackBind: LOOPBACK_BIND, port: boundPort }),
          Effect.as(Option.none<Context.Context<HttpServer.HttpServer>>()),
        )
      }
      additionalHttp = yield* Effect.transposeMapOption(network.tls, readNetworkTls).pipe(
        Effect.flatMap(tls => bindHttpServer(network.bind, boundPort, httpScope, tls)),
        Effect.map(Option.some),
        Effect.catchTags({
          AcnNetworkTlsError: error => fallBackToLoopback(unusableTlsWarning(error)),
          AcnServerBindError: error => Option.contains(error.code, "EADDRNOTAVAIL")
            ? fallBackToLoopback(unavailableBindWarning(network.bind))
            : reportBindFailure(error),
        }),
      )
    }
    const allowRemoteApp = activeNetwork.remoteApp
    const sessions = allowRemoteApp
      ? yield* fileSessionStore(join(dataDir, REMOTE_SESSIONS_FILE), activeNetwork).pipe(
          Effect.provideService(FileSystem.FileSystem, Context.get(baseInfrastructure, FileSystem.FileSystem)),
        )
      : memorySessionStore
    const remote = yield* makeRemoteAccess(activeNetwork, sessions)
    yield* installAcnRoutes(router, lifecycle, remote, inContainer, dataDir).pipe(
      Effect.provideService(FileSystem.FileSystem, Context.get(baseInfrastructure, FileSystem.FileSystem)),
    )
    yield* server.serve(router.asHttpEffect()).pipe(
      Effect.provide(Context.merge(baseInfrastructure, primaryHttp)),
      Scope.extend(httpScope),
    )
    if (Option.isSome(additionalHttp)) {
      const additionalServer = Context.get(additionalHttp.value, HttpServer.HttpServer)
      yield* additionalServer.serve(router.asHttpEffect()).pipe(
        Effect.provide(Context.merge(baseInfrastructure, additionalHttp.value)),
        Scope.extend(httpScope),
      )
    }
    yield* owner.awaitShutdown.pipe(
      Effect.zipRight(lifecycle.beginStopping({ reason: "administrative" })),
      Effect.catchAll(error => Effect.logError("ACN lost its owner's shutdown channel").pipe(
        Effect.annotateLogs({ cause: error.message }),
        Effect.zipRight(lifecycle.beginStopping({ reason: "fatal" })),
      )),
      Effect.forkIn(baseScope),
    )

    yield* Layer.buildWithScope(AcnProcessHandlersLive, baseScope).pipe(
      Effect.provide(baseInfrastructure),
    )

    yield* lifecycle.reportStarting("Resolving", Option.none())
    const application = Effect.gen(function* () {
      const builtServices = yield* Layer.buildWithScope(
        withServerOwnedServices(
          AcnServicesLayer(dataDir),
          { dataDir, port: boundPort, activeNetwork, container },
          owner,
        ),
        servicesScope,
      ).pipe(Effect.provide(baseInfrastructure))
      const serviceContext = Context.merge(baseInfrastructure, builtServices)
      const handlers = yield* Layer.buildWithScope(AcnBoundaryLive, servicesScope).pipe(
        Effect.provide(serviceContext),
      )
      const applicationContext = Context.merge(serviceContext, handlers)
      const localRpcRouter = yield* HttpLayerRouter.make
      const localRawProtocol = yield* RpcServer.makeProtocolHttpRouter({ path: "/rpc" }).pipe(
        Effect.provideService(HttpLayerRouter.HttpRouter, localRpcRouter),
        Effect.provide(baseInfrastructure),
      )
      const localProtocol = yield* makeAcnSubscriptionProtocol(localRawProtocol).pipe(
        Effect.provide(applicationContext),
      )
      yield* RpcServer.make(AcnRpcGroup, acnRpcServerOptions).pipe(
        Effect.provideService(RpcServer.Protocol, localProtocol),
        Effect.provide(applicationContext),
        Effect.forkIn(servicesScope),
      )
      // Remote browser sessions get a separate RpcServer built strictly from RemoteAcnRpcGroup.
      const remoteRpc = allowRemoteApp
        ? yield* Effect.gen(function* () {
            const remoteRpcRouter = yield* HttpLayerRouter.make
            const remoteRawProtocol = yield* RpcServer.makeProtocolHttpRouter({ path: "/rpc" }).pipe(
              Effect.provideService(HttpLayerRouter.HttpRouter, remoteRpcRouter),
              Effect.provide(baseInfrastructure),
            )
            const remoteProtocol = yield* makeAcnSubscriptionProtocol(remoteRawProtocol).pipe(
              Effect.provide(applicationContext),
            )
            yield* RpcServer.make(RemoteAcnRpcGroup, acnRpcServerOptions).pipe(
              Effect.provideService(RpcServer.Protocol, remoteProtocol),
              Effect.provide(applicationContext),
              Effect.forkIn(servicesScope),
            )
            return Option.some(remoteRpcRouter.asHttpEffect().pipe(Effect.orDie))
          })
        : Option.none()
      const icn = Context.get(applicationContext, IcnProcess)
      const usage = Context.get(applicationContext, ServingUsage)
      const activity = Context.get(applicationContext, InferenceActivity)
      const hardware = yield* Context.get(applicationContext, IcnHardware).get.pipe(
        Effect.map(({ state }) => Option.some(state)),
        Effect.catchAll(() => Effect.succeed(Option.none())),
      )
      const instances = yield* Context.get(applicationContext, IcnInstances).get
      yield* lifecycle.becomeReady(
        {
          rpc: {
            local: localRpcRouter.asHttpEffect().pipe(Effect.orDie),
            remote: remoteRpc,
          },
          inference: {
            icn,
            fetchTarget: makeUsageFetch(icn.origin, usage),
            usage,
            activity,
          },
        },
        Option.map(hardware, snapshot => ({ hardware: snapshot, instances })),
      )
      return {
        subscriptions: Context.get(applicationContext, AcnSubscriptions),
        sessions: Context.get(applicationContext, Sessions),
        activity,
        icn,
      }
    })

    // An engine download or a wait to retry it keeps reporting progress; only silence means startup is stuck.
    const startupSilence = lifecycle.changes.pipe(
      Stream.timeoutFail(
        () => new Cause.TimeoutException("ACN startup reported no progress for 5 minutes"),
        Duration.minutes(5),
      ),
      Stream.runDrain,
    )
    const startup = Effect.raceFirst(application, startupSilence.pipe(Effect.zipRight(Effect.never))).pipe(
      Effect.tapErrorCause((cause) => lifecycle.beginStopping({
        reason: "startup-failed",
        detail: acnStartupFailureDetail(cause),
        permanent: Option.exists(Cause.failureOption(cause), failure => failure instanceof ReleaseIcnInstallationError && failure.permanent),
      }).pipe(Effect.zipRight(logStartupFailure(cause)))),
    )
    const started = yield* Effect.raceFirst(
      startup.pipe(Effect.disconnect, Effect.map(Option.some)),
      lifecycle.awaitStopping.pipe(Effect.map(() => Option.none())),
    )
    const request = yield* lifecycle.awaitStopping
    if (Option.isNone(started)) {
      yield* closeServerScopes
    } else {
      const { subscriptions, sessions, activity, icn } = started.value
      yield* (request.reason === "administrative" ? Effect.logDebug : Effect.logInfo)("ACN shutdown requested").pipe(Effect.annotateLogs({
        reason: request.reason,
        detail: Option.getOrNull(request.safeDetail),
      }))
      yield* boundedShutdownStep(subscriptions.terminate)
      // Stop in-app agent turns before draining external inference requests: an in-app turn holds
      // `InferenceActivity` inside `servicesScope` and would otherwise self-deadlock `activity.drain`
      // for the full timeout instead of cancelling its ICN call cleanly.
      yield* boundedShutdownStep(sessions.closeAll)
      if (isCooperativeStopReason(request.reason)) {
        const activeBeforeDrain = yield* activity.count
        if (activeBeforeDrain > 0) {
          yield* Effect.logInfo("Draining active inference requests before shutdown").pipe(Effect.annotateLogs({
            active: activeBeforeDrain,
            reason: request.reason,
          }))
        }
        const drained = yield* activity.drain(options.drainTimeout ?? ACN_INFERENCE_DRAIN_TIMEOUT)
        if (!drained.drained) {
          yield* Effect.logWarning("Inference drain timed out before shutdown").pipe(Effect.annotateLogs({
            remaining: drained.remaining,
            reason: request.reason,
          }))
        } else if (activeBeforeDrain > 0) {
          yield* Effect.logInfo("Active inference requests drained before shutdown").pipe(Effect.annotateLogs({
            reason: request.reason,
          }))
        }
      }
      // Close HTTP listeners first so no request can reach a shutting-down engine, then stop
      // ICN so its event stream closes cleanly before tearing down the remaining services.
      yield* closeHttpScope
      yield* boundedShutdownStep(icn.shutdown, Duration.seconds(18))
      yield* closeServerScopes
    }
    if (request.reason === "fatal"
      || request.reason === "icn-exited"
      || request.reason === "startup-failed") {
      return yield* new AcnRestartRequired({
        reason: request.reason,
        message: Option.getOrElse(request.safeDetail, () => `ACN stopped because ${request.reason}`),
      })
    }
  }))

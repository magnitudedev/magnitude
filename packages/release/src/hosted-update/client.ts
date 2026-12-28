import { isGithubReleaseAssetUrl } from "./github-artifact"
import { FetchHttpClient, HttpClient, HttpClientRequest } from "@effect/platform"
import { Clock, Effect, Option, Schema, Stream } from "effect"
import type { KeyObject } from "node:crypto"
import { newUpdateNonce, updateQuery, type UpdateSigningFailed } from "./request-auth"
import { UpdateRequest, UpdateRequestFields, type UpdateCheckReason, type UpdateHardware, type UpdateOutcome } from "./request"
import { acceptsUpdateRelease, verifyUpdateRelease, UpdateRelease, releaseTargetOf } from "./release"
import { releaseChannelOf } from "../client-update/release-channels"
import { classifyNetworkError, NetworkErrorCategory } from "../network-error"

export const UpdateClientMetadata = UpdateRequestFields.pipe(Schema.omit("protocol", "product", "channel", "ts", "nonce", "reason", "pinned", "outcome", "outcome_version", "outcome_reason", "outcome_from",
  "backend", "gpu_name", "gpu_kind", "gpu_memory_gb", "gpu_count", "gpu_unused_reason", "cpu_model", "cpu_cores", "memory_gb"))
export type UpdateClientMetadata = typeof UpdateClientMetadata.Type
export interface UpdateCheck {
  readonly reason: UpdateCheckReason
  readonly pinned?: boolean
  readonly outcome: Option.Option<UpdateOutcome>
  readonly hardware: Option.Option<UpdateHardware>
}
export class HostedUpdateCheckFailed extends Schema.TaggedError<HostedUpdateCheckFailed>()("HostedUpdateCheckFailed", {
  reason: Schema.Literal("request", "network", "response", "publisher"),
  status: Schema.optional(Schema.Number),
  category: Schema.optional(NetworkErrorCategory),
  detail: Schema.optional(Schema.String),
}) {}

const networkFailure = (error: unknown) => {
  const { category, detail } = classifyNetworkError(error)
  return new HostedUpdateCheckFailed({ reason: "network", category, detail })
}
const proxyAuthenticationRequired = () => networkFailure("proxy authentication required (HTTP 407)")
const timedOut = () => new HostedUpdateCheckFailed({ reason: "network", category: "network", detail: "request timed out" })

export interface HostedUpdateConnection {
  readonly origin: string
  readonly metadata: UpdateClientMetadata
  readonly sign: (url: URL) => Effect.Effect<string, UpdateSigningFailed>
  readonly userAgent: string
}

const signedRequest = (options: HostedUpdateConnection, path: string, check: Option.Option<UpdateCheck>, extra: Readonly<Record<string, string>> = {}) => Effect.gen(function* () {
  const channel = releaseChannelOf(options.metadata.version)
  const outcome = Option.flatMap(check, check => check.outcome)
  const hardware = Option.flatMap(check, check => check.hardware)
  const fields = yield* Schema.decodeUnknown(Schema.typeSchema(UpdateRequest))({
    ...options.metadata, protocol: "1", product: "desktop", channel: channel === "unknown" ? "stable" : channel,
    ts: Math.floor((yield* Clock.currentTimeMillis) / 1000), nonce: yield* newUpdateNonce,
    reason: Option.map(check, check => check.reason),
    pinned: Option.flatMap(check, check => check.pinned ? Option.some("1" as const) : Option.none()),
    outcome: Option.map(outcome, outcome => outcome.outcome),
    outcome_version: Option.map(outcome, outcome => outcome.version),
    outcome_reason: Option.flatMap(outcome, outcome => outcome.reason),
    outcome_from: Option.flatMap(outcome, outcome => outcome.from),
    backend: Option.flatMap(hardware, hardware => hardware.backend),
    gpu_name: Option.flatMap(hardware, hardware => hardware.gpu_name),
    gpu_kind: Option.flatMap(hardware, hardware => hardware.gpu_kind),
    gpu_memory_gb: Option.flatMap(hardware, hardware => hardware.gpu_memory_gb),
    gpu_count: Option.flatMap(hardware, hardware => hardware.gpu_count),
    gpu_unused_reason: Option.flatMap(hardware, hardware => hardware.gpu_unused_reason),
    cpu_model: Option.flatMap(hardware, hardware => hardware.cpu_model),
    cpu_cores: Option.flatMap(hardware, hardware => hardware.cpu_cores),
    memory_gb: Option.flatMap(hardware, hardware => hardware.memory_gb),
  }).pipe(Effect.mapError(() => new HostedUpdateCheckFailed({ reason: "request" })))
  const encoded = yield* Schema.encode(UpdateRequest)(fields).pipe(Effect.mapError(() => new HostedUpdateCheckFailed({ reason: "request" })))
  const url = yield* Effect.try({ try: () => {
    const origin = new URL(options.origin)
    if (origin.origin !== options.origin || origin.protocol !== "https:") throw new Error("Invalid update origin")
    return new URL(`${path}?${updateQuery({ ...Object.fromEntries(Object.entries(encoded).filter((entry): entry is [string, string] => typeof entry[1] === "string")), ...extra })}`, origin)
  }, catch: () => new HostedUpdateCheckFailed({ reason: "request" }) })
  const authorization = yield* options.sign(url).pipe(Effect.mapError(() => new HostedUpdateCheckFailed({ reason: "request" })))
  const http = (yield* HttpClient.HttpClient).pipe(HttpClient.withTracerDisabledWhen(() => true))
  const response = yield* http.execute(HttpClientRequest.get(url.href, {
    headers: { authorization, "user-agent": options.userAgent, accept: "application/json" },
  })).pipe(
    Effect.tapError(error => {
      const classified = classifyNetworkError(error)
      return Effect.logWarning(`Hosted update request to ${url.host} failed: ${classified.detail}`).pipe(
        Effect.annotateLogs({ category: classified.category, host: url.host }),
      )
    }),
    Effect.mapError(networkFailure),
  )
  return { response, fields }
})

/** No retries or redirects. The scoped caller owns startup, hourly and explicit check admission. */
export const checkHostedUpdate = (options: HostedUpdateConnection & {
  readonly trustedPublishers: ReadonlyMap<string, KeyObject>
}, check: UpdateCheck) => Effect.gen(function* () {
  const { response, fields } = yield* signedRequest(options, "/api/update", Option.some(check))
  if (response.status === 204) return Option.none()
  if (response.status === 407) {
    yield* Effect.logWarning("Hosted update check failed: proxy authentication required (HTTP 407)")
    return yield* proxyAuthenticationRequired()
  }
  if (response.status === 401 || response.status === 403) {
    yield* Effect.logWarning(`Hosted update check was rejected (HTTP ${response.status}): check the system clock (must be within 5 minutes) and VPN/proxy`)
    return yield* new HostedUpdateCheckFailed({ reason: "response", status: response.status })
  }
  if (response.status !== 200) return yield* new HostedUpdateCheckFailed({ reason: "response", status: response.status })
  const bytes = yield* response.stream.pipe(Stream.mapError(networkFailure), Stream.runFoldEffect({ chunks: [] as Uint8Array[], size: 0 }, (state, chunk) => {
    const size = state.size + chunk.byteLength
    return size > 32 * 1024 ? new HostedUpdateCheckFailed({ reason: "response" })
      : Effect.succeed({ chunks: [...state.chunks, chunk], size })
  }))
  const json = yield* Effect.try({ try: () => new TextDecoder("utf-8", { fatal: true }).decode(Buffer.concat(bytes.chunks)), catch: () => new HostedUpdateCheckFailed({ reason: "response" }) })
  const offer = yield* Schema.decodeUnknown(Schema.parseJson(UpdateRelease))(json, { onExcessProperty: "error" }).pipe(Effect.mapError(() => new HostedUpdateCheckFailed({ reason: "response" })))
  const target = yield* releaseTargetOf(fields).pipe(Effect.mapError(() => new HostedUpdateCheckFailed({ reason: "request" })))
  const release = yield* verifyUpdateRelease(offer, target, options.trustedPublishers).pipe(Effect.mapError(() => new HostedUpdateCheckFailed({ reason: "publisher" })))
  if (!acceptsUpdateRelease(release, fields.version)) return yield* new HostedUpdateCheckFailed({ reason: "response" })
  return Option.some(release)
}).pipe(
  Effect.provideService(FetchHttpClient.RequestInit, { redirect: "manual" }),
  Effect.timeoutFail({ duration: "10 seconds", onTimeout: timedOut }),
)

/** Resolve once, then transfer bytes without forwarding installation credentials to storage. */
export const resolveHostedDownload = (options: HostedUpdateConnection & {
  readonly release: UpdateRelease
}) => Effect.gen(function* () {
  const { response, fields } = yield* signedRequest(options, "/api/download", Option.none(), { release: options.release.version })
  if (response.status === 407) {
    yield* Effect.logWarning("Hosted update download resolution failed: proxy authentication required (HTTP 407)")
    return yield* proxyAuthenticationRequired()
  }
  if (response.status !== 302) return yield* new HostedUpdateCheckFailed({ reason: "response", status: response.status })
  if (!acceptsUpdateRelease(options.release, fields.version)) return yield* new HostedUpdateCheckFailed({ reason: "response" })
  return yield* Effect.try({ try: () => {
    const location = response.headers.location
    if (!location || !isGithubReleaseAssetUrl(location)) throw new Error("Unexpected artifact redirect")
    return location
  }, catch: () => new HostedUpdateCheckFailed({ reason: "response" }) })
}).pipe(
  Effect.provideService(FetchHttpClient.RequestInit, { redirect: "manual" }),
  Effect.timeoutFail({ duration: "10 seconds", onTimeout: timedOut }),
)

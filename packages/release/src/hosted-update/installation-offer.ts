import { FetchHttpClient, HttpClient, HttpClientRequest } from "@effect/platform"
import { Effect, Schema } from "effect"
import type { KeyObject } from "node:crypto"
import { admittedChannels, isValidVersion, releaseChannelOf } from "../client-update/release-channels"
import { explainNetworkError } from "../network-error"
import { githubArtifactUrl, isGithubReleaseAssetUrl } from "./github-artifact"
import { verifyUpdateManifest, type PublishedUpdate } from "./manifest"
import { ReleaseTarget, UpdateRelease, verifyUpdateRelease } from "./release"
import { Version } from "./request"

export const InstallationChannel = Schema.Literal("stable", "beta", "alpha")
export const InstallationSelector = Schema.Union(
  Schema.TaggedStruct("Channel", { channel: InstallationChannel }),
  Schema.TaggedStruct("Version", { version: Version }),
)
export type InstallationSelector = typeof InstallationSelector.Type
export const InstallationOffer = Schema.Struct({
  release: UpdateRelease,
  download: Schema.String.pipe(Schema.maxLength(2048), Schema.filter(isGithubReleaseAssetUrl)),
})
export type InstallationOffer = typeof InstallationOffer.Type
export const AvailableVersionsResponse = Schema.Struct({
  versions: Schema.Array(Version),
})
export type AvailableVersionsResponse = typeof AvailableVersionsResponse.Type
export class InvalidInstallationOffer extends Schema.TaggedError<InvalidInstallationOffer>()("InvalidInstallationOffer", {}) {
  override get message() { return "Application release verification failed. Download the installer again." }
}
export class InstallationOfferFetchFailed extends Schema.TaggedError<InstallationOfferFetchFailed>()("InstallationOfferFetchFailed", {
  reason: Schema.Literal("not_found", "network", "response", "verification"),
  message: Schema.String,
}) {}

const normalizeSelector = (
  selector: typeof InstallationChannel.Type | InstallationSelector,
): InstallationSelector => typeof selector === "string" ? { _tag: "Channel", channel: selector } : selector

/** Installation has no prior version; platform and either channel or exact version are explicit caller choices. */
export const verifyInstallationOffer = (
  input: unknown,
  target: ReleaseTarget,
  selector: typeof InstallationChannel.Type | InstallationSelector,
  trustedPublishers: ReadonlyMap<string, KeyObject>,
) => Effect.gen(function* () {
  const offer = yield* Schema.decodeUnknown(InstallationOffer)(input, { onExcessProperty: "error" })
  const normalized = yield* Schema.decodeUnknown(InstallationSelector)(normalizeSelector(selector), { onExcessProperty: "error" })
  yield* verifyUpdateRelease(offer.release, target, trustedPublishers)
  if (normalized._tag === "Channel") {
    if (!admittedChannels(normalized.channel).has(releaseChannelOf(offer.release.version))) return yield* new InvalidInstallationOffer()
  } else {
    if (offer.release.version !== normalized.version) return yield* new InvalidInstallationOffer()
  }
  return offer
}).pipe(Effect.mapError(() => new InvalidInstallationOffer()))

/** Fetch and verify a signed installation offer for a channel or exact version from the hosted installer API. */
export const fetchInstallationOffer = (options: {
  readonly origin: string
  readonly target: ReleaseTarget
  readonly selector: InstallationSelector
  readonly trustedPublishers: ReadonlyMap<string, KeyObject>
  readonly userAgent?: string
}) => Effect.gen(function* () {
  const origin = yield* Effect.try({
    try: () => {
      const parsed = new URL(options.origin)
      if (parsed.origin !== options.origin || parsed.protocol !== "https:") throw new Error("Invalid origin")
      return parsed
    },
    catch: () => new InstallationOfferFetchFailed({ reason: "response", message: "Invalid release origin." }),
  })
  const query = new URLSearchParams({
    os: options.target.os,
    arch: options.target.arch,
    package: options.target.package,
    offer: "1",
  })
  if (options.selector._tag === "Version") {
    query.set("version", options.selector.version)
  } else if (options.selector.channel !== "stable") {
    query.set("channel", options.selector.channel)
  }
  const url = new URL(`/api/installer?${query.toString()}`, origin)
  const http = (yield* HttpClient.HttpClient).pipe(HttpClient.withTracerDisabledWhen(() => true))
  const response = yield* http.execute(HttpClientRequest.get(url.href, {
    headers: { accept: "application/json", ...(options.userAgent ? { "user-agent": options.userAgent } : {}) },
  })).pipe(Effect.mapError(error => new InstallationOfferFetchFailed({
    reason: "network",
    message: `${options.selector._tag === "Version"
      ? `Could not reach the release server to find Magnitude ${options.selector.version}`
      : "Could not reach the release server"} ${explainNetworkError(error, origin.href)}`,
  })))
  if (response.status === 404 || response.status === 410) {
    return yield* new InstallationOfferFetchFailed({
      reason: "not_found",
      message: options.selector._tag === "Version"
        ? `Magnitude ${options.selector.version} is not available for this platform.`
        : "No release is available for this platform.",
    })
  }
  if (response.status !== 200) {
    return yield* new InstallationOfferFetchFailed({
      reason: "response",
      message: "The release server returned an unexpected response.",
    })
  }
  const text = yield* response.text.pipe(Effect.mapError(() => new InstallationOfferFetchFailed({
    reason: "response",
    message: "Could not read the release offer.",
  })))
  if (Buffer.byteLength(text, "utf8") > 16384) {
    return yield* new InstallationOfferFetchFailed({ reason: "response", message: "The release offer is too large." })
  }
  const json = yield* Effect.try({
    try: () => JSON.parse(text) as unknown,
    catch: () => new InstallationOfferFetchFailed({ reason: "response", message: "The release offer is malformed." }),
  })
  return yield* verifyInstallationOffer(json, options.target, options.selector, options.trustedPublishers).pipe(
    Effect.mapError(error => new InstallationOfferFetchFailed({ reason: "verification", message: error.message })),
  )
}).pipe(
  Effect.provideService(FetchHttpClient.RequestInit, { redirect: "manual" }),
  Effect.timeoutFail({
    duration: "10 seconds",
    onTimeout: () => new InstallationOfferFetchFailed({ reason: "network", message: "Timed out checking for the requested version." }),
  }),
)

/** Fetch the list of published, non-withdrawn versions available for this target from the hosted installer API. */
export const fetchAvailableVersions = (options: {
  readonly origin: string
  readonly target: ReleaseTarget
  readonly channel?: typeof InstallationChannel.Type
  readonly userAgent?: string
}) => Effect.gen(function* () {
  const origin = yield* Effect.try({
    try: () => {
      const parsed = new URL(options.origin)
      if (parsed.origin !== options.origin || parsed.protocol !== "https:") throw new Error("Invalid origin")
      return parsed
    },
    catch: () => new InstallationOfferFetchFailed({ reason: "response", message: "Invalid release origin." }),
  })
  const query = new URLSearchParams({
    os: options.target.os,
    arch: options.target.arch,
    package: options.target.package,
  })
  if (options.channel && options.channel !== "stable") query.set("channel", options.channel)
  const url = new URL(`/api/installer/versions?${query.toString()}`, origin)
  const http = (yield* HttpClient.HttpClient).pipe(HttpClient.withTracerDisabledWhen(() => true))
  const response = yield* http.execute(HttpClientRequest.get(url.href, {
    headers: { accept: "application/json", ...(options.userAgent ? { "user-agent": options.userAgent } : {}) },
  })).pipe(Effect.mapError(error => new InstallationOfferFetchFailed({ reason: "network", message: `Could not load available versions ${explainNetworkError(error, origin.href)}` })))
  if (response.status !== 200) {
    return yield* new InstallationOfferFetchFailed({ reason: "response", message: "Could not load available versions." })
  }
  const text = yield* response.text.pipe(Effect.mapError(() => new InstallationOfferFetchFailed({ reason: "response", message: "Could not read available versions." })))
  if (Buffer.byteLength(text, "utf8") > 65536) {
    return yield* new InstallationOfferFetchFailed({ reason: "response", message: "Available versions response is too large." })
  }
  const decoded = yield* Schema.decodeUnknown(Schema.parseJson(AvailableVersionsResponse))(text, { onExcessProperty: "error" }).pipe(
    Effect.mapError(() => new InstallationOfferFetchFailed({ reason: "response", message: "Available versions response is malformed." })),
  )
  return decoded.versions.filter(isValidVersion)
}).pipe(
  Effect.provideService(FetchHttpClient.RequestInit, { redirect: "manual" }),
  Effect.timeoutFail({
    duration: "10 seconds",
    onTimeout: () => new InstallationOfferFetchFailed({ reason: "network", message: "Timed out loading available versions." }),
  }),
)

/** Reuse accepted publisher records without exposing their internal publication coordinates. */
export const installationOfferFromPublication = (published: PublishedUpdate, trustedPublishers: ReadonlyMap<string, KeyObject>) =>
  verifyUpdateManifest(published, trustedPublishers).pipe(Effect.map(manifest => InstallationOffer.make({
    release: published.release, download: githubArtifactUrl(manifest),
  })))

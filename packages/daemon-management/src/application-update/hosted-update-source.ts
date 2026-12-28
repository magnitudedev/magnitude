import { FetchHttpClient, FileSystem, HttpClient, Path } from "@effect/platform"
import {
  acquireRelease,
  currentHost,
  defaultArtifactDownloadPolicy,
  explainRequestFailure,
  installArtifact,
  isCompleteInferenceArtifact,
  NodeArchiveExtractor,
  releaseArtifactDestination,
  releaseBaseUrl,
  releaseManifestDirectory,
  selectArtifact,
  type HostId,
  type ReleaseArtifact,
} from "@magnitudedev/release"
import {
  checkHostedUpdate,
  resolveHostedDownload,
  downloadUpdateArtifact,
  fetchAvailableVersions,
  fetchInstallationOffer,
  isGithubReleaseAssetUrl,
  updateInstallerFilename,
  releaseTargetOf,
  type HostedUpdateCheckFailed,
  type HostedUpdateConnection,
  type InstallationOffer,
} from "@magnitudedev/release/hosted-update"
import { releaseChannelOf } from "@magnitudedev/release"
import { Effect, Layer, Option } from "effect"
import type { KeyObject } from "node:crypto"
import { join } from "node:path"
import { PreparedUpdateStore } from "../desktop-native/prepared-update"
import { ApplicationUpdateFailed, ApplicationUpdateSource } from "./application-update"
import { UpdateHardwareSource } from "./update-hardware"

export type HostedUpdateSourceOptions = HostedUpdateConnection & {
  readonly trustedPublishers: ReadonlyMap<string, KeyObject>
  readonly dataDirectory: string
  readonly releaseBaseUrl?: string
}

interface PendingInferenceArtifact {
  readonly baseUrl: string
  readonly host: HostId
  readonly artifact: ReleaseArtifact
  readonly destination: string
}

const resolveEngineBaseUrl = (downloadUrl: string, configured?: string): Option.Option<string> => {
  if (configured !== undefined) return Option.some(configured.replace(/\/+$/, ""))
  if (process.env.MAGNITUDE_RELEASE_BASE_URL) return Option.some(releaseBaseUrl())
  return isGithubReleaseAssetUrl(downloadUrl) ? Option.some(releaseBaseUrl()) : Option.none()
}

/**
 * Inspects whether the target version's inference engine needs pre-staging in the shared
 * `<dataDirectory>/releases/` cache. Best-effort: startup always falls back to acquiring it.
 */
const planInferencePrestage = (
  baseUrl: string,
  version: string,
  dataDirectory: string,
) => Effect.gen(function* () {
  const host = currentHost()
  const release = yield* acquireRelease(baseUrl, version, releaseManifestDirectory(dataDirectory, version))
  const artifact = yield* selectArtifact(release.manifest, "icn-base", host)
  const destination = releaseArtifactDestination(dataDirectory, version, host, artifact)
  if (yield* isCompleteInferenceArtifact(destination, host)) return Option.none<PendingInferenceArtifact>()
  return Option.some<PendingInferenceArtifact>({ baseUrl, host, artifact, destination })
}).pipe(
  Effect.catchAll(error =>
    Effect.logWarning(`Could not plan inference engine pre-download for Magnitude ${version}; startup will download it instead.`, error).pipe(
      Effect.as(Option.none<PendingInferenceArtifact>()),
    )),
)

/** Best-effort pre-staging gives up after 30s without progress so an engine host outage never stalls an app update. */
const PRESTAGE_DOWNLOAD_POLICY = {
  ...defaultArtifactDownloadPolicy,
  retryWindow: "30 seconds",
  stallTimeout: "30 seconds",
} as const

const prestageInferenceArtifact = (
  version: string,
  pending: PendingInferenceArtifact,
  onDownloadBytes: (completedBytes: number) => Effect.Effect<void>,
) => Effect.gen(function* () {
  const fs = yield* FileSystem.FileSystem
  yield* fs.remove(pending.destination, { recursive: true, force: true }).pipe(Effect.ignore)
  yield* installArtifact(pending.baseUrl, version, pending.artifact, pending.destination, {
    policy: PRESTAGE_DOWNLOAD_POLICY,
    observer: Option.some({
      report: event => event._tag === "Downloading"
        ? onDownloadBytes(Math.min(pending.artifact.bytes, event.progress.acceptedBytes))
        : Effect.void,
    }),
  }).pipe(Effect.provide(NodeArchiveExtractor))
  if (!(yield* isCompleteInferenceArtifact(pending.destination, pending.host))) {
    yield* fs.remove(pending.destination, { recursive: true, force: true }).pipe(Effect.ignore)
    yield* Effect.logWarning(`Pre-staged inference engine for Magnitude ${version} was incomplete; startup will download it instead.`)
  }
}).pipe(
  Effect.catchAll(error =>
    Effect.logWarning(`Could not pre-stage inference engine for Magnitude ${version}; startup will download it instead.`, error)),
)

const explainHostedUpdateFailure = (error: HostedUpdateCheckFailed, origin: string): string => {
  switch (error.reason) {
    case "network": return explainRequestFailure({ message: error.detail ?? "request failed", transient: true, category: error.category }, origin)
    case "response": return explainRequestFailure({ message: error.status === undefined ? "unexpected response" : `HTTP ${error.status}`, transient: false }, origin,
      error.status === 401 || error.status === 403 ? "Check that your computer's clock is right, and check your VPN or proxy settings." : "Try again later.")
    case "publisher": return explainRequestFailure({ message: "unverified release", transient: false }, origin, "Try again later.")
    case "request": return "(the request could not be prepared). Restart Magnitude, then try again."
  }
}

/** All native installers consume the same authenticated, checksum-verified transfer. */
export const hostedUpdateSource = (options: HostedUpdateSourceOptions, stage: ApplicationUpdateSource["stage"]) => Effect.gen(function* () {
  const fs = yield* FileSystem.FileSystem
  const path = yield* Path.Path
  const store = yield* PreparedUpdateStore
  const hardwareSource = yield* UpdateHardwareSource
  const existingHttpClient = yield* Effect.serviceOption(HttpClient.HttpClient)
  const customFetch = yield* Effect.serviceOption(FetchHttpClient.Fetch)
  const httpClientLayer: Layer.Layer<HttpClient.HttpClient> = Option.match(existingHttpClient, {
    onSome: client => Layer.succeed(HttpClient.HttpClient, client),
    onNone: () => Option.match(customFetch, {
      onSome: fetch => FetchHttpClient.layer.pipe(Layer.provide(Layer.succeed(FetchHttpClient.Fetch, fetch))),
      onNone: () => FetchHttpClient.layer,
    }),
  })
  const downloadFromUrl = (
    url: string,
    release: InstallationOffer["release"],
    progress: (completed: number, total?: number) => Effect.Effect<void>,
  ) => Effect.gen(function* () {
    const engineBaseUrl = resolveEngineBaseUrl(url, options.releaseBaseUrl)
    const pendingEngine = Option.isSome(engineBaseUrl)
      ? yield* planInferencePrestage(engineBaseUrl.value, release.version, options.dataDirectory)
      : Option.none<PendingInferenceArtifact>()
    const totalBytes = release.bytes + Option.match(pendingEngine, { onNone: () => 0, onSome: engine => engine.artifact.bytes })
    if (Option.isSome(pendingEngine)) yield* progress(0, totalBytes)
    const transfers = join(options.dataDirectory, "update-downloads")
    yield* fs.makeDirectory(transfers, { recursive: true, mode: 0o700 })
    const directory = yield* fs.makeTempDirectoryScoped({ directory: transfers, prefix: "desktop-update-" })
    const downloaded = yield* downloadUpdateArtifact({
      url,
      destination: join(directory, updateInstallerFilename(yield* releaseTargetOf(options.metadata))),
      release,
      onProgress: Option.some(value => progress(value.acceptedBytes, totalBytes)),
    })
    if (Option.isSome(pendingEngine)) {
      yield* prestageInferenceArtifact(
        release.version,
        pendingEngine.value,
        completedBytes => progress(release.bytes + completedBytes, totalBytes),
      )
    }
    return downloaded.destination
  }).pipe(
    Effect.tapError(error => Effect.logWarning(`Update download failed for Magnitude ${release.version}.`, error)),
    Effect.mapError(error => new ApplicationUpdateFailed({
      message: error._tag !== "ArtifactDownloadError" || error.phase === "filesystem"
        ? `Could not save the download of Magnitude ${release.version}. Check that the disk has free space and that Magnitude can write to ${options.dataDirectory}.`
        : error.phase === "integrity"
          ? `The download of Magnitude ${release.version} did not match its signed size and checksum, so it was not installed.`
          : `Could not download Magnitude ${release.version} ${explainRequestFailure(error, url)}`,
    })),
    Effect.provideService(FileSystem.FileSystem, fs),
    Effect.provideService(Path.Path, path),
    Effect.provide(httpClientLayer),
  )

  return ApplicationUpdateSource.of({
    check: (reason, checkOptions) => Effect.gen(function* () {
      const outcome = yield* store.outcome.pipe(Effect.orElseSucceed(() => Option.none()))
      const hardware = yield* hardwareSource.current
      const candidate = yield* checkHostedUpdate(options, {
        reason,
        ...(checkOptions?.pinned ? { pinned: true } : {}),
        outcome,
        hardware,
      })
      if (Option.isSome(outcome)) yield* store.markOutcomeReported.pipe(Effect.ignore)
      return candidate
    }).pipe(
      Effect.tapError(error => Effect.logWarning("Application update check failed.", error)),
      Effect.mapError(error => new ApplicationUpdateFailed({ message: `Could not check for updates ${explainHostedUpdateFailure(error, options.origin)}` })), Effect.provide(httpClientLayer),
    ),
    download: (candidate, progress) => resolveHostedDownload({ ...options, release: candidate }).pipe(
      Effect.provide(httpClientLayer),
      Effect.tapError(error => Effect.logWarning(`Could not resolve download URL for Magnitude ${candidate.version}.`, error)),
      Effect.mapError(error => new ApplicationUpdateFailed({ message: `Could not download Magnitude ${candidate.version} ${explainHostedUpdateFailure(error, options.origin)}` })),
      Effect.flatMap(url => downloadFromUrl(String(url), candidate, progress)),
    ),
    resolveVersion: version => Effect.gen(function* () {
      const target = yield* releaseTargetOf(options.metadata).pipe(
        Effect.mapError(() => new ApplicationUpdateFailed({ message: "Could not determine the installation target." })),
      )
      return yield* fetchInstallationOffer({
        origin: options.origin,
        target,
        selector: { _tag: "Version", version },
        trustedPublishers: options.trustedPublishers,
        userAgent: options.userAgent,
      }).pipe(Effect.mapError(error => new ApplicationUpdateFailed({ message: error.message })))
    }).pipe(Effect.provide(httpClientLayer)),
    downloadOffer: (offer, progress) => downloadFromUrl(offer.download, offer.release, progress),
    listVersions: Effect.gen(function* () {
      const target = yield* releaseTargetOf(options.metadata).pipe(
        Effect.mapError(() => new ApplicationUpdateFailed({ message: "Could not determine the installation target." })),
      )
      const channel = releaseChannelOf(options.metadata.version)
      return yield* fetchAvailableVersions({
        origin: options.origin,
        target,
        channel: channel === "unknown" ? "stable" : channel,
        userAgent: options.userAgent,
      }).pipe(Effect.mapError(error => new ApplicationUpdateFailed({ message: error.message })))
    }).pipe(Effect.provide(httpClientLayer)),
    stage,
  })
})

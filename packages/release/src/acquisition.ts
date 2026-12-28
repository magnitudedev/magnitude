import { createHash } from "node:crypto"
import { join as joinPath } from "node:path"
import * as FileSystem from "@effect/platform/FileSystem"
import * as HttpClient from "@effect/platform/HttpClient"
import * as HttpClientRequest from "@effect/platform/HttpClientRequest"
import * as Path from "@effect/platform/Path"
import { Effect, Option, Schedule, Stream } from "effect"
import { ArchiveExtractor } from "./archive"
import {
  defaultArtifactDownloadPolicy,
  downloadArtifact as downloadReleaseArtifact,
  partialDirectoryName,
  type ArtifactDownloadPolicy,
} from "./artifact-download"
import type { ArtifactInstallationObserver } from "./installation-progress"
import { ReleaseAcquisitionError } from "./errors"
import { classifyNetworkError, type NetworkErrorCategory } from "./network-error"
import {
  decodeReleaseManifest,
  releaseTag,
  type ReleaseArtifact,
  type ReleaseManifest,
} from "./contracts"
import { inferenceRequiredPaths } from "./inference-installation"
import { hostById, type HostId } from "./targets"

const MANIFEST_LIMIT = 16 * 1024 * 1024
const MAXIMUM_DOWNLOAD_CHUNK_SIZE = 16 * 1024 * 1024
const PARALLEL_DOWNLOAD_CONCURRENCY = 4

export interface AcquiredRelease {
  readonly manifest: ReleaseManifest
  readonly manifestSha256: string
}

export interface ReleaseBundleSizes {
  readonly daemonBytes: number
  readonly inferenceEngineBytes: number
  readonly inferenceEngineBytesExact: boolean
}

export interface InstallArtifactOptions {
  readonly observer: Option.Option<ArtifactInstallationObserver>
  readonly policy?: ArtifactDownloadPolicy
}

const NoArtifactInstallationObserver: InstallArtifactOptions = {
  observer: Option.none(),
}

const failure = (
  stage: ReleaseAcquisitionError["stage"],
  message: string,
  transient = false,
  category?: NetworkErrorCategory,
) => new ReleaseAcquisitionError({
  stage,
  message,
  transient,
  ...(category !== undefined ? { category } : {}),
})

export const releaseBaseUrl = (): string => (
  process.env.MAGNITUDE_RELEASE_BASE_URL ??
  "https://github.com/magnitudedev/magnitude/releases/download"
).replace(/\/+$/, "")

/** Single cache layout shared by startup resolution and background update pre-staging. */
export const releaseManifestDirectory = (dataDir: string, version: string): string =>
  joinPath(dataDir, "releases", "manifests", version)

export const releaseArtifactRoot = (dataDir: string, version: string, host: HostId): string =>
  joinPath(dataDir, "releases", "artifacts", version, host)

export const releaseArtifactDestination = (
  dataDir: string,
  version: string,
  host: HostId,
  artifact: Pick<ReleaseArtifact, "id" | "sha256">,
): string => joinPath(releaseArtifactRoot(dataDir, version, host), artifact.id, artifact.sha256)

const isNonEmptyFile = (path: string): Effect.Effect<boolean, never, FileSystem.FileSystem> =>
  Effect.gen(function* () {
    const fs = yield* FileSystem.FileSystem
    const info = yield* fs.stat(path).pipe(Effect.option)
    return Option.isSome(info) && info.value.type === "File" && Number(info.value.size) > 0
  })

/** The inference artifact is one complete installation layout with every backend of its host. */
export const isCompleteInferenceArtifact = (
  directory: string,
  host: HostId,
): Effect.Effect<boolean, never, FileSystem.FileSystem | Path.Path> =>
  Effect.gen(function* () {
    const path = yield* Path.Path
    const files = yield* Effect.all(
      inferenceRequiredPaths(hostById(host)).map((required) =>
        isNonEmptyFile(path.join(directory, required))
      )
    )
    return files.every((present) => present)
  })

export const releaseUrl = (
  baseUrl: string,
  version: string,
  filename: string
) =>
  `${baseUrl.replace(/\/+$/, "")}/${releaseTag(version)
    .split("/")
    .map(encodeURIComponent)
    .join("/")}/${encodeURIComponent(filename)}`

const transientStatus = (status: number) =>
  status === 408 || status === 429 || status >= 500

const collectBounded = <E>(
  stream: Stream.Stream<Uint8Array, E>,
  maximumBytes: number
): Effect.Effect<Uint8Array, ReleaseAcquisitionError> =>
  stream.pipe(
    Stream.mapError((error) => {
      const classified = classifyNetworkError(error)
      return failure("download", `release response stream failed (${classified.detail})`, true, classified.category)
    }),
    Stream.runFoldEffect(
      { chunks: [] as Uint8Array[], bytes: 0 },
      (state, chunk) => {
        const bytes = state.bytes + chunk.byteLength
        return bytes > maximumBytes
          ? Effect.fail(
              failure("download", "release response exceeds its size bound")
            )
          : Effect.succeed({
              chunks: [...state.chunks, chunk],
              bytes,
            })
      }
    ),
    Effect.map(({ chunks, bytes }) => {
      const value = new Uint8Array(bytes)
      let offset = 0
      for (const chunk of chunks) {
        value.set(chunk, offset)
        offset += chunk.byteLength
      }
      return value
    })
  )

const getBounded = (
  url: string,
  maximumBytes: number
): Effect.Effect<Uint8Array, ReleaseAcquisitionError, HttpClient.HttpClient> =>
  Effect.gen(function* () {
    const client = yield* HttpClient.HttpClient
    const response = yield* client
      .execute(HttpClientRequest.get(url))
      .pipe(
        Effect.mapError((error) => {
          const classified = classifyNetworkError(error)
          return failure("download", `release ${classified.detail}`, true, classified.category)
        })
      )
    if (response.status === 407) {
      return yield* failure(
        "download",
        "proxy authentication required (HTTP 407)",
        true,
        "proxy-auth",
      )
    }
    if (response.status < 200 || response.status >= 300) {
      return yield* failure(
        "download",
        `release endpoint returned HTTP ${response.status}`,
        transientStatus(response.status)
      )
    }
    const declared = Number(response.headers["content-length"])
    if (Number.isFinite(declared) && declared > maximumBytes) {
      return yield* failure(
        "download",
        "release response exceeds its size bound"
      )
    }
    return yield* collectBounded(response.stream, maximumBytes)
  }).pipe(
    Effect.timeoutFail({
      duration: "30 seconds",
      onTimeout: () => failure("download", "release response timed out", true, "network"),
    }),
    Effect.retry({
      while: (error) => error.transient && error.category !== "tls" && error.category !== "proxy-auth",
      schedule: Schedule.exponential("500 millis").pipe(
        Schedule.jittered,
        Schedule.intersect(Schedule.recurs(2))
      ),
    })
  )

export const validateReleaseManifestBytes = (
  manifestBytes: Uint8Array
): Effect.Effect<AcquiredRelease, ReleaseAcquisitionError> =>
  Effect.gen(function* () {
    const manifest = yield* decodeReleaseManifest(manifestBytes).pipe(
      Effect.mapError((error) => failure("validate", error.message))
    )
    return {
      manifest,
      manifestSha256: createHash("sha256").update(manifestBytes).digest("hex"),
    }
  })

const readCachedManifest = (
  directory: string
): Effect.Effect<
  Option.Option<Uint8Array>,
  never,
  FileSystem.FileSystem | Path.Path
> =>
  Effect.gen(function* () {
    const fs = yield* FileSystem.FileSystem
    const path = yield* Path.Path
    const manifest = yield* fs
      .readFile(path.join(directory, "magnitude-release.json"))
      .pipe(Effect.option)
    if (Option.isNone(manifest)) return Option.none()
    return manifest.value.byteLength <= MANIFEST_LIMIT
      ? manifest
      : Option.none()
  })

const publishCachedManifest = (
  directory: string,
  manifest: Uint8Array
): Effect.Effect<void, never, FileSystem.FileSystem | Path.Path> =>
  Effect.gen(function* () {
    const fs = yield* FileSystem.FileSystem
    const path = yield* Path.Path
    const parent = path.dirname(directory)
    yield* fs.makeDirectory(parent, { recursive: true, mode: 0o700 })
    const staging = yield* fs.makeTempDirectory({
      directory: parent,
      prefix: ".manifest-",
    })
    yield* Effect.gen(function* () {
      yield* fs.writeFile(
        path.join(staging, "magnitude-release.json"),
        manifest,
        {
          flag: "wx",
          mode: 0o600,
        }
      )
      yield* fs
        .rename(staging, directory)
        .pipe(Effect.catchAll(() => Effect.void))
    }).pipe(
      Effect.ensuring(
        fs
          .remove(staging, { recursive: true, force: true })
          .pipe(Effect.catchAll(() => Effect.void))
      )
    )
  }).pipe(Effect.catchAll(() => Effect.void))

export const acquireRelease = (
  baseUrl: string,
  version: string,
  cacheDirectory: string
): Effect.Effect<
  AcquiredRelease,
  ReleaseAcquisitionError,
  FileSystem.FileSystem | Path.Path | HttpClient.HttpClient
> =>
  Effect.gen(function* () {
    const fs = yield* FileSystem.FileSystem
    const cached = yield* readCachedManifest(cacheDirectory)
    if (Option.isSome(cached)) {
      const acquired = yield* validateReleaseManifestBytes(cached.value).pipe(
        Effect.option
      )
      if (
        Option.isSome(acquired) &&
        acquired.value.manifest.version === version &&
        acquired.value.manifest.tag === releaseTag(version)
      ) {
        return acquired.value
      }
    }
    yield* fs
      .remove(cacheDirectory, { recursive: true, force: true })
      .pipe(Effect.catchAll(() => Effect.void))
    const manifestUrl = releaseUrl(baseUrl, version, "magnitude-release.json")
    const manifestBytes = yield* getBounded(manifestUrl, MANIFEST_LIMIT)
    const acquired = yield* validateReleaseManifestBytes(manifestBytes)
    if (
      acquired.manifest.version !== version ||
      acquired.manifest.tag !== releaseTag(version)
    )
      return yield* failure(
        "validate",
        "release identity differs from requested version"
      )
    yield* publishCachedManifest(cacheDirectory, manifestBytes)
    return acquired
  })

export const selectArtifact = (
  manifest: ReleaseManifest,
  kind: ReleaseArtifact["kind"],
  host?: string,
): Effect.Effect<ReleaseArtifact, ReleaseAcquisitionError> => {
  const matches = manifest.artifacts.filter(
    (artifact) =>
      artifact.kind === kind &&
      (host === undefined || Option.getOrUndefined(artifact.host) === host)
  )
  return matches.length === 1
    ? Effect.succeed(matches[0]!)
    : Effect.fail(
        failure(
          "validate",
          `release has ${matches.length} matching ${kind} artifacts`
        )
      )
}

/** Each host has one inference artifact with every backend, so its size is known before download. */
export const releaseBundleSizes = (
  manifest: ReleaseManifest,
  host: string,
): Effect.Effect<ReleaseBundleSizes, ReleaseAcquisitionError> =>
  Effect.gen(function* () {
    const daemon = yield* selectArtifact(manifest, "acn", host)
    const inference = yield* selectArtifact(manifest, "icn-base", host)
    return {
      daemonBytes: daemon.bytes,
      inferenceEngineBytes: inference.bytes,
      inferenceEngineBytesExact: true,
    }
  })

/**
 * Staging beside installations is only ever this process's own, so anything there but the
 * resumable parts of the artifact being installed was left by an interrupted or older install.
 */
const removeAbandonedStaging = (
  directory: string,
  sha256: string,
): Effect.Effect<void, ReleaseAcquisitionError, FileSystem.FileSystem | Path.Path> =>
  Effect.gen(function* () {
    const fs = yield* FileSystem.FileSystem
    const path = yield* Path.Path
    const entries = yield* fs.readDirectory(directory).pipe(
      Effect.mapError(() => failure("install", "unable to read release directory"))
    )
    yield* Effect.forEach(
      entries.filter((entry) => entry.startsWith(".") && entry !== partialDirectoryName(sha256)),
      (entry) =>
        fs.remove(path.join(directory, entry), { recursive: true, force: true }).pipe(
          Effect.mapError(() => failure("install", `unable to remove abandoned download ${entry}`))
        ),
      { discard: true }
    )
  })

export const installArtifact = (
  baseUrl: string,
  version: string,
  artifact: ReleaseArtifact,
  destination: string,
  options: InstallArtifactOptions = NoArtifactInstallationObserver
): Effect.Effect<
  string,
  ReleaseAcquisitionError,
  FileSystem.FileSystem | Path.Path | HttpClient.HttpClient | ArchiveExtractor
> =>
  Effect.scoped(
    Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const path = yield* Path.Path
      const extractor = yield* ArchiveExtractor
      const existing = yield* fs.stat(destination).pipe(Effect.option)
      if (Option.isSome(existing) && existing.value.type === "Directory")
        return destination
      const parent = path.dirname(destination)
      yield* fs
        .makeDirectory(parent, { recursive: true, mode: 0o700 })
        .pipe(
          Effect.mapError(() =>
            failure("install", "unable to create release directory")
          )
        )
      yield* removeAbandonedStaging(parent, artifact.sha256)
      const archive = path.join(parent, `.archive-${artifact.sha256}`)
      yield* Effect.addFinalizer(() =>
        fs.remove(archive, { force: true }).pipe(Effect.catchAll(() => Effect.void))
      )
      yield* downloadReleaseArtifact({
        url: releaseUrl(baseUrl, version, artifact.filename),
        destination: archive,
        bytes: artifact.bytes,
        sha256: artifact.sha256,
        strategy: {
          _tag: "Segmented",
          concurrency: PARALLEL_DOWNLOAD_CONCURRENCY,
          chunkBytes: Math.min(
            MAXIMUM_DOWNLOAD_CHUNK_SIZE,
            Math.ceil(artifact.bytes / PARALLEL_DOWNLOAD_CONCURRENCY)
          ),
          fallbackToSequential: true,
        },
        policy: options.policy ?? defaultArtifactDownloadPolicy,
        onProgress: Option.map(
          options.observer,
          (observer) => (progress) =>
            observer.report({ _tag: "Downloading", progress })
        ),
        onVerificationProgress: Option.map(
          options.observer,
          (observer) => (progress) =>
            observer.report({ _tag: "Verifying", progress })
        ),
      }).pipe(
        Effect.mapError((error) =>
          failure("download", error.message, error.transient, error.category)
        )
      )
      const staging = yield* fs
        .makeTempDirectory({
          directory: parent,
          prefix: ".release-",
        })
        .pipe(
          Effect.mapError(() =>
            failure("install", "unable to create extraction staging directory")
          )
        )
      yield* Effect.gen(function* () {
        yield* extractor.extract(
          archive,
          staging,
          artifact,
          Option.map(
            options.observer,
            (observer) => (progress) =>
              observer.report({ _tag: "Extracting", progress })
          )
        )
        yield* fs.rename(staging, destination).pipe(
          Effect.catchAll((cause) =>
            fs.stat(destination).pipe(
              Effect.flatMap((info) =>
                info.type === "Directory" ? Effect.void : Effect.fail(cause)
              ),
              Effect.mapError(() => cause)
            )
          ),
          Effect.mapError(() =>
            failure("install", "unable to publish release installation")
          )
        )
      }).pipe(
        Effect.ensuring(
          fs
            .remove(staging, { recursive: true, force: true })
            .pipe(Effect.catchAll(() => Effect.void))
        )
      )
      return destination
    })
  )

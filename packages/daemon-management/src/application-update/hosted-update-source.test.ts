import { FetchHttpClient, FileSystem } from "@effect/platform"
import { BunContext } from "@effect/platform-bun"
import { Deferred, Effect, Either, Fiber, Option, Ref, Schema } from "effect"
import { execFileSync } from "node:child_process"
import { createHash } from "node:crypto"
import { mkdir, mkdtemp, readFile, readdir, rm, writeFile } from "node:fs/promises"
import { tmpdir } from "node:os"
import { dirname, join } from "node:path"
import { describe, expect, it, vi } from "vitest"
import {
  type ArtifactDownloadError,
  currentHost,
  hostById,
  inferenceRequiredPaths,
  isCompleteInferenceArtifact,
  releaseArtifactDestination,
  releaseManifestDirectory,
  releaseTag,
} from "@magnitudedev/release"
import { HostedUpdateCheckFailed, UpdateClientMetadata, UpdateRelease, type UpdateCheck, type UpdateHardware, type UpdateOutcome } from "@magnitudedev/release/hosted-update"
import { PreparedUpdateStore } from "../desktop-native/prepared-update"
import { UpdatePreferences } from "../desktop-native/update-preferences"
import { ApplicationUpdateSource, makeApplicationUpdate } from "./application-update"
import { hostedUpdateSource } from "./hosted-update-source"
import { UpdateHardwareSource } from "./update-hardware"

const checks: UpdateCheck[] = []
let serverAvailable = true
let downloadFailure: Partial<ArtifactDownloadError> | undefined
let resolveFailure: HostedUpdateCheckFailed | undefined
vi.mock("@magnitudedev/release/hosted-update", async importOriginal => {
  const actual = await importOriginal<typeof import("@magnitudedev/release/hosted-update")>()
  return {
    ...actual,
    checkHostedUpdate: (_options: unknown, check: UpdateCheck) => Effect.suspend(() => {
      checks.push(check)
      return serverAvailable ? Effect.succeed(Option.none()) : Effect.fail(new actual.HostedUpdateCheckFailed({ reason: "network" }))
    }),
    resolveHostedDownload: () => Effect.suspend((): Effect.Effect<URL, HostedUpdateCheckFailed> => resolveFailure ?? Effect.succeed(new URL("https://github.com/installer"))),
    downloadUpdateArtifact: (options: Parameters<typeof actual.downloadUpdateArtifact>[0]) => Effect.gen(function* () {
      if (downloadFailure !== undefined) return yield* Effect.fail({ _tag: "ArtifactDownloadError", ...downloadFailure })
      const fs = yield* FileSystem.FileSystem
      yield* fs.writeFileString(options.destination, "verified transfer fixture")
      if (Option.isSome(options.onProgress)) {
        yield* options.onProgress.value({ strategy: "Sequential", acceptedBytes: options.release.bytes, totalBytes: options.release.bytes, attempt: 1 })
      }
      return { destination: options.destination }
    }),
  }
})

const store = (outcome: Option.Option<UpdateOutcome>, reported: Ref.Ref<number>): PreparedUpdateStore => ({
  outcome: Effect.succeed(outcome), previousVersion: Effect.succeed(Option.none()), markOutcomeReported: Ref.update(reported, n => n + 1), recordOutcome: () => Effect.void, hold: Effect.succeed(Option.none()), recordHold: () => Effect.void, releaseHold: Effect.void,
  read: Effect.succeed(Option.none()), prepare: () => Effect.void, verify: () => Effect.die("unused"), recordAttempt: () => Effect.void,
  recordFailure: () => Effect.void, complete: () => Effect.void, discard: Effect.void, removeAbandonedTransfers: Effect.void,
})
const hardwareSource = (hardware: Option.Option<UpdateHardware>) => ({ current: Effect.succeed(hardware) })
const cuda: UpdateHardware = { backend: Option.some("cuda"), gpu_name: Option.some("NVIDIA A10-8Q"), gpu_kind: Option.some("discrete"), gpu_memory_gb: Option.some(8), gpu_count: Option.some(1),
  gpu_unused_reason: Option.none(), cpu_model: Option.some("AMD EPYC 7V13"), cpu_cores: Option.some(12), memory_gb: Option.some(110) }
const metadata = Schema.decodeUnknownSync(UpdateClientMetadata)({ version: "1.0.0", os: "windows", os_version: "11", arch: "x64", package: "windows-exe" })
const options = { origin: "https://example.com", metadata, dataDirectory: "/unused", userAgent: "fixture", sign: () => Effect.succeed("unused"), trustedPublishers: new Map() }

describe("hosted update checks", () => {
  it("sends a pending outcome with the check and marks it reported only after the server answers", async () => {
    checks.length = 0
    const outcome: UpdateOutcome = { outcome: "failed", version: "1.0.1", from: Option.some("1.0.0"), reason: Option.some("install") }
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const reported = yield* Ref.make(0)
      const source = yield* hostedUpdateSource(options, () => Effect.void).pipe(Effect.provideService(PreparedUpdateStore, store(Option.some(outcome), reported)), Effect.provideService(UpdateHardwareSource, hardwareSource(Option.some(cuda))))
      serverAvailable = false
      expect(Either.isLeft(yield* Effect.either(source.check("launch")))).toBe(true)
      expect(yield* Ref.get(reported)).toBe(0)
      serverAvailable = true
      expect(Option.isNone(yield* source.check("scheduled"))).toBe(true)
      expect(yield* Ref.get(reported)).toBe(1)
      const silent = yield* hostedUpdateSource(options, () => Effect.void).pipe(Effect.provideService(PreparedUpdateStore, store(Option.none(), reported)), Effect.provideService(UpdateHardwareSource, hardwareSource(Option.none())))
      yield* silent.check("manual")
      expect(yield* Ref.get(reported)).toBe(1)
    })).pipe(Effect.provide(BunContext.layer)))
    expect(checks).toEqual([{ reason: "launch", outcome: Option.some(outcome), hardware: Option.some(cuda) }, { reason: "scheduled", outcome: Option.some(outcome), hardware: Option.some(cuda) }, { reason: "manual", outcome: Option.none(), hardware: Option.none() }])
  })
})

describe("hosted update transfer storage", () => {
  it("never pre-creates the private prepared directory and removes its scoped transfer", async () => {
    const root = await mkdtemp(join(tmpdir(), "hosted-update-transfer-"))
    const metadata = Schema.decodeUnknownSync(UpdateClientMetadata)({ version: "1.0.0", os: "windows", os_version: "11", arch: "x64", package: "windows-exe" })
    const release = Schema.decodeUnknownSync(UpdateRelease)({ version: "2.0.0", bytes: 25, sha256: "a".repeat(64), signature: "A".repeat(86) + "==" })

    try {
      await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
        const source = yield* hostedUpdateSource({ origin: "https://example.com", metadata, dataDirectory: root,
          userAgent: "fixture", sign: () => Effect.succeed("unused"), trustedPublishers: new Map() }, () => Effect.void).pipe(
            Effect.provideService(PreparedUpdateStore, store(Option.none(), yield* Ref.make(0))), Effect.provideService(UpdateHardwareSource, hardwareSource(Option.none())))
        const fs = yield* FileSystem.FileSystem
        const archive = yield* source.download(release, () => Effect.void)
        expect(dirname(dirname(archive))).toBe(join(root, "update-downloads"))
        expect(yield* fs.exists(join(root, "updates"))).toBe(false)
        expect(yield* fs.readFileString(archive)).toBe("verified transfer fixture")
      })).pipe(Effect.provide(BunContext.layer)))
      expect(await readdir(join(root, "update-downloads"))).toEqual([])
      expect(await readdir(root)).toEqual(["update-downloads"])
    } finally { await rm(root, { recursive: true, force: true }) }
  })
})

describe("hosted update transfer failures", () => {
  it("says why a download failed and what to do about it", async () => {
    const release = Schema.decodeUnknownSync(UpdateRelease)({ version: "2.0.0", bytes: 25, sha256: "a".repeat(64), signature: "A".repeat(86) + "==" })
    const root = await mkdtemp(join(tmpdir(), "hosted-update-failure-"))
    const message = async (failure: typeof downloadFailure, resolving?: HostedUpdateCheckFailed) => {
      downloadFailure = failure
      resolveFailure = resolving
      try {
        return await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
          const source = yield* hostedUpdateSource({ ...options, dataDirectory: root }, () => Effect.void).pipe(
            Effect.provideService(PreparedUpdateStore, store(Option.none(), yield* Ref.make(0))), Effect.provideService(UpdateHardwareSource, hardwareSource(Option.none())))
          return yield* source.download(release, () => Effect.void).pipe(Effect.flip, Effect.map(error => error.message))
        })).pipe(Effect.provide(BunContext.layer)))
      } finally { downloadFailure = resolveFailure = undefined }
    }
    try {
      expect(await message({ phase: "integrity", message: "artifact digest mismatch", transient: false }))
        .toBe("The download of Magnitude 2.0.0 did not match its signed size and checksum, so it was not installed.")
      expect(await message({ phase: "filesystem", message: "unable to write downloaded artifact", transient: false }))
        .toBe(`Could not save the download of Magnitude 2.0.0. Check that the disk has free space and that Magnitude can write to ${root}.`)
      expect(await message({ phase: "request", message: "range 0 TLS certificate error (ERR_CERT_AUTHORITY_INVALID)", transient: true, category: "tls" }))
        .toBe("Could not download Magnitude 2.0.0 (TLS certificate error (ERR_CERT_AUTHORITY_INVALID) from github.com). If you're on a corporate network, ensure your organization's root CA is trusted by the system or set NODE_EXTRA_CA_CERTS.")
      expect(await message({ phase: "request", message: "artifact endpoint returned HTTP 403", transient: false }))
        .toBe("Could not download Magnitude 2.0.0 (HTTP 403 from github.com). The release host refused the download. Try again later.")
      expect(await message({ phase: "request", message: "range 3 returned HTTP 503, expected 206", transient: true }))
        .toBe("Could not download Magnitude 2.0.0 (HTTP 503, expected 206 from github.com). Check your internet connection.")
      expect(await message(undefined, new HostedUpdateCheckFailed({ reason: "network", category: "dns", detail: "DNS lookup failed (ENOTFOUND)" })))
        .toBe("Could not download Magnitude 2.0.0 (DNS lookup failed (ENOTFOUND) from example.com). Check your internet connection, VPN, or proxy settings.")
      expect(await message(undefined, new HostedUpdateCheckFailed({ reason: "response", status: 401 })))
        .toBe("Could not download Magnitude 2.0.0 (HTTP 401 from example.com). Check that your computer's clock is right, and check your VPN or proxy settings.")
    } finally { await rm(root, { recursive: true, force: true }) }
  })
})

const buildInferenceFixture = async (scratch: string, version: string) => {
  const host = currentHost()
  const required = inferenceRequiredPaths(hostById(host))
  const tree = join(scratch, "tree")
  for (const relative of required) {
    const file = join(tree, relative)
    await mkdir(dirname(file), { recursive: true })
    await writeFile(file, `fixture:${relative}`)
  }
  const archivePath = join(scratch, `magnitude-icn-base-${host}.tar.gz`)
  execFileSync("tar", ["-czf", archivePath, "-C", tree, ...required])
  const archiveBytes = await readFile(archivePath)
  const sha = createHash("sha256").update(archiveBytes).digest("hex")
  const artifact = {
    id: `icn-base-${host}`,
    kind: "icn-base" as const,
    host,
    filename: `magnitude-icn-base-${host}.tar.gz`,
    bytes: archiveBytes.byteLength,
    sha256: sha,
    nativeBuild: "test-build",
  }
  const manifest = JSON.stringify({
    schemaVersion: 2,
    version,
    acnRevision: 1_000_000,
    rpc: { version: 20, fingerprint: "a".repeat(64) },
    plugins: [],
    tag: releaseTag(version),
    sourceCommit: "a".repeat(40),
    artifacts: [artifact],
  })
  return { host, artifact, archiveBytes, manifest }
}

describe("hosted update inference engine pre-staging", () => {
  it("pre-downloads and extracts the target version's icn-base with combined progress, then skips when cached", async () => {
    const root = await mkdtemp(join(tmpdir(), "hosted-update-prestage-"))
    const scratch = await mkdtemp(join(tmpdir(), "hosted-update-prestage-fixture-"))
    const release = Schema.decodeUnknownSync(UpdateRelease)({ version: "2.0.0", bytes: 25, sha256: "a".repeat(64), signature: "A".repeat(86) + "==" })
    const { host, artifact, archiveBytes, manifest } = await buildInferenceFixture(scratch, release.version)
    let archiveRequests = 0
    const server = Bun.serve({
      hostname: "127.0.0.1",
      port: 0,
      fetch: request => {
        const pathname = decodeURIComponent(new URL(request.url).pathname)
        if (pathname.endsWith("/magnitude-release.json")) return new Response(manifest)
        if (pathname.endsWith(`/${artifact.filename}`)) {
          archiveRequests += 1
          const range = request.headers.get("range")
          if (range) {
            const match = /^bytes=(\d+)-(\d+)$/.exec(range)
            if (match) {
              const start = Number(match[1])
              const end = Number(match[2])
              const slice = archiveBytes.subarray(start, end + 1)
              return new Response(slice, {
                status: 206,
                headers: {
                  "content-length": String(slice.byteLength),
                  "content-range": `bytes ${start}-${end}/${archiveBytes.byteLength}`,
                  "accept-ranges": "bytes",
                },
              })
            }
          }
          return new Response(archiveBytes, {
            headers: { "content-length": String(archiveBytes.byteLength), "accept-ranges": "bytes" },
          })
        }
        return new Response("not found", { status: 404 })
      },
    })
    const releaseBaseUrl = `http://127.0.0.1:${server.port}`
    try {
      const updates: Array<{ completed: number; total: number | undefined }> = []
      await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
        const source = yield* hostedUpdateSource({ ...options, dataDirectory: root, releaseBaseUrl }, () => Effect.void).pipe(
          Effect.provideService(PreparedUpdateStore, store(Option.none(), yield* Ref.make(0))),
          Effect.provideService(UpdateHardwareSource, hardwareSource(Option.none())),
        )
        yield* source.download(release, (completed, total) => Effect.sync(() => { updates.push({ completed, total }) }))
        const destination = releaseArtifactDestination(root, release.version, host, artifact)
        expect(yield* isCompleteInferenceArtifact(destination, host)).toBe(true)
        expect(yield* (yield* FileSystem.FileSystem).exists(join(releaseManifestDirectory(root, release.version), "magnitude-release.json"))).toBe(true)
      })).pipe(Effect.provide(BunContext.layer)))

      const expectedTotal = release.bytes + artifact.bytes
      expect(updates[0]).toEqual({ completed: 0, total: expectedTotal })
      expect(updates.some(entry => entry.completed === release.bytes && entry.total === expectedTotal)).toBe(true)
      expect(updates.at(-1)).toEqual({ completed: expectedTotal, total: expectedTotal })
      expect(archiveRequests).toBeGreaterThan(0)

      // A second download for the same version reuses the cached engine without re-downloading it.
      const beforeSecond = archiveRequests
      const secondUpdates: Array<{ completed: number; total: number | undefined }> = []
      await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
        const source = yield* hostedUpdateSource({ ...options, dataDirectory: root, releaseBaseUrl }, () => Effect.void).pipe(
          Effect.provideService(PreparedUpdateStore, store(Option.none(), yield* Ref.make(0))),
          Effect.provideService(UpdateHardwareSource, hardwareSource(Option.none())),
        )
        yield* source.download(release, (completed, total) => Effect.sync(() => { secondUpdates.push({ completed, total }) }))
      })).pipe(Effect.provide(BunContext.layer)))
      expect(archiveRequests).toBe(beforeSecond)
      expect(secondUpdates).toEqual([{ completed: release.bytes, total: release.bytes }])
    } finally {
      server.stop(true)
      await rm(root, { recursive: true, force: true })
      await rm(scratch, { recursive: true, force: true })
    }
  })

  it("still completes the application download when engine pre-staging fails", async () => {
    const root = await mkdtemp(join(tmpdir(), "hosted-update-prestage-fallback-"))
    const release = Schema.decodeUnknownSync(UpdateRelease)({ version: "2.0.0", bytes: 25, sha256: "a".repeat(64), signature: "A".repeat(86) + "==" })
    const server = Bun.serve({
      hostname: "127.0.0.1",
      port: 0,
      fetch: () => new Response("unavailable", { status: 404 }),
    })
    try {
      await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
        const source = yield* hostedUpdateSource({
          ...options,
          dataDirectory: root,
          releaseBaseUrl: `http://127.0.0.1:${server.port}`,
        }, () => Effect.void).pipe(
          Effect.provideService(PreparedUpdateStore, store(Option.none(), yield* Ref.make(0))),
          Effect.provideService(UpdateHardwareSource, hardwareSource(Option.none())),
        )
        const archive = yield* source.download(release, () => Effect.void)
        expect(yield* (yield* FileSystem.FileSystem).readFileString(archive)).toBe("verified transfer fixture")
      })).pipe(Effect.provide(BunContext.layer)))
    } finally {
      server.stop(true)
      await rm(root, { recursive: true, force: true })
    }
  })

  it("replaces a corrupt or incomplete pre-existing icn-base directory cleanly", async () => {
    const root = await mkdtemp(join(tmpdir(), "hosted-update-prestage-corrupt-"))
    const scratch = await mkdtemp(join(tmpdir(), "hosted-update-prestage-corrupt-fixture-"))
    const release = Schema.decodeUnknownSync(UpdateRelease)({ version: "2.0.0", bytes: 25, sha256: "a".repeat(64), signature: "A".repeat(86) + "==" })
    const { host, artifact, archiveBytes, manifest } = await buildInferenceFixture(scratch, release.version)
    // Simulate a half-written directory left behind by a hard crash (missing required planner bundle).
    const destination = releaseArtifactDestination(root, release.version, host, artifact)
    await mkdir(join(destination, "bin"), { recursive: true })
    await writeFile(join(destination, "bin", "magnitude-inference"), "")
    const server = Bun.serve({
      hostname: "127.0.0.1",
      port: 0,
      fetch: request => {
        const pathname = decodeURIComponent(new URL(request.url).pathname)
        if (pathname.endsWith("/magnitude-release.json")) return new Response(manifest)
        if (pathname.endsWith(`/${artifact.filename}`)) return new Response(archiveBytes, { headers: { "content-length": String(archiveBytes.byteLength) } })
        return new Response("not found", { status: 404 })
      },
    })
    try {
      await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
        const source = yield* hostedUpdateSource({
          ...options,
          dataDirectory: root,
          releaseBaseUrl: `http://127.0.0.1:${server.port}`,
        }, () => Effect.void).pipe(
          Effect.provideService(PreparedUpdateStore, store(Option.none(), yield* Ref.make(0))),
          Effect.provideService(UpdateHardwareSource, hardwareSource(Option.none())),
        )
        yield* source.download(release, () => Effect.void)
        expect(yield* isCompleteInferenceArtifact(destination, host)).toBe(true)
      })).pipe(Effect.provide(BunContext.layer)))
    } finally {
      server.stop(true)
      await rm(root, { recursive: true, force: true })
      await rm(scratch, { recursive: true, force: true })
    }
  })

  it("cleans up cleanly when interrupted mid-icn-base download and recovers on the next download", async () => {
    const root = await mkdtemp(join(tmpdir(), "hosted-update-prestage-interrupt-"))
    const scratch = await mkdtemp(join(tmpdir(), "hosted-update-prestage-interrupt-fixture-"))
    const release = Schema.decodeUnknownSync(UpdateRelease)({ version: "2.0.0", bytes: 25, sha256: "a".repeat(64), signature: "A".repeat(86) + "==" })
    const { host, artifact, archiveBytes, manifest } = await buildInferenceFixture(scratch, release.version)
    let holdEngine = true
    let resolveEngineStarted!: () => void
    const engineStarted = new Promise<void>(resolve => { resolveEngineStarted = resolve })
    const server = Bun.serve({
      hostname: "127.0.0.1",
      port: 0,
      fetch: request => {
        const pathname = decodeURIComponent(new URL(request.url).pathname)
        if (pathname.endsWith("/magnitude-release.json")) return new Response(manifest)
        if (pathname.endsWith(`/${artifact.filename}`)) {
          if (holdEngine) {
            resolveEngineStarted()
            const stream = new ReadableStream({
              start(controller) {
                controller.enqueue(archiveBytes.subarray(0, 16))
              },
            })
            return new Response(stream, { headers: { "content-length": String(archiveBytes.byteLength) } })
          }
          return new Response(archiveBytes, { headers: { "content-length": String(archiveBytes.byteLength) } })
        }
        return new Response("not found", { status: 404 })
      },
    })
    try {
      await Effect.runPromise(Effect.gen(function* () {
        const source = yield* hostedUpdateSource({
          ...options,
          dataDirectory: root,
          releaseBaseUrl: `http://127.0.0.1:${server.port}`,
        }, () => Effect.void).pipe(
          Effect.provideService(PreparedUpdateStore, store(Option.none(), yield* Ref.make(0))),
          Effect.provideService(UpdateHardwareSource, hardwareSource(Option.none())),
        )
        const fiber = yield* Effect.fork(Effect.scoped(source.download(release, () => Effect.void)))
        yield* Effect.promise(() => engineStarted)
        yield* Fiber.interrupt(fiber)
        // Scoped installer download directory is cleaned up and no corrupt icn-base destination exists.
        expect(yield* Effect.promise(() => readdir(join(root, "update-downloads")))).toEqual([])
        const destination = releaseArtifactDestination(root, release.version, host, artifact)
        expect(yield* isCompleteInferenceArtifact(destination, host)).toBe(false)

        // A subsequent download recovers cleanly and finishes pre-staging.
        holdEngine = false
        yield* Effect.scoped(source.download(release, () => Effect.void))
        expect(yield* isCompleteInferenceArtifact(destination, host)).toBe(true)
      }).pipe(Effect.provide(BunContext.layer)))
    } finally {
      server.stop(true)
      await rm(root, { recursive: true, force: true })
      await rm(scratch, { recursive: true, force: true })
    }
  })

  it("handles closing and cancelling auto-download during check, icn-base download, and staging cleanly", async () => {
    const root = await mkdtemp(join(tmpdir(), "hosted-update-lifecycle-"))
    const scratch = await mkdtemp(join(tmpdir(), "hosted-update-lifecycle-fixture-"))
    const release = Schema.decodeUnknownSync(UpdateRelease)({ version: "2.0.0", bytes: 25, sha256: "a".repeat(64), signature: "A".repeat(86) + "==" })
    const { host, artifact, archiveBytes, manifest } = await buildInferenceFixture(scratch, release.version)
    let holdEngine = true
    let notifyEngineStarted = () => {}
    const server = Bun.serve({
      hostname: "127.0.0.1",
      port: 0,
      fetch: request => {
        const pathname = decodeURIComponent(new URL(request.url).pathname)
        if (pathname.endsWith("/magnitude-release.json")) return new Response(manifest)
        if (pathname.endsWith(`/${artifact.filename}`)) {
          if (holdEngine) {
            notifyEngineStarted()
            const stream = new ReadableStream({
              start(controller) { controller.enqueue(archiveBytes.subarray(0, 16)) },
            })
            return new Response(stream, { headers: { "content-length": String(archiveBytes.byteLength) } })
          }
          return new Response(archiveBytes, { headers: { "content-length": String(archiveBytes.byteLength) } })
        }
        return new Response("not found", { status: 404 })
      },
    })
    try {
      await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
        const preparedStore = store(Option.none(), yield* Ref.make(0))
        const prefs = { read: Effect.succeed({ autoDownload: true, pinnedVersion: Option.none() }), write: () => Effect.void, writePinnedVersion: () => Effect.void }

        // 1. Cancel auto-download mid-icn-base download -> transitions back to Available, then manual download completes to Ready.
        let engineHit = yield* Deferred.make<void>()
        notifyEngineStarted = () => { void Effect.runSync(Deferred.succeed(engineHit, undefined)) }
        const stageStarted = yield* Deferred.make<void>()
        const allowStage = yield* Deferred.make<void>()
        const base = yield* hostedUpdateSource({
          ...options,
          dataDirectory: root,
          releaseBaseUrl: `http://127.0.0.1:${server.port}`,
        }, () => Deferred.succeed(stageStarted, undefined).pipe(Effect.zipRight(Deferred.await(allowStage)))).pipe(
          Effect.provideService(PreparedUpdateStore, preparedStore),
          Effect.provideService(UpdateHardwareSource, hardwareSource(Option.none())),
        )
        const owner = yield* makeApplicationUpdate().pipe(
          Effect.provideService(PreparedUpdateStore, preparedStore),
          Effect.provideService(UpdatePreferences, prefs),
          Effect.provideService(ApplicationUpdateSource, {
            ...base,
            check: () => Effect.succeed(Option.some(release)),
          }),
        )
        yield* owner.check("launch")
        yield* Deferred.await(engineHit)
        expect((yield* owner.state).transfer).toMatchObject({ _tag: "Downloading", total: release.bytes + artifact.bytes })
        yield* owner.setAutoDownload(false)
        // Wait until cancellation settles back to Available.
        for (let i = 0; i < 40; i++) {
          if ((yield* owner.state).transfer._tag === "Available") break
          yield* Effect.sleep("25 millis")
        }
        expect((yield* owner.state).transfer._tag).toBe("Available")
        expect(yield* Effect.promise(() => readdir(join(root, "update-downloads")))).toEqual([])

        // 2. Manual download succeeds through icn-base pre-staging into Staging, then close mid-Staging exits cleanly.
        holdEngine = false
        yield* owner.download
        yield* Deferred.await(stageStarted)
        expect((yield* owner.state).transfer._tag).toBe("Staging")
        const destination = releaseArtifactDestination(root, release.version, host, artifact)
        expect(yield* isCompleteInferenceArtifact(destination, host)).toBe(true)
        yield* owner.close
        expect((yield* owner.state).transfer._tag).toBe("Closed")
      })).pipe(Effect.provide(BunContext.layer)))
    } finally {
      server.stop(true)
      await rm(root, { recursive: true, force: true })
      await rm(scratch, { recursive: true, force: true })
    }
  })

  it("uses a caller-provided FetchHttpClient.Fetch for update HTTP traffic (e.g. Electron net.fetch)", async () => {
    const requestedUrls: string[] = []
    const customFetch = Object.assign(
      async (input: RequestInfo | URL) => {
        const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url
        requestedUrls.push(url)
        return new Response(JSON.stringify({ versions: [] }), { status: 200, headers: { "content-type": "application/json" } })
      },
      { preconnect: () => {} },
    ) as typeof globalThis.fetch

    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const source = yield* hostedUpdateSource(options, () => Effect.void).pipe(
        Effect.provideService(PreparedUpdateStore, store(Option.none(), yield* Ref.make(0))),
        Effect.provideService(UpdateHardwareSource, hardwareSource(Option.none())),
        Effect.provideService(FetchHttpClient.Fetch, customFetch),
      )
      if (source.listVersions) yield* source.listVersions.pipe(Effect.either)
    })).pipe(Effect.provide(BunContext.layer)))

    expect(requestedUrls.some(url => url.startsWith("https://example.com/"))).toBe(true)
  })
})

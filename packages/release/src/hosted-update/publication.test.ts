import { generateKeyPairSync } from "node:crypto"
import { NodeContext } from "@effect/platform-node"
import { FetchHttpClient } from "@effect/platform"
import { Effect, Schema } from "effect"
import { describe, expect, it } from "vitest"
import { publishHostedRelease, ReleasePublicationStore } from "./publication"
import { PublisherKeyId, UpdateManifest, verifyUpdateManifest } from "./manifest"

const publisher = generateKeyPairSync("ed25519"), keyId = PublisherKeyId.make("test")
const artifact = (pkg: "dmg" | "mac-zip", version = "2.0.0") => Schema.decodeUnknownSync(UpdateManifest)({
  protocol: 1, tag: `@magnitudedev/cli@${version}`, version, commit: "a".repeat(40), artifact: { id: pkg, target: { os: "darwin", arch: "arm64", package: pkg }, filename: `mac.${pkg}`, bytes: 100, sha256: "a".repeat(64) },
})
const options = { artifacts: [artifact("dmg"), artifact("mac-zip")], keyId, privateKey: publisher.privateKey, }
const run = async (artifacts: typeof options.artifacts) => {
  let promoted = false
  const result = await Effect.runPromise(publishHostedRelease({ ...options, artifacts }).pipe(
    Effect.provideService(ReleasePublicationStore, { promote: () => Effect.sync(() => { promoted = true }) }),
    Effect.provide([NodeContext.layer, FetchHttpClient.layer]), Effect.either,
  ))
  expect(promoted).toBe(false)
  if (result._tag !== "Left") throw new Error("Invalid publication succeeded")
  return result.left
}
describe("release publication admission", () => {
  it("rejects mixed cohorts before any artifact access or channel promotion", async () => {
    expect(await run([artifact("dmg"), artifact("mac-zip", "3.0.0")])).toMatchObject({ _tag: "ReleasePublicationFailed", stage: "batch" })
  })
  it("signs and promotes a metadata batch without filesystem or binary transport services", async () => {
    const envelopes = await Effect.runPromise(publishHostedRelease(options).pipe(
      Effect.provideService(ReleasePublicationStore, { promote: envelopes => Effect.sync(() => expect(envelopes).toHaveLength(2)) }),
    ))
    const decoded = await Effect.runPromise(Effect.forEach(envelopes, envelope => verifyUpdateManifest(envelope, new Map([[keyId, publisher.publicKey]]))))
    expect(decoded).toEqual(options.artifacts)
  })
  it("admits a complete 17-artifact multi-host release batch including Windows ARM64", async () => {
    const targets = [
      { os: "darwin", arch: "arm64", package: "dmg" },
      { os: "darwin", arch: "arm64", package: "mac-zip" },
      { os: "darwin", arch: "arm64", package: "cli-only" },
      { os: "darwin", arch: "x64", package: "dmg" },
      { os: "darwin", arch: "x64", package: "mac-zip" },
      { os: "darwin", arch: "x64", package: "cli-only" },
      { os: "linux", arch: "arm64", package: "deb" },
      { os: "linux", arch: "arm64", package: "rpm" },
      { os: "linux", arch: "arm64", package: "cli-only" },
      { os: "linux", arch: "x64", package: "deb" },
      { os: "linux", arch: "x64", package: "rpm" },
      { os: "linux", arch: "x64", package: "pacman" },
      { os: "linux", arch: "x64", package: "cli-only" },
      { os: "windows", arch: "arm64", package: "windows-exe" },
      { os: "windows", arch: "arm64", package: "cli-only" },
      { os: "windows", arch: "x64", package: "windows-exe" },
      { os: "windows", arch: "x64", package: "cli-only" },
    ] as const
    const fullBatch = targets.map((target, index) => Schema.decodeUnknownSync(UpdateManifest)({
      protocol: 1, tag: "@magnitudedev/cli@2.0.0", version: "2.0.0", commit: "a".repeat(40),
      artifact: { id: `artifact-${index}`, target, filename: `magnitude-${target.os}-${target.arch}-${target.package}.bin`, bytes: 100, sha256: "a".repeat(64) },
    }))
    const envelopes = await Effect.runPromise(publishHostedRelease({ ...options, artifacts: fullBatch }).pipe(
      Effect.provideService(ReleasePublicationStore, { promote: promoted => Effect.sync(() => expect(promoted).toHaveLength(17)) }),
    ))
    expect(envelopes).toHaveLength(17)
  })
})

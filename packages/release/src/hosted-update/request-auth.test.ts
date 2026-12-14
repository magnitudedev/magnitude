import { createPrivateKey, generateKeyPairSync } from "node:crypto"
import { Effect, Either, Option } from "effect"
import { describe, expect, it } from "vitest"
import { installationId, newUpdateNonce, signUpdateRequest, updateQuery, verifyUpdateRequest } from "./request-auth"
import { decodeUpdateRequest } from "./request"
import goVector from "./go-ssh-vector.json"

const pair = generateKeyPairSync("ed25519")
const url = () => new URL(`https://magnitude.dev/api/update?${updateQuery({ protocol: "1", product: "desktop", version: "1.2.3", os: "darwin", os_version: "26.0", arch: "arm64", package: "mac-zip", channel: "stable", ts: "1000000", nonce: "ABCDEFGHIJKLMNOPQRSTUA" })}`)
describe("Ollama-compatible update authentication", () => {
  it("matches a real Go crypto/ssh signer byte for byte", async () => {
    // Golden vector generated with Go's ssh.NewSignerFromKey and Sign over GET,<RequestURI>.
    // The all-zero seed is a public test fixture, never an installation or publisher key.
    const privateKey = createPrivateKey({ key: Buffer.concat([Buffer.from("302e020100300506032b657004220420", "hex"), Buffer.alloc(32)]), format: "der", type: "pkcs8" })
    const url = new URL(goVector.url)
    expect(await Effect.runPromise(signUpdateRequest(privateKey, url))).toBe(goVector.authorization)
    expect(await Effect.runPromise(verifyUpdateRequest(goVector.authorization, url))).toBe(await Effect.runPromise(installationId(privateKey)))
  })
  it("round-trips an installation identity without exposing private material", async () => {
    const signed = await Effect.runPromise(signUpdateRequest(pair.privateKey, url()))
    expect(await Effect.runPromise(verifyUpdateRequest(signed, url()))).toBe(await Effect.runPromise(installationId(pair.publicKey)))
    expect(signed.split(":").map(value => Buffer.from(value, "base64").length)).toEqual([51, 64])
  })
  it("binds every query field and the request path", async () => {
    const original = url(), signed = await Effect.runPromise(signUpdateRequest(pair.privateKey, original))
    for (const field of original.searchParams.keys()) {
      const changed = new URL(original); changed.searchParams.set(field, "changed")
      expect(Either.isLeft(await Effect.runPromise(Effect.either(verifyUpdateRequest(signed, changed))))).toBe(true)
    }
    const changed = new URL(original); changed.pathname = "/api/download/file"
    expect(Either.isLeft(await Effect.runPromise(Effect.either(verifyUpdateRequest(signed, changed))))).toBe(true)
  })
  it("admits check reasons and outcome fields only in valid combinations", async () => {
    const withFields = (fields: Record<string, string>) => { const changed = url(); for (const [key, value] of Object.entries(fields)) changed.searchParams.set(key, value); return changed }
    const decoded = await Effect.runPromise(decodeUpdateRequest(withFields({ reason: "launch", outcome: "failed", outcome_version: "1.2.4", outcome_reason: "install" }), 1000000))
    expect([decoded.reason, decoded.outcome, decoded.outcome_version, decoded.outcome_reason].map(Option.getOrNull)).toEqual(["launch", "failed", "1.2.4", "install"])
    expect(Option.getOrNull((await Effect.runPromise(decodeUpdateRequest(withFields({ outcome: "applied", outcome_version: "1.2.3" }), 1000000))).outcome)).toBe("applied")
    for (const fields of [
      { reason: "startup" }, { outcome: "applied" }, { outcome: "failed", outcome_version: "1.2.4" },
      { outcome: "applied", outcome_version: "1.2.3", outcome_reason: "install" }, { outcome_version: "1.2.3" }, { outcome_reason: "install" },
      { outcome: "failed", outcome_version: "bad", outcome_reason: "install" }, { outcome: "failed", outcome_version: "1.2.4", outcome_reason: "other" },
    ] as Record<string, string>[]) {
      expect(Either.isLeft(await Effect.runPromise(Effect.either(decodeUpdateRequest(withFields(fields), 1000000))))).toBe(true)
    }
  })
  it("admits the owner, deferred outcomes and startup failures", async () => {
    const withFields = (fields: Record<string, string>) => { const changed = url(); for (const [key, value] of Object.entries(fields)) changed.searchParams.set(key, value); return changed }
    const decode = (fields: Record<string, string>) => Effect.runPromise(Effect.either(decodeUpdateRequest(withFields(fields), 1000000)))
    for (const owner of ["desktop", "headless", "service"]) {
      const decoded = await decode({ owner })
      expect(Either.isRight(decoded) && Option.getOrNull(decoded.right.owner)).toBe(owner)
    }
    const old = await decode({})
    expect(Either.isRight(old) && Option.isNone(old.right.owner)).toBe(true)
    const deferred = await decode({ owner: "service", outcome: "deferred", outcome_version: "1.2.4" })
    expect(Either.isRight(deferred) && Option.getOrNull(deferred.right.outcome)).toBe("deferred")
    const startup = await decode({ outcome: "failed", outcome_version: "1.2.4", outcome_reason: "startup" })
    expect(Either.isRight(startup) && Option.getOrNull(startup.right.outcome_reason)).toBe("startup")
    for (const fields of [{ owner: "server" }, { owner: "" }, { outcome: "deferred", outcome_version: "1.2.4", outcome_reason: "install" }, { outcome: "deferred" }] as Record<string, string>[]) {
      expect(Either.isLeft(await decode(fields))).toBe(true)
    }
  })
  it("admits outcome_from only with an outcome", async () => {
    const withFields = (fields: Record<string, string>) => { const changed = url(); for (const [key, value] of Object.entries(fields)) changed.searchParams.set(key, value); return changed }
    const decode = (fields: Record<string, string>) => Effect.runPromise(Effect.either(decodeUpdateRequest(withFields(fields), 1000000)))
    for (const fields of [
      { outcome: "applied", outcome_version: "1.2.3", outcome_from: "1.2.2" },
      { outcome: "failed", outcome_version: "1.2.4", outcome_reason: "install", outcome_from: "1.2.3" },
      { outcome: "deferred", outcome_version: "1.2.4", outcome_from: "1.2.3" },
    ] as Record<string, string>[]) {
      const decoded = await decode(fields)
      expect(Either.isRight(decoded) && Option.getOrNull(decoded.right.outcome_from)).toBe(fields.outcome_from)
    }
    const without = await decode({ outcome: "applied", outcome_version: "1.2.3" })
    expect(Either.isRight(without) && Option.isNone(without.right.outcome_from)).toBe(true)
    for (const fields of [
      { outcome_from: "1.2.2" }, { outcome: "applied", outcome_version: "1.2.3", outcome_from: "bad" },
      { outcome: "applied", outcome_version: "1.2.3", outcome_from: "" },
    ] as Record<string, string>[]) {
      expect(Either.isLeft(await decode(fields))).toBe(true)
    }
  })
  it("admits hardware fields and rejects GPU details without a GPU name", async () => {
    const withFields = (fields: Record<string, string>) => { const changed = url(); for (const [key, value] of Object.entries(fields)) changed.searchParams.set(key, value); return changed }
    const decoded = await Effect.runPromise(decodeUpdateRequest(withFields({ backend: "vulkan", gpu_name: "AMD Radeon PRO V710", gpu_kind: "discrete", gpu_memory_gb: "24", gpu_count: "1", gpu_unused_reason: "cuda: no CUDA-capable device is detected", cpu_model: "AMD EPYC 9V74", cpu_cores: "8", memory_gb: "32" }), 1000000))
    expect([decoded.backend, decoded.gpu_name, decoded.gpu_kind, decoded.gpu_unused_reason, decoded.cpu_model].map(Option.getOrNull)).toEqual(["vulkan", "AMD Radeon PRO V710", "discrete", "cuda: no CUDA-capable device is detected", "AMD EPYC 9V74"])
    expect([decoded.gpu_memory_gb, decoded.gpu_count, decoded.cpu_cores, decoded.memory_gb].map(Option.getOrNull)).toEqual([24, 1, 8, 32])
    for (const fields of [
      { backend: "opencl" }, { gpu_kind: "discrete" }, { gpu_memory_gb: "8" }, { gpu_name: "x".repeat(97) }, { gpu_name: "caf\u00e9" },
      { gpu_name: "GPU", gpu_memory_gb: "-1" }, { cpu_cores: "1.5" }, { gpu_unused_reason: "r".repeat(201) },
    ] as Record<string, string>[]) {
      expect(Either.isLeft(await Effect.runPromise(Effect.either(decodeUpdateRequest(withFields(fields), 1000000))))).toBe(true)
    }
  })
  it("rejects malformed, noncanonical and oversized authorization", async () => {
    const signed = await Effect.runPromise(signUpdateRequest(pair.privateKey, url()))
    for (const value of ["", "x:y", signed + ":x", signed.replace(":", " :"), "a".repeat(1000)]) {
      expect(Either.isLeft(await Effect.runPromise(Effect.either(verifyUpdateRequest(value, url()))))).toBe(true)
    }
  })
  it("percent-encodes query values plainly and generates unique 16-byte nonces", async () => {
    expect(updateQuery({ z: "a b+c!()*'~", a: "x/y" })).toBe("a=x%2Fy&z=a%20b%2Bc!()*'~")
    const nonces = await Effect.runPromise(Effect.all(Array.from({ length: 100 }, () => newUpdateNonce)))
    expect(new Set(nonces).size).toBe(100)
    expect(nonces.every(value => Buffer.from(value, "base64url").length === 16)).toBe(true)
  })
})
describe("update request admission", () => {
  it("accepts the clock-skew boundary and rejects an expired request", async () => {
    expect((await Effect.runPromise(decodeUpdateRequest(url(), 1000300))).version).toBe("1.2.3")
    expect(Either.isLeft(await Effect.runPromise(Effect.either(decodeUpdateRequest(url(), 1000301))))).toBe(true)
  })
  it("rejects duplicate, unknown, incompatible, or malformed fields", async () => {
    for (const [key, value] of [["version", "bad"], ["package", "rpm"], ["ts", "NaN"], ["nonce", "short"], ["unknown", "x"]]) {
      const changed = url(); changed.searchParams.set(key!, value!)
      expect(Either.isLeft(await Effect.runPromise(Effect.either(decodeUpdateRequest(changed, 1000000))))).toBe(true)
    }
    const changed = url(); changed.searchParams.append("version", "1.2.3")
    expect(Either.isLeft(await Effect.runPromise(Effect.either(decodeUpdateRequest(changed, 1000000))))).toBe(true)
  })
  it("accepts CLI-only and desktop installations on every supported host including Windows ARM64", async () => {
    const decode = (os: string, arch: string, pkg = "cli-only") => {
      const changed = url()
      changed.searchParams.set("os", os); changed.searchParams.set("arch", arch); changed.searchParams.set("package", pkg)
      return Effect.runPromise(Effect.either(decodeUpdateRequest(changed, 1000000)))
    }
    for (const [os, arch] of [["darwin", "arm64"], ["darwin", "x64"], ["linux", "arm64"], ["linux", "x64"], ["windows", "arm64"], ["windows", "x64"]]) {
      expect(Either.getOrThrow(await decode(os!, arch!)).package).toBe("cli-only")
    }
    expect(Either.getOrThrow(await decode("windows", "arm64", "windows-exe")).package).toBe("windows-exe")
    expect(Either.isLeft(await decode("windows", "arm64", "deb"))).toBe(true)
  })
})

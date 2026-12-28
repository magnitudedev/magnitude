import { NodeContext } from "@effect/platform-node"
import { Effect } from "effect"
import { execFileSync } from "node:child_process"
import { generateKeyPairSync } from "node:crypto"
import { mkdirSync, mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { afterEach, describe, expect, it } from "vitest"
import {
  hasPowershellSignature,
  hasUtf8Bom,
  hasWindowsCrlf,
  isAsciiOnly,
  stripPowershellSignature,
  syncInstallationScripts,
  SyncInstallationScriptsError,
} from "./sync-installation-scripts"

const publicKey = generateKeyPairSync("ed25519").publicKey.export({ type: "spki", format: "pem" }).toString()
const sourceCommit = "a".repeat(40)
const tempRoots: string[] = []

const git = (cwd: string, ...args: string[]) =>
  execFileSync("git", args, { cwd, encoding: "utf8", stdio: ["ignore", "pipe", "pipe"] }).trim()

const createLandingFixture = (initial?: { readonly sh?: string; readonly ps1?: string }) => {
  const root = mkdtempSync(join(tmpdir(), "magnitude-landing-sync-"))
  tempRoots.push(root)
  const remote = join(root, "remote.git")
  const clone = join(root, "landing")
  git(root, "init", "--bare", "--initial-branch=main", remote)
  git(root, "clone", remote, clone)
  mkdirSync(join(clone, "public"), { recursive: true })
  writeFileSync(join(clone, "public", "install.sh"), initial?.sh ?? "#!/bin/sh\necho old\n", { mode: 0o755 })
  writeFileSync(join(clone, "public", "install.ps1"), initial?.ps1 ?? "# old\n")
  git(clone, "add", ".")
  git(clone, "-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-m", "Initial landing commit")
  git(clone, "push", "-u", "origin", "main")
  return { root, remote, clone }
}

const asFetch = (fn: (input: string | URL | Request, init?: RequestInit) => Promise<Response>): typeof fetch =>
  fn as unknown as typeof fetch

const runSync = (options: Parameters<typeof syncInstallationScripts>[0]) =>
  Effect.runPromise(syncInstallationScripts(options).pipe(Effect.provide(NodeContext.layer)))

const baseOptions = (landingRepo: string, overrides: Partial<Parameters<typeof syncInstallationScripts>[0]> = {}) => ({
  landingRepo,
  version: "0.3.3",
  sourceCommit,
  origin: "https://magnitude.dev",
  appleTeam: "ABCDEFGHIJ",
  windowsPublisher: "Magnitude AI Inc.",
  publicKey,
  ...overrides,
})

afterEach(() => {
  for (const root of tempRoots.splice(0)) rmSync(root, { recursive: true, force: true })
})

describe("syncInstallationScripts", () => {
  it("renders, validates, commits, and pushes updated install scripts on a stable release, and is idempotent", async () => {
    const { remote, clone } = createLandingFixture()
    const initialRemoteHead = git(remote, "rev-parse", "refs/heads/main")

    const first = await runSync(baseOptions(clone))
    expect(first.status).toBe("synced")
    if (first.status !== "synced") throw new Error("expected synced")
    expect(first.changed).toEqual(["install.sh", "install.ps1"])

    const remoteHead = git(remote, "rev-parse", "refs/heads/main")
    expect(remoteHead).toBe(first.commit)
    expect(remoteHead).not.toBe(initialRemoteHead)
    expect(git(remote, "log", "-1", "--pretty=%B", "refs/heads/main")).toContain("Sync install.sh and install.ps1 for v0.3.3")
    expect(git(remote, "log", "-1", "--pretty=%B", "refs/heads/main")).toContain(`magnitudedev/magnitude@${sourceCommit}`)

    const syncedSh = git(remote, "show", "refs/heads/main:public/install.sh")
    const syncedPs1 = git(remote, "show", "refs/heads/main:public/install.ps1")
    expect(syncedSh).toContain("origin='https://magnitude.dev'")
    expect(syncedSh).toContain("apple_team='ABCDEFGHIJ'")
    expect(syncedSh).not.toContain("@MAGNITUDE_")
    expect(syncedPs1).toContain("$origin = 'https://magnitude.dev'")
    expect(syncedPs1).toContain("$publisher = 'Magnitude AI Inc.'")
    expect(statSync(join(clone, "public", "install.sh")).mode & 0o111).not.toBe(0)

    // Re-running against the already-synced repo is a clean no-op with zero extra commits.
    const second = await runSync(baseOptions(clone))
    expect(second).toEqual({ status: "up-to-date", changed: [] })
    expect(git(remote, "rev-parse", "refs/heads/main")).toBe(remoteHead)
  })

  it("skips prerelease versions without touching landing files or pushing", async () => {
    const { remote, clone } = createLandingFixture()
    const initialRemoteHead = git(remote, "rev-parse", "refs/heads/main")

    for (const version of ["0.3.4-alpha.1", "0.3.4-beta.0"]) {
      const result = await runSync(baseOptions(clone, { version }))
      expect(result).toEqual({ status: "skipped-prerelease", changed: [] })
    }
    expect(readFileSync(join(clone, "public", "install.sh"), "utf8")).toBe("#!/bin/sh\necho old\n")
    expect(git(remote, "rev-parse", "refs/heads/main")).toBe(initialRemoteHead)
  })

  it("commits locally without pushing when push is false (dry run)", async () => {
    const { remote, clone } = createLandingFixture()
    const initialRemoteHead = git(remote, "rev-parse", "refs/heads/main")

    const result = await runSync(baseOptions(clone, { push: false }))
    expect(result.status).toBe("synced")
    expect(git(clone, "rev-parse", "HEAD")).not.toBe(initialRemoteHead)
    expect(git(remote, "rev-parse", "refs/heads/main")).toBe(initialRemoteHead)
  })

  it("rejects invalid versions and commit SHAs", async () => {
    const { clone } = createLandingFixture()
    await expect(runSync(baseOptions(clone, { version: "not-a-version" }))).rejects.toThrow("Invalid release version")
    await expect(runSync(baseOptions(clone, { sourceCommit: "deadbeef" }))).rejects.toThrow("Invalid source commit SHA")
  })

  it("signs install.ps1, upgrades an unsigned script, and stays idempotent across re-runs", async () => {
    const { remote, clone } = createLandingFixture()
    let signCalls = 0
    const signWindowsScript = (scriptPath: string) => Effect.sync(() => {
      signCalls += 1
      const current = readFileSync(scriptPath, "utf8")
      writeFileSync(
        scriptPath,
        `${current}\r\n# SIG # Begin signature block\r\n# MIItest${signCalls}\r\n# SIG # End signature block\r\n`,
      )
    })

    const first = await runSync(baseOptions(clone, { signWindowsScript }))
    expect(first.status).toBe("synced")
    expect(signCalls).toBe(1)
    const signedPs1 = git(remote, "show", "refs/heads/main:public/install.ps1")
    expect(hasPowershellSignature(signedPs1)).toBe(true)
    expect(hasWindowsCrlf(signedPs1)).toBe(true)
    expect(hasUtf8Bom(signedPs1)).toBe(false)
    expect(isAsciiOnly(signedPs1)).toBe(true)
    expect(stripPowershellSignature(signedPs1)).toContain("$publisher = 'Magnitude AI Inc.'")
    const signedRawBytes = execFileSync("git", ["show", "refs/heads/main:public/install.ps1"], {
      cwd: remote,
      stdio: ["ignore", "pipe", "pipe"],
    })
    expect(signedRawBytes.subarray(0, 3).equals(Buffer.from([0xef, 0xbb, 0xbf]))).toBe(false)

    // Re-running with identical unsigned script body must NOT re-sign or create a spurious commit.
    const second = await runSync(baseOptions(clone, { signWindowsScript }))
    expect(second).toEqual({ status: "up-to-date", changed: [] })
    expect(signCalls).toBe(1)

    // If the landing repo's copy was unsigned even with matching body, signing upgrades it.
    writeFileSync(join(clone, "public", "install.ps1"), stripPowershellSignature(signedPs1))
    git(clone, "add", "public/install.ps1")
    git(clone, "-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-m", "Unsigned copy")
    git(clone, "push", "origin", "main")

    const third = await runSync(baseOptions(clone, { signWindowsScript }))
    expect(third.status).toBe("synced")
    expect(third.changed).toEqual(["install.ps1"])
    expect(signCalls).toBe(2)
  })

  it("preserves CRLF bytes in the committed blob under core.autocrlf=true and upgrades LF-corrupted signed blobs", async () => {
    const { remote, clone } = createLandingFixture()
    git(clone, "config", "core.autocrlf", "true")

    let signCalls = 0
    const signWindowsScript = (scriptPath: string) => Effect.sync(() => {
      signCalls += 1
      const current = readFileSync(scriptPath, "utf8")
      writeFileSync(
        scriptPath,
        `${current}\r\n# SIG # Begin signature block\r\n# MIItest${signCalls}\r\n# SIG # End signature block\r\n`,
      )
    })

    const first = await runSync(baseOptions(clone, { signWindowsScript }))
    expect(first.status).toBe("synced")
    expect(signCalls).toBe(1)

    const committedSh = execFileSync("git", ["show", "refs/heads/main:public/install.sh"], {
      cwd: remote,
      encoding: "utf8",
      stdio: ["ignore", "pipe", "pipe"],
    })
    expect(committedSh.includes("\r")).toBe(false)
    expect(committedSh.includes("\n")).toBe(true)

    const committedBlob = execFileSync("git", ["show", "refs/heads/main:public/install.ps1"], {
      cwd: remote,
      encoding: "utf8",
      stdio: ["ignore", "pipe", "pipe"],
    })
    expect(hasPowershellSignature(committedBlob)).toBe(true)
    expect(hasWindowsCrlf(committedBlob)).toBe(true)

    // Simulate a previously signed blob whose CRLF line endings were stripped to LF.
    writeFileSync(join(clone, "public", "install.ps1"), committedBlob.replace(/\r\n/g, "\n"))
    git(clone, "-c", "core.autocrlf=false", "add", "public/install.ps1")
    git(clone, "-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-m", "Corrupt CRLF to LF")
    git(clone, "push", "origin", "main")

    const upgraded = await runSync(baseOptions(clone, { signWindowsScript }))
    expect(upgraded.status).toBe("synced")
    expect(upgraded.changed).toEqual(["install.ps1"])
    expect(signCalls).toBe(2)

    const repairedBlob = execFileSync("git", ["show", "refs/heads/main:public/install.ps1"], {
      cwd: remote,
      encoding: "utf8",
      stdio: ["ignore", "pipe", "pipe"],
    })
    expect(hasPowershellSignature(repairedBlob)).toBe(true)
    expect(hasWindowsCrlf(repairedBlob)).toBe(true)
    expect(hasUtf8Bom(repairedBlob)).toBe(false)
    expect(isAsciiOnly(repairedBlob)).toBe(true)

    // Once repaired with CRLF, re-running is a clean no-op.
    const noop = await runSync(baseOptions(clone, { signWindowsScript }))
    expect(noop).toEqual({ status: "up-to-date", changed: [] })
    expect(signCalls).toBe(2)
  })

  it("upgrades a legacy UTF-8 BOM signed install.ps1 to pure-ASCII no-BOM and rejects BOM-adding signers", async () => {
    const { remote, clone } = createLandingFixture()
    let signCalls = 0
    const signWindowsScript = (scriptPath: string) => Effect.sync(() => {
      signCalls += 1
      const current = readFileSync(scriptPath, "utf8")
      // Input passed to signer must already be pure-ASCII CRLF without a UTF-8 BOM.
      expect(hasUtf8Bom(current)).toBe(false)
      expect(isAsciiOnly(current)).toBe(true)
      expect(hasWindowsCrlf(current)).toBe(true)
      writeFileSync(
        scriptPath,
        `${current}\r\n# SIG # Begin signature block\r\n# MIItest${signCalls}\r\n# SIG # End signature block\r\n`,
      )
    })

    const first = await runSync(baseOptions(clone, { signWindowsScript }))
    expect(first.status).toBe("synced")
    expect(signCalls).toBe(1)

    const cleanBlob = execFileSync("git", ["show", "refs/heads/main:public/install.ps1"], {
      cwd: remote,
      encoding: "utf8",
      stdio: ["ignore", "pipe", "pipe"],
    })
    expect(hasUtf8Bom(cleanBlob)).toBe(false)

    // Simulate the legacy landing-repo state: identical body + valid signature + CRLF, but prefixed with UTF-8 BOM.
    writeFileSync(join(clone, "public", "install.ps1"), `\uFEFF${cleanBlob}`)
    git(clone, "-c", "core.autocrlf=false", "add", "public/install.ps1")
    git(clone, "-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-m", "Legacy BOM signed script")
    git(clone, "push", "origin", "main")

    const upgraded = await runSync(baseOptions(clone, { signWindowsScript }))
    expect(upgraded.status).toBe("synced")
    expect(upgraded.changed).toEqual(["install.ps1"])
    expect(signCalls).toBe(2)

    const repairedRaw = execFileSync("git", ["show", "refs/heads/main:public/install.ps1"], {
      cwd: remote,
      stdio: ["ignore", "pipe", "pipe"],
    })
    expect(repairedRaw.subarray(0, 3).equals(Buffer.from([0xef, 0xbb, 0xbf]))).toBe(false)
    const repairedText = repairedRaw.toString("utf8")
    expect(hasUtf8Bom(repairedText)).toBe(false)
    expect(isAsciiOnly(repairedText)).toBe(true)
    expect(hasPowershellSignature(repairedText)).toBe(true)
    expect(hasWindowsCrlf(repairedText)).toBe(true)

    // Re-running after repair is a clean no-op.
    const noop = await runSync(baseOptions(clone, { signWindowsScript }))
    expect(noop).toEqual({ status: "up-to-date", changed: [] })
    expect(signCalls).toBe(2)

    // If a signer re-introduces a UTF-8 BOM, sync must fail before committing.
    const headBefore = git(remote, "rev-parse", "refs/heads/main")
    writeFileSync(join(clone, "public", "install.ps1"), `\uFEFF${cleanBlob}`)
    const bomAddingSigner = (scriptPath: string) => Effect.sync(() => {
      const current = readFileSync(scriptPath, "utf8")
      writeFileSync(
        scriptPath,
        `\uFEFF${current}\r\n# SIG # Begin signature block\r\n# MIIbom\r\n# SIG # End signature block\r\n`,
      )
    })
    await expect(runSync(baseOptions(clone, { signWindowsScript: bomAddingSigner }))).rejects.toThrow("UTF-8 BOM")
    expect(git(remote, "rev-parse", "refs/heads/main")).toBe(headBefore)
  })

  it("triggers the Vercel deploy hook once after push and skips it when up-to-date", async () => {
    const { clone } = createLandingFixture()
    const hookUrl = "https://api.vercel.com/v1/integrations/deploy/prj_test/secret-token-123"
    const requests: { url: string; method: string | undefined; hasSignal: boolean }[] = []
    const fetchImpl = asFetch(async (input, init) => {
      requests.push({
        url: String(input),
        method: init?.method,
        hasSignal: init?.signal !== undefined,
      })
      return new Response(JSON.stringify({ job: { id: "job_123" } }), {
        status: 201,
        headers: { "content-type": "application/json" },
      })
    })

    const first = await runSync(baseOptions(clone, { deployHookUrl: hookUrl, fetchImpl }))
    expect(first.status).toBe("synced")
    if (first.status !== "synced") throw new Error("expected synced")
    expect(first.deployTriggered).toBe(true)
    expect(first.deployJobId).toBe("job_123")
    expect(requests).toEqual([{ url: hookUrl, method: "POST", hasSignal: true }])

    const second = await runSync(baseOptions(clone, { deployHookUrl: hookUrl, fetchImpl }))
    expect(second).toEqual({ status: "up-to-date", changed: [] })
    expect(requests).toHaveLength(1)
  })

  it("does not trigger the Vercel deploy hook on dry runs (push: false)", async () => {
    const { clone } = createLandingFixture()
    let calls = 0
    const fetchImpl = asFetch(async () => {
      calls += 1
      return new Response(JSON.stringify({ job: { id: "job_unused" } }), { status: 201 })
    })

    const result = await runSync(
      baseOptions(clone, {
        push: false,
        deployHookUrl: "https://api.vercel.com/v1/integrations/deploy/prj_test/secret-token-456",
        fetchImpl,
      }),
    )
    expect(result.status).toBe("synced")
    if (result.status !== "synced") throw new Error("expected synced")
    expect(result.deployTriggered).toBe(false)
    expect(result.deployJobId).toBeUndefined()
    expect(calls).toBe(0)
  })

  it("fails with SyncInstallationScriptsError without leaking the hook URL on HTTP 500 or network failure", async () => {
    const secretToken = "SUPER_SECRET_HOOK_TOKEN_987"
    const hookUrl = `https://api.vercel.com/v1/integrations/deploy/prj_test/${secretToken}`

    const fixture500 = createLandingFixture()
    const fetch500 = asFetch(async () => new Response("internal error", { status: 500 }))
    const err500 = await Effect.runPromise(
      Effect.flip(
        syncInstallationScripts(baseOptions(fixture500.clone, { deployHookUrl: hookUrl, fetchImpl: fetch500 })).pipe(
          Effect.provide(NodeContext.layer),
        ),
      ),
    )
    expect(err500).toBeInstanceOf(SyncInstallationScriptsError)
    expect(err500.message).toContain("HTTP 500")
    expect(err500.message).not.toContain(hookUrl)
    expect(err500.message).not.toContain(secretToken)

    const fixtureNet = createLandingFixture()
    const fetchReject = asFetch(async () => {
      throw new Error(`connect ECONNREFUSED ${hookUrl}`)
    })
    const errNet = await Effect.runPromise(
      Effect.flip(
        syncInstallationScripts(baseOptions(fixtureNet.clone, { deployHookUrl: hookUrl, fetchImpl: fetchReject })).pipe(
          Effect.provide(NodeContext.layer),
        ),
      ),
    )
    expect(errNet).toBeInstanceOf(SyncInstallationScriptsError)
    expect(errNet.message).toContain("Vercel deploy hook")
    expect(errNet.message).not.toContain(hookUrl)
    expect(errNet.message).not.toContain(secretToken)
  })

  it("rejects invalid or non-HTTPS deployHookUrl without calling fetch or leaking the URL", async () => {
    const secretToken = "NON_HTTPS_SECRET_TOKEN_321"
    const invalidUrls = [
      `http://api.vercel.com/v1/integrations/deploy/prj_test/${secretToken}`,
      `not-a-valid-url-${secretToken}`,
    ]
    for (const invalidUrl of invalidUrls) {
      const { remote, clone } = createLandingFixture()
      const headBefore = git(remote, "rev-parse", "refs/heads/main")
      let calls = 0
      const fetchImpl = asFetch(async () => {
        calls += 1
        return new Response("ok", { status: 200 })
      })
      const err = await Effect.runPromise(
        Effect.flip(
          syncInstallationScripts(baseOptions(clone, { deployHookUrl: invalidUrl, fetchImpl })).pipe(
            Effect.provide(NodeContext.layer),
          ),
        ),
      )
      expect(err).toBeInstanceOf(SyncInstallationScriptsError)
      expect(err.message).toContain("https://")
      expect(err.message).not.toContain(invalidUrl)
      expect(err.message).not.toContain(secretToken)
      expect(calls).toBe(0)
      expect(git(remote, "rev-parse", "refs/heads/main")).toBe(headBefore)
    }
  })
})

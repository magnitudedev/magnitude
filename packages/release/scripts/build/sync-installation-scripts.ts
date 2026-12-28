import { FileSystem } from "@effect/platform"
import { Data, Effect } from "effect"
import { execFileSync } from "node:child_process"
import { chmodSync, existsSync, mkdtempSync, rmSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { valid as validSemver } from "semver"
import { isPrereleaseVersion } from "../release-channel"
import { renderUnixInstallationScript, renderWindowsInstallationScript } from "./installation-scripts"

export class SyncInstallationScriptsError extends Data.TaggedError("SyncInstallationScriptsError")<{
  readonly message: string
}> {}

export interface SyncInstallationScriptsOptions {
  readonly landingRepo: string
  readonly branch?: string
  readonly version: string
  readonly sourceCommit: string
  readonly origin: string
  readonly appleTeam: string
  readonly windowsPublisher: string
  readonly publicKey: string
  readonly signWindowsScript?: (scriptPath: string) => Effect.Effect<void, SyncInstallationScriptsError>
  readonly push?: boolean
  readonly authorName?: string
  readonly authorEmail?: string
  readonly deployHookUrl?: string
  readonly fetchImpl?: typeof fetch
}

const POWERSHELL_SIGNATURE_MARKER = "# SIG # Begin signature block"

/** Strip BOM, normalize line endings, and remove any trailing Authenticode signature block. */
export const stripPowershellSignature = (content: string): string => {
  const normalized = content.replace(/^\uFEFF/, "").replace(/\r\n/g, "\n")
  const markerIndex = normalized.indexOf(`\n${POWERSHELL_SIGNATURE_MARKER}`)
  const body = markerIndex === -1
    ? (normalized.startsWith(POWERSHELL_SIGNATURE_MARKER) ? "" : normalized)
    : normalized.slice(0, markerIndex)
  return body.replace(/\n+$/, "\n")
}

export const hasPowershellSignature = (content: string): boolean =>
  content.includes(POWERSHELL_SIGNATURE_MARKER) && content.includes("# SIG # End signature block")

/** Signed PowerShell scripts require CRLF line endings so Authenticode hashes stay valid. */
export const hasWindowsCrlf = (content: string): boolean =>
  content.includes("\r\n") && !/(?<!\r)\n/.test(content)

export const hasUtf8Bom = (content: string): boolean => content.startsWith("\uFEFF")

export const isAsciiOnly = (content: string): boolean => !/[^\x00-\x7f]/.test(content)

const isValidSignedPs1 = (content: string): boolean =>
  hasPowershellSignature(content) && hasWindowsCrlf(content) && !hasUtf8Bom(content) && isAsciiOnly(content)

export type SyncInstallationScriptsResult =
  | { readonly status: "skipped-prerelease"; readonly changed: readonly [] }
  | { readonly status: "up-to-date"; readonly changed: readonly [] }
  | {
    readonly status: "synced"
    readonly changed: readonly ("install.sh" | "install.ps1")[]
    readonly commit: string
    readonly deployTriggered: boolean
    readonly deployJobId?: string
  }

const fail = (message: string) => Effect.fail(new SyncInstallationScriptsError({ message }))

/** Decode UTF-8 without stripping a leading BOM (unlike `@effect/platform`'s TextDecoder-backed `readFileString`). */
const readUtf8Raw = (fs: FileSystem.FileSystem, path: string) =>
  fs.readFile(path).pipe(Effect.map((bytes) => Buffer.from(bytes).toString("utf8")))

const runCommandRaw = (command: string, args: readonly string[], cwd?: string) =>
  Effect.try({
    try: () => execFileSync(command, args, { cwd, encoding: "utf8", stdio: ["ignore", "pipe", "pipe"] }),
    catch: (error) => {
      const detail = error instanceof Error && "stderr" in error && typeof error.stderr === "string" && error.stderr.trim()
        ? error.stderr.trim()
        : error instanceof Error
          ? error.message
          : String(error)
      return new SyncInstallationScriptsError({ message: `${command} ${args.join(" ")} failed: ${detail}` })
    },
  })

const runCommand = (command: string, args: readonly string[], cwd?: string) =>
  runCommandRaw(command, args, cwd).pipe(Effect.map((output) => output.trim()))

const readOptionalGitBlob = (cwd: string, spec: string) =>
  Effect.sync(() => {
    try {
      return execFileSync("git", ["show", spec], { cwd, encoding: "utf8", stdio: ["ignore", "pipe", "pipe"] })
    } catch {
      return undefined
    }
  })

const resolvePosixShell = (): string => {
  if (process.platform !== "win32") return "sh"
  for (const candidate of ["C:\\Program Files\\Git\\bin\\sh.exe", "C:\\Program Files\\Git\\usr\\bin\\sh.exe"]) {
    if (existsSync(candidate)) return candidate
  }
  return "sh"
}

const assertPowershellInvariants = (content: string, label: string, signed: boolean) => {
  if (/@MAGNITUDE_[A-Z_]+@/.test(content)) {
    return fail(`${label} still contains an unreplaced @MAGNITUDE_ placeholder`)
  }
  if (hasUtf8Bom(content)) {
    return fail(`${label} contains a UTF-8 BOM, which breaks irm | iex and [scriptblock]::Create((irm ...))`)
  }
  if (!isAsciiOnly(content)) {
    return fail(`${label} contains non-ASCII characters`)
  }
  if (signed) {
    if (!hasPowershellSignature(content)) {
      return fail(`${label} is missing its Authenticode signature block`)
    }
    if (!hasWindowsCrlf(content)) {
      return fail(`${label} does not have CRLF line endings`)
    }
  }
  return Effect.void
}

const validatePowershellScriptblockSyntax = (scriptPath: string) =>
  Effect.try({
    try: () => {
      if (process.platform !== "win32") return
      // Decode raw bytes with UTF8.GetString (which preserves any leading U+FEFF BOM,
      // matching `Invoke-RestMethod` / `irm`) and parse via `[scriptblock]::Create(...)`.
      const command =
        "$ErrorActionPreference = 'Stop'; " +
        "$raw = [Text.Encoding]::UTF8.GetString([IO.File]::ReadAllBytes($env:MAGNITUDE_PS1_CHECK_PATH)); " +
        "[void][scriptblock]::Create($raw)"
      execFileSync(
        "powershell.exe",
        ["-NoLogo", "-NoProfile", "-NonInteractive", "-Command", command],
        {
          encoding: "utf8",
          stdio: ["ignore", "pipe", "pipe"],
          env: { ...process.env, MAGNITUDE_PS1_CHECK_PATH: scriptPath },
        },
      )
    },
    catch: (error) => {
      const detail = error instanceof Error && "stderr" in error && typeof error.stderr === "string" && error.stderr.trim()
        ? error.stderr.trim()
        : error instanceof Error
          ? error.message
          : String(error)
      return new SyncInstallationScriptsError({
        message: `install.ps1 failed PowerShell [scriptblock]::Create parse check: ${detail}`,
      })
    },
  })

const validateUnixShellSyntax = (shell: string) =>
  Effect.try({
    try: () => {
      const dir = mkdtempSync(join(tmpdir(), "magnitude-install-check-"))
      try {
        const script = join(dir, "install.sh")
        writeFileSync(script, shell, { mode: 0o755 })
        execFileSync(resolvePosixShell(), ["-n", script], { encoding: "utf8", stdio: ["ignore", "pipe", "pipe"] })
      } finally {
        rmSync(dir, { recursive: true, force: true })
      }
    },
    catch: (error) => {
      const detail = error instanceof Error && "stderr" in error && typeof error.stderr === "string" && error.stderr.trim()
        ? error.stderr.trim()
        : error instanceof Error
          ? error.message
          : String(error)
      return new SyncInstallationScriptsError({ message: `Rendered install.sh failed sh -n syntax check: ${detail}` })
    },
  })

const DEPLOY_HOOK_TIMEOUT_MS = 30_000

const validateDeployHookUrl = (url: string) =>
  Effect.try({
    try: () => {
      const parsed = new URL(url)
      if (parsed.protocol !== "https:") {
        throw new Error("protocol must be https:")
      }
    },
    catch: () =>
      new SyncInstallationScriptsError({
        message: "Invalid Vercel deploy hook URL: expected an https:// URL",
      }),
  })

const triggerDeployHook = (url: string, fetchImpl: typeof fetch) =>
  Effect.gen(function* () {
    yield* validateDeployHookUrl(url)
    const response = yield* Effect.tryPromise({
      try: () => fetchImpl(url, { method: "POST", signal: AbortSignal.timeout(DEPLOY_HOOK_TIMEOUT_MS) }),
      catch: (error) => {
        const reason = error instanceof Error && (error.name === "TimeoutError" || error.name === "AbortError")
          ? `timed out after ${DEPLOY_HOOK_TIMEOUT_MS}ms`
          : "request failed"
        return new SyncInstallationScriptsError({ message: `Vercel deploy hook ${reason}` })
      },
    })
    if (!response.ok) {
      return yield* fail(`Vercel deploy hook failed with HTTP ${response.status}`)
    }
    const deployJobId = yield* Effect.tryPromise({
      try: async () => {
        const body: unknown = await response.json()
        if (typeof body !== "object" || body === null || !("job" in body)) return undefined
        const job = (body as { readonly job?: unknown }).job
        if (typeof job !== "object" || job === null || !("id" in job)) return undefined
        const id = (job as { readonly id?: unknown }).id
        return typeof id === "string" && id.trim().length > 0 ? id.trim() : undefined
      },
      catch: () => undefined,
    }).pipe(Effect.orElseSucceed(() => undefined))
    return { deployJobId } as const
  })

/**
 * Renders `install.sh` and `install.ps1` from this repository and syncs them into the checked-out
 * landing repository's `public/` directory on stable releases. Safe to re-run: identical files are
 * a clean no-op with no commit or push.
 */
export const syncInstallationScripts = (options: SyncInstallationScriptsOptions) =>
  Effect.gen(function* () {
    if (validSemver(options.version) === null) {
      return yield* fail(`Invalid release version: ${options.version}`)
    }
    if (!/^[a-f0-9]{40}$/.test(options.sourceCommit)) {
      return yield* fail(`Invalid source commit SHA: ${options.sourceCommit}`)
    }
    if (isPrereleaseVersion(options.version)) {
      return { status: "skipped-prerelease", changed: [] } as const satisfies SyncInstallationScriptsResult
    }

    const fs = yield* FileSystem.FileSystem
    const branch = options.branch ?? "main"
    const push = options.push ?? true
    const authorName = options.authorName ?? "github-actions[bot]"
    const authorEmail = options.authorEmail ?? "41898282+github-actions[bot]@users.noreply.github.com"

    const shell = yield* renderUnixInstallationScript({
      origin: options.origin,
      appleTeam: options.appleTeam,
      publicKey: options.publicKey,
    })
    const powershell = yield* renderWindowsInstallationScript({
      origin: options.origin,
      publisher: options.windowsPublisher,
    })
    if (shell.includes("@MAGNITUDE_")) {
      return yield* fail("Rendered install.sh still contains an unreplaced @MAGNITUDE_ placeholder")
    }
    if (shell.includes("\r")) {
      return yield* fail("Rendered install.sh contains CR line endings")
    }
    yield* validateUnixShellSyntax(shell)
    yield* assertPowershellInvariants(powershell, "Rendered install.ps1", false)

    const publicDir = join(options.landingRepo, "public")
    if (!(yield* fs.exists(publicDir))) {
      return yield* fail(`Landing repository public/ directory does not exist: ${publicDir}`)
    }

    const shellPath = join(publicDir, "install.sh")
    const powershellPath = join(publicDir, "install.ps1")
    const currentShell = (yield* fs.exists(shellPath)) ? yield* readUtf8Raw(fs, shellPath) : undefined
    const currentPowershell = (yield* fs.exists(powershellPath)) ? yield* readUtf8Raw(fs, powershellPath) : undefined

    const changed: ("install.sh" | "install.ps1")[] = []
    const headShellBlob = yield* readOptionalGitBlob(options.landingRepo, "HEAD:public/install.sh")
    if (currentShell !== shell || headShellBlob !== shell) {
      yield* fs.writeFileString(shellPath, shell, { mode: 0o755 })
      yield* Effect.sync(() => chmodSync(shellPath, 0o755))
      changed.push("install.sh")
    }
    const signedPs1 = options.signWindowsScript !== undefined
    const desiredPs1Body = stripPowershellSignature(powershell)
    const currentPs1Body = currentPowershell === undefined ? undefined : stripPowershellSignature(currentPowershell)
    const headPs1Blob = yield* readOptionalGitBlob(options.landingRepo, "HEAD:public/install.ps1")
    const needsPs1SignUpgrade = signedPs1 && (
      currentPowershell === undefined ||
      !isValidSignedPs1(currentPowershell) ||
      (headPs1Blob !== undefined && !isValidSignedPs1(headPs1Blob))
    )
    const ps1Changed = signedPs1
      ? currentPs1Body !== desiredPs1Body || needsPs1SignUpgrade
      : currentPowershell !== powershell || headPs1Blob !== powershell

    if (ps1Changed) {
      if (options.signWindowsScript !== undefined) {
        // Pure ASCII + CRLF with NO UTF-8 BOM: Windows PowerShell 5.1 and PowerShell 7
        // hash and verify ASCII Authenticode signatures identically without a BOM, while
        // a leading UTF-8 BOM breaks `irm ... | iex` and `[scriptblock]::Create((irm ...))`.
        const signable = powershell.replace(/\r?\n/g, "\r\n")
        yield* fs.writeFileString(powershellPath, signable, { mode: 0o644 })
        yield* options.signWindowsScript(powershellPath)
        const signedContent = yield* readUtf8Raw(fs, powershellPath)
        yield* assertPowershellInvariants(signedContent, "Signed install.ps1", true)
      } else {
        yield* fs.writeFileString(powershellPath, powershell, { mode: 0o644 })
      }
      yield* validatePowershellScriptblockSyntax(powershellPath)
      changed.push("install.ps1")
    }

    if (changed.length === 0) {
      return { status: "up-to-date", changed: [] } as const satisfies SyncInstallationScriptsResult
    }

    // Disable autocrlf when staging so signed install.ps1 retains exact CRLF bytes in Git blobs.
    yield* runCommand(
      "git",
      ["-c", "core.autocrlf=false", "add", "--", "public/install.sh", "public/install.ps1"],
      options.landingRepo,
    )
    yield* runCommand("git", ["update-index", "--chmod=+x", "public/install.sh"], options.landingRepo)
    const stagedSh = yield* runCommandRaw("git", ["show", ":public/install.sh"], options.landingRepo)
    if (stagedSh.includes("\r")) {
      return yield* fail("Staged public/install.sh contains CR line endings")
    }
    const stagedPs1 = yield* runCommandRaw("git", ["show", ":public/install.ps1"], options.landingRepo)
    yield* assertPowershellInvariants(stagedPs1, "Staged public/install.ps1", signedPs1)
    const stagedDiff = yield* runCommand(
      "git",
      ["diff", "--cached", "--name-only", "--", "public/install.sh", "public/install.ps1"],
      options.landingRepo,
    )
    if (!stagedDiff) {
      return { status: "up-to-date", changed: [] } as const satisfies SyncInstallationScriptsResult
    }

    const message = [
      `Sync install.sh and install.ps1 for v${options.version}`,
      "",
      `Rendered from magnitudedev/magnitude@${options.sourceCommit}.`,
    ].join("\n")

    yield* runCommand(
      "git",
      [
        "-c", "core.autocrlf=false",
        "-c", `user.name=${authorName}`,
        "-c", `user.email=${authorEmail}`,
        "commit", "-m", message, "--", "public/install.sh", "public/install.ps1",
      ],
      options.landingRepo,
    )
    const committedSh = yield* runCommandRaw("git", ["show", "HEAD:public/install.sh"], options.landingRepo)
    if (committedSh.includes("\r")) {
      return yield* fail("Committed public/install.sh contains CR line endings")
    }
    const committedPs1 = yield* runCommandRaw("git", ["show", "HEAD:public/install.ps1"], options.landingRepo)
    yield* assertPowershellInvariants(committedPs1, "Committed public/install.ps1", signedPs1)
    const commit = yield* runCommand("git", ["rev-parse", "HEAD"], options.landingRepo)
    const deployHookUrl = options.deployHookUrl?.trim()
    let deployTriggered = false
    let deployJobId: string | undefined
    if (push) {
      if (deployHookUrl) {
        yield* validateDeployHookUrl(deployHookUrl)
      }
      yield* runCommand("git", ["push", "origin", `HEAD:refs/heads/${branch}`], options.landingRepo)
      if (deployHookUrl) {
        const deploy = yield* triggerDeployHook(deployHookUrl, options.fetchImpl ?? fetch)
        deployTriggered = true
        deployJobId = deploy.deployJobId
      }
    }
    return {
      status: "synced",
      changed,
      commit,
      deployTriggered,
      ...(deployJobId !== undefined ? { deployJobId } : {}),
    } as const satisfies SyncInstallationScriptsResult
  })

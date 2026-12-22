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

export type SyncInstallationScriptsResult =
  | { readonly status: "skipped-prerelease"; readonly changed: readonly [] }
  | { readonly status: "up-to-date"; readonly changed: readonly [] }
  | { readonly status: "synced"; readonly changed: readonly ("install.sh" | "install.ps1")[]; readonly commit: string }

const fail = (message: string) => Effect.fail(new SyncInstallationScriptsError({ message }))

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

    const publicDir = join(options.landingRepo, "public")
    if (!(yield* fs.exists(publicDir))) {
      return yield* fail(`Landing repository public/ directory does not exist: ${publicDir}`)
    }

    const shellPath = join(publicDir, "install.sh")
    const powershellPath = join(publicDir, "install.ps1")
    const currentShell = (yield* fs.exists(shellPath)) ? yield* fs.readFileString(shellPath) : undefined
    const currentPowershell = (yield* fs.exists(powershellPath)) ? yield* fs.readFileString(powershellPath) : undefined

    const changed: ("install.sh" | "install.ps1")[] = []
    const headShellBlob = yield* readOptionalGitBlob(options.landingRepo, "HEAD:public/install.sh")
    if (currentShell !== shell || headShellBlob !== shell) {
      yield* fs.writeFileString(shellPath, shell, { mode: 0o755 })
      yield* Effect.sync(() => chmodSync(shellPath, 0o755))
      changed.push("install.sh")
    }
    const desiredPs1Body = stripPowershellSignature(powershell)
    const currentPs1Body = currentPowershell === undefined ? undefined : stripPowershellSignature(currentPowershell)
    const headPs1Blob = options.signWindowsScript !== undefined
      ? yield* readOptionalGitBlob(options.landingRepo, "HEAD:public/install.ps1")
      : undefined
    const needsPs1SignUpgrade = options.signWindowsScript !== undefined && (
      currentPowershell === undefined ||
      !hasPowershellSignature(currentPowershell) ||
      !hasWindowsCrlf(currentPowershell) ||
      (headPs1Blob !== undefined && (!hasPowershellSignature(headPs1Blob) || !hasWindowsCrlf(headPs1Blob)))
    )
    const ps1Changed = options.signWindowsScript !== undefined
      ? currentPs1Body !== desiredPs1Body || needsPs1SignUpgrade
      : currentPowershell !== powershell

    if (ps1Changed) {
      if (options.signWindowsScript !== undefined) {
        // UTF-8 with BOM + CRLF ensures Windows PowerShell 5.1's Authenticode SIP hashes
        // the exact bytes consistently and preserves signature validity across checkouts.
        const signable = `\uFEFF${powershell.replace(/\r?\n/g, "\r\n")}`
        yield* fs.writeFileString(powershellPath, signable, { mode: 0o644 })
        yield* options.signWindowsScript(powershellPath)
        const signedContent = yield* fs.readFileString(powershellPath)
        if (!hasPowershellSignature(signedContent)) {
          return yield* fail("Signed install.ps1 is missing its Authenticode signature block")
        }
        if (!hasWindowsCrlf(signedContent)) {
          return yield* fail("Signed install.ps1 does not have CRLF line endings")
        }
      } else {
        yield* fs.writeFileString(powershellPath, powershell, { mode: 0o644 })
      }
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
    if (options.signWindowsScript !== undefined) {
      const stagedPs1 = yield* runCommandRaw("git", ["show", ":public/install.ps1"], options.landingRepo)
      if (!hasPowershellSignature(stagedPs1)) {
        return yield* fail("Staged public/install.ps1 is missing its Authenticode signature block")
      }
      if (!hasWindowsCrlf(stagedPs1)) {
        return yield* fail("Staged public/install.ps1 lost CRLF line endings during git staging")
      }
    }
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
    if (options.signWindowsScript !== undefined) {
      const committedPs1 = yield* runCommandRaw("git", ["show", "HEAD:public/install.ps1"], options.landingRepo)
      if (!hasPowershellSignature(committedPs1)) {
        return yield* fail("Committed public/install.ps1 is missing its Authenticode signature block")
      }
      if (!hasWindowsCrlf(committedPs1)) {
        return yield* fail("Committed public/install.ps1 lost CRLF line endings during git commit")
      }
    }
    const commit = yield* runCommand("git", ["rev-parse", "HEAD"], options.landingRepo)
    if (push) {
      yield* runCommand("git", ["push", "origin", `HEAD:refs/heads/${branch}`], options.landingRepo)
    }
    return { status: "synced", changed, commit } as const satisfies SyncInstallationScriptsResult
  })

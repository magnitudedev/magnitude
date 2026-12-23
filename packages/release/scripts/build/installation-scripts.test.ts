import { NodeContext } from "@effect/platform-node"
import { Effect } from "effect"
import { execFileSync, spawnSync } from "node:child_process"
import { generateKeyPairSync } from "node:crypto"
import { mkdtempSync, mkdirSync, writeFileSync, readFileSync, realpathSync, symlinkSync, rmSync, existsSync } from "node:fs"
import { tmpdir } from "node:os"
import { dirname, join, resolve } from "node:path"
import { fileURLToPath } from "node:url"
import { describe, expect, it } from "vitest"
import { renderUnixInstallationScript, renderWindowsInstallationScript } from "./installation-scripts"

const publicKey = generateKeyPairSync("ed25519").publicKey.export({ type: "spki", format: "pem" }).toString()
const render = (origin = "https://magnitude.dev", appleTeam = "ABCDEFGHIJ") =>
  renderUnixInstallationScript({ origin, appleTeam, publicKey }).pipe(Effect.provide(NodeContext.layer))

describe("installation script generation", () => {
  it.skipIf(process.platform !== "darwin")("constructs the Mac installer request with native plist tools", async () => {
    const scratch = mkdtempSync(join(tmpdir(), "magnitude request ' "))
    try {
      const script = await Effect.runPromise(render())
      const start = script.indexOf("/usr/bin/plutil -create ")
      const end = script.indexOf("run_step 'Installing app", start)
      expect(start).toBeGreaterThan(0)
      expect(end).toBeGreaterThan(start)
      const offer = { release: { version: "1.2.3", bytes: 123, sha256: "abc", signature: "proof" }, download: "https://github.com/magnitudedev/magnitude/releases/download/v1.2.3/app.zip" }
      writeFileSync(join(scratch, "offer.json"), JSON.stringify(offer))
      const destination = "/Applications/Magnitude user's test.app"
      const result = spawnSync("/bin/sh", ["-eu", "-c", script.slice(start, end)], {
        encoding: "utf8", timeout: 15000, env: { ...process.env, scratch, destination, channel: "stable" },
      })
      expect(result.status, result.stderr).toBe(0)
      expect(JSON.parse(readFileSync(join(scratch, "request.json"), "utf8"))).toEqual({
        bundle: destination, archive: join(scratch, "magnitude.zip"), channel: "stable", offer,
      })
      const versionResult = spawnSync("/bin/sh", ["-eu", "-c", script.slice(start, end)], {
        encoding: "utf8", timeout: 15000, env: { ...process.env, scratch, destination, channel: "stable", requested_version: "1.2.3" },
      })
      expect(versionResult.status, versionResult.stderr).toBe(0)
      expect(JSON.parse(readFileSync(join(scratch, "request.json"), "utf8"))).toEqual({
        bundle: destination, archive: join(scratch, "magnitude.zip"), version: "1.2.3", offer,
      })
    } finally { rmSync(scratch, { recursive: true, force: true }) }
  })
  it("canonicalizes a linked temporary directory with a trailing slash before download", async () => {
    const root = mkdtempSync(join(tmpdir(), "magnitude script ' "))
    try {
      const bin = join(root, "bin"), temporary = join(root, "temporary"), alias = join(root, "alias"), receipt = join(root, "curl-arguments")
      mkdirSync(bin); mkdirSync(temporary); symlinkSync(temporary, alias)
      writeFileSync(join(bin, "curl"), '#!/bin/sh\nprintf "%s\\n" "$@" > "$TEST_CURL_ARGUMENTS"\nexit 73\n', { mode: 0o700 })
      const script = await Effect.runPromise(render())
      // The desktop path downloads on every machine; the CLI-only path stops where a desktop is installed.
      const result = spawnSync("/bin/sh", ["-s", "--", "--desktop"], { input: script, encoding: "utf8", timeout: 15000,
        env: { ...process.env, PATH: `${bin}:${process.env.PATH}`, TMPDIR: `${alias}/`, TEST_CURL_ARGUMENTS: receipt } })
      expect(result.status, result.stderr).toBe(1)
      expect(result.stderr).toContain("Check the network connection")
      const args = readFileSync(receipt, "utf8").trimEnd().split("\n")
      const output = args[args.indexOf("--output") + 1]!
      expect(output).toBe(resolve(output))
      expect(output.startsWith(`${realpathSync(temporary)}/magnitude-install.`)).toBe(true)
      expect(existsSync(dirname(output))).toBe(false)
    } finally { rmSync(root, { recursive: true, force: true }) }
  })
  it("quotes the Windows publisher as literal PowerShell text", async () => {
    const script = await Effect.runPromise(renderWindowsInstallationScript({ origin: "https://magnitude.dev", publisher: "Publisher's Name" }).pipe(Effect.provide(NodeContext.layer)))
    expect(script).toContain("$publisher = 'Publisher''s Name'")
    expect(script).not.toMatch(/@MAGNITUDE_[A-Z_]+@/)
  })
  it("renders install.ps1 as pure ASCII without a UTF-8 BOM and rejects non-ASCII publishers", async () => {
    const rawTemplate = readFileSync(fileURLToPath(new URL("../../resources/install.ps1", import.meta.url)))
    expect(rawTemplate.subarray(0, 3).equals(Buffer.from([0xef, 0xbb, 0xbf]))).toBe(false)
    for (const byte of rawTemplate) {
      expect(byte).toBeLessThanOrEqual(0x7f)
    }
    const script = await Effect.runPromise(renderWindowsInstallationScript({ origin: "https://magnitude.dev", publisher: "Magnitude AI Inc." }).pipe(Effect.provide(NodeContext.layer)))
    expect(script.startsWith("\uFEFF")).toBe(false)
    expect(/^[\x00-\x7f]*$/.test(script)).toBe(true)
    for (const badPublisher of ["\uFEFFMagnitude", "Magnitudé", "Magnitude\nInc"]) {
      expect(await Effect.runPromise(
        renderWindowsInstallationScript({ origin: "https://magnitude.dev", publisher: badPublisher })
          .pipe(Effect.provide(NodeContext.layer), Effect.isFailure),
      )).toBe(true)
    }
  })
  it("supports opt-in -Channel alpha and uses System32\\tar.exe in install.ps1", async () => {
    const script = await Effect.runPromise(renderWindowsInstallationScript({ origin: "https://magnitude.dev", publisher: "Magnitude" }).pipe(Effect.provide(NodeContext.layer)))
    expect(script).toContain("[ValidateSet('stable', 'alpha')]")
    expect(script).toContain("[string]$Channel = $(if ($env:MAGNITUDE_CHANNEL) { $env:MAGNITUDE_CHANNEL } else { 'stable' })")
    expect(script).toContain("Assert-ReleaseChannel $resolvedVersion")
    expect(script).toContain("$script:RequestedVersion = $Version")
    expect(script).not.toMatch(/^\s+\$version\s*=/m)
    expect(script).toContain("[string]$Version = $(if ($env:MAGNITUDE_VERSION) { $env:MAGNITUDE_VERSION } else { '' })")
    expect(script).toContain("package=cli-only$selectorQuery&offer=1")
    expect(script).toContain("package=windows-exe$selectorQuery&offer=1")
    // Never invoke bare 'tar.exe', which may resolve to Git Bash/MSYS tar on PATH.
    expect(script).not.toMatch(/Invoke-InstallerProcess\s+'tar\.exe'/)
    expect(script.match(/Join-Path \$env:SystemRoot 'System32\\tar\.exe'/g)).toHaveLength(2)
  })
  it("detects native Windows architecture reliably for ARM64 and x64 in install.ps1", async () => {
    const script = await Effect.runPromise(renderWindowsInstallationScript({ origin: "https://magnitude.dev", publisher: "Magnitude" }).pipe(Effect.provide(NodeContext.layer)))
    // Check native OS registry key first so emulated PowerShell 5.1 on Windows 11 ARM64 does not misreport AMD64.
    expect(script).toContain("SYSTEM\\CurrentControlSet\\Control\\Session Manager\\Environment")
    expect(script).toContain("PROCESSOR_ARCHITECTURE")
    expect(script).toContain("[Runtime.InteropServices.RuntimeInformation]::OSArchitecture")
    expect(script).toContain("$env:PROCESSOR_ARCHITEW6432")
    expect(script).toContain("'ARM64' { return 'arm64' }")
    expect(script).toContain('$script:HostId = "windows-${script:Arch}-msvc"')
    expect(script).toContain("os=windows&arch=${script:Arch}&package=cli-only$selectorQuery&offer=1")
    expect(script).toContain("os=windows&arch=${script:Arch}&package=windows-exe$selectorQuery&offer=1")
    expect(script).toContain("magnitude-cli-${script:HostId}.tar.gz")
    expect(script).not.toContain("arch=x64")
    expect(script).not.toContain("magnitude-cli-windows-x64-msvc.tar.gz")
  })
  it("retries transient Windows file locks on staging, target, and current swaps in install.ps1", async () => {
    const script = await Effect.runPromise(renderWindowsInstallationScript({ origin: "https://magnitude.dev", publisher: "Magnitude" }).pipe(Effect.provide(NodeContext.layer)))
    expect(script).toContain("function Invoke-WithFileLockRetry")
    expect(script).toContain("function Test-FileLockException")
    expect(script).toContain("Invoke-WithFileLockRetry { Move-Item -LiteralPath $script:Staging -Destination $target -ErrorAction Stop }")
    expect(script).toContain("Invoke-WithFileLockRetry { Remove-Item -LiteralPath $target -Recurse -Force -ErrorAction Stop }")
    expect(script).toContain("Stop any running Magnitude processes and run the installer again.")
  })
  it("passes --version=<ver> as a single argument to _verify-windows-installation for both CLI-only and desktop installs in install.ps1", async () => {
    const script = await Effect.runPromise(renderWindowsInstallationScript({ origin: "https://magnitude.dev", publisher: "Magnitude" }).pipe(Effect.provide(NodeContext.layer)))
    expect(script).toContain("function Get-VerifySelector")
    expect(script).toContain('return @("--version=$($script:RequestedVersion)")')
    expect(script).not.toMatch(/@\(\s*['"]--version['"]\s*,/)
    expect(script.match(/\$verifySelector = @\(Get-VerifySelector\)/g)).toHaveLength(2)
    expect(script).toContain("Invoke-InstallerProcess $staged (@('_verify-windows-installation', $offerPath, $archive) + $verifySelector + @('cli-only'))")
    expect(script).toContain("Invoke-InstallerProcess $verifier (@('_verify-windows-installation', $offerPath, $installer) + $verifySelector)")
  })
  it("grants SYSTEM and Administrators full control alongside the current user on the protected launcher directory in install.ps1", async () => {
    const script = await Effect.runPromise(renderWindowsInstallationScript({ origin: "https://magnitude.dev", publisher: "Magnitude" }).pipe(Effect.provide(NodeContext.layer)))
    expect(script).toContain("[Security.Principal.WellKnownSidType]::LocalSystemSid")
    expect(script).toContain("[Security.Principal.WellKnownSidType]::BuiltinAdministratorsSid")
    expect(script).toContain("$security.SetAccessRuleProtection($true, $false)")
    expect(script).toContain("FileSystemAccessRule($user, 'FullControl', 'ContainerInherit, ObjectInherit', 'None', 'Allow')")
    expect(script).toContain("FileSystemAccessRule($system, 'FullControl', 'ContainerInherit, ObjectInherit', 'None', 'Allow')")
    expect(script).toContain("FileSystemAccessRule($admins, 'FullControl', 'ContainerInherit, ObjectInherit', 'None', 'Allow')")
  })
  it("pins publisher configuration and emits valid shell syntax", async () => {
    const script = await Effect.runPromise(render())
    expect(script).not.toContain("@MAGNITUDE_")
    expect(script).toContain("origin='https://magnitude.dev'")
    expect(() => execFileSync("/bin/sh", ["-n"], { input: script })).not.toThrow()
  })
  it.each(["http://magnitude.dev", "https://magnitude.dev/path", "https://magnitude.dev';exit 0", "https://user@magnitude.dev"])(
    "rejects an unsafe origin before rendering", async origin => {
      expect(await Effect.runPromise(render(origin).pipe(Effect.isFailure))).toBe(true)
    })
  it("requires a concrete publisher identity", async () => {
    expect(await Effect.runPromise(render("https://magnitude.dev", "").pipe(Effect.isFailure))).toBe(true)
  })
})

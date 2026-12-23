import { NodeContext } from "@effect/platform-node"
import { Effect } from "effect"
import { createHash, generateKeyPairSync } from "node:crypto"
import { mkdtempSync, writeFileSync, mkdirSync, readFileSync, existsSync, rmSync, symlinkSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { spawnSync } from "node:child_process"
import { describe, expect, it } from "vitest"
import { signUpdateRelease } from "../../src/hosted-update/release"
import { renderUnixInstallationScript } from "./installation-scripts"
import { LINUX_GLIBC_MINIMUM } from "../../src/linux-package"

// The script selects its package manager by availability, so each case sees only its own.
const setsid = spawnSync("/bin/sh", ["-c", "command -v setsid"], { encoding: "utf8" }).stdout.trim()
const systemTools = ["awk", "date", "cat", "chmod", "cp", "cut", "getconf", "grep", "id", "kill", "mkdir", "mktemp", "openssl", "rm", "sed", "sha256sum", "sh", "sleep", "timeout", "tr", "uname", "wc"]
const resolvedTools = new Map<string, string>()
const resolveSystemTool = (tool: string): string => {
  const cached = resolvedTools.get(tool)
  if (cached !== undefined) return cached
  const found = spawnSync("/bin/sh", ["-c", `command -v ${tool}`], { encoding: "utf8" }).stdout.trim()
  resolvedTools.set(tool, found)
  return found
}
const managers = [
  { manager: "apt-get", package: "deb", receipt: /^update\n-o\nAPT::Update::Error-Mode=any\n-o\nDPkg::Lock::Timeout=300\ninstall\n-y\n-o\nDPkg::Lock::Timeout=300\n.*magnitude\.deb\n$/ },
  { manager: "pacman", package: "pacman", receipt: /^-Q\nmagnitude-desktop\n-U\n--noconfirm\n.*magnitude\.pacman\n-Q\nmagnitude-desktop\n$/ },
] as const

describe.skipIf(process.platform !== "linux").each(managers)("Linux installation shell verification with $manager", ({ manager, package: format, receipt: expected }) => {
  it.each(["valid", "valid-alpha", "signature", "digest", "architecture", "channel", "lock-released", "lock-stale"])("admits the package manager only for %s input", async scenario => {
    if (format === "pacman" && process.arch !== "x64") return
    if (format !== "pacman" && scenario.startsWith("lock-")) return
    const root = mkdtempSync(join(tmpdir(), "magnitude shell ' "))
    try {
      const bin = join(root, "bin"), tools = join(root, "tools")
      mkdirSync(bin)
      mkdirSync(tools)
      for (const tool of systemTools) {
        const found = resolveSystemTool(tool)
        if (found) symlinkSync(found, join(tools, tool))
      }
      const executable = (name: string, contents: string) => writeFileSync(join(bin, name), contents, { mode: 0o700 })
      // Only network and privileged package mutation are replaced; parsing and OpenSSL run natively.
      executable("curl", '#!/bin/sh\nwhile [ "$#" -gt 0 ]; do\n case "$1" in --output) output=$2; shift 2;; *) url=$1; shift;; esac\ndone\ncase "$url" in */api/installer?*"&offer=1") cp "$TEST_OFFER" "$output";; *) cp "$TEST_PACKAGE" "$output";; esac\n')
      // Like pacman, the stub refuses to install while db.lck exists.
      executable(manager, '#!/bin/sh\n[ "$1" != -U ] || [ ! -e "$TEST_DATABASE/db.lck" ] || exit 1\nprintf "%s\\n" "$@" >> "$TEST_APT_RECEIPT"\n')
      executable("pacman-conf", '#!/bin/sh\n[ "$*" = DBPath ] || exit 1\n: > "$TEST_DATABASE/seconds"\nprintf "%s/\\n" "$TEST_DATABASE"\n')
      // Seconds slept after the lock is looked up are counted instead of slept; progress reports sleep normally.
      executable("sleep", `#!/bin/sh\n[ "$1" = 1 ] && [ -e "$TEST_DATABASE/seconds" ] || exec "${resolveSystemTool("sleep")}" "$@"\necho >> "$TEST_DATABASE/seconds"\n${
        scenario === "lock-released" ? '[ "$(wc -l < "$TEST_DATABASE/seconds")" -lt 3 ] || rm -f "$TEST_DATABASE/db.lck"\n' : ""}`)
      const database = join(root, "pacman database"), lock = join(database, "db.lck")
      mkdirSync(database)
      if (scenario.startsWith("lock-")) writeFileSync(lock, "")
      // The installer runs apt-get through env to set a noninteractive frontend.
      executable("env", '#!/bin/sh\nwhile [ "$#" -gt 0 ]; do case "$1" in *=*) shift;; *) break;; esac; done\nexec "$@"\n')
      executable("sudo", '#!/bin/sh\ncase "$1" in -v|-n) exit 0;; esac\nexec "$@"\n')
      const keys = generateKeyPairSync("ed25519")
      const bytes = Buffer.from("verified package fixture")
      const packagePath = join(root, "package.deb"), offerPath = join(root, "offer.json"), receipt = join(root, "receipt")
      writeFileSync(packagePath, scenario === "digest" ? Buffer.from("modified package fixture") : bytes)
      const arch = process.arch === "arm64" ? "arm64" : "x64"
      const release = await Effect.runPromise(signUpdateRelease({ version: scenario === "channel" ? "0.1.6-beta.1" : scenario === "valid-alpha" ? "0.1.6-alpha.1" : "0.1.6",
        bytes: bytes.length, sha256: createHash("sha256").update(bytes).digest("hex") },
      { os: "linux", arch: scenario === "architecture" ? (arch === "arm64" ? "x64" : "arm64") : arch, package: format }, keys.privateKey))
      writeFileSync(offerPath, JSON.stringify({ release: scenario === "signature" ? { ...release, signature: "A".repeat(86) + "==" } : release,
        download: `https://github.com/magnitudedev/magnitude/releases/download/test/magnitude.${format}` }))
      const script = await Effect.runPromise(renderUnixInstallationScript({ origin: "https://magnitude.dev", appleTeam: "ABCDEFGHIJ",
        publicKey: keys.publicKey.export({ type: "spki", format: "pem" }).toString() }).pipe(Effect.provide(NodeContext.layer)))
      const isolated = script.replace("server_marker=/etc/magnitude/server", `server_marker="${join(root, "server")}"`)
      // setsid: no controlling terminal, as when an agent runs the installer.
      const args = scenario === "valid-alpha" ? ["--desktop", "--channel", "alpha"] : ["--desktop"]
      const result = spawnSync(setsid, ["-w", "/bin/sh", "-s", "--", ...args], { input: isolated, encoding: "utf8", timeout: 15000,
        env: { ...process.env, PATH: `${bin}:${tools}`, HOME: root, TEST_OFFER: offerPath, TEST_PACKAGE: packagePath, TEST_APT_RECEIPT: receipt, TEST_DATABASE: database } })
      if (scenario === "valid" || scenario === "valid-alpha" || scenario === "lock-released") {
        expect(result.status, result.stderr).toBe(0)
        expect(readFileSync(receipt, "utf8")).toMatch(expected)
        expect(result.stderr.includes("another pacman transaction")).toBe(scenario === "lock-released")
      } else if (scenario === "lock-stale") {
        expect(result.status).not.toBe(0)
        expect(result.stderr).toContain("could not be installed")
        expect(readFileSync(join(database, "seconds"), "utf8")).toHaveLength(300)
        expect(existsSync(lock)).toBe(true)
        expect(readFileSync(receipt, "utf8")).not.toContain("-U")
      } else {
        expect(result.status).not.toBe(0)
        expect(existsSync(receipt)).toBe(false)
      }
    } finally { rmSync(root, { recursive: true, force: true }) }
  }, 15_000)
})

describe.skipIf(process.platform !== "linux")("Linux installation shell architecture admission", () => {
  it("refuses pacman installation on ARM before downloading", () => {
    const root = mkdtempSync(join(tmpdir(), "magnitude-shell-arm-"))
    try {
      const bin = join(root, "bin")
      mkdirSync(bin)
      const executable = (name: string, contents: string) => writeFileSync(join(bin, name), contents, { mode: 0o700 })
      executable("uname", '#!/bin/sh\ncase "$1" in -m) echo aarch64;; *) echo Linux;; esac\n')
      executable("pacman", "#!/bin/sh\nexit 1\n")
      executable("curl", `#!/bin/sh\ntouch ${JSON.stringify(join(root, "downloaded"))}\nexit 1\n`)
      for (const tool of ["getconf", "openssl", "mktemp", "rm", "timeout"]) {
        const found = resolveSystemTool(tool)
        if (found) symlinkSync(found, join(bin, tool))
      }
      const script = readFileSync(join(import.meta.dirname, "../../resources/install.sh"), "utf8").replace("@MAGNITUDE_INSTALL_ORIGIN@", "https://magnitude.dev")
      // setsid: no controlling terminal, as when an agent runs the installer.
      const result = spawnSync(setsid, ["-w", "/bin/sh", "-s", "--", "--desktop"], { input: script, encoding: "utf8", timeout: 15000, env: { PATH: bin } })
      expect(result.status).not.toBe(0)
      expect(result.stderr).toContain("x86-64 only")
      expect(existsSync(join(root, "downloaded"))).toBe(false)
    } finally { rmSync(root, { recursive: true, force: true }) }
  }, 15_000)

  const refusal = (stubs: Readonly<Record<string, string>>, tools: readonly string[]) => {
    const root = mkdtempSync(join(tmpdir(), "magnitude-shell-refusal-"))
    try {
      const bin = join(root, "bin")
      mkdirSync(bin)
      const executable = (name: string, contents: string) => writeFileSync(join(bin, name), contents, { mode: 0o700 })
      for (const [name, contents] of Object.entries(stubs)) executable(name, contents)
      if (tools.includes("id") && !("id" in stubs)) executable("id", '#!/bin/sh\necho 1000\n')
      executable("curl", `#!/bin/sh\n: > ${JSON.stringify(join(root, "downloaded"))}\nexit 1\n`)
      executable("sudo", `#!/bin/sh\n: > ${JSON.stringify(join(root, "sudo"))}\nexit 1\n`)
      for (const tool of ["uname", "mktemp", "rm", ...tools]) {
        const found = resolveSystemTool(tool)
        if (found && !(tool in stubs) && !existsSync(join(bin, tool))) symlinkSync(found, join(bin, tool))
      }
      const script = readFileSync(join(import.meta.dirname, "../../resources/install.sh"), "utf8").replace("@MAGNITUDE_INSTALL_ORIGIN@", "https://magnitude.dev")
      const result = spawnSync(setsid, ["-w", "/bin/sh", "-s", "--", "--desktop"], { input: script, encoding: "utf8", timeout: 15000, env: { PATH: bin } })
      return { ...result, downloaded: existsSync(join(root, "downloaded")), sudo: existsSync(join(root, "sudo")) }
    } finally { rmSync(root, { recursive: true, force: true }) }
  }

  it("refuses a glibc below the packages' floor before sudo or downloading", () => {
    const result = refusal({ getconf: "#!/bin/sh\necho glibc 2.31\n", "apt-get": "#!/bin/sh\nexit 1\n" }, ["openssl", "timeout"])
    expect(result.status).not.toBe(0)
    expect(result.stderr).toContain(`needs glibc ${LINUX_GLIBC_MINIMUM} or later, and this system has glibc 2.31`)
    expect(result.downloaded || result.sudo).toBe(false)
  }, 15_000)

  it("admits the packages' glibc floor", () => {
    expect(readFileSync(join(import.meta.dirname, "../../resources/install.sh"), "utf8")).toContain(`\n  glibc_minimum=${LINUX_GLIBC_MINIMUM}\n`)
    const result = refusal({ getconf: `#!/bin/sh\necho glibc ${LINUX_GLIBC_MINIMUM}\n`, "apt-get": "#!/bin/sh\nexit 1\n" }, ["id", "openssl", "timeout"])
    expect(result.stderr).not.toContain("needs glibc")
    expect(result.sudo, result.stderr).toBe(true)
  }, 15_000)
})

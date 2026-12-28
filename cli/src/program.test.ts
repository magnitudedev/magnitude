import { CommanderError } from "@commander-js/extra-typings"
import { afterEach, describe, expect, it, vi } from "vitest"

const verifyInstallationDownload = vi.hoisted(() => vi.fn(async () => undefined))

// Root-relative path avoids Bun's relative vi.mock callsite resolution mismatch while remaining portable across Node and Bun.
vi.mock("/src/startup/verify-installation.ts", () => ({
  verifyInstallationDownload,
}))

import { createProgram } from "./program"
import { CLI_VERSION } from "./version"

describe("CLI root program option parsing", () => {
  afterEach(() => {
    verifyInstallationDownload.mockClear()
    vi.restoreAllMocks()
  })

  it.each([
    [
      "space-separated --version for CLI-only",
      ["_verify-windows-installation", "offer.json", "archive.tar.gz", "--version", "0.3.35", "cli-only"],
      { offer: "offer.json", artifact: "archive.tar.gz", version: "0.3.35", package: "cli-only" },
    ],
    [
      "space-separated --version for desktop (default windows-exe)",
      ["_verify-windows-installation", "offer.json", "magnitude-setup.exe", "--version", "0.3.35"],
      { offer: "offer.json", artifact: "magnitude-setup.exe", version: "0.3.35", package: "windows-exe" },
    ],
    [
      "equals-separated --version= for CLI-only",
      ["_verify-windows-installation", "offer.json", "archive.tar.gz", "--version=0.3.35", "cli-only"],
      { offer: "offer.json", artifact: "archive.tar.gz", version: "0.3.35", package: "cli-only" },
    ],
    [
      "equals-separated --version= for desktop (default windows-exe)",
      ["_verify-windows-installation", "offer.json", "magnitude-setup.exe", "--version=0.3.35"],
      { offer: "offer.json", artifact: "magnitude-setup.exe", version: "0.3.35", package: "windows-exe" },
    ],
    [
      "channel selector for CLI-only",
      ["_verify-windows-installation", "offer.json", "archive.tar.gz", "stable", "cli-only"],
      { offer: "offer.json", artifact: "archive.tar.gz", channel: "stable", package: "cli-only" },
    ],
    [
      "channel selector for desktop (default windows-exe)",
      ["_verify-windows-installation", "offer.json", "magnitude-setup.exe", "stable"],
      { offer: "offer.json", artifact: "magnitude-setup.exe", channel: "stable", package: "windows-exe" },
    ],
  ])("parses _verify-windows-installation with %s", async (_label, args, expected) => {
    const program = createProgram().exitOverride()
    await program.parseAsync(args, { from: "user" })
    expect(verifyInstallationDownload).toHaveBeenCalledTimes(1)
    expect(verifyInstallationDownload).toHaveBeenCalledWith(expected)
  })

  it.each([["--version"], ["-v"]])("prints the CLI version for root %s", async (flag) => {
    let stdout = ""
    vi.spyOn(process.stdout, "write").mockImplementation((chunk) => {
      stdout += String(chunk)
      return true
    })
    const program = createProgram().exitOverride()
    await program.parseAsync([flag], { from: "user" })
    expect(stdout).toBe(`${CLI_VERSION}\n`)
    expect(verifyInstallationDownload).not.toHaveBeenCalled()
  })

  it("does not let root --version swallow options passed to other subcommands", async () => {
    const program = createProgram()
    for (const command of [program, ...program.commands]) {
      command.exitOverride().configureOutput({ writeOut: () => {}, writeErr: () => {} })
    }
    const failure = await program.parseAsync(["status", "--version"], { from: "user" })
      .then(() => undefined, (error: unknown) => error)
    expect(failure).toBeInstanceOf(CommanderError)
    expect((failure as CommanderError).code).toBe("commander.unknownOption")
  })
})

import { spawn, spawnSync } from "node:child_process"
import { existsSync, mkdtempSync, readFileSync, rmSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { describe, expect, it, vi } from "vitest"
import { linuxRelaunchCommand } from "./linux-relaunch"

describe.skipIf(process.platform === "win32")("Linux relaunch", () => {
  it("starts the launcher with the arguments", () => {
    const { command, args } = linuxRelaunchCommand("/bin/echo", ["--background", "a b"])
    const result = spawnSync(command, args, { encoding: "utf8", input: "" })
    expect(result.stdout).toBe("--background a b\n")
  })
  it("waits for the relaunching process to exit, not for its pid to be free", async () => {
    const directory = mkdtempSync(join(tmpdir(), "magnitude-relaunch-"))
    const log = join(directory, "log")
    const module = join(import.meta.dirname, "linux-relaunch.ts")
    // The application: it relaunches, keeps running for a while, then exits.
    const application = `
      import { appendFileSync } from "node:fs"
      import { relaunchLinuxPackage } from ${JSON.stringify(module)}
      relaunchLinuxPackage("/bin/sh", ["-c", 'echo launched >> "$0"', ${JSON.stringify(log)}])
      setTimeout(() => { appendFileSync(${JSON.stringify(log)}, "exiting\\n"); process.exit() }, 300)`
    try {
      // Never reaped here, its pid stays taken after it exits, as a reused one would.
      spawn("/bin/sh", ["-c", '"$0" "$@" & exec sleep 5', process.execPath, "--input-type=module", "-e", application], { stdio: "ignore" }).unref()
      await vi.waitFor(() => expect(existsSync(log) && readFileSync(log, "utf8")).toBe("exiting\nlaunched\n"), { timeout: 4000 })
    } finally {
      rmSync(directory, { recursive: true, force: true })
    }
  })
})

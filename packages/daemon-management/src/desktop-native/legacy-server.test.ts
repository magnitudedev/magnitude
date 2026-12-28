import { spawnSync } from "node:child_process"
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { afterEach, beforeEach, describe, expect, it } from "vitest"
import { legacyServerUnit, LEGACY_SERVER_HOME, LEGACY_SERVER_MARKER } from "./legacy-server"

const setting = (name: string) => legacyServerUnit.match(new RegExp(`^${name}=(.*)$`, "m"))![1]!

describe.skipIf(process.platform === "win32")("converted server unit", () => {
  let root: string
  const marker = () => join(root, "marker")
  const start = () => spawnSync("/bin/sh", ["-c", setting("ExecStart").replaceAll(LEGACY_SERVER_MARKER, marker()).replaceAll(LEGACY_SERVER_HOME, root)], { encoding: "utf8" })

  beforeEach(() => {
    root = mkdtempSync(join(tmpdir(), "magnitude-converted-"))
    mkdirSync(join(root, ".magnitude/bin"), { recursive: true })
    writeFileSync(join(root, ".magnitude/bin/magnitude"), "#!/bin/sh\necho \"ran $*\"\nexit 1\n", { mode: 0o755 })
  })
  afterEach(() => rmSync(root, { recursive: true, force: true }))

  it("ends in a status systemd does not restart while the conversion is unfinished", () => {
    writeFileSync(marker(), "")
    const { status, stdout, stderr } = start()
    expect(stdout).toBe("")
    expect(stderr).toContain("sudo systemctl restart magnitude")
    expect(setting("RestartPreventExitStatus").split(" ")).toContain(String(status))
  })

  it("serves once converted, and a server that fails is restarted", () => {
    const { status, stdout } = start()
    expect(stdout).toBe("ran serve\n")
    expect(setting("Restart")).toBe("always")
    expect(setting("RestartPreventExitStatus").split(" ")).not.toContain(String(status))
  })
})

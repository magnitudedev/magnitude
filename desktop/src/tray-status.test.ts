import { mkdtempSync, rmSync, writeFileSync } from "node:fs"
import { createRequire } from "node:module"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { Effect, Option } from "effect"
import { afterEach, describe, expect, it } from "vitest"
import { loadMacTray } from "./tray-status"

const requireAddon = createRequire(import.meta.url)
const tempDirs: string[] = []
const makeFixtureAddon = (source: string) => {
  const dir = mkdtempSync(join(tmpdir(), "magnitude-tray-status-test-"))
  tempDirs.push(dir)
  const file = join(dir, "tray-status.cjs")
  writeFileSync(file, source, "utf8")
  return file
}

afterEach(() => {
  while (tempDirs.length > 0) rmSync(tempDirs.pop()!, { recursive: true, force: true })
})

describe("loadMacTray", () => {
  it.skipIf(process.platform !== "darwin")("degrades to none when a stale addon omits setMainWindowOpen", async () => {
    const addon = makeFixtureAddon(`
      let configured = false;
      module.exports = {
        configureTrayStatus() { configured = true; },
        expectTrayStatus() {},
        updateTrayStatus() {},
        wasConfigured() { return configured; },
      };
    `)
    const tray = await Effect.runPromise(loadMacTray(addon))
    expect(Option.isNone(tray)).toBe(true)
    expect((requireAddon(addon) as { wasConfigured: () => boolean }).wasConfigured()).toBe(false)
  })

  it.skipIf(process.platform !== "darwin")("loads and forwards calls when all required bindings exist", async () => {
    const addon = makeFixtureAddon(`
      const calls = [];
      module.exports = {
        calls,
        setMainWindowOpen(open) { calls.push(["setMainWindowOpen", open]); },
        configureTrayStatus(phases) { calls.push(["configureTrayStatus", phases]); },
        expectTrayStatus(index) { calls.push(["expectTrayStatus", index]); },
        updateTrayStatus(model, phase, fraction, text) { calls.push(["updateTrayStatus", model, phase, fraction, text]); },
      };
    `)
    const tray = await Effect.runPromise(loadMacTray(addon))
    expect(Option.isSome(tray)).toBe(true)
    if (Option.isSome(tray)) {
      tray.value.setMainWindowOpen(true)
      tray.value.expect(2)
      tray.value.present({ model: "Qwen", phase: "Loaded", detail: { _tag: "Memory", text: "4.2 GB" } })
    }
    expect((requireAddon(addon) as { calls: unknown[] }).calls).toEqual([
      ["configureTrayStatus", expect.any(Array)],
      ["setMainWindowOpen", true],
      ["expectTrayStatus", 2],
      ["updateTrayStatus", "Qwen", "Loaded", null, "4.2 GB"],
    ])
  })
})

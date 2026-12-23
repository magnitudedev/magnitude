import { CommandExecutor } from "@effect/platform"
import { BunFileSystem } from "@effect/platform-bun"
import { Effect, Option } from "effect"
import { createHash, generateKeyPairSync } from "node:crypto"
import { mkdtemp, rm } from "node:fs/promises"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { fileURLToPath } from "node:url"
import { nativeHostLayerFromLoader } from "../desktop-native/index"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { signUpdateRelease } from "../../../release/src/hosted-update/release"
import { PreparedUpdateStore } from "../desktop-native/prepared-update"
import { WindowsInstallerVerifier } from "../desktop-native/windows-update-signature"
import {
  WINDOWS_INSTALLER_EXIT_ACCESS_DENIED,
  WINDOWS_INSTALLER_EXIT_DISK_FULL,
  WINDOWS_INSTALLER_EXIT_FILES_IN_USE,
  WINDOWS_INSTALLER_EXIT_INVALID_INSTALLATION,
} from "../desktop-native/windows-update-handoff"
import { completeWindowsForegroundUpdate } from "./windows-foreground-update"

const events: string[] = []
const test = it.runIf(process.platform === "win32")
const keys = generateKeyPairSync("ed25519")
const release = await Effect.runPromise(signUpdateRelease({ version: "0.1.6", bytes: 1,
  sha256: createHash("sha256").update("x").digest("hex") }, { os: "windows", arch: "x64", package: "windows-exe" }, keys.privateKey))
beforeEach(() => { events.length = 0; vi.spyOn(process, "chdir").mockImplementation(() => {}) })
afterEach(() => vi.restoreAllMocks())
const run = async (options: { attempted?: boolean; installerCode?: number; version?: string } = {}) => {
  const root = await mkdtemp(join(tmpdir(), "magnitude-windows-foreground-"))
  const locks = new Set<string>()
  const host = nativeHostLayerFromLoader(() => ({
    acquireLock: (path: string) => {
      if (locks.has(path)) return null
      locks.add(path)
      events.push(path.endsWith("application.lock") ? "owner acquired" : "installation acquired")
      return { path }
    },
    releaseLock: ({ path }: { path: string }) => {
      locks.delete(path)
      events.push(path.endsWith("application.lock") ? "owner released" : "installation released")
    },
  }))
  const step = (event: string) => Effect.sync(() => { events.push(event) })
  const store = PreparedUpdateStore.of({
    read: Effect.succeed(Option.some({ release, from: Option.none(), installation: options.attempted ? { _tag: "Attempted" } : { _tag: "Unattempted" } })),
    verify: () => step("verify").pipe(Effect.as("installer.exe")), recordAttempt: () => step("attempt"),
    recordFailure: () => step("failure"), complete: () => step("complete"), discard: step("discard"), removeAbandonedTransfers: Effect.void, outcome: Effect.succeed(Option.none()), previousVersion: Effect.succeed(Option.none()), recordOutcome: () => Effect.void, markOutcomeReported: Effect.void, hold: Effect.succeed(Option.none()), recordHold: () => Effect.void, releaseHold: Effect.void,
    prepare: () => Effect.die("Unexpected download"),
  })
  return Effect.runPromise(completeWindowsForegroundUpdate({ resources: fileURLToPath(new URL("../../dist/native/win32-x64", import.meta.url)), dataDirectory: root,
    stateDirectory: join(root, "state"), version: "0.1.5" }).pipe(
    Effect.provideService(PreparedUpdateStore, store), Effect.provideService(WindowsInstallerVerifier, { verify: () => step("publisher") }),
    Effect.provideService(CommandExecutor.CommandExecutor, {
      ...CommandExecutor.makeExecutor(() => Effect.die("Unexpected start")),
      exitCode: command => Effect.sync(() => {
        expect(command._tag === "StandardCommand" && command.command).toBe("installer.exe")
        expect(events).toContain("owner released")
        expect(locks.has(join(root, "state/update-installation.lock"))).toBe(true)
        events.push("installer")
        return CommandExecutor.ExitCode(options.installerCode ?? 0)
      }),
      string: () => step("version").pipe(Effect.as(options.version ?? "0.1.6\n")),
    }), Effect.provide(host), Effect.provide(BunFileSystem.layer), Effect.either)).finally(() => rm(root, { recursive: true, force: true }))
}
test("releases application ownership while retaining installation admission through completion", async () => {
  expect(await run()).toMatchObject({ _tag: "Right", right: true })
  expect(events).toEqual(["owner acquired", "installation acquired", "verify", "publisher", "attempt", "owner released", "installer", "version", "complete", "installation released"])
})
test("permits an explicit retry of an attempted preparation", async () => {
  expect(await run({ attempted: true })).toMatchObject({ _tag: "Right", right: true })
})
test.each([
  { installerCode: 1, expectedMessage: "The Windows installer could not finish. Retry with `magnitude update install`." },
  { installerCode: WINDOWS_INSTALLER_EXIT_DISK_FULL, expectedMessage: "Not enough free disk space to install the application update. Free up disk space and try again." },
  { installerCode: WINDOWS_INSTALLER_EXIT_FILES_IN_USE, expectedMessage: "Could not replace the existing Magnitude files because another program is using them. Close Magnitude and try again." },
  { installerCode: WINDOWS_INSTALLER_EXIT_INVALID_INSTALLATION, expectedMessage: "Could not update Magnitude because the installation folder contains unexpected or modified files. Move any personal files or models out of the installation folder, or reinstall Magnitude." },
  { installerCode: WINDOWS_INSTALLER_EXIT_ACCESS_DENIED, expectedMessage: "Could not update Magnitude because access to the installation folder or registration was denied. Check folder permissions or reinstall Magnitude." },
  { version: "0.1.5", expectedMessage: "The installed application does not report the prepared update version. Retry the installation." },
])("retains failed preparation instead of continuing: %j", async options => {
  const result = await run(options)
  expect(result).toMatchObject({ _tag: "Left", left: { message: options.expectedMessage } })
  expect(events).toContain("failure")
  expect(events).not.toContain("complete")
  expect(events).not.toContain("discard")
  expect(events.at(-1)).toBe("installation released")
})

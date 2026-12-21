import { CommandExecutor } from "@effect/platform"
import { Effect, Layer, Option, Schema } from "effect"
import { EventEmitter } from "node:events"
import { spawn } from "node:child_process"
import { PassThrough, Writable } from "node:stream"
import { afterEach, describe, expect, it, vi } from "vitest"
import { UpdateRelease } from "@magnitudedev/release/hosted-update"
import {
  completeWindowsUpdateHandoff,
  readLastWindowsInstallerDetail,
  startWindowsUpdateHandoff,
  WindowsUpdateHandoffRequest,
  relaunchWindowsAfterUpdate,
  WINDOWS_INSTALLER_EXIT_ACCESS_DENIED,
  WINDOWS_INSTALLER_EXIT_INVALID_INSTALLATION,
  WINDOWS_INSTALLER_EXIT_FILES_IN_USE,
  WINDOWS_INSTALLER_EXIT_UNSUPPORTED_ARCH,
  WINDOWS_INSTALLER_EXIT_PATH_CONFLICT,
  WINDOWS_INSTALLER_EXIT_DISK_FULL,
} from "./windows-update-handoff"

import { PreparedUpdate } from "./prepared-update"
import { BunContext } from "@effect/platform-bun"
import { unixPrivateFilePermissions } from "./private-files"
import { mkdtemp, mkdir, readFile, writeFile, rm } from "node:fs/promises"
import { tmpdir } from "node:os"
import { join } from "node:path"

vi.mock("node:child_process", () => ({ spawn: vi.fn() }))
afterEach(() => { vi.unstubAllGlobals(); vi.clearAllMocks() })
const request: WindowsUpdateHandoffRequest = {
  stateDirectory: "C:\\Users\\tester\\Magnitude",
  helperDirectory: "C:\\Users\\tester\\Magnitude\\update-helpers\\helper-12345678-1234-1234-1234-123456789abc",
  applicationPath: "C:\\Users\\tester\\AppData\\Local\\Programs\\Magnitude\\Magnitude.exe",
  dataDirectory: "C:\\Users\\tester\\.magnitude", continuation: { _tag: "Desktop", showWindow: false },
  release: Schema.decodeUnknownSync(UpdateRelease)({ version: "2.0.0", bytes: 1, sha256: "a".repeat(64), signature: "A".repeat(86) + "==" }),
}
it("leaves caller continuation to the invoking command without launching Desktop", async () => {
  await Effect.runPromise(relaunchWindowsAfterUpdate({ ...request, continuation: { _tag: "Caller" } }))
  expect(spawn).not.toHaveBeenCalled()
})

describe("Windows update handoff", () => {
  it.each([
    { helperDirectory: "C:\\unrelated\\helper-12345678-1234-1234-1234-123456789abc" },
    { helperDirectory: request.helperDirectory + "\\..\\other" },
    { applicationPath: "\\\\server\\share\\Magnitude.exe" },
    { applicationPath: "C:\\Windows\\cmd.exe" },
    { ownerPid: 0 },
    { ownerPid: -1 },
  ])("rejects an unrelated or redirected handoff path", change => {
    expect(Schema.decodeUnknownEither(WindowsUpdateHandoffRequest)({ ...request, ...change })._tag).toBe("Left")
  })
  it("accepts an optional positive ownerPid for OS process-exit synchronization", () => {
    expect(Schema.decodeUnknownEither(WindowsUpdateHandoffRequest)({ ...request, ownerPid: 4242 })._tag).toBe("Right")
  })
  it("waits for helper readiness while keeping the owner's lifetime pipe open", async () => {
    const stdout = new PassThrough()
    const chunks: Buffer[] = []
    const stdin = new Writable({ write(chunk, _, done) { chunks.push(Buffer.from(chunk)); done(); queueMicrotask(() => stdout.write("ready\n")) } })
    vi.mocked(spawn).mockImplementation(() => {
      const child = Object.assign(new EventEmitter(), { stdin, stdout, kill: vi.fn(), unref: vi.fn() })
      queueMicrotask(() => child.emit("spawn"))
      return child as unknown as ReturnType<typeof spawn>
    })
    await Effect.runPromise(startWindowsUpdateHandoff(request))
    expect(stdin.writableEnded).toBe(false)
    expect(Schema.decodeUnknownSync(Schema.parseJson(WindowsUpdateHandoffRequest))(Buffer.concat(chunks).toString())).toEqual(request)
    expect(vi.mocked(spawn).mock.calls[0]?.slice(0, 2)).toEqual([`${request.helperDirectory}\\magnitude.exe`, ["_complete-windows-application-update"]])
    expect(vi.mocked(spawn).mock.calls[0]?.[2]?.cwd).toBe(request.helperDirectory)
    stdin.destroy(); stdout.destroy()
  })
  it("retires an unready helper on cancellation", async () => {
    const stdin = new Writable({ write(_, __, done) { done() } })
    const stdout = new PassThrough()
    const kill = vi.fn()
    vi.mocked(spawn).mockImplementation(() => {
      const child = Object.assign(new EventEmitter(), { stdin, stdout, kill, unref: vi.fn() })
      queueMicrotask(() => child.emit("spawn"))
      return child as unknown as ReturnType<typeof spawn>
    })
    await Effect.runPromise(startWindowsUpdateHandoff(request).pipe(Effect.timeoutOption("20 millis")))
    expect(kill).toHaveBeenCalledOnce()
    expect(stdin.destroyed).toBe(true)
    expect(stdout.destroyed).toBe(true)
  })
  it.each([
    { code: 0, expectedReason: undefined },
    { code: 1, expectedReason: "The application update installer could not finish. Check for updates to retry." },
    { code: WINDOWS_INSTALLER_EXIT_DISK_FULL, expectedReason: "Not enough free disk space to install the application update. Free up disk space and try again." },
    { code: WINDOWS_INSTALLER_EXIT_FILES_IN_USE, expectedReason: "Could not replace the existing Magnitude files because another program is using them. Close Magnitude and try again." },
    { code: WINDOWS_INSTALLER_EXIT_INVALID_INSTALLATION, expectedReason: "Could not update Magnitude because the installation folder contains unexpected or modified files. Move any personal files or models out of the installation folder, or reinstall Magnitude." },
    { code: WINDOWS_INSTALLER_EXIT_ACCESS_DENIED, expectedReason: "Could not update Magnitude because access to the installation folder or registration was denied. Check folder permissions or reinstall Magnitude." },
    { code: WINDOWS_INSTALLER_EXIT_UNSUPPORTED_ARCH, expectedReason: "This update installer does not match your Windows device architecture. Download the matching installer from magnitude.dev/download." },
    { code: WINDOWS_INSTALLER_EXIT_PATH_CONFLICT, expectedReason: "Could not install Magnitude because the destination folder or shortcut conflicts with an existing installation. Uninstall the previous copy or reinstall Magnitude." },
  ])("records installer exit $code before relaunch and leaves helper cleanup to the new desktop", async ({ code, expectedReason }) => {
    const directory = await mkdtemp(join(tmpdir(), "windows-update-result-"))
    const attempt = { ...request, dataDirectory: directory }
    await mkdir(join(directory, "updates"))
    await writeFile(join(directory, "updates", "update.json"), Schema.encodeSync(Schema.parseJson(PreparedUpdate))({ release: request.release, from: Option.none(), installation: { _tag: "Attempted" } }))
    vi.stubGlobal("process", { ...process, platform: "win32", execPath: `${request.helperDirectory}\\magnitude.exe` })
    const events: string[] = []
    vi.mocked(spawn).mockImplementation(() => {
      events.push("relaunch")
      const child = Object.assign(new EventEmitter(), { unref: vi.fn() })
      queueMicrotask(() => child.emit("spawn"))
      return child as unknown as ReturnType<typeof spawn>
    })
    const executor = CommandExecutor.makeExecutor(() => Effect.die("Unexpected process"))
    await Effect.runPromise(completeWindowsUpdateHandoff(attempt).pipe(
      Effect.provideService(CommandExecutor.CommandExecutor, { ...executor, exitCode: command => Effect.sync(() => {
        expect(command._tag === "StandardCommand" && command.command).toBe(`${directory.replaceAll("/", "\\")}\\updates\\magnitude-setup.exe`)
        expect(command._tag === "StandardCommand" && command.args).toEqual(["/S"])
        events.push("installer exited")
        return CommandExecutor.ExitCode(code)
      }) }),

      Effect.provide(unixPrivateFilePermissions.pipe(Layer.provideMerge(BunContext.layer))),
    ))
    expect(events).toEqual(["installer exited"])
    const saved = Schema.decodeUnknownSync(Schema.parseJson(PreparedUpdate))(await readFile(join(directory, "updates", "update.json"), "utf8"))
    expect(saved.installation._tag).toBe(code === 0 ? "Attempted" : "Failed")
    if (saved.installation._tag === "Failed") {
      expect(saved.installation.kind).toBe("install")
      expect(saved.installation.reason).toBe(expectedReason)
    }
    const updateLog = await readFile(join(directory, "logs", "update.log"), "utf8")
    expect(updateLog).toContain(`installer exited version=${request.release.version} code=${code}`)
    await rm(directory, { recursive: true, force: true })
    await Effect.runPromise(relaunchWindowsAfterUpdate(request))
    expect(vi.mocked(spawn).mock.calls[0]?.slice(0, 2)).toEqual([request.applicationPath, ["--background"]])
    expect(vi.mocked(spawn).mock.calls[0]?.[2]?.cwd).toBe(tmpdir())
  })

  it("enriches silent installer failure reason with the latest installer detail from update.log", async () => {
    const directory = await mkdtemp(join(tmpdir(), "windows-update-detail-"))
    const attempt = { ...request, dataDirectory: directory }
    await mkdir(join(directory, "updates"))
    await writeFile(join(directory, "updates", "update.json"), Schema.encodeSync(Schema.parseJson(PreparedUpdate))({ release: request.release, from: Option.none(), installation: { _tag: "Attempted" } }))
    vi.stubGlobal("process", { ...process, platform: "win32", execPath: `${request.helperDirectory}\\magnitude.exe` })
    const executor = CommandExecutor.makeExecutor(() => Effect.die("Unexpected process"))
    await Effect.runPromise(completeWindowsUpdateHandoff(attempt).pipe(
      Effect.provideService(CommandExecutor.CommandExecutor, { ...executor, exitCode: () => Effect.promise(async () => {
        const logPath = join(directory, "logs", "update.log")
        const prior = await readFile(logPath, "utf8")
        await writeFile(logPath, `${prior}2026-12-21T11:28:37.387Z [installer] version=${request.release.version} instdir="D:\\Magnitude" step=ValidateOwnedInstallation code=13 detail="unexpected directory: models"\r\n`, "utf8")
        return CommandExecutor.ExitCode(WINDOWS_INSTALLER_EXIT_INVALID_INSTALLATION)
      }) }),
      Effect.provide(unixPrivateFilePermissions.pipe(Layer.provideMerge(BunContext.layer))),
    ))
    const detail = await Effect.runPromise(readLastWindowsInstallerDetail(directory, request.release.version))
    expect(detail).toEqual(Option.some("unexpected directory: models"))
    const saved = Schema.decodeUnknownSync(Schema.parseJson(PreparedUpdate))(await readFile(join(directory, "updates", "update.json"), "utf8"))
    expect(saved.installation._tag).toBe("Failed")
    if (saved.installation._tag === "Failed") {
      expect(saved.installation.reason).toContain("unexpected directory: models")
    }
    await rm(directory, { recursive: true, force: true })
  })
})

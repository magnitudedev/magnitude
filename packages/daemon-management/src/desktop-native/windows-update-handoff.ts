import { UpdateContinuation } from "../application-update/update-continuation"
import { Command, CommandExecutor } from "@effect/platform"
import { Effect, Option, Schema } from "effect"
import { spawn } from "node:child_process"
import { appendFile, mkdir, readFile, stat, writeFile } from "node:fs/promises"
import { tmpdir } from "node:os"
import { join, win32 } from "node:path"
import { recordPreparedUpdateFailure } from "./prepared-update"
import { UpdateRelease } from "@magnitudedev/release/hosted-update"
import { WindowsProcessId } from "@magnitudedev/utils/windows-native"

/** Win32 error codes preserved by `desktop.nsi` for actionable silent-update diagnostics. */
export const WINDOWS_INSTALLER_EXIT_ACCESS_DENIED = 5
export const WINDOWS_INSTALLER_EXIT_INVALID_INSTALLATION = 13
export const WINDOWS_INSTALLER_EXIT_FILES_IN_USE = 32
export const WINDOWS_INSTALLER_EXIT_UNSUPPORTED_ARCH = 50
export const WINDOWS_INSTALLER_EXIT_PATH_CONFLICT = 80
export const WINDOWS_INSTALLER_EXIT_DISK_FULL = 112

const MAX_UPDATE_LOG_BYTES = 2 * 1024 * 1024

/** Best-effort structured log written beside desktop.log/service.log in `<dataDirectory>/logs/update.log`. */
export const appendWindowsUpdateLog = (dataDirectory: string, message: string): Effect.Effect<void> =>
  Effect.tryPromise(async () => {
    const logsDirectory = join(dataDirectory, "logs")
    const logPath = join(logsDirectory, "update.log")
    await mkdir(logsDirectory, { recursive: true })
    const line = `${new Date().toISOString()} [handoff] ${message.replace(/[\r\n]+/g, " ")}\n`
    const existing = await stat(logPath).catch(() => null)
    if (existing && existing.size > MAX_UPDATE_LOG_BYTES) {
      await writeFile(logPath, line, "utf8")
    } else {
      await appendFile(logPath, line, "utf8")
    }
  }).pipe(Effect.ignore)

/**
 * Best-effort extraction of the most recent `[installer]` diagnostic `detail="..."` written
 * by `MagnitudeInstallGuard.dll` for `version` after the latest handoff invocation marker.
 */
export const readLastWindowsInstallerDetail = (dataDirectory: string, version: string): Effect.Effect<Option.Option<string>> =>
  Effect.tryPromise(async () => {
    const content = await readFile(join(dataDirectory, "logs", "update.log"), "utf8")
    const lines = content.split(/\r?\n/)
    const versionToken = `version=${version} `
    for (let i = lines.length - 1; i >= 0; --i) {
      const line = lines[i]!
      if (line.includes("[handoff] invoking ") && line.includes(versionToken)) break
      if (!line.includes("[installer]") || !line.includes(versionToken) || line.includes("code=0")) continue
      const match = / detail="([^"]+)"/.exec(line)
      if (match?.[1] && match[1].trim().length > 0) return Option.some(match[1].trim())
    }
    return Option.none<string>()
  }).pipe(Effect.orElseSucceed(() => Option.none<string>()))

const withDetail = (message: string, detail?: string): string => {
  const trimmed = detail?.trim()
  if (!trimmed) return message
  const dot = message.indexOf(". ")
  if (dot > 0) return `${message.slice(0, dot)} (${trimmed})${message.slice(dot)}`
  return `${message} (${trimmed})`
}

export const windowsInstallerFailureMessage = (code: number, fallback: string, detail?: string): string => {
  switch (code) {
    case WINDOWS_INSTALLER_EXIT_DISK_FULL:
      return withDetail("Not enough free disk space to install the application update. Free up disk space and try again.", detail)
    case WINDOWS_INSTALLER_EXIT_FILES_IN_USE:
      return withDetail("Could not replace the existing Magnitude files because another program is using them. Close Magnitude and try again.", detail)
    case WINDOWS_INSTALLER_EXIT_INVALID_INSTALLATION:
      return withDetail("Could not update Magnitude because the installation folder contains unexpected or modified files. Move any personal files or models out of the installation folder, or reinstall Magnitude.", detail)
    case WINDOWS_INSTALLER_EXIT_ACCESS_DENIED:
      return withDetail("Could not update Magnitude because access to the installation folder or registration was denied. Check folder permissions or reinstall Magnitude.", detail)
    case WINDOWS_INSTALLER_EXIT_UNSUPPORTED_ARCH:
      return withDetail("This update installer does not match your Windows device architecture. Download the matching installer from magnitude.dev/download.", detail)
    case WINDOWS_INSTALLER_EXIT_PATH_CONFLICT:
      return withDetail("Could not install Magnitude because the destination folder or shortcut conflicts with an existing installation. Uninstall the previous copy or reinstall Magnitude.", detail)
    default:
      return withDetail(fallback, detail)
  }
}

const absolutePath = Schema.NonEmptyString.pipe(Schema.filter(path => win32.isAbsolute(path)
  && win32.resolve(path) === path && !path.startsWith("\\\\") && !path.includes("\0")))
export const WindowsUpdateHandoffRequest = Schema.Struct({
  stateDirectory: absolutePath,
  helperDirectory: absolutePath,
  applicationPath: absolutePath,
  dataDirectory: absolutePath,
  ownerPid: Schema.optional(WindowsProcessId),
  release: UpdateRelease,
  continuation: UpdateContinuation,
}).pipe(Schema.filter(request => win32.dirname(request.helperDirectory) === win32.join(request.stateDirectory, "update-helpers")
  && /^helper-[a-f0-9-]{36}$/.test(win32.basename(request.helperDirectory))
  && win32.basename(request.applicationPath) === "Magnitude.exe"))
export type WindowsUpdateHandoffRequest = typeof WindowsUpdateHandoffRequest.Type
export class WindowsUpdateHandoffFailed extends Schema.TaggedError<WindowsUpdateHandoffFailed>()("WindowsUpdateHandoffFailed", {
  message: Schema.String,
}) {}
const failed = () => new WindowsUpdateHandoffFailed({ message: "Could not start the application update installer." })

/** The copied CLI survives replacement; its stdin remains open until the desktop exits. */
export const startWindowsUpdateHandoff = (request: WindowsUpdateHandoffRequest) =>
  Schema.encode(Schema.parseJson(WindowsUpdateHandoffRequest))(request).pipe(Effect.mapError(failed), Effect.flatMap(payload => Effect.async<void, WindowsUpdateHandoffFailed>(resume => {
    const helper = spawn(win32.join(request.helperDirectory, "magnitude.exe"), ["_complete-windows-application-update"], {
      cwd: request.helperDirectory, detached: true, windowsHide: true, stdio: ["pipe", "pipe", "ignore"],
    })
    let admitted = false
    const fail = () => {
      if (admitted) return
      helper.kill()
      resume(Effect.fail(failed()))
    }
    helper.once("error", fail)
    helper.once("exit", fail)
    helper.stdin!.on("error", fail)
    helper.stdout!.on("error", fail)
    let acknowledgement = ""
    helper.stdout!.on("data", (bytes: Buffer) => {
      acknowledgement += bytes.toString("utf8")
      if (acknowledgement === "ready\n") {
        admitted = true
        helper.removeListener("exit", fail)
        helper.unref()
        resume(Effect.void)
      } else if (acknowledgement.length >= 6) fail()
    })
    helper.once("spawn", () => helper.stdin!.write(`${payload}\n`, error => { if (error) fail() }))
    return Effect.sync(() => { helper.kill(); helper.stdin!.destroy(); helper.stdout!.destroy() })
  })), Effect.timeoutFail({ duration: "10 seconds", onTimeout: failed }))

/** Per-user installation needs no elevation. Installer exit, not spawn, is the completion boundary. */
export const completeWindowsUpdateHandoff = (request: WindowsUpdateHandoffRequest) => Effect.gen(function* () {
  if (process.platform !== "win32" || win32.resolve(process.execPath) !== win32.join(request.helperDirectory, "magnitude.exe")) {
    return yield* failed()
  }
  const installerPath = win32.join(request.dataDirectory, "updates", "magnitude-setup.exe")
  yield* appendWindowsUpdateLog(request.dataDirectory, `invoking silent installer version=${request.release.version} path="${installerPath}"`)
  const executor = yield* CommandExecutor.CommandExecutor
  const result = yield* executor.exitCode(Command.make(installerPath, "/S")
    .pipe(Command.workingDirectory(request.helperDirectory))).pipe(Effect.either)
  const installerDetail = result._tag === "Right" && result.right !== 0
    ? Option.getOrUndefined(yield* readLastWindowsInstallerDetail(request.dataDirectory, request.release.version))
    : undefined
  const error = result._tag === "Left" ? Option.some("The application update installer could not be started.")
    : result.right === 0 ? Option.none<string>()
    : Option.some(windowsInstallerFailureMessage(result.right, "The application update installer could not finish. Check for updates to retry.", installerDetail))
  if (result._tag === "Left") {
    yield* appendWindowsUpdateLog(request.dataDirectory, `installer spawn failed version=${request.release.version} error="${String(result.left)}"`)
  } else {
    yield* appendWindowsUpdateLog(request.dataDirectory, `installer exited version=${request.release.version} code=${result.right}`)
  }
  if (Option.isSome(error)) {
    yield* appendWindowsUpdateLog(request.dataDirectory, `recording install failure version=${request.release.version} reason="${error.value}"`)
    yield* recordPreparedUpdateFailure(request.dataDirectory, request.release, "install", error.value)
  }
}).pipe(Effect.mapError(failed))

/** Called only after the helper releases its native installation lease. */
export const relaunchWindowsAfterUpdate = (request: WindowsUpdateHandoffRequest) => {
  const continuation = request.continuation
  if (continuation._tag === "Caller") return Effect.void
  return Effect.async<void, WindowsUpdateHandoffFailed>(resume => {
    // Not windowsHide: Windows applies a hidden start to the app's first shown window, leaving it tray-only.
    // Never use the installation directory as cwd, or detached children inherit a non-deletable handle to it.
    const application = spawn(request.applicationPath, continuation.showWindow ? [] : ["--background"], {
      cwd: tmpdir(), detached: true, stdio: "ignore",
    })
    application.once("error", () => resume(Effect.fail(failed())))
    application.once("spawn", () => { application.unref(); resume(Effect.void) })
})
}

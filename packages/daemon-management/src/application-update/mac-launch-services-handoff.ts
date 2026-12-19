import { execFile } from "node:child_process"
import { Effect, Option } from "effect"
import type { ApplicationUpdateState } from "@magnitudedev/sdk/desktop-host"
import { launchdGuiDomainIsAbsent } from "../desktop-native/launchd-gui-domain"
import { ApplicationUpdateFailed } from "./application-update"

export const MAC_INSTALL_PREPARED_UPDATE_ARG = "--install-prepared-update"

const HANDOFF_ENV_KEYS = [
  "MAGNITUDE_DEV_DATA_DIR",
  "MAGNITUDE_DESKTOP_STATE_DIR",
  "MAGNITUDE_DEV_PORT",
  "MAGNITUDE_PORT",
] as const

export interface MacHandoffCommandResult {
  readonly code: number
  readonly stdout: string
  readonly stderr: string
}

export type MacHandoffCommandRunner = (
  executable: string,
  args: readonly string[],
  timeoutMilliseconds: number,
) => Effect.Effect<Option.Option<MacHandoffCommandResult>>

export type MacLaunchServicesHandoffResult =
  | { readonly _tag: "Completed" }
  | { readonly _tag: "Fallback" }

const defaultCommandRunner: MacHandoffCommandRunner = (executable, args, timeoutMilliseconds) =>
  Effect.async<Option.Option<MacHandoffCommandResult>>(resume => {
    const child = execFile(
      executable,
      [...args],
      { encoding: "utf8", timeout: timeoutMilliseconds, maxBuffer: 256 * 1024, env: { ...process.env, LC_ALL: "C" } },
      (error, stdout, stderr) => {
        if (!error) {
          resume(Effect.succeed(Option.some({ code: 0, stdout: String(stdout ?? ""), stderr: String(stderr ?? "") })))
          return
        }
        const exitCode = typeof (error as { code?: unknown }).code === "number"
          ? (error as { code: number }).code
          : undefined
        if (exitCode !== undefined) {
          resume(Effect.succeed(Option.some({ code: exitCode, stdout: String(stdout ?? ""), stderr: String(stderr ?? "") })))
          return
        }
        resume(Effect.succeed(Option.none()))
      },
    )
    return Effect.sync(() => {
      if (child.exitCode === null && child.signalCode === null) child.kill("SIGKILL")
    })
  })

/** Arguments for `/usr/bin/open --env` to forward isolated profile overrides into `Magnitude.app`. */
export const macUpdateHandoffEnvArguments = (
  environment: Readonly<Record<string, string | undefined>>,
): readonly string[] => {
  const args: string[] = []
  for (const key of HANDOFF_ENV_KEYS) {
    const value = environment[key]?.trim()
    if (value) args.push("--env", `${key}=${value}`)
  }
  return args
}

/**
 * Builds the `/usr/bin/open` arguments to launch `Magnitude.app` via LaunchServices so macOS
 * attributes the process to `Magnitude.app` itself (allowing self-update without granting
 * App Management permission to the caller's terminal).
 *
 * `-W` blocks until the spawned process (and its `execve`'d private helper, which keeps the
 * same PID) exits. `-n` launches a fresh instance of `bundle`. `-g -j` keeps it hidden in the
 * background without stealing focus.
 */
export const macUpdateHandoffOpenArguments = (
  bundle: string,
  environment: Readonly<Record<string, string | undefined>> = {},
): readonly string[] => [
  "-W",
  "-n",
  "-g",
  "-j",
  ...macUpdateHandoffEnvArguments(environment),
  "-a",
  bundle,
  "--args",
  MAC_INSTALL_PREPARED_UPDATE_ARG,
]

/** Whether the current user has an active macOS GUI launchd domain capable of LaunchServices handoff. */
export const macGuiSessionAvailable = (options: {
  readonly uid?: number
  readonly runCommand?: MacHandoffCommandRunner
  readonly timeoutMilliseconds?: number
} = {}): Effect.Effect<boolean> => Effect.gen(function* () {
  const uid = options.uid ?? process.getuid?.()
  if (uid === undefined) return false
  const runCommand = options.runCommand ?? defaultCommandRunner
  const result = yield* runCommand("/bin/launchctl", ["print", `gui/${uid}`], options.timeoutMilliseconds ?? 5_000)
  if (Option.isNone(result)) return false
  if (result.value.code === 0) return true
  if (launchdGuiDomainIsAbsent(result.value, uid)) return false
  return false
})

/**
 * Hands off a prepared macOS Desktop update to `Magnitude.app` via LaunchServices when a GUI
 * session is present. Returns `Fallback` when no GUI session exists or LaunchServices cannot
 * launch the bundle, allowing the caller to fall back to the direct foreground installer.
 */
export const runMacLaunchServicesUpdateHandoff = (options: {
  readonly bundle: string
  readonly environment?: Readonly<Record<string, string | undefined>>
  readonly uid?: number
  readonly runCommand?: MacHandoffCommandRunner
  readonly timeoutMilliseconds?: number
}): Effect.Effect<MacLaunchServicesHandoffResult> => Effect.gen(function* () {
  const runCommand = options.runCommand ?? defaultCommandRunner
  const hasGui = yield* macGuiSessionAvailable({
    ...(options.uid !== undefined ? { uid: options.uid } : {}),
    runCommand,
  })
  if (!hasGui) return { _tag: "Fallback" } as const
  const args = macUpdateHandoffOpenArguments(options.bundle, options.environment ?? process.env)
  const result = yield* runCommand("/usr/bin/open", args, options.timeoutMilliseconds ?? 5 * 60_000)
  if (Option.isNone(result) || result.value.code !== 0) return { _tag: "Fallback" } as const
  return { _tag: "Completed" } as const
})

/**
 * Classifies the persisted `PreparedUpdateStore` state read after `open -W` returns.
 * Because `/usr/bin/open -W` exits 0 even if the launched app exited non-zero, the persisted
 * prepared update record is the authoritative source of whether installation succeeded or failed.
 */
export const reconcileMacHandoffOutcome = (
  state: ApplicationUpdateState,
): Effect.Effect<ApplicationUpdateState, ApplicationUpdateFailed> => {
  if (state.transfer._tag === "Idle" || state.transfer._tag === "InstallationFailed") {
    return Effect.succeed(state)
  }
  if (state.transfer._tag === "Ready") {
    return Effect.fail(new ApplicationUpdateFailed({
      message: "The Magnitude update could not be started. Make sure Magnitude is not running and retry `magnitude update`.",
    }))
  }
  return Effect.fail(new ApplicationUpdateFailed({
    message: "The Magnitude update did not finish. Check `magnitude update status` and retry.",
  }))
}

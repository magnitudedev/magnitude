import { Effect, Option } from "effect"
import { describe, expect, it } from "vitest"
import { ApplicationUpdateState } from "@magnitudedev/sdk/desktop-host"
import {
  MAC_INSTALL_PREPARED_UPDATE_ARG,
  macGuiSessionAvailable,
  macUpdateHandoffEnvArguments,
  macUpdateHandoffOpenArguments,
  reconcileMacHandoffOutcome,
  runMacLaunchServicesUpdateHandoff,
  type MacHandoffCommandRunner,
} from "./mac-launch-services-handoff"

const state = (transfer: ApplicationUpdateState["transfer"]) => ApplicationUpdateState.make({
  transfer,
  check: { _tag: "Idle" },
  preference: { _tag: "Known", autoDownload: true, pinnedVersion: Option.none() },
  previousVersion: Option.none(),
  availableVersions: Option.some({ _tag: "Idle" }),
  downgradeMode: Option.some("InPlace"),
})

describe("macOS LaunchServices update handoff", () => {
  it("forwards only non-empty profile override environment variables to open --env", () => {
    expect(macUpdateHandoffEnvArguments({
      MAGNITUDE_DEV_DATA_DIR: "/tmp/mag-data",
      MAGNITUDE_DESKTOP_STATE_DIR: "  /tmp/mag-state  ",
      MAGNITUDE_DEV_PORT: "",
      MAGNITUDE_PORT: " 10200 ",
      ELECTRON_RUN_AS_NODE: "1",
      HOME: "/Users/example",
    })).toEqual([
      "--env", "MAGNITUDE_DEV_DATA_DIR=/tmp/mag-data",
      "--env", "MAGNITUDE_DESKTOP_STATE_DIR=/tmp/mag-state",
      "--env", "MAGNITUDE_PORT=10200",
    ])
  })

  it("builds hidden, waiting, new-instance open arguments targeting the installed bundle", () => {
    expect(macUpdateHandoffOpenArguments("/Applications/Magnitude.app", {
      MAGNITUDE_DESKTOP_STATE_DIR: "/tmp/state",
    })).toEqual([
      "-W", "-n", "-g", "-j",
      "--env", "MAGNITUDE_DESKTOP_STATE_DIR=/tmp/state",
      "-a", "/Applications/Magnitude.app",
      "--args", MAC_INSTALL_PREPARED_UPDATE_ARG,
    ])
  })

  it("detects active vs absent macOS GUI sessions via launchctl", async () => {
    const active: MacHandoffCommandRunner = () => Effect.succeed(Option.some({ code: 0, stdout: "gui/501 = {\n", stderr: "" }))
    const absent112: MacHandoffCommandRunner = () => Effect.succeed(Option.some({ code: 112, stdout: "", stderr: "Bad request.\nCould not find domain for user gui: 501\n" }))
    const absent125: MacHandoffCommandRunner = () => Effect.succeed(Option.some({ code: 125, stdout: "", stderr: "Could not print domain: 125: Domain does not support specified action\n" }))
    const spawnFailed: MacHandoffCommandRunner = () => Effect.succeed(Option.none())

    expect(await Effect.runPromise(macGuiSessionAvailable({ uid: 501, runCommand: active }))).toBe(true)
    expect(await Effect.runPromise(macGuiSessionAvailable({ uid: 501, runCommand: absent112 }))).toBe(false)
    expect(await Effect.runPromise(macGuiSessionAvailable({ uid: 501, runCommand: absent125 }))).toBe(false)
    expect(await Effect.runPromise(macGuiSessionAvailable({ uid: 501, runCommand: spawnFailed }))).toBe(false)
  })

  it("hands off via /usr/bin/open when a GUI session exists and falls back otherwise", async () => {
    const calls: Array<{ executable: string; args: readonly string[] }> = []
    const runner: MacHandoffCommandRunner = (executable, args) => {
      calls.push({ executable, args })
      if (executable === "/bin/launchctl") return Effect.succeed(Option.some({ code: 0, stdout: "", stderr: "" }))
      return Effect.succeed(Option.some({ code: 0, stdout: "", stderr: "" }))
    }
    const completed = await Effect.runPromise(runMacLaunchServicesUpdateHandoff({
      bundle: "/Applications/Magnitude.app",
      environment: {},
      uid: 501,
      runCommand: runner,
    }))
    expect(completed).toEqual({ _tag: "Completed" })
    expect(calls).toEqual([
      { executable: "/bin/launchctl", args: ["print", "gui/501"] },
      { executable: "/usr/bin/open", args: ["-W", "-n", "-g", "-j", "-a", "/Applications/Magnitude.app", "--args", "--install-prepared-update"] },
    ])

    const noGuiCalls: string[] = []
    const noGuiRunner: MacHandoffCommandRunner = (executable) => {
      noGuiCalls.push(executable)
      return Effect.succeed(Option.some({ code: 112, stdout: "", stderr: "Bad request.\nCould not find domain for user gui: 501\n" }))
    }
    expect(await Effect.runPromise(runMacLaunchServicesUpdateHandoff({
      bundle: "/Applications/Magnitude.app",
      environment: {},
      uid: 501,
      runCommand: noGuiRunner,
    }))).toEqual({ _tag: "Fallback" })
    expect(noGuiCalls).toEqual(["/bin/launchctl"])

    const failedOpenRunner: MacHandoffCommandRunner = (executable) =>
      executable === "/bin/launchctl"
        ? Effect.succeed(Option.some({ code: 0, stdout: "", stderr: "" }))
        : Effect.succeed(Option.some({ code: 1, stdout: "", stderr: "LSOpenURLsWithRole() failed" }))
    expect(await Effect.runPromise(runMacLaunchServicesUpdateHandoff({
      bundle: "/Applications/Magnitude.app",
      environment: {},
      uid: 501,
      runCommand: failedOpenRunner,
    }))).toEqual({ _tag: "Fallback" })
  })

  it("reconciles persisted PreparedUpdateStore outcome after open -W exits", async () => {
    const idle = state({ _tag: "Idle" })
    expect(await Effect.runPromise(reconcileMacHandoffOutcome(idle))).toEqual(idle)

    const failed = state({ _tag: "InstallationFailed", version: "0.3.24", message: "Permission denied." })
    expect(await Effect.runPromise(reconcileMacHandoffOutcome(failed))).toEqual(failed)

    const stillReady = await Effect.runPromise(reconcileMacHandoffOutcome(state({ _tag: "Ready", version: "0.3.24" })).pipe(Effect.either))
    expect(stillReady._tag).toBe("Left")
    if (stillReady._tag === "Left") expect(stillReady.left.message).toContain("could not be started")
  })
})

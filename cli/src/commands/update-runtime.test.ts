import { Effect, Option } from "effect"
import { describe, expect, it, vi } from "vitest"
import { ApplicationUpdateState, type ApplicationUpdateAction } from "@magnitudedev/sdk/desktop-host"
import {
  awaitUpdateCheck,
  renderApplicationUpdate,
  renderIdleInstallation,
  resolveUpdateArguments,
  updateCommand,
  updateFailureMessage,
  type UpdateActionResult,
} from "./update-runtime"

const state = (
  transfer: ApplicationUpdateState["transfer"],
  check: ApplicationUpdateState["check"] = { _tag: "Succeeded", at: 1 },
  pinnedVersion: Option.Option<string> = Option.none(),
) => ApplicationUpdateState.make({
  transfer,
  check,
  preference: { _tag: "Known", autoDownload: false, pinnedVersion },
  previousVersion: Option.none(),
  availableVersions: Option.some({ _tag: "Idle" }),
  downgradeMode: Option.some("InPlace"),
})

const captureCommand = async (run: () => Promise<void>) => {
  const stdoutChunks: string[] = []
  const stderrChunks: string[] = []
  const stdoutSpy = vi.spyOn(process.stdout, "write").mockImplementation((chunk) => { stdoutChunks.push(String(chunk)); return true })
  const stderrSpy = vi.spyOn(process.stderr, "write").mockImplementation((chunk) => { stderrChunks.push(String(chunk)); return true })
  const previousExitCode = process.exitCode
  try {
    process.exitCode = 0
    await run()
    return {
      exitCode: process.exitCode,
      stdout: stdoutChunks.join(""),
      stderr: stderrChunks.join(""),
    }
  } finally {
    process.exitCode = previousExitCode
    stdoutSpy.mockRestore()
    stderrSpy.mockRestore()
  }
}

describe("resolveUpdateArguments", () => {
  it("defaults bare `magnitude update` to install and accepts direct versions or subcommands", async () => {
    expect(await Effect.runPromise(resolveUpdateArguments())).toEqual({ action: "install", targetVersion: Option.none() })
    expect(await Effect.runPromise(resolveUpdateArguments("0.3.23"))).toEqual({ action: "install", targetVersion: Option.some("0.3.23") })
    expect(await Effect.runPromise(resolveUpdateArguments("install"))).toEqual({ action: "install", targetVersion: Option.none() })
    expect(await Effect.runPromise(resolveUpdateArguments("install", "0.3.23"))).toEqual({ action: "install", targetVersion: Option.some("0.3.23") })
    expect(await Effect.runPromise(resolveUpdateArguments("check"))).toEqual({ action: "check", targetVersion: Option.none() })
    expect(await Effect.runPromise(resolveUpdateArguments("pin", "0.3.23"))).toEqual({ action: "pin", targetVersion: Option.some("0.3.23") })
    expect(await Effect.runPromise(resolveUpdateArguments("unpin"))).toEqual({ action: "unpin", targetVersion: Option.none() })
  })

  it("rejects invalid actions, extra version args, and invalid version strings", async () => {
    expect((await Effect.runPromise(resolveUpdateArguments("bogus").pipe(Effect.either)))._tag).toBe("Left")
    expect((await Effect.runPromise(resolveUpdateArguments("check", "0.3.23").pipe(Effect.either)))._tag).toBe("Left")
    expect((await Effect.runPromise(resolveUpdateArguments("install", "not-a-version").pipe(Effect.either)))._tag).toBe("Left")
    expect((await Effect.runPromise(resolveUpdateArguments("0.3.23", "0.3.24").pipe(Effect.either)))._tag).toBe("Left")
  })
})

describe("headless application update output", () => {
  it("gives owner-specific installation instructions without suggesting a live server restart", () => {
    const ready = state({ _tag: "Ready", version: "2.0.0" })
    expect(renderApplicationUpdate(ready, "Headless")).toBe("Magnitude 2.0.0 is ready to install.\n`magnitude serve` installs it once it is idle.\n")
    expect(renderApplicationUpdate(ready, "None")).toBe("Magnitude 2.0.0 is ready to install.\nInstall: magnitude update\n")
    expect(renderApplicationUpdate(ready, "Desktop")).toContain("Install and restart: magnitude update")
  })

  it("says a running serve installs an accepted update once idle, and otherwise reports why nothing installs", () => {
    expect(renderIdleInstallation(state({ _tag: "Downloading", version: "2.0.0", completed: 1, total: 2 })))
      .toBe("Magnitude 2.0.0 is downloading. Once it is verified, `magnitude serve` installs it when idle and restarts into the new version.\nCheck progress: magnitude update status\n")
    expect(renderIdleInstallation(state({ _tag: "Ready", version: "2.0.0" })))
      .toBe("Magnitude 2.0.0 will be installed once `magnitude serve` is idle; it restarts into the new version.\nCheck progress: magnitude update status\n")
    expect(renderIdleInstallation(state({ _tag: "Idle" }))).toBe("Magnitude is up to date.\n")
  })

  it("distinguishes available, downloading and prepared updates with exact next commands", () => {
    expect(renderApplicationUpdate(state({ _tag: "Available", version: "2.0.0", bytes: 17800000000, failed: Option.none() }))).toContain("17.8 GB")
    expect(renderApplicationUpdate(state({ _tag: "Available", version: "2.0.0", bytes: 100, failed: Option.none() })))
      .toBe("Magnitude 2.0.0 is available (100 B).\nUpdate: magnitude update\n")
    expect(renderApplicationUpdate(state({ _tag: "Available", version: "2.0.0", bytes: 100, failed: Option.some("startup") })))
      .toBe("Magnitude 2.0.0 is available (100 B), but it failed to start on this machine, so it is not downloaded automatically.\n"
        + "A newer release replaces it when one is published. To try it again anyway: magnitude update\n")
    expect(renderApplicationUpdate(state({ _tag: "Downloading", version: "2.0.0", completed: 10, total: 100 }))).toContain("magnitude update status")
    expect(renderApplicationUpdate(state({ _tag: "Ready", version: "2.0.0" }))).toContain("magnitude update")
  })

  it("recommends `magnitude update` for available updates on CLI-only installs too", () => {
    expect(renderApplicationUpdate(state({ _tag: "Available", version: "2.0.0", bytes: 100, failed: Option.none() }), "Headless", true))
      .toBe("Magnitude 2.0.0 is available (100 B).\nUpdate: magnitude update\n")
    expect(renderApplicationUpdate(state({ _tag: "Available", version: "2.0.0", bytes: 100, failed: Option.some("startup") }), "None", true))
      .toBe("Magnitude 2.0.0 is available (100 B), but it failed to start on this machine, so it is not downloaded automatically.\n"
        + "A newer release replaces it when one is published. To try it again anyway: magnitude update\n")
  })

  it("tells a container to pull the newer image instead of downloading", () => {
    expect(renderApplicationUpdate(state({ _tag: "ImageAvailable", version: "2.0.0", image: "magnitudedev/magnitude" }), "Headless"))
      .toBe("Magnitude 2.0.0 is available. Pull the new image (docker pull magnitudedev/magnitude) and recreate the container.\n")
    expect(renderApplicationUpdate(state({ _tag: "ImageAvailable", version: "2.0.0", image: "magnitudedev/magnitude" }, { _tag: "Checking" }))).toBe("Checking for updates.\n")
  })

  it("never calls an unchecked or failed observation up to date", () => {
    expect(renderApplicationUpdate(state({ _tag: "Idle" }))).toBe("Magnitude is up to date.\n")
    expect(renderApplicationUpdate(state({ _tag: "Idle" }, { _tag: "Idle" }))).toBe("No update check has completed.\nCheck now: magnitude update check\n")
    expect(renderApplicationUpdate(state({ _tag: "Idle" }, { _tag: "Failed", message: "Network unavailable" }))).toBe("Network unavailable\n")
    expect(renderApplicationUpdate(state({ _tag: "Unavailable", kind: "NotInThisBuild", message: "Install manually" }))).toBe("Install manually\n")
  })

  it("shows a new check instead of the previous download error without hiding an active download", () => {
    expect(renderApplicationUpdate(state({ _tag: "Failed", message: "Previous transfer failed" }, { _tag: "Checking" })))
      .toBe("Checking for updates.\n")
    expect(renderApplicationUpdate(state({ _tag: "Downloading", version: "2.0.0", completed: 10, total: 100 }, { _tag: "Checking" })))
      .toContain("Downloading Magnitude 2.0.0")
    expect(renderApplicationUpdate(state({ _tag: "Available", version: "1.0.0", bytes: 100, failed: Option.none() }, { _tag: "Checking" })))
      .toBe("Checking for updates.\n")
  })

  it("waits for a started check to finish before reporting it", async () => {
    const results = [state({ _tag: "Idle" }, { _tag: "Checking" }), state({ _tag: "Idle" })]
    let polls = 0
    const status = Effect.sync(() => ({ state: results[Math.min(polls++, results.length - 1)]! }))
    const finished = await Effect.runPromise(awaitUpdateCheck({ state: state({ _tag: "Idle" }, { _tag: "Checking" }) }, status, "1 millis"))
    expect(renderApplicationUpdate(finished.state)).toBe("Magnitude is up to date.\n")
    expect(polls).toBe(2)
  })

  it("exits non-zero and writes to stderr when `update check` ends in a failed check or transfer", async () => {
    expect(updateFailureMessage("check", state({ _tag: "Idle" }, { _tag: "Failed", message: "Network unavailable" })))
      .toEqual(Option.some("Network unavailable"))
    expect(updateFailureMessage("check", state({ _tag: "Failed", message: "Download failed" })))
      .toEqual(Option.some("Download failed"))
    expect(updateFailureMessage("install", state({ _tag: "Idle" }, { _tag: "Failed", message: "Network unavailable" })))
      .toEqual(Option.some("Network unavailable"))
    expect(updateFailureMessage("status", state({ _tag: "Idle" }, { _tag: "Failed", message: "Network unavailable" })))
      .toEqual(Option.none())

    const failed = await captureCommand(() => Effect.runPromise(updateCommand("check", {
      isStandalone: Effect.succeed(false),
      runAction: () => Effect.succeed({
        state: state({ _tag: "Idle" }, { _tag: "Failed", message: "Update server unreachable" }),
        owner: "Headless",
      }),
    })))
    expect(failed.exitCode).toBe(1)
    expect(failed.stderr).toBe("Update server unreachable\n")
    expect(failed.stdout).toBe("")

    const succeeded = await captureCommand(() => Effect.runPromise(updateCommand("check", {
      isStandalone: Effect.succeed(false),
      runAction: () => Effect.succeed({
        state: state({ _tag: "Idle" }, { _tag: "Succeeded", at: 1 }),
        owner: "Headless",
      }),
    })))
    expect(succeeded.exitCode).toBe(0)
    expect(succeeded.stdout).toBe("Magnitude is up to date.\n")
    expect(succeeded.stderr).toBe("")
  })

  it("renders pinned status, running-vs-pinned mismatch, and pin/unpin/install-version output", async () => {
    expect(renderApplicationUpdate(
      state({ _tag: "Available", version: "0.3.20", bytes: 100, failed: Option.none() }, { _tag: "Succeeded", at: 1 }, Option.some("0.3.16")),
      "Headless",
      true,
      "0.3.16",
    )).toBe("Pinned to Magnitude 0.3.16.\nMagnitude 0.3.20 is available (100 B).\nUnpin to resume updates: magnitude update unpin\n")

    expect(renderApplicationUpdate(
      state({ _tag: "Idle" }, { _tag: "Succeeded", at: 1 }, Option.some("0.3.16")),
      "Desktop",
      false,
      "0.3.20",
    )).toBe("Pinned to Magnitude 0.3.16 (currently running 0.3.20).\nSwitch: magnitude update 0.3.16\nUnpin: magnitude update unpin\n")

    const pinned = await captureCommand(() => Effect.runPromise(updateCommand("pin", {
      isStandalone: Effect.succeed(true),
      runningVersion: "0.3.16",
      runAction: (action, target) => {
        expect(action).toBe("pin")
        expect(target).toEqual(Option.none())
        return Effect.succeed({ state: state({ _tag: "Idle" }, { _tag: "Idle" }, Option.some("0.3.16")), owner: "Headless" })
      },
    })))
    expect(pinned.stdout).toContain("Pinned to Magnitude 0.3.16")

    const installedVersion = await captureCommand(() => Effect.runPromise(updateCommand("0.3.16", {
      isStandalone: Effect.succeed(true),
      runningVersion: "0.3.20",
      runAction: (action, target) => {
        expect(action).toBe("install")
        expect(target).toEqual(Option.some("0.3.16"))
        return Effect.succeed({ state: state({ _tag: "Idle" }, { _tag: "Idle" }, Option.some("0.3.16")), owner: "None" })
      },
    })))
    expect(installedVersion.exitCode).toBe(0)
    expect(installedVersion.stdout).toBe("Magnitude 0.3.16 was installed and pinned.\n")

    const unpinned = await captureCommand(() => Effect.runPromise(updateCommand("unpin", {
      isStandalone: Effect.succeed(true),
      runningVersion: "0.3.16",
      runAction: () => Effect.succeed({ state: state({ _tag: "Idle" }), owner: "Headless" }),
    })))
    expect(unpinned.stdout).toContain("Unpinned Magnitude")
  })
})

describe("single-step `magnitude update` orchestration", () => {
  it("checks, downloads, waits until ready, and restarts when Desktop is running", async () => {
    const actions: Array<ApplicationUpdateAction> = []
    const queue: UpdateActionResult[] = [
      // initial status -> Idle
      { owner: "Desktop", state: state({ _tag: "Idle" }, { _tag: "Idle" }) },
      // check -> Checking
      { owner: "Desktop", state: state({ _tag: "Idle" }, { _tag: "Checking" }) },
      // poll status -> Available
      { owner: "Desktop", state: state({ _tag: "Available", version: "0.3.24", bytes: 100, failed: Option.none() }) },
      // download -> Downloading
      { owner: "Desktop", state: state({ _tag: "Downloading", version: "0.3.24", completed: 25, total: 100 }) },
      // poll status -> Staging
      { owner: "Desktop", state: state({ _tag: "Staging", version: "0.3.24" }) },
      // poll status -> Ready
      { owner: "Desktop", state: state({ _tag: "Ready", version: "0.3.24" }) },
      // install -> Ready (restarting)
      { owner: "Desktop", state: state({ _tag: "Ready", version: "0.3.24" }) },
    ]
    const output = await captureCommand(() => Effect.runPromise(updateCommand(undefined, {
      isStandalone: Effect.succeed(false),
      pollInterval: "1 millis",
      runAction: (action) => {
        actions.push(action)
        return Effect.succeed(queue.shift()!)
      },
    })))
    expect(actions).toEqual(["status", "check", "status", "download", "status", "status", "install"])
    expect(output.exitCode).toBe(0)
    expect(output.stdout).toBe("Magnitude is stopping its model and service to install the update and restart.\n")
    expect(output.stderr).toBe("")
  })

  it("reports up to date cleanly with exit 0 when Desktop check finds no newer release", async () => {
    const actions: Array<ApplicationUpdateAction> = []
    const queue: UpdateActionResult[] = [
      { owner: "Desktop", state: state({ _tag: "Idle" }, { _tag: "Idle" }) },
      { owner: "Desktop", state: state({ _tag: "Idle" }, { _tag: "Succeeded", at: 2 }) },
    ]
    const output = await captureCommand(() => Effect.runPromise(updateCommand(undefined, {
      isStandalone: Effect.succeed(false),
      pollInterval: "1 millis",
      runAction: (action) => {
        actions.push(action)
        return Effect.succeed(queue.shift()!)
      },
    })))
    expect(actions).toEqual(["status", "check"])
    expect(output.exitCode).toBe(0)
    expect(output.stdout).toBe("Magnitude is up to date.\n")
  })

  it("reports up to date with exit 0 when stopped (owner None) and no update is available", async () => {
    const actions: Array<ApplicationUpdateAction> = []
    const output = await captureCommand(() => Effect.runPromise(updateCommand(undefined, {
      isStandalone: Effect.succeed(false),
      pollInterval: "1 millis",
      runAction: (action) => {
        actions.push(action)
        return Effect.succeed(action === "status"
          ? { owner: "None", state: state({ _tag: "Idle" }, { _tag: "Idle" }) }
          : { owner: "None", state: state({ _tag: "Idle" }, { _tag: "Succeeded", at: 2 }) })
      },
    })))
    expect(actions).toEqual(["status", "install"])
    expect(output.exitCode).toBe(0)
    expect(output.stdout).toBe("Magnitude is up to date.\n")
  })

  it("reports installed with exit 0 when stopped (owner None) and update completes", async () => {
    const output = await captureCommand(() => Effect.runPromise(updateCommand(undefined, {
      isStandalone: Effect.succeed(false),
      pollInterval: "1 millis",
      runAction: (action) => Effect.succeed(action === "status"
        ? { owner: "None", state: state({ _tag: "Ready", version: "0.3.24" }, { _tag: "Idle" }) }
        : { owner: "None", state: state({ _tag: "Idle" }, { _tag: "Idle" }) }),
    })))
    expect(output.exitCode).toBe(0)
    expect(output.stdout).toBe("The Magnitude update was installed.\n")
  })

  it("waits for explicit version download on Desktop and restarts automatically once ready", async () => {
    const actions: Array<string> = []
    const queue: UpdateActionResult[] = [
      { owner: "Desktop", state: state({ _tag: "Downloading", version: "0.3.20", completed: 50, total: 100 }) },
      { owner: "Desktop", state: state({ _tag: "Ready", version: "0.3.20" }) },
      { owner: "Desktop", state: state({ _tag: "Ready", version: "0.3.20" }) },
    ]
    const output = await captureCommand(() => Effect.runPromise(updateCommand("0.3.20", {
      isStandalone: Effect.succeed(false),
      runningVersion: "0.3.23",
      pollInterval: "1 millis",
      runAction: (action, target) => {
        actions.push(`${action}:${Option.getOrElse(target ?? Option.none(), () => "")}`)
        return Effect.succeed(queue.shift()!)
      },
    })))
    expect(actions).toEqual(["install:0.3.20", "status:", "install:0.3.20"])
    expect(output.exitCode).toBe(0)
    expect(output.stdout).toBe("Magnitude is stopping its model and service to install the update and restart.\n")
  })

  it("exits non-zero if Desktop check or download fails during `magnitude update`", async () => {
    const checkFail = await captureCommand(() => Effect.runPromise(updateCommand(undefined, {
      isStandalone: Effect.succeed(false),
      pollInterval: "1 millis",
      runAction: (action) => Effect.succeed(action === "status"
        ? { owner: "Desktop", state: state({ _tag: "Idle" }, { _tag: "Idle" }) }
        : { owner: "Desktop", state: state({ _tag: "Idle" }, { _tag: "Failed", message: "No internet connection." }) }),
    })))
    expect(checkFail.exitCode).toBe(1)
    expect(checkFail.stderr).toBe("No internet connection.\n")

    const downloadQueue: UpdateActionResult[] = [
      { owner: "Desktop", state: state({ _tag: "Available", version: "0.3.24", bytes: 100, failed: Option.none() }) },
      { owner: "Desktop", state: state({ _tag: "Downloading", version: "0.3.24", completed: 10, total: 100 }) },
      { owner: "Desktop", state: state({ _tag: "Failed", message: "Download interrupted." }) },
    ]
    const downloadFail = await captureCommand(() => Effect.runPromise(updateCommand(undefined, {
      isStandalone: Effect.succeed(false),
      pollInterval: "1 millis",
      runAction: () => Effect.succeed(downloadQueue.shift()!),
    })))
    expect(downloadFail.exitCode).toBe(1)
    expect(downloadFail.stderr).toBe("Download interrupted.\n")
  })

  it("does not falsely report installation if Desktop quits mid-download", async () => {
    const queue: UpdateActionResult[] = [
      { owner: "Desktop", state: state({ _tag: "Downloading", version: "0.3.24", completed: 10, total: 100 }) },
      { owner: "None", state: state({ _tag: "Ready", version: "0.3.24" }, { _tag: "Idle" }) },
    ]
    const output = await captureCommand(() => Effect.runPromise(updateCommand(undefined, {
      isStandalone: Effect.succeed(false),
      pollInterval: "1 millis",
      runAction: () => Effect.succeed(queue.shift()!),
    })))
    expect(output.exitCode).toBe(0)
    expect(output.stdout).not.toContain("was installed")
    expect(output.stdout).toContain("Magnitude 0.3.24 is ready to install.")
  })

  it("preserves Headless idle installation messaging when `magnitude serve` owns updates", async () => {
    const output = await captureCommand(() => Effect.runPromise(updateCommand(undefined, {
      isStandalone: Effect.succeed(true),
      pollInterval: "1 millis",
      runAction: (action) => Effect.succeed(action === "status"
        ? { owner: "Headless", state: state({ _tag: "Available", version: "0.3.24", bytes: 100, failed: Option.none() }) }
        : { owner: "Headless", state: state({ _tag: "Downloading", version: "0.3.24", completed: 0, total: 100 }) }),
    })))
    expect(output.exitCode).toBe(0)
    expect(output.stdout).toContain("`magnitude serve` installs it when idle")
  })

  it("reports restart with exit 0 when Desktop accepts an InstallationFailed retry", async () => {
    const failed = state({ _tag: "InstallationFailed", version: "0.3.45", message: "The update failed to install." })
    const actions: Array<ApplicationUpdateAction> = []
    const output = await captureCommand(() => Effect.runPromise(updateCommand(undefined, {
      isStandalone: Effect.succeed(false),
      pollInterval: "1 millis",
      runAction: (action) => {
        actions.push(action)
        return Effect.succeed(action === "status"
          ? { owner: "Desktop", state: failed }
          : { owner: "Desktop", state: failed, restarting: true })
      },
    })))
    expect(actions).toEqual(["status", "install"])
    expect(output.exitCode).toBe(0)
    expect(output.stdout).toBe("Magnitude is stopping its model and service to install the update and restart.\n")
    expect(output.stderr).toBe("")

    const explicitActions: Array<string> = []
    const explicitOutput = await captureCommand(() => Effect.runPromise(updateCommand("0.3.45", {
      isStandalone: Effect.succeed(false),
      runningVersion: "0.3.44",
      pollInterval: "1 millis",
      runAction: (action, target) => {
        explicitActions.push(`${action}:${Option.getOrElse(target ?? Option.none(), () => "")}`)
        return Effect.succeed({ owner: "Desktop", state: failed, restarting: true })
      },
    })))
    expect(explicitActions).toEqual(["install:0.3.45"])
    expect(explicitOutput.exitCode).toBe(0)
    expect(explicitOutput.stdout).toBe("Magnitude is stopping its model and service to install the update and restart.\n")
    expect(explicitOutput.stderr).toBe("")
  })

  it("still exits non-zero when an offline (owner None) install ends in InstallationFailed", async () => {
    const failed = state({ _tag: "InstallationFailed", version: "0.3.45", message: "The update failed to install." })
    const output = await captureCommand(() => Effect.runPromise(updateCommand(undefined, {
      isStandalone: Effect.succeed(false),
      pollInterval: "1 millis",
      runAction: () => Effect.succeed({ owner: "None", state: failed }),
    })))
    expect(output.exitCode).toBe(1)
    expect(output.stderr).toContain("The update failed to install.")
    expect(output.stdout).toBe("")
  })

  it("triggers a follow-up install when superseding finishes staging before Desktop reads its reply state", async () => {
    const failed = state({ _tag: "InstallationFailed", version: "0.3.45", message: "Old installer failed." })
    const ready = state({ _tag: "Ready", version: "0.3.46" })
    const actions: Array<ApplicationUpdateAction> = []
    const queue: UpdateActionResult[] = [
      { owner: "Desktop", state: failed },
      // Superseding download finished staging before Desktop read state, so restart was NOT scheduled yet.
      { owner: "Desktop", state: ready, restarting: false },
      // Follow-up install triggers the actual restart.
      { owner: "Desktop", state: ready, restarting: true },
    ]
    const output = await captureCommand(() => Effect.runPromise(updateCommand(undefined, {
      isStandalone: Effect.succeed(false),
      pollInterval: "1 millis",
      runAction: (action) => {
        actions.push(action)
        return Effect.succeed(queue.shift()!)
      },
    })))
    expect(actions).toEqual(["status", "install", "install"])
    expect(output.exitCode).toBe(0)
    expect(output.stdout).toBe("Magnitude is stopping its model and service to install the update and restart.\n")
    expect(output.stderr).toBe("")

    const noRestartQueue: UpdateActionResult[] = [
      { owner: "Desktop", state: failed },
      { owner: "Desktop", state: ready, restarting: false },
      { owner: "Desktop", state: ready, restarting: false },
    ]
    const noRestart = await captureCommand(() => Effect.runPromise(updateCommand(undefined, {
      isStandalone: Effect.succeed(false),
      pollInterval: "1 millis",
      runAction: () => Effect.succeed(noRestartQueue.shift()!),
    })))
    expect(noRestart.exitCode).toBe(0)
    expect(noRestart.stdout).not.toContain("stopping its model and service")
    expect(noRestart.stdout).toContain("Magnitude 0.3.46 is ready to install.")
  })
})

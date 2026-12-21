import { Command } from "@effect/platform"
import { BunContext } from "@effect/platform-bun"
import { Effect, Layer, Option, Schema } from "effect"
import { dirname } from "node:path"
import { release } from "node:os"
import { ApplicationUpdateControlFailed, type ApplicationUpdateAction } from "@magnitudedev/sdk/desktop-host"
import { bundledWindowsNative } from "@magnitudedev/daemon-management/bun"
import { acquireApplicationMaintenance, acquireUpdateInstallationLease, isUpdateInstallationActive, applicationNativeHostPath, nativeHostLayer, resolveInstalledApplicationRuntime,
  PreparedUpdateStore, UpdatePreferences, standaloneInstallationRoot, unixPrivateFilePermissions, windowsPrivateFilePermissions, recoverWindowsUpdateDirectory, nodeTerminalCommand } from "@magnitudedev/daemon-management/desktop-native"
import { ApplicationUpdateSource, makeInstalledUpdatePreparation, readPreparedUpdateState, discardPreparedUpdate, runFiniteUpdatePreparation, runFiniteVersionPreparation, setFiniteUpdatePin, completeLinuxForegroundUpdate, startMacForegroundInstallation, runMacLaunchServicesUpdateHandoff, reconcileMacHandoffOutcome, UpdateHardwareSource, unavailableUpdateHardware,
  completeStandaloneUpdate, nativeStandaloneCodeVerifier, pinnedUpdateRefusal, containerUpdateRefusal, containerImage } from "@magnitudedev/daemon-management/application-update"
import { runWindowsInstalledUpdate } from "./windows-startup-update"
import { isContainer } from "./container"
import { CLI_VERSION } from "../version"
import { isDevelopmentBuild } from "../runtime/environment"

/** Called only after passive owner observation reports absence; mutation replies are never replayed here. */
export const runLocalUpdateMaintenance = (options: {
  readonly action: ApplicationUpdateAction
  readonly targetVersion?: Option.Option<string>
  readonly dataDirectory: string
  readonly stateDirectory: string
  readonly isolated: boolean
}) => Effect.scoped(Effect.gen(function* () {
  if (isDevelopmentBuild()) return yield* new ApplicationUpdateControlFailed({ message: "Application updates require an installed Magnitude application." })
  const platform = yield* Schema.decodeUnknown(Schema.Literal("darwin", "linux", "win32"))(process.platform)
  const architecture = yield* Schema.decodeUnknown(Schema.Literal("arm64", "x64"))(process.arch)
  const runtime = yield* resolveInstalledApplicationRuntime(process.execPath, platform)
  const container = yield* isContainer(runtime)
  const targetVersion = options.targetVersion ?? Option.none<string>()
  if (container && (options.action === "install" || options.action === "download" || options.action === "discard" || options.action === "pin" || options.action === "unpin")) {
    const message = options.action === "install" && Option.isSome(targetVersion)
      ? `Magnitude in a container is updated by its image, not in place. Pull the image (docker pull magnitudedev/magnitude:${targetVersion.value}) and recreate the container.`
      : containerUpdateRefusal(containerImage(CLI_VERSION))
    return yield* new ApplicationUpdateControlFailed({ message })
  }
  const addon = applicationNativeHostPath(runtime, platform, architecture)
  const privateFiles = (platform === "win32" ? windowsPrivateFilePermissions(addon) : unixPrivateFilePermissions).pipe(Layer.provideMerge(BunContext.layer))
  const osVersion = platform === "darwin"
    ? (yield* Command.make("/usr/bin/sw_vers", "-productVersion").pipe(Command.string, Effect.timeout("5 seconds"))).trim()
    : release()
  return yield* Effect.gen(function* () {
    const standalone = runtime.layout === "Standalone"
    const makePreparation = () => makeInstalledUpdatePreparation({ resources: runtime.resourcesDirectory, layout: runtime.layout, addonPath: addon,
      dataDirectory: options.dataDirectory, version: CLI_VERSION, osVersion, platform, architecture, isolated: options.isolated, owner: "headless" })
    const windowsDesktopInstall = options.action === "install" && platform === "win32" && !standalone
    if (windowsDesktopInstall && Option.isNone(targetVersion)) {
      const prepared = yield* Effect.scoped(Effect.gen(function* () {
        yield* acquireApplicationMaintenance(options.stateDirectory)
        yield* recoverWindowsUpdateDirectory(addon, options.dataDirectory)
        const preparation = yield* makePreparation()
        const current = yield* readPreparedUpdateState.pipe(
          Effect.provideService(PreparedUpdateStore, preparation.store),
          Effect.provideService(UpdatePreferences, preparation.preferences),
        )
        const pinned = current.preference._tag === "Known" ? current.preference.pinnedVersion : Option.none<string>()
        const explicitReady = (current.transfer._tag === "Ready" || current.transfer._tag === "InstallationFailed") && current.transfer.explicit
        if (Option.isSome(pinned) && !explicitReady) {
          return yield* new ApplicationUpdateControlFailed({ message: pinnedUpdateRefusal(pinned.value) })
        }
        if (current.transfer._tag !== "Ready" && !explicitReady) {
          const downloaded = yield* preparation.makeSource.pipe(
            Effect.provideService(UpdateHardwareSource, unavailableUpdateHardware),
            Effect.flatMap(source => runFiniteUpdatePreparation("download").pipe(
              Effect.provideService(ApplicationUpdateSource, source),
              Effect.provideService(PreparedUpdateStore, preparation.store),
              Effect.provideService(UpdatePreferences, preparation.preferences),
            )),
            Effect.catchAll(error => current.transfer._tag === "InstallationFailed"
              ? Effect.succeed(current)
              : Effect.fail(error)),
          )
          if (downloaded.transfer._tag !== "Ready" && downloaded.transfer._tag !== "InstallationFailed") return { _tag: "Done" as const, state: downloaded }
        }
        return { _tag: "Install" as const, preparation }
      }))
      if (prepared._tag === "Done") return prepared.state
      yield* runWindowsInstalledUpdate(runtime, options, options.stateDirectory)
      return yield* readPreparedUpdateState.pipe(
        Effect.provideService(PreparedUpdateStore, prepared.preparation.store),
        Effect.provideService(UpdatePreferences, prepared.preparation.preferences),
      )
    }
    if (windowsDesktopInstall && Option.isSome(targetVersion)) {
      if (targetVersion.value === CLI_VERSION) {
        return yield* Effect.scoped(Effect.gen(function* () {
          yield* acquireApplicationMaintenance(options.stateDirectory)
          const preparation = yield* makePreparation()
          return yield* setFiniteUpdatePin(Option.some(CLI_VERSION)).pipe(
            Effect.provideService(PreparedUpdateStore, preparation.store),
            Effect.provideService(UpdatePreferences, preparation.preferences),
          )
        }))
      }
      const preparation = yield* Effect.scoped(Effect.gen(function* () {
        yield* acquireApplicationMaintenance(options.stateDirectory)
        yield* recoverWindowsUpdateDirectory(addon, options.dataDirectory)
        const preparation = yield* makePreparation()
        yield* preparation.makeSource.pipe(
          Effect.provideService(UpdateHardwareSource, unavailableUpdateHardware),
          Effect.flatMap(source => runFiniteVersionPreparation(targetVersion.value).pipe(
            Effect.provideService(ApplicationUpdateSource, source),
            Effect.provideService(PreparedUpdateStore, preparation.store),
            Effect.provideService(UpdatePreferences, preparation.preferences),
          )),
        )
        return preparation
      }))
      yield* runWindowsInstalledUpdate(runtime, options, options.stateDirectory)
      return yield* readPreparedUpdateState.pipe(
        Effect.provideService(PreparedUpdateStore, preparation.store),
        Effect.provideService(UpdatePreferences, preparation.preferences),
      )
    }
    const macDesktopInstall = options.action === "install" && platform === "darwin" && !standalone
    if (macDesktopInstall) {
      const prepared = yield* Effect.scoped(Effect.gen(function* () {
        yield* acquireApplicationMaintenance(options.stateDirectory)
        const preparation = yield* makePreparation()
        if (Option.isSome(targetVersion)) {
          if (targetVersion.value === CLI_VERSION) {
            return {
              _tag: "Done" as const,
              state: yield* setFiniteUpdatePin(Option.some(CLI_VERSION)).pipe(
                Effect.provideService(PreparedUpdateStore, preparation.store),
                Effect.provideService(UpdatePreferences, preparation.preferences),
              ),
            }
          }
          yield* preparation.makeSource.pipe(
            Effect.provideService(UpdateHardwareSource, unavailableUpdateHardware),
            Effect.flatMap(source => runFiniteVersionPreparation(targetVersion.value).pipe(
              Effect.provideService(ApplicationUpdateSource, source),
              Effect.provideService(PreparedUpdateStore, preparation.store),
              Effect.provideService(UpdatePreferences, preparation.preferences),
            )),
          )
          return { _tag: "Install" as const, preparation }
        }
        const current = yield* readPreparedUpdateState.pipe(
          Effect.provideService(PreparedUpdateStore, preparation.store),
          Effect.provideService(UpdatePreferences, preparation.preferences),
        )
        const pinned = current.preference._tag === "Known" ? current.preference.pinnedVersion : Option.none<string>()
        const explicitReady = (current.transfer._tag === "Ready" || current.transfer._tag === "InstallationFailed") && current.transfer.explicit
        if (Option.isSome(pinned) && !explicitReady) {
          return yield* new ApplicationUpdateControlFailed({ message: pinnedUpdateRefusal(pinned.value) })
        }
        if (current.transfer._tag !== "Ready" && !explicitReady) {
          const downloaded = yield* preparation.makeSource.pipe(
            Effect.provideService(UpdateHardwareSource, unavailableUpdateHardware),
            Effect.flatMap(source => runFiniteUpdatePreparation("download").pipe(
              Effect.provideService(ApplicationUpdateSource, source),
              Effect.provideService(PreparedUpdateStore, preparation.store),
              Effect.provideService(UpdatePreferences, preparation.preferences),
            )),
            Effect.catchAll(error => current.transfer._tag === "InstallationFailed"
              ? Effect.succeed(current)
              : Effect.fail(error)),
          )
          if (downloaded.transfer._tag !== "Ready" && downloaded.transfer._tag !== "InstallationFailed") return { _tag: "Done" as const, state: downloaded }
        }
        return { _tag: "Install" as const, preparation }
      }))
      if (prepared._tag === "Done") return prepared.state
      // Release maintenance ownership before LaunchServices handoff so Magnitude.app can acquire it
      // and self-update under its own TCC identity without requiring App Management on the terminal.
      const bundle = dirname(dirname(runtime.resourcesDirectory))
      const handoff = yield* runMacLaunchServicesUpdateHandoff({ bundle, environment: process.env })
      if (handoff._tag === "Completed") {
        const after = yield* readPreparedUpdateState.pipe(
          Effect.provideService(PreparedUpdateStore, prepared.preparation.store),
          Effect.provideService(UpdatePreferences, prepared.preparation.preferences),
        )
        return yield* reconcileMacHandoffOutcome(after)
      }
      yield* acquireApplicationMaintenance(options.stateDirectory)
      yield* acquireUpdateInstallationLease(options.stateDirectory)
      return yield* startMacForegroundInstallation({ resources: runtime.resourcesDirectory,
        stateDirectory: options.stateDirectory, dataDirectory: options.dataDirectory, version: CLI_VERSION, architecture,
        operation: "Install", continuation: { _tag: "None" } })
    }
    if (options.action !== "status") {
      yield* acquireApplicationMaintenance(options.stateDirectory)
      if (platform === "win32") yield* recoverWindowsUpdateDirectory(addon, options.dataDirectory)
    }
    const preparation = yield* makePreparation()
    const prepare = (action: "check" | "download") => preparation.makeSource.pipe(Effect.provideService(UpdateHardwareSource, unavailableUpdateHardware),
      Effect.flatMap(source => runFiniteUpdatePreparation(action).pipe(Effect.provideService(ApplicationUpdateSource, source))))
    const prepareVersion = (version: string) => preparation.makeSource.pipe(Effect.provideService(UpdateHardwareSource, unavailableUpdateHardware),
      Effect.flatMap(source => runFiniteVersionPreparation(version).pipe(Effect.provideService(ApplicationUpdateSource, source))))
    const execute = Effect.gen(function* () {
      if (options.action === "status") {
        const state = yield* readPreparedUpdateState
        // While the installer runs, its record already says it was attempted; that is not yet a failure.
        return (yield* isUpdateInstallationActive(options.stateDirectory))
          ? { ...state, transfer: { _tag: "Unavailable", kind: "Installing", message: "An update is being installed.\nCheck again when it finishes: magnitude update status" } } as const
          : state
      }
      if (options.action === "pin") {
        return yield* setFiniteUpdatePin(Option.some(Option.getOrElse(targetVersion, () => CLI_VERSION)))
      }
      if (options.action === "unpin") {
        return yield* setFiniteUpdatePin(Option.none())
      }
      if (options.action === "install") {
        if (Option.isSome(targetVersion)) {
          if (targetVersion.value === CLI_VERSION) {
            return yield* setFiniteUpdatePin(Option.some(CLI_VERSION))
          }
          yield* prepareVersion(targetVersion.value)
        } else {
          const prepared = yield* readPreparedUpdateState
          const pinned = prepared.preference._tag === "Known" ? prepared.preference.pinnedVersion : Option.none<string>()
          const explicitReady = (prepared.transfer._tag === "Ready" || prepared.transfer._tag === "InstallationFailed") && prepared.transfer.explicit
          if (Option.isSome(pinned) && !explicitReady) {
            return yield* new ApplicationUpdateControlFailed({ message: pinnedUpdateRefusal(pinned.value) })
          }
          if (prepared.transfer._tag !== "Ready" && !explicitReady) {
            const downloaded = yield* prepare("download").pipe(
              Effect.catchAll(error => prepared.transfer._tag === "InstallationFailed"
                ? Effect.succeed(prepared)
                : Effect.fail(error)),
            )
            if (downloaded.transfer._tag !== "Ready" && downloaded.transfer._tag !== "InstallationFailed") return downloaded
          }
        }
        if (standalone) {
          yield* acquireUpdateInstallationLease(options.stateDirectory)
          yield* completeStandaloneUpdate({ root: standaloneInstallationRoot(runtime, platform), runningVersion: CLI_VERSION, platform, environment: process.env }).pipe(
            Effect.provide(nativeStandaloneCodeVerifier(platform, addon, preparation.configuration.windowsPublisher)))
          return yield* readPreparedUpdateState
        }
        yield* acquireUpdateInstallationLease(options.stateDirectory)
        yield* completeLinuxForegroundUpdate(options.dataDirectory, process.stdin.isTTY && process.stderr.isTTY ? "Terminal" : "Unattended", CLI_VERSION).pipe(Effect.provide(nodeTerminalCommand))
        return yield* readPreparedUpdateState
      }
      if (options.action === "discard") return yield* discardPreparedUpdate
      return yield* prepare(options.action === "check" ? "check" : "download")
    })
    return yield* execute.pipe(Effect.provideService(PreparedUpdateStore, preparation.store),
      Effect.provideService(UpdatePreferences, preparation.preferences))
  }).pipe(Effect.provide([privateFiles, platform === "win32" ? bundledWindowsNative.host : nativeHostLayer(addon)]))
})).pipe(Effect.provide(BunContext.layer), Effect.mapError(error => new ApplicationUpdateControlFailed({ message: error.message })))

import { dirname, resolve } from "node:path"
import { fileURLToPath } from "node:url"
import { BunContext } from "@effect/platform-bun"
import { Effect, Option } from "effect"
import { applicationStateDirectory, makeDesktopApplicationHost, resolveInstalledApplicationRuntime } from "@magnitudedev/daemon-management/desktop-native"
import { bundledWindowsNative } from "@magnitudedev/daemon-management/bun"
import { isDevelopmentBuild } from "../runtime/environment"

const host = makeDesktopApplicationHost(isDevelopmentBuild()
  ? Option.some(resolve(dirname(fileURLToPath(import.meta.url)), "../../.."))
  : Option.none(), bundledWindowsNative)

export const isStandaloneInstallation = isDevelopmentBuild() ? Effect.succeed(false)
  : resolveInstalledApplicationRuntime(process.execPath, process.platform).pipe(
    Effect.map(runtime => runtime.layout === "Standalone"), Effect.orElseSucceed(() => false), Effect.provide(BunContext.layer))

export const {
  desktopIsolatedProfile, desktopDataDirectory, desktopServiceOrigin, desktopApplication, applicationDataDirectory,
  startDesktopApplication,
  readDesktopLoginStartup, updateDesktopApplication,
} = host

export const updateApplication = (
  action: import("@magnitudedev/sdk/desktop-host").ApplicationUpdateAction,
  targetVersion: Option.Option<string> = Option.none(),
) => Effect.gen(function* () {
  const owner = yield* host.desktopApplication.observe.pipe(Effect.map(Option.some),
    Effect.catchTag("ApplicationControlUnavailable", () => Effect.succeed(Option.none())))
  if (Option.isSome(owner)) {
    const reply = yield* host.updateDesktopApplication(action, targetVersion)
    return {
      owner: owner.value.owner._tag,
      state: reply.state,
      ...(reply.restarting !== undefined ? { restarting: reply.restarting } : {}),
    }
  }
  const { runLocalUpdateMaintenance } = yield* Effect.promise(() => import("./update-maintenance"))
  const stateDirectory = yield* applicationStateDirectory({ platform: process.platform, dataDirectory: host.desktopDataDirectory,
    override: Option.fromNullable(process.env.MAGNITUDE_DESKTOP_STATE_DIR) })
  return { owner: "None" as const, state: yield* runLocalUpdateMaintenance({ action, targetVersion, stateDirectory,
    dataDirectory: host.desktopDataDirectory, isolated: host.desktopIsolatedProfile }) }
})

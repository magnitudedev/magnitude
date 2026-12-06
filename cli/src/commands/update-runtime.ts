import { Data, Effect, Option, Schema } from "effect"
import { ApplicationUpdateAction, type ApplicationUpdateState } from "@magnitudedev/sdk/desktop-host"
import { formatStorageSize } from "@magnitudedev/client-common"
import { isValidVersion } from "@magnitudedev/release"
import { isStandaloneInstallation, updateApplication } from "../server/application"
import { commandEffect } from "./output"
import { containerUpdateNotice } from "@magnitudedev/daemon-management/application-update"
import { CLI_VERSION } from "../version"

export class UpdateCommandFailed extends Data.TaggedError("UpdateCommandFailed")<{
  readonly message: string
}> {}

const failedPhrase = { verify: "could not be verified", install: "failed to install", authorization: "was not authorized to install", startup: "failed to start" } as const

const pinnedVersionOf = (state: ApplicationUpdateState): Option.Option<string> =>
  state.preference._tag === "Known" ? state.preference.pinnedVersion : Option.none()

export const renderApplicationUpdate = (
  state: ApplicationUpdateState,
  owner: "Desktop" | "Headless" | "None" = "Desktop",
  standalone = false,
  runningVersion = CLI_VERSION,
): string => {
  const pinned = pinnedVersionOf(state)
  // A running check supersedes the previous check's offer or failure; only transfers in progress stay visible.
  if (state.check._tag === "Checking" && (state.transfer._tag === "Idle" || state.transfer._tag === "Failed" || state.transfer._tag === "Available" || state.transfer._tag === "ImageAvailable")) {
    return "Checking for updates.\n"
  }
  const pinnedHeader = Option.match(pinned, {
    onNone: () => "",
    onSome: version => version !== runningVersion
      ? `Pinned to Magnitude ${version} (currently running ${runningVersion}).\nSwitch: magnitude update install ${version}\nUnpin: magnitude update unpin\n`
      : `Pinned to Magnitude ${version}.\n`,
  })
  switch (state.transfer._tag) {
    case "Unavailable": case "Failed": return `${state.transfer.message}\n`
    case "Available": {
      if (Option.isSome(pinned)) {
        const offer = `Magnitude ${state.transfer.version} is available (${formatStorageSize(state.transfer.bytes)}).`
        return `${pinnedHeader}${offer}\nUnpin to resume updates: magnitude update unpin\n`
      }
      const offer = `Magnitude ${state.transfer.version} is available (${formatStorageSize(state.transfer.bytes)})`
      const command = standalone ? "magnitude update install" : "magnitude update download"
      return Option.match(state.transfer.failed, {
        onNone: () => `${offer}.\n${standalone ? "Install" : "Download"}: ${command}\n`,
        onSome: failed => `${offer}, but it ${failedPhrase[failed]} on this machine, so it is not downloaded automatically.\n`
          + `A newer release replaces it when one is published. To try it again anyway: ${command}\n`,
      })
    }
    case "Downloading": return `Downloading Magnitude ${state.transfer.version}: ${formatStorageSize(state.transfer.completed)} of ${formatStorageSize(state.transfer.total)}.\nCheck progress: magnitude update status\n`
    case "Staging": return `Preparing Magnitude ${state.transfer.version}.\nCheck progress: magnitude update status\n`
    case "InstallationFailed": return `${state.transfer.message}\nRetry installation: magnitude update install\nDiscard download: magnitude update discard\n`
    case "Ready": return `Magnitude ${state.transfer.version} is ready to install.\n${owner === "Headless"
      ? "`magnitude serve` installs it once it is idle."
      : owner === "None" ? "Install: magnitude update install" : "Install and restart: magnitude update install"}\n`
    case "ImageAvailable": return `${containerUpdateNotice(state.transfer.version, state.transfer.image)}\n`
    case "Cancelling": return "Cancelling the automatic update download.\nCheck progress: magnitude update status\n"
    case "Closed": return "Magnitude is quitting.\n"
    case "Idle": {
      if (Option.isSome(pinned)) {
        if (state.check._tag === "Failed") return `${pinnedHeader}${state.check.message}\n`
        if (pinned.value !== runningVersion) return pinnedHeader
        return `${pinnedHeader}Unpin to resume updates: magnitude update unpin\n`
      }
      return state.check._tag === "Succeeded" ? "Magnitude is up to date.\n"
        : state.check._tag === "Checking" ? "Checking for updates.\n"
        : state.check._tag === "Failed" ? `${state.check.message}\n` : "No update check has completed.\nCheck now: magnitude update\n"
    }
  }
}

/** The reply to an install request a running `magnitude serve` accepts: it installs the update at its next idle point, once the download is verified. */
export const renderIdleInstallation = (state: ApplicationUpdateState, standalone = false): string => state.transfer._tag === "Ready"
  ? `Magnitude ${state.transfer.version} will be installed once \`magnitude serve\` is idle; it restarts into the new version.\nCheck progress: magnitude update status\n`
  : state.transfer._tag === "Downloading" || state.transfer._tag === "Staging"
  ? `Magnitude ${state.transfer.version} is downloading. Once it is verified, \`magnitude serve\` installs it when idle and restarts into the new version.\nCheck progress: magnitude update status\n`
  : renderApplicationUpdate(state, "Headless", standalone)

/** Polls the update status until a check started by `update check` finishes, so its result is what is printed. */
export const awaitUpdateCheck = <A extends { readonly state: ApplicationUpdateState }, E, R>(started: A, status: Effect.Effect<A, E, R>) =>
  started.state.check._tag !== "Checking" ? Effect.succeed(started) : status.pipe(Effect.delay("250 millis"),
    Effect.repeat({ until: result => result.state.check._tag !== "Checking" }),
    Effect.timeout("2 minutes"), Effect.catchTag("TimeoutException", () => Effect.succeed(started)))

/** Returns the failure message when an update action finishes in a failed check or transfer state. */
export const updateFailureMessage = (
  action: ApplicationUpdateAction,
  state: ApplicationUpdateState,
  owner: "Desktop" | "Headless" | "None" = "Desktop",
  standalone = false,
): Option.Option<string> => {
  if (action === "check" && state.check._tag === "Failed") {
    return Option.some(state.check.message)
  }
  if (action === "check" || action === "download" || action === "install") {
    if (state.transfer._tag === "Failed") {
      return Option.some(state.transfer.message)
    }
    if (action === "install" && state.transfer._tag === "InstallationFailed") {
      return Option.some(renderApplicationUpdate(state, owner, standalone).trimEnd())
    }
  }
  return Option.none()
}

export const updateCommand = (
  input: string,
  dependencies: {
    readonly isStandalone: Effect.Effect<boolean>
    readonly runAction: (action: ApplicationUpdateAction, targetVersion?: Option.Option<string>) => Effect.Effect<{ readonly state: ApplicationUpdateState; readonly owner: "Desktop" | "Headless" | "None" }, unknown>
    readonly runningVersion?: string
  } = {
    isStandalone: isStandaloneInstallation,
    runAction: updateApplication,
  },
  versionInput?: string,
) => commandEffect({
  effect: Schema.decodeUnknown(ApplicationUpdateAction)(input).pipe(Effect.flatMap(action => {
    const targetVersion = Option.fromNullable(versionInput?.trim()).pipe(Option.filter(value => value.length > 0))
    if (Option.isSome(targetVersion) && action !== "install" && action !== "pin") {
      return Effect.fail(new UpdateCommandFailed({ message: `\`magnitude update ${action}\` does not accept a version argument.` }))
    }
    if (Option.isSome(targetVersion) && !isValidVersion(targetVersion.value)) {
      return Effect.fail(new UpdateCommandFailed({ message: `Invalid version: ${targetVersion.value}` }))
    }
    return Effect.all({
      standalone: dependencies.isStandalone,
      result: dependencies.runAction(action, targetVersion).pipe(
        Effect.flatMap(result => action === "check" ? awaitUpdateCheck(result, dependencies.runAction("status")) : Effect.succeed(result)),
      ),
    }).pipe(Effect.flatMap(({ standalone, result }) => Option.match(
      updateFailureMessage(action, result.state, result.owner, standalone),
      {
        onNone: () => Effect.succeed({ action, targetVersion, standalone, ...result }),
        onSome: (message) => Effect.fail(new UpdateCommandFailed({ message })),
      },
    )))
  })),
  render: ({ action, targetVersion, standalone, state, owner }) => {
    const runningVersion = dependencies.runningVersion ?? CLI_VERSION
    if (action === "pin") {
      const pinned = Option.getOrElse(pinnedVersionOf(state), () => Option.getOrElse(targetVersion, () => runningVersion))
      return `Pinned to Magnitude ${pinned}. Automatic updates are paused.\nUnpin: magnitude update unpin\n`
    }
    if (action === "unpin") {
      return "Unpinned Magnitude. Updates will follow the release channel again.\n"
    }
    if (action === "install") {
      if (Option.isSome(targetVersion) && targetVersion.value === runningVersion) {
        return `Magnitude ${runningVersion} is already installed and pinned. Automatic updates are paused.\nUnpin: magnitude update unpin\n`
      }
      if (owner === "None") {
        return Option.isSome(targetVersion)
          ? `Magnitude ${targetVersion.value} was installed and pinned.\n`
          : "The Magnitude update was installed.\n"
      }
      if (owner === "Headless") return renderIdleInstallation(state, standalone)
      if (state.transfer._tag === "Downloading" || state.transfer._tag === "Staging") {
        return `Downloading Magnitude ${state.transfer.version} and pinning to it.\nOnce ready, click Restart in the app or run \`magnitude update install\`.\nCheck progress: magnitude update status\n`
      }
      return "Magnitude is stopping its model and service to install the update and restart.\n"
    }
    if (action === "discard") return "The prepared update was discarded.\n"
    return renderApplicationUpdate(state, owner, standalone, runningVersion)
  },
})

export const runUpdate = (input: string, version?: string) => Effect.runPromise(updateCommand(input, undefined, version))

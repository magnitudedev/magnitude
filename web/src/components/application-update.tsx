import { useUiText, translateUi, type UiTranslator } from "../i18n/draft"
import { Result, useAtomSet, useAtomValue } from "@effect-atom/atom-react"
import { ArrowCircleUpIcon, ArrowClockwiseIcon, CircleNotchIcon } from "@phosphor-icons/react"
import { useAgentClient, type ApplicationPage } from "@magnitudedev/client-common"
import type { ApplicationUpdateDowngradeMode, ApplicationUpdateState, OwnerCapability } from "@magnitudedev/sdk"
import { Option } from "effect"
import { createContext, useContext, type ReactNode } from "react"
import { useDisconnectWarning, useRemoteAccess } from "../remote-access"

export type UpdateTransfer = ApplicationUpdateState["transfer"]

/**
 * Where the automatic-download preference stands. A build that doesn't update itself (a development build, an
 * isolated one) has updates unavailable as a whole, with its reason, and is no failure; update setup that failed here
 * is, with its reason, as is a preference that couldn't be read beside working updates or an owner that couldn't be
 * asked. While an update installs as the application starts, the preference is still being read.
 */
export type AutomaticUpdates =
  | { readonly _tag: "Reading" }
  | { readonly _tag: "Known"; readonly autoDownload: boolean; readonly pinnedVersion: Option.Option<string> }
  | { readonly _tag: "NotInThisBuild"; readonly reason: string }
  | { readonly _tag: "SetupFailed"; readonly reason: string }
  | { readonly _tag: "ReadFailed" }

export const pinnedVersionOf = (snapshot: ApplicationUpdateState | null | undefined): Option.Option<string> =>
  snapshot?.preference._tag === "Known" ? (snapshot.preference.pinnedVersion ?? Option.none()) : Option.none()

/** User-facing alert description for Settings -> About, preserving actionable installer diagnostics. */
export const updateAlertDescription = (
  snapshot: ApplicationUpdateState | null | undefined,
  trUi: UiTranslator = (source, params) => translateUi("en", source, params),
): string => {
  const current = snapshot?.transfer
  if (current?._tag === "InstallationFailed") {
    const detail = current.message.trim()
    return detail.length > 0
      ? trUi("{detail} Retry it, or discard its download.", { detail })
      : trUi("The prepared update is still available. Retry it, or discard its download.")
  }
  if (current?._tag === "Ready") {
    return trUi("The prepared update is still available. Retry it, or discard its download.")
  }
  if (snapshot?.check._tag === "Failed") return snapshot.check.message
  if (current?._tag === "Failed") return current.message
  return trUi("Check your connection before trying again.")
}

export const automaticUpdates = (observation: Result.Result<ApplicationUpdateState, unknown>): AutomaticUpdates => {
  if (Result.isFailure(observation)) return { _tag: "ReadFailed" }
  if (!Result.isSuccess(observation)) return { _tag: "Reading" }
  const { transfer, preference } = observation.value
  if (transfer._tag === "Unavailable") {
    switch (transfer.kind) {
      case "NotInThisBuild": return { _tag: "NotInThisBuild", reason: transfer.message }
      case "SetupFailed": return { _tag: "SetupFailed", reason: transfer.message }
      case "Installing": return { _tag: "Reading" }
    }
  }
  return preference._tag === "Known"
    ? { _tag: "Known", autoDownload: preference.autoDownload, pinnedVersion: preference.pinnedVersion ?? Option.none() }
    : { _tag: "ReadFailed" }
}

/** Simple semver comparison (major.minor.patch + prerelease) without pulling Node dependencies into the renderer. */
export const compareSemver = (a: string, b: string): number => {
  const parse = (value: string) => {
    const [core = "", pre = ""] = value.split("+")[0]!.split("-", 2)
    const [major = 0, minor = 0, patch = 0] = core.split(".").map(Number)
    return { major, minor, patch, pre }
  }
  const pa = parse(a), pb = parse(b)
  if (pa.major !== pb.major) return pa.major - pb.major
  if (pa.minor !== pb.minor) return pa.minor - pb.minor
  if (pa.patch !== pb.patch) return pa.patch - pb.patch
  if (pa.pre === pb.pre) return 0
  if (pa.pre === "") return 1
  if (pb.pre === "") return -1
  return pa.pre.localeCompare(pb.pre, undefined, { numeric: true })
}

export interface VersionChoice {
  readonly value: string
  readonly label: string
}

/** Builds deduplicated dropdown options for Settings → About: Latest first, then known versions newest-first. */
export const buildVersionChoices = (options: {
  readonly remoteVersions: ReadonlyArray<string>
  readonly currentVersion?: string
  readonly previousVersion: Option.Option<string>
  readonly pinnedVersion: Option.Option<string>
}, trUi: UiTranslator = (source, params) => translateUi("en", source, params)): ReadonlyArray<VersionChoice> => {
  const unique = new Set<string>(options.remoteVersions)
  if (options.currentVersion) unique.add(options.currentVersion)
  if (Option.isSome(options.previousVersion)) unique.add(options.previousVersion.value)
  if (Option.isSome(options.pinnedVersion)) unique.add(options.pinnedVersion.value)
  const sorted = [...unique].sort((a, b) => compareSemver(b, a))
  return [
    { value: "latest", label: trUi("Latest") },
    ...sorted.map(version => {
      const tags: string[] = []
      if (version === options.currentVersion) tags.push(trUi("current"))
      else if (Option.contains(options.previousVersion, version)) tags.push(trUi("previous"))
      return { value: version, label: tags.length > 0 ? `${version} (${tags.join(", ")})` : version }
    }),
  ]
}

export interface VersionSwitchInstruction {
  readonly hint: string
  readonly command: string
  readonly label: string
}

/** Returns a copyable command when switching to `targetVersion` cannot happen in-place from the GUI. */
export const versionSwitchInstruction = (
  downgradeMode: Option.Option<ApplicationUpdateDowngradeMode> | undefined,
  runningVersion: string | undefined,
  targetVersion: string,
  trUi: UiTranslator = (source, params) => translateUi("en", source, params),
): Option.Option<VersionSwitchInstruction> => {
  const mode = Option.getOrElse(downgradeMode ?? Option.none(), () => "InPlace" as const)
  if (mode === "Docker") {
    return Option.some({
      hint: trUi("Magnitude in a container is switched by pulling its image tag and recreating the container."),
      command: `docker pull magnitudedev/magnitude:${targetVersion}`,
      label: trUi("Copy pull command"),
    })
  }
  if (mode === "LinuxTerminal" && runningVersion !== undefined && compareSemver(targetVersion, runningVersion) < 0) {
    return Option.some({
      hint: trUi("Downgrading the Linux desktop package requires sudo in a terminal. Stop Magnitude first, then run:"),
      command: `magnitude update install ${targetVersion}`,
      label: trUi("Copy install command"),
    })
  }
  return Option.none()
}

/** The application that owns the service, and whether it supports a request. */
export function useApplicationOwner() {
  const client = useAgentClient()
  const owner = useAtomValue(client.Application.WatchApplicationOwner({})).result
  const supports = (capability: OwnerCapability) => Result.isSuccess(owner) && owner.value.capabilities.includes(capability)
  return { owner, supports }
}

/** The owner's update state; initial until the owner reports one. */
export function useApplicationUpdateObservation() {
  const { owner, supports } = useApplicationOwner()
  const observation = Result.flatMap(owner, value => Option.match(value.updates, { onNone: () => Result.initial(), onSome: updates => Result.success(updates) }))
  return { owner, supports, observation, snapshot: Result.isSuccess(observation) ? observation.value : null }
}

/** The update requests, their shared pending state, and Restart behind the remote-viewer disconnect warning. */
export function useApplicationUpdateActions() {
  const client = useAgentClient()
  const checkUpdate = useAtomSet(client.Application.CheckApplicationUpdate)
  const downloadUpdate = useAtomSet(client.Application.DownloadApplicationUpdate)
  const installUpdate = useAtomSet(client.Application.InstallApplicationUpdate)
  const installAppVersion = useAtomSet(client.Application.InstallApplicationVersion)
  const setUpdatePin = useAtomSet(client.Application.SetApplicationUpdatePin)
  const refreshUpdateState = useAtomSet(client.Application.RefreshApplicationUpdateState)
  const discardUpdate = useAtomSet(client.Application.DiscardApplicationUpdate)
  const checking = useAtomValue(client.Application.CheckApplicationUpdate)
  const downloading = useAtomValue(client.Application.DownloadApplicationUpdate)
  const restarting = useAtomValue(client.Application.InstallApplicationUpdate)
  const installingVersion = useAtomValue(client.Application.InstallApplicationVersion)
  const settingPin = useAtomValue(client.Application.SetApplicationUpdatePin)
  const discarding = useAtomValue(client.Application.DiscardApplicationUpdate)
  const disconnect = useDisconnectWarning()
  return {
    check: () => checkUpdate({}),
    download: () => downloadUpdate({}),
    restart: () => disconnect.warn("Restart", () => installUpdate({})),
    installVersion: (version: string) => installAppVersion({ version }),
    setPin: (version: Option.Option<string>) => setUpdatePin({ version }),
    refresh: () => refreshUpdateState({}),
    discard: () => discardUpdate({}),
    checking, downloading, restarting, installingVersion, settingPin, discarding,
    pending: downloading.waiting || restarting.waiting || installingVersion.waiting || settingPin.waiting || discarding.waiting,
    dialog: disconnect.dialog,
  }
}

/** What the sidebar offers for an update: only states a person can act on, or a download already under way. */
export type SidebarUpdate =
  | { readonly _tag: "None" }
  | { readonly _tag: "Available"; readonly version: string; readonly previouslyFailed: boolean }
  | { readonly _tag: "Downloading"; readonly version: string; readonly fraction: Option.Option<number> }
  | { readonly _tag: "Preparing"; readonly version: string }
  | { readonly _tag: "Ready"; readonly version: string; readonly retry: boolean }
  | { readonly _tag: "ImageAvailable"; readonly version: string }

export const sidebarUpdate = (transfer: UpdateTransfer | undefined, pinned = false, remote = false): SidebarUpdate => {
  if (remote && transfer?._tag !== "ImageAvailable") return { _tag: "None" }
  switch (transfer?._tag) {
    case "Available": return pinned ? { _tag: "None" } : { _tag: "Available", version: transfer.version, previouslyFailed: Option.isSome(transfer.failed) }
    case "Downloading": return { _tag: "Downloading", version: transfer.version, fraction: transfer.total > 0 ? Option.some(Math.min(1, transfer.completed / transfer.total)) : Option.none() }
    case "Staging": return { _tag: "Preparing", version: transfer.version }
    case "Ready": return { _tag: "Ready", version: transfer.version, retry: false }
    case "InstallationFailed": return { _tag: "Ready", version: transfer.version, retry: true }
    case "ImageAvailable": return pinned ? { _tag: "None" } : { _tag: "ImageAvailable", version: transfer.version }
    default: return { _tag: "None" }
  }
}

interface SidebarUpdateState {
  readonly update: SidebarUpdate
  readonly busy: boolean
  readonly download: () => void
  readonly restart: () => void
}

/** The sidebar also frames the boot skeleton, before any client exists, where no update is shown. */
const SidebarUpdateContext = createContext<SidebarUpdateState>({ update: { _tag: "None" }, busy: false, download: () => {}, restart: () => {} })
export const useSidebarUpdate = () => useContext(SidebarUpdateContext)

/** Observes the owner's updates once for the sidebar's row and its collapsed toggle. */
export function SidebarUpdateProvider({ children }: { children: ReactNode }) {
  const { remote } = useRemoteAccess()
  const { supports, snapshot } = useApplicationUpdateObservation()
  const actions = useApplicationUpdateActions()
  const pinned = Option.isSome(pinnedVersionOf(snapshot))
  const update = supports("Updates") ? sidebarUpdate(snapshot?.transfer, pinned, remote) : { _tag: "None" as const }
  const busy = actions.pending || actions.checking.waiting || snapshot?.check._tag === "Checking"
  return <SidebarUpdateContext.Provider value={{ update, busy, download: actions.download, restart: actions.restart }}>
    {actions.dialog}{children}
  </SidebarUpdateContext.Provider>
}

const pillBase = "relative flex w-full items-center gap-2.5 overflow-hidden rounded-lg border px-3 py-2 text-left focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-500"
const pillAction = `${pillBase} border-blue-300 text-blue-700 hover:bg-blue-50 disabled:opacity-60 dark:border-blue-400/30 dark:text-blue-400 dark:hover:bg-blue-400/10`
const iconClass = "size-[18px] shrink-0"

/** A title, then the version and what a click does, so the row says which release and how to get it. */
function PillText({ title, detail, attention = false }: { title: string; detail: string; attention?: boolean }) {
  const trUi = useUiText()
  return <>
    <span className="flex min-w-0 flex-1 flex-col">
      <span className="truncate text-sm font-medium leading-5">{title}</span>
      <span className="truncate text-xs leading-4 text-slate-500 dark:text-slate-400">{detail}</span>
    </span>
    {attention && <span aria-label={trUi("Needs attention")} className="size-2 shrink-0 rounded-full bg-orange-400" />}
  </>
}

/** Presentation only: the sidebar row for an update, given what clicking it does. */
export function UpdatePill({ update, busy, onDownload, onRestart, onOpenSettings }: {
  update: SidebarUpdate; busy: boolean; onDownload: () => void; onRestart: () => void; onOpenSettings: () => void
}) {
  const trUi = useUiText()
  switch (update._tag) {
    case "None": return null
    case "Available": return <button type="button" data-update-pill="Available" disabled={busy} className={pillAction}
      title={update.previouslyFailed ? trUi("Version {version} didn’t install last time. Open Settings for details.", { version: update.version }) : trUi("Download version {version}", { version: update.version })}
      onClick={update.previouslyFailed ? onOpenSettings : onDownload}>
      <ArrowCircleUpIcon weight="fill" aria-hidden="true" className={iconClass} />
      <PillText title={trUi("Update available")} detail={update.previouslyFailed ? trUi("{version} · See Settings", { version: update.version }) : trUi("Click to download {version}", { version: update.version })} attention={update.previouslyFailed} />
    </button>
    case "ImageAvailable": return <button type="button" data-update-pill="ImageAvailable" className={pillAction} title={trUi("Version {version} is available as a new image", { version: update.version })} onClick={onOpenSettings}>
      <ArrowCircleUpIcon weight="fill" aria-hidden="true" className={iconClass} />
      <PillText title={trUi("Update available")} detail={trUi("{version} · See Settings", { version: update.version })} />
    </button>
    case "Downloading":
    case "Preparing": {
      const percent = update._tag === "Downloading" ? Option.map(update.fraction, fraction => Math.round(fraction * 100)) : Option.none<number>()
      const detail = `${update.version}${Option.match(percent, { onNone: () => "", onSome: value => ` · ${value}%` })}`
      return <div role="status" data-update-pill={update._tag} title={trUi(update._tag === "Preparing" ? "Preparing version {version}" : "Downloading version {version}", { version: update.version })}
        className={`${pillBase} border-blue-200 text-blue-700 dark:border-blue-400/20 dark:text-blue-400`}>
        <CircleNotchIcon aria-hidden="true" className={`${iconClass} motion-safe:animate-spin`} />
        <PillText title={update._tag === "Preparing" ? trUi("Preparing update") : trUi("Downloading")} detail={detail} />
        {Option.isSome(percent) && <span aria-hidden="true" className="absolute inset-x-0 bottom-0 h-0.5 bg-blue-100 dark:bg-slate-700">
          <span className="block h-full bg-blue-500 transition-[width] duration-300 motion-reduce:transition-none" style={{ width: `${percent.value}%` }} />
        </span>}
      </div>
    }
    case "Ready": return <button type="button" data-update-pill="Ready" disabled={busy} className={pillAction}
      title={update.retry ? trUi("Version {version} didn’t finish installing. Click to restart and try again.", { version: update.version }) : trUi("Restart Magnitude to install version {version}. Restarting stops the running model and service.", { version: update.version })}
      onClick={onRestart}>
      <ArrowClockwiseIcon weight="bold" aria-hidden="true" className={iconClass} />
      <PillText title={trUi("Click to restart")} detail={update.retry ? trUi("{version} didn’t install", { version: update.version }) : trUi("Update {version} ready", { version: update.version })} attention={update.retry} />
    </button>
  }
}

/** The sidebar's update row; absent while the application is up to date or can't update itself. */
export function SidebarUpdatePill({ navigate, onNavigate }: { navigate?: (page: ApplicationPage) => void; onNavigate?: () => void }) {
  const { update, busy, download, restart } = useSidebarUpdate()
  if (update._tag === "None") return null
  return <UpdatePill update={update} busy={busy} onDownload={download} onRestart={restart}
    onOpenSettings={() => { navigate?.("settings"); onNavigate?.() }} />
}

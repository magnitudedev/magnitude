import { useUiText, type UiTranslator } from "./i18n/draft"
import { translate, useLocale, useLanguagePreference, setLanguagePreference, type LanguagePreference } from "./i18n/draft"

import { ChatPage } from "./components/chat"
import { composingKey } from "./components/chat/keyboard"
import { SidePanel } from "./components/panel/side-panel"
import { SkillsSettings } from "./components/skills-settings"
import { ErrorBoundary } from "./components/error-boundary"
import { ErrorNotice, NoticeAction } from "./components/error-notice"
import { RestartNotice, networkWarningTitle, reachableAt, restartReason } from "./components/restart-notice"
import { SkeletonLine, ConnectionsSkeleton } from "./components/page-skeletons"
import { MachineCardSkeleton, ModelsSkeleton } from "./components/models/skeletons"
import { Skeleton } from "./components/ui/skeleton"
import { pageLayout } from "./components/page-layout"
import { ServingUsage } from "./components/serving-usage"
import { setAppearancePreference, useAppearancePreference } from "./stores/appearance-store"
import { Button } from "./components/ui/button"
import { Switch } from "./components/ui/switch"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "./components/ui/select"
import { usePanel } from "./components/panel/state"
import {
  CHAT_WIDTH_CSS,
  MIN_SIDEBAR_WIDTH,
  maxSidebarWidth,
  resetWorkspaceLayout,
  sidebarWidthFor,
  useChatWidth,
  useHasCustomLayout,
  useSidebarWidth,
  type ChatWidth,
} from "./components/panel/widths"
import {
  ArrowLeftIcon,
  ChatCircleIcon,
  PlusIcon,
  ArrowUpRightIcon,
  CubeIcon,
  PlugsIcon,
  ChartBarIcon,
  GearSixIcon,
  HardDrivesIcon,
  LightningIcon,
  PaletteIcon,
  SlidersIcon,
  WifiHighIcon,
  InfoIcon,
  MonitorIcon,
  SunIcon,
  MoonIcon,
  FolderOpenIcon,
  type Icon,
} from "@phosphor-icons/react"
import { CopyCommand } from "./components/copy-command"
import { useEffect, useMemo, useState, useSyncExternalStore, type CSSProperties, type ReactNode } from "react"
import { Atom, Result, useAtomValue, useAtomSet, useAtomMount } from "@effect-atom/atom-react"
import { Cause, Effect, Option } from "effect"
import { DEFAULT_CHAT_FONT_SIZE, type ChatFontSize, type LocalModelsState, type ProviderModelId } from "@magnitudedev/sdk"
import type { AppearancePreference } from "@magnitudedev/sdk/desktop-host"
import { ServerSettingsFailed, type ModelStorageSettings, type NetworkAccessChange, type NetworkAccessSettings, type NetworkBind } from "@magnitudedev/sdk"
import { FolderPicker, choosePath, useNativeOpenPath } from "./components/folder-picker"
import { SettingsGroup, SettingsRow } from "./components/settings-row"
import {
  activeLocalModel,
  deriveHardwareRoles,
  formatLocalModelDisplayName,
  useAgentClient,
  type ApplicationPage,
  type MainPage,
  useLocalModels,
  selectedSession,
  useLocalInferenceHardware,
  formatStorageSize,
  localModelConnectionOptions,
} from "@magnitudedev/client-common"
import { appearanceReadError } from "./appearance"
import { useNavigate, useServerPlatform, useSession } from "./session"
import { formatStartupRetryDescription, useReconnectAttempt, useRetryNowMillis, useServiceObservation, type ServiceObservation, type ServiceView, type StartupRetry } from "./service-view"
import { signOut, useDisconnectWarning, useRemoteAccess, viewerPlatform } from "./remote-access"
import { useNarrowViewport } from "./lib/viewport"
import { AlertDialog, AlertDialogAction, AlertDialogCancel, AlertDialogContent, AlertDialogDescription, AlertDialogFooter, AlertDialogHeader, AlertDialogTitle } from "./components/ui/alert-dialog"
import { ConfirmDialog } from "./components/confirm-dialog"
import { AppModal, ModalBody } from "./components/app-modal"
import { SettingsStatus } from "./components/settings-status"
import { HarnessConnections, type CommandModel } from "./components/harness-connections"
import { HarnessSetupList } from "./components/harness-setup"
import { OtherApps } from "./components/other-apps"
import { ModelLocationsRow, ModelLocationsView } from "./components/model-locations"
import { HuggingFaceRow } from "./components/hugging-face"
import { ModelIdleTimeoutRow } from "./components/model-idle-timeout"
import { ChatFontSizeRow, UiZoomRow } from "./components/display-settings"
import { HostNotices } from "./components/host-notices"
import { ModelsScreen } from "./components/models/models-screen"
import { MachineCard, MachineStrip } from "./components/models/parts"
import type { LocalInferenceHardware } from "@magnitudedev/sdk"
import { useMachineMemoryLimits } from "./components/models/memory-limits"
import { machineView } from "./components/models/machine"
import { Explore, exploreFirst, PopularModelsPreloader } from "./components/models/explore"
import { HuggingFaceLogo } from "./components/model-logo"
import { OnboardingScreen } from "./components/models/onboarding-screen"
import { onThisComputer } from "./components/models/data"
import { onboardingCompletedHere, recordOnboardingCompleted } from "./components/models/onboarding-record"
import { useRecommendations } from "./components/models/recommendations"
import { ChatModelSettings, chatSettingsTarget } from "./components/chat/model-settings"
import { SidebarChats, type SidebarServiceState } from "./components/chat/sidebar-list"
import { SidebarUpdatePill, SidebarUpdateProvider, automaticUpdates, buildVersionChoices, compareSemver, pinnedVersionOf, updateAlertDescription, useApplicationOwner, useApplicationUpdateActions, useApplicationUpdateObservation, useSidebarUpdate, versionSwitchInstruction, type UpdateTransfer } from "./components/application-update"

const ALL_INTERFACES = "all"
const formatHost = (address: string) => address.includes(":") ? `[${address}]` : address
const webAppUrl = (address: string, port: number, tls: boolean) => `${tls ? "https" : "http"}://${formatHost(address)}:${port}`
const inferenceUrl = (address: string, port: number, tls: boolean) => `${webAppUrl(address, port, tls)}/inference/v1`
/** The exact command that moves an existing store; the root holds only hub/, locks/ and one JSON file. */
const moveModelsCommand = (platform: string, from: string, to: string) => platform === "win32"
  ? `robocopy "${from}" "${to}" /E /MOVE`
  : `mv "${from}/"* "${to}/"`

/** The computer Magnitude runs on: its photo, name, memory and free disk. */
function ThisMachineLocal({ hardware }: { readonly hardware: LocalInferenceHardware }) {
  const models = useLocalModels()
  const active = Result.isSuccess(models) ? Option.getOrUndefined(activeLocalModel(models.value)) : undefined
  const loadedModelName = active
    && (active.residency._tag === "Ready" || active.residency._tag === "Loading" || active.residency._tag === "Requested")
    ? formatLocalModelDisplayName(active.model)
    : null
  const memoryLimits = useMachineMemoryLimits(hardware, loadedModelName)
  return <MachineCard machine={machineView(hardware)} {...(memoryLimits ? { memoryLimits } : {})} />
}

function ThisMachine() {
  const { remote } = useRemoteAccess()
  const hardware = useLocalInferenceHardware()
  if (!Result.isSuccess(hardware)) return <MachineCardSkeleton />
  return remote
    ? <MachineCard machine={machineView(hardware.value)} />
    : <ThisMachineLocal hardware={hardware.value} />
}

/**
 * Unified Models hub: switches cleanly between `Your models (N)` and `Explore` via a top-right toggle.
 * Defaults to `Explore` when 0 models exist on this computer, and `Your models` once at least 1 model is present.
 * Deep links and "Explore other quants" jump straight into `Explore` with the search prefilled.
 */
function ModelsPage({ observation, occluded = false }: { observation: ServiceObservation; occluded?: boolean }) {
  const trUi = useUiText()
  const session = useSession()
  const linked = useAtomValue(session.addModelRequest)
  const onboardingDownloading = Option.isSome(useAtomValue(session.onboardingDownload))
  const clearLinked = useAtomSet(useMemo(() => Atom.fn((_: void) => session.clearAddModelRequest), [session]))
  const hardware = useLocalInferenceHardware()
  const models = useLocalModels()
  const [explicitTab, setExplicitTab] = useState<"yours" | "explore" | null>(null)
  const [initialDefault, setInitialDefault] = useState<"yours" | "explore" | null>(null)
  const [foldersOpen, setFoldersOpen] = useState(false)
  const [typed, setTyped] = useState("")
  const [first, setFirst] = useState<{ readonly query: string; readonly repository: string } | null>(null)
  const memory = Result.isSuccess(hardware) ? deriveHardwareRoles(hardware.value).servingMemory : "Device"
  const recommendations = useRecommendations(false, memory)
  const service = Result.isSuccess(observation.service) ? observation.service.value : null
  const ready = service?._tag === "Ready"
  const linkedQuery = Option.map(linked, request => request._tag === "HuggingFace" ? request.repository : request.query)
  const ownedCount = Result.isSuccess(models) ? modelsOnComputer(models.value) : null

  // Lock the initial landing tab once visible and local inventory resolves, so starting a download from Explore doesn't yank the user away.
  // If Onboarding just started a download, land on Your models so the active download progress is visible right away.
  useEffect(() => {
    if (!occluded && initialDefault === null && ownedCount !== null) {
      setInitialDefault(ownedCount === 0 && !onboardingDownloading ? "explore" : "yours")
    }
  }, [occluded, initialDefault, ownedCount, onboardingDownloading])

  const activeTab: "yours" | "explore" =
    ready && Option.isSome(linkedQuery)
      ? "explore"
      : explicitTab ?? (onboardingDownloading ? "yours" : initialDefault) ?? "yours"

  const openYours = () => {
    if (Option.isSome(linked)) clearLinked()
    setExplicitTab("yours")
  }
  const openExplore = ({ query, first: firstRepo }: { readonly query: string; readonly first: string | null }) => {
    if (Option.isSome(linked)) clearLinked()
    setTyped(query)
    setFirst(firstRepo === null ? null : { query, repository: firstRepo })
    setExplicitTab("explore")
  }

  return <>
    <div className="workspace-page-head flex flex-wrap items-center justify-between gap-3">
      <h1 className={pageLayout.pageTitle}>{trUi("Models")}</h1>
      {ready ? (
        <div role="tablist" data-ui-region="models-view" aria-label={trUi("Models view")} className="inline-flex rounded-lg border border-slate-200 bg-white p-0.5 dark:border-slate-750 dark:bg-slate-850">
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "yours"}
            onClick={openYours}
            className={activeTab === "yours"
              ? "cursor-pointer rounded-md bg-blue-50 px-3.5 py-1.5 text-xs font-medium text-blue-700 dark:bg-slate-800 dark:text-blue-400"
              : "cursor-pointer rounded-md px-3.5 py-1.5 text-xs font-medium text-slate-600 transition-colors hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-100"}
          >
            {trUi("Your models")}{ownedCount !== null ? ` (${ownedCount})` : ""}
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "explore"}
            onClick={() => setExplicitTab("explore")}
            className={activeTab === "explore"
              ? "inline-flex cursor-pointer items-center gap-1.5 rounded-md bg-blue-50 px-3.5 py-1.5 text-xs font-medium text-blue-700 dark:bg-slate-800 dark:text-blue-400"
              : "inline-flex cursor-pointer items-center gap-1.5 rounded-md px-3.5 py-1.5 text-xs font-medium text-slate-600 transition-colors hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-100"}
          >
            <HuggingFaceLogo className="size-3.5" />
            {trUi("Explore")}
          </button>
        </div>
      ) : (
        <Skeleton aria-hidden="true" className="h-8 w-44" />
      )}
    </div>
    {ready && Result.isSuccess(hardware) ? <MachineStrip machine={machineView(hardware.value)} formFactor={hardware.value.identity.formFactor} /> : <div className="mb-5" />}
    <div>
      {!ready ? (
        Result.isFailure(observation.service)
          ? <ErrorNotice title={trUi("Magnitude needs your attention")} description={trUi("The inference service is unavailable.")} />
          : (() => {
              const stopping = Result.isSuccess(observation.service) && observation.service.value._tag === "Stopping"
              return <ModelsSkeleton startingService={!stopping} stoppingService={stopping} />
            })()
      ) : activeTab === "explore" ? (
        <Explore
          query={Option.getOrElse(linkedQuery, () => typed)}
          memory={memory}
          recommendations={recommendations}
          first={Option.isNone(linkedQuery) && first !== null && first.query === typed ? exploreFirst(first.repository, recommendations.offered) : null}
          owned={new Set(Result.isSuccess(models) ? [...models.value.models, ...models.value.hidden].filter(onThisComputer).map(model => String(model.modelId)) : [])}
          setQuery={next => {
            if (Option.isSome(linked)) {
              setExplicitTab("explore")
              clearLinked()
            }
            setTyped(next)
          }}
          paused={occluded}
        />
      ) : (
        <>
          {!occluded && <PopularModelsPreloader />}
          <ModelsScreen onExplore={openExplore} onOpenFolders={() => setFoldersOpen(true)} />
        </>
      )}
    </div>
    {foldersOpen && (
      <AppModal title={trUi("Model folders")} onClose={() => setFoldersOpen(false)}>
        <ModalBody>
          <ErrorBoundary
            resetKey="model-folders"
            title={trUi("Model folders couldn’t be displayed")}
            description={trUi("Try again, or manage model folders in Settings → Storage.")}
            actionLabel={trUi("Try again")}
          >
            <ModelLocationsView />
          </ErrorBoundary>
        </ModalBody>
      </AppModal>
    )}
  </>
}
function Connections({ serviceReady, selectedModel }: { serviceReady: boolean; selectedModel: Option.Option<ProviderModelId> }) {
  const trUi = useUiText()
  const service = useSession()
  const models = useLocalModels()
  const commandModels = Result.isSuccess(models) ? localModelConnectionOptions(models.value.models) : []
  const canConnect = serviceReady && commandModels.length > 0
  const navigate = useNavigate()
  const state = useAtomValue(service.application)
  // The desktop app, its service, and the agents always share one computer and user, so it
  // configures agents in place. A browser can't know where its viewer's agents run.
  const desktop = Option.isSome(service.clientWindow)
  // A desktop window serves its own loopback endpoint; a browser reaches the service at its own origin.
  const apiOrigin = desktop
    ? (Result.isSuccess(state) ? Option.some(`http://127.0.0.1:${new URL(state.value.endpoint).port}`) : Option.none<string>())
    : Option.some(window.location.origin)
  const platform = useServerPlatform()
  const { remote } = useRemoteAccess()
  const client = useAgentClient()
  const network = useAtomValue(client.Configuration.GetNetworkAccess({})).result
  const active = Result.isSuccess(models) ? Option.getOrUndefined(activeLocalModel(models.value))?.model.modelId : undefined
  const defaultModel = commandModels.find(model => model.id === active)?.id ?? commandModels[0]?.id
  // One rhythm for the page's blocks, whichever are shown: each is separated from the next by the same gap.
  return <div className="flex flex-col gap-6">
    {!serviceReady && <p className="text-sm text-slate-500">{desktop ? trUi("Configuration checks are available. Check the service in Settings before connecting a harness.") : trUi("Check the service in Settings before setting up an agent.")}</p>}
    {serviceReady && !canConnect && !Result.isInitial(models) && <ErrorNotice severity={Result.isFailure(models) ? "error" : "info"} title={Result.isFailure(models) ? trUi("Couldn’t check available models") : trUi("Download a model to connect an agent")} description={Result.isFailure(models) ? trUi("Check the service in Settings.") : trUi("Choose a compatible model. It doesn’t need to be loaded.")} actions={!Result.isFailure(models) && <Button variant="outline" size="sm" className="mt-1" onClick={() => navigate("models")}>{trUi("Open Models")}</Button>} />}
    {desktop
      ? <DesktopHarnessConnections canConnect={canConnect} models={commandModels} defaultModel={defaultModel} platform={platform} selectedModel={selectedModel} />
      : Option.isSome(apiOrigin) && <HarnessSetupList defaultModel={defaultModel} origin={apiOrigin.value} remote={remote} platform={viewerPlatform()} />}
    {Option.isSome(apiOrigin) && <OtherApps origin={apiOrigin.value} model={defaultModel} platform={remote ? viewerPlatform() : platform} remote={remote} networkAccess={Result.isSuccess(network) && network.value.enabled} onOpenSettings={() => navigate("settings")} />}
  </div>
}
/** One-click connections, for the desktop app only: it runs where the agents run. */
function DesktopHarnessConnections({ canConnect, models, defaultModel, platform, selectedModel }: { canConnect: boolean; models: readonly CommandModel[]; defaultModel: ProviderModelId | undefined; platform: string; selectedModel: Option.Option<ProviderModelId> }) {
  const trUi = useUiText()
  const client = useAgentClient()
  const rows = useAtomValue(client.Connections.WatchHarnessConnections({})).result
  const connect = useAtomSet(client.Connections.ConnectHarness)
  const disconnect = useAtomSet(client.Connections.DisconnectHarness)
  const connecting = useAtomValue(client.Connections.ConnectHarness)
  const disconnecting = useAtomValue(client.Connections.DisconnectHarness)
  const busy = connecting.waiting || disconnecting.waiting
  const error = !busy && firstFailure([connecting, disconnecting])
  return <>
    {error && Result.isFailure(error) && <ErrorNotice title={Result.isFailure(disconnecting) ? trUi("Couldn’t disconnect this agent") : trUi("Couldn’t connect this agent")} description={trUi("Check the agent’s configuration before trying again. Some changes may not have completed.")} />}
    {Result.isFailure(rows) ? <ErrorNotice title={trUi("Couldn’t check your connections")} description={trUi("Connection status is unavailable. Magnitude will check again automatically.")} />
      : !Result.isSuccess(rows) ? <ConnectionsSkeleton />
      : rows.value._tag === "Unavailable" ? <ErrorNotice title={trUi("Couldn’t check your connections")} description={trUi("Magnitude can’t read the saved connection information. Check that its configuration is accessible.")} />
      : <HarnessConnections connections={rows.value.connections} busy={busy} canConnect={canConnect} models={models} defaultModel={defaultModel} platform={platform}
          onConnect={harness => connect({ harness, model: selectedModel, installSkill: true })} onDisconnect={harness => disconnect({ harness })} />}
  </>
}
const firstFailure = (results: ReadonlyArray<Result.Result<unknown, unknown>>) => results.find((result): result is Result.Failure<unknown, unknown> => Result.isFailure(result) && !result.waiting)
function ThemeRow() {
  const trUi = useUiText()
  const appearance = useAppearancePreference()
  const session = useSession()
  const saveAppearance = useMemo(() => Atom.fn((preference: AppearancePreference) => session.saveAppearance(preference).pipe(
    Effect.tap(() => Effect.sync(() => setAppearancePreference(preference))))), [session])
  const save = useAtomSet(saveAppearance)
  const saving = useAtomValue(saveAppearance)
  const readError = useAtomValue(appearanceReadError)
  return <SettingsRow label={trUi("Theme")} alert={!saving.waiting && (Result.isFailure(saving) ? <ErrorNotice title={trUi("Your theme wasn’t saved")} description={trUi("Your previous appearance setting is still in use.")} /> : readError ? <ErrorNotice title={trUi("Couldn’t read your saved theme")} description={trUi("System appearance is being used for this window.")} /> : undefined)} control={
    <div className="inline-flex rounded-md border border-slate-300 p-0.5 dark:border-slate-700" role="group" aria-label={trUi("Theme")}>
      {(["system", "light", "dark"] as const).map(value => { const Icon = value === "system" ? MonitorIcon : value === "light" ? SunIcon : MoonIcon
        return <Button key={value} size="sm" variant={appearance === value ? "secondary" : "ghost"} aria-pressed={appearance === value} disabled={saving.waiting} onClick={() => save(value)}><Icon />{value[0]!.toUpperCase() + value.slice(1)}</Button> })}
    </div>} />
}
function ChatWidthRow() {
  const trUi = useUiText()
  const [chatWidth, saveChatWidth] = useChatWidth()
  const options: ReadonlyArray<{ readonly value: ChatWidth; readonly label: string }> = [
    { value: "standard", label: "Standard" },
    { value: "wide", label: "Wide" },
    { value: "full", label: "Full" },
  ]
  return <SettingsRow label={trUi("Chat width")} hint={trUi("Maximum width of messages and the prompt composer.")} control={
    <div className="inline-flex rounded-md border border-slate-300 p-0.5 dark:border-slate-700" role="group" aria-label={trUi("Chat width")}>
      {options.map(({ value, label }) =>
        <Button key={value} size="sm" variant={chatWidth === value ? "secondary" : "ghost"} aria-pressed={chatWidth === value} onClick={() => saveChatWidth(value)}>{label}</Button>)}
    </div>} />
}
function ResetLayoutRow() {
  const trUi = useUiText()
  const hasCustom = useHasCustomLayout()
  return <SettingsRow label={trUi("Reset layout")} hint={trUi("Restore default chat width and panel sizes.")} control={
    <Button size="sm" variant="outline" disabled={!hasCustom} onClick={resetWorkspaceLayout}>{trUi("Reset")}</Button>} />
}
function LaunchAtLoginRow() {
  const trUi = useUiText()
  const { remote } = useRemoteAccess()
  const client = useAgentClient()
  const { owner, supports } = useApplicationOwner()
  const state = Result.flatMap(owner, value => Option.match(value.loginStartup, { onNone: () => Result.initial(), onSome: login => Result.success(login) }))
  const setLaunchAtLogin = useAtomSet(client.Application.SetLaunchAtLogin)
  const set = (enabled: boolean) => setLaunchAtLogin({ enabled })
  const change = useAtomValue(client.Application.SetLaunchAtLogin)
  if (remote || (Result.isSuccess(owner) && !supports("LaunchAtLogin"))) return null
  const current = Result.isSuccess(state) ? state.value : null
  const enabled = current?._tag === "Enabled" || current?._tag === "RequiresApproval"
  const hint = current?._tag === "Unavailable" ? current.message
    : current?._tag === "RequiresApproval" ? trUi("Allow Magnitude in your system login settings to finish enabling startup.")
    : trUi("Starts in the background with its tray icon.")
  const alert = !change.waiting && Result.isFailure(change) ? <ErrorNotice title={trUi("Couldn’t update launch at login")} description={trUi("Check Magnitude’s status in your system startup settings.")} /> : Result.isFailure(state) ? <ErrorNotice title={trUi("Couldn’t check launch at login")} description={trUi("Magnitude can’t confirm whether it will open when you sign in.")} /> : undefined
  return <SettingsRow label={trUi("Launch at login")} hint={Result.isInitial(state) ? <SkeletonLine className="h-4 text-xs" width="160px" /> : hint} alert={alert}
    control={current && <Switch aria-label={trUi("Launch at login")} checked={enabled} disabled={current._tag === "Unavailable" || change.waiting} onCheckedChange={checked => set(checked)} />} />
}
function ModelStorageRow() {
  const trUi = useUiText()
  const client = useAgentClient()
  const platform = useServerPlatform()
  const settings = useAtomValue(client.Configuration.GetModelStorage({})).result
  const save = useAtomSet(client.Configuration.SetModelStorage)
  const saving = useAtomValue(client.Configuration.SetModelStorage)
  const [choosing, setChoosing] = useState(false)
  const [previousPath, setPreviousPath] = useState<string | null>(null)
  const busy = saving.waiting
  const current = Result.isSuccess(settings) ? settings.value : null
  const native = useNativeOpenPath()
  const applyPath = (next: Option.Option<string>) => {
    if (current) setPreviousPath(current.active)
    save({ path: next })
  }
  const chooseFolder = choosePath(native, { title: trUi("Choose a folder for downloaded models"), defaultPath: current ? Option.some(current.path) : Option.none() }, path => applyPath(Option.some(path)), () => setChoosing(true))
  const failure = firstFailure([saving])
  const refusal = failure ? Option.flatMap(Cause.failureOption(failure.cause), error => error instanceof ServerSettingsFailed ? Option.some(error.message) : Option.none()) : Option.none<string>()
  const switchedLive = current !== null && current.path === current.active && previousPath !== null && previousPath !== current.active
  return <>
    <FolderPicker open={choosing} onOpenChange={setChoosing} initialPath={current ? Option.some(current.path) : Option.none()}
      title={trUi("Choose a folder for downloaded models")} description={trUi("Folders on the computer running Magnitude.")} confirmLabel={trUi("Use this folder")}
      onChoose={path => applyPath(Option.some(path))} />
    <SettingsRow label={trUi("Model storage")} alert={!busy && failure ? <ErrorNotice title={trUi("The model folder wasn’t saved")} description={Option.getOrElse(refusal, () => trUi("Check that the folder is available and writable, then try again."))} /> : Result.isFailure(settings) ? <ErrorNotice title={trUi("Couldn’t read the model folder setting")} description={trUi("The folder used by the running service has not been changed.")} /> : current && Option.isSome(current.warning) ? <ErrorNotice severity="warning" title={current.source === "Configured" ? trUi("Model folder blocks application updates") : trUi("The saved model folder can’t be used")} description={current.warning.value} /> : undefined}
      hint={current ? <span className="block truncate" title={current.path}>{trUi("Current path is")}{" "}<span className="text-slate-700 dark:text-slate-300" data-testid="model-storage-path">{current.path}</span>{current.source === "Default" && trUi(" (default)")}</span>  : Result.isInitial(settings) ? <SkeletonLine className="h-4 text-xs" width="220px" /> : undefined}
      control={<>
        {(current?.source === "Configured" || (current && Option.isSome(current.warning))) && <Button size="sm" variant="ghost" disabled={busy} onClick={() => applyPath(Option.none())}>{trUi("Use default")}</Button>}
        <Button size="sm" variant="outline" disabled={!current || busy} onClick={chooseFolder}><FolderOpenIcon />{busy ? trUi("Switching…") : trUi("Change…")}</Button>
      </>}>
      {current && current.path !== current.active && <div className="mt-2"><RestartRequired storage={Option.some(current)} network={Option.none()} /></div>}
      {switchedLive && <details className="mt-2 text-xs text-slate-600 dark:text-slate-400">
        <summary className="w-fit cursor-pointer rounded py-0.5 hover:underline focus-visible:outline-2 focus-visible:outline-blue-500">{trUi("Switched live · Moving existing models")}</summary>
        <p className="my-2">{trUi("New downloads save to the new folder right away. Existing downloads stay in the previous folder; to move them, run this command:")}</p>
        <CopyCommand command={moveModelsCommand(platform, previousPath, current.active)} label={trUi("Copy move command")} />
      </details>}
    </SettingsRow>
  </>
}
function useRestartPending() {
  const client = useAgentClient()
  const storage = useAtomValue(client.Configuration.GetModelStorage({})).result
  const network = useAtomValue(client.Configuration.GetNetworkAccess({})).result
  const storageValue = Result.isSuccess(storage) ? storage.value : null
  return { storageValue, storagePending: storageValue !== null && storageValue.path !== storageValue.active, network: Result.isSuccess(network) && network.value.pending ? Option.some(network.value) : Option.none() }
}
/** Restarts Magnitude where its owner can, telling remote viewers first that they will be disconnected. */
function RestartRequired({ storage, network }: { storage: Option.Option<ModelStorageSettings>; network: Option.Option<NetworkAccessSettings> }) {
  const trUi = useUiText()
  const client = useAgentClient()
  const platform = useServerPlatform()
  const { supports } = useApplicationOwner()
  const restartApplication = useAtomSet(client.Application.RestartApplication)
  const disconnect = useDisconnectWarning()
  const relaunching = useAtomValue(client.Application.RestartApplication)
  return <>
    {disconnect.dialog}
    <RestartNotice reason={restartReason({ storage: Option.isSome(storage), network }, trUi)} canRestart={supports("RestartService")}
      failed={Result.isFailure(relaunching) && !relaunching.waiting} restarting={relaunching.waiting}
      onRestart={() => disconnect.warn("Restart", () => restartApplication({}))}>
      {Option.isSome(storage) && <details className="mt-2 text-xs text-slate-600 dark:text-slate-400">
        <summary className="w-fit cursor-pointer rounded py-0.5 hover:underline focus-visible:outline-2 focus-visible:outline-blue-500">{trUi("Moving existing models")}</summary>
        <p className="my-2">{trUi("Existing downloads stay in the previous folder. To move them, quit Magnitude, run this command, then open Magnitude again.")}</p>
        <CopyCommand command={moveModelsCommand(platform, storage.value.active, storage.value.path)} label={trUi("Copy move command")} />
      </details>}
    </RestartNotice>
  </>
}
/** Below the page, in its own space, so the page's content scrolls above it rather than under it. */
function RestartRequiredBar() {
  const { storageValue, storagePending, network } = useRestartPending()
  if (!storagePending && Option.isNone(network)) return null
  return <div className="shrink-0 border-t border-slate-200 px-4 py-3 dark:border-slate-750 md:px-10">
    <div className="mx-auto max-w-[min(100%,72rem)]"><RestartRequired storage={storagePending ? Option.fromNullable(storageValue) : Option.none()} network={network} /></div>
  </div>
}

/** Describe the actual reachable inference endpoint and its authentication requirement. */
export function NetworkEndpointRow({ address, settings, trUi }: { address: string; settings: Pick<NetworkAccessSettings, "requireApiKey" | "port" | "tls">; trUi: UiTranslator }) {
  return <SettingsRow nested label={trUi("Reachable at")} hint={settings.requireApiKey
    ? trUi("Use this as the OpenAI-compatible base URL on other devices, with the API key above. Anthropic-compatible apps use /inference/anthropic on the same address.")
    : trUi("Use this as the OpenAI-compatible base URL on other devices. Anthropic-compatible apps use /inference/anthropic on the same address.")}>
    <div className="mt-2"><CopyCommand command={inferenceUrl(address, settings.port, settings.tls)} label={trUi("Copy base URL")} /></div>
  </SettingsRow>
}

function NetworkAccessRows() {
  const trUi = useUiText()
  const client = useAgentClient()
  const { remote } = useRemoteAccess()
  const settings = useAtomValue(client.Configuration.GetNetworkAccess({})).result
  const save = useAtomSet(client.Configuration.SetNetworkAccess)
  const update = (change: Partial<NetworkAccessChange>) => save({ enabled: Option.none(), bind: Option.none(), requireApiKey: Option.none(), remoteApp: Option.none(), ...change })
  const disconnect = useDisconnectWarning()
  const updating = useAtomValue(client.Configuration.SetNetworkAccess)
  const regenerate = useAtomSet(client.Configuration.RegenerateNetworkApiKey)
  const regenerating = useAtomValue(client.Configuration.RegenerateNetworkApiKey)
  const current = Result.isSuccess(settings) ? settings.value : null
  // A container always serves on every interface with a key, set by its environment; Settings only shows it.
  // Remote browser sessions cannot change network access (SetNetworkAccess and RegenerateNetworkApiKey are loopback-only).
  const managed = current?.container === true
  const readOnly = managed || remote
  const busy = updating.waiting || regenerating.waiting || readOnly
  const failure = firstFailure([updating, regenerating])
  const reachable = current ? Option.getOrUndefined(reachableAt(current)) : undefined
  return <>
    {disconnect.dialog}
    <SettingsRow label={trUi("Network access")} hint={current ? <>{managed ? trUi("Set by the container: it accepts connections on every interface with an API key. MAGNITUDE_NETWORK_KEY sets the key and MAGNITUDE_ALLOWED_HOSTS adds host names. ") : remote ? trUi("Network access settings can only be changed on the computer running Magnitude. ") : trUi("Let other devices on your network use Magnitude for inference. ")}<a href={managed ? "https://docs.magnitude.dev/installation/docker" : "https://docs.magnitude.dev/api/network-access"} target="_blank" rel="noreferrer" className="inline-flex items-center gap-0.5 font-medium text-slate-700 hover:underline dark:text-slate-300">{managed ? trUi("Docker guide") : trUi("Network access guide")}<ArrowUpRightIcon aria-hidden="true" className="size-3" /></a></> : Result.isInitial(settings) ? <SkeletonLine className="h-4 text-xs" width="240px" /> : undefined}
      alert={!busy && failure ? <ErrorNotice title={trUi("Network settings weren’t saved")} description={trUi("Your previous saved settings are still in use.")} /> : Result.isFailure(settings) ? <ErrorNotice title={trUi("Couldn’t read network settings")} description={trUi("The running service’s network settings have not been changed.")} /> : current && Option.isSome(current.warning) ? <ErrorNotice severity="warning" title={networkWarningTitle(current.warning.value, trUi)} description={current.warning.value} /> : undefined}
      control={current && <Switch aria-label={trUi("Network access")} checked={current.enabled} disabled={busy} onCheckedChange={checked => checked ? update({ enabled: Option.some(true) }) : disconnect.warn("TurnOffNetworkAccess", () => update({ enabled: Option.some(false) }))} />}>
      {current?.pending && !managed && <div className="mt-2"><RestartRequired storage={Option.none()} network={Option.some(current)} /></div>}
    </SettingsRow>
    {current?.enabled && <>
      {!managed && <SettingsRow nested label={trUi("Address")} hint={current.interfaces.length === 0 ? trUi("No network interfaces were found.") : trUi("Which of this computer's addresses accepts connections.")}
        control={<Select disabled={busy} items={[{ value: ALL_INTERFACES, label: trUi("All interfaces") }, ...current.interfaces.map(entry => ({ value: entry.address, label: `${entry.address} (${entry.kind === "tailscale" ? "Tailscale" : entry.name})` }))]}
          value={Option.getOrElse(current.bind, () => ALL_INTERFACES)} onValueChange={value => value === ALL_INTERFACES || value === null ? update({ bind: Option.some<NetworkBind>({ _tag: "AllInterfaces" }) }) : disconnect.warn("ChangeAddress", () => update({ bind: Option.some<NetworkBind>({ _tag: "Address", address: String(value) }) }))}>
          <SelectTrigger aria-label={trUi("Network address")} className="min-w-56"><SelectValue /></SelectTrigger>
          <SelectContent>{[<SelectItem key={ALL_INTERFACES} value={ALL_INTERFACES}>{trUi("All interfaces")}</SelectItem>, ...current.interfaces.map(entry => <SelectItem key={entry.address} value={entry.address}>{entry.address} ({entry.kind === "tailscale" ? trUi("Tailscale") : entry.name})</SelectItem>)]}</SelectContent>
        </Select>} />}
      <SettingsRow nested label={trUi("API key")} hint={current.requireApiKey ? trUi("Other devices must send this key as a Bearer token.") : current.remoteApp ? trUi("Inference works without a key on this network. Signing in to the remote web interface still requires this key.") : trUi("Other devices can connect without a key. Only do this on a network you trust.")}
        control={<>{!readOnly && <Button size="sm" variant="ghost" disabled={busy} onClick={() => disconnect.warn("RegenerateKey", () => regenerate({}))}>{trUi("Regenerate")}</Button>}<span className="flex items-center gap-2 text-sm text-slate-600 dark:text-slate-400"><span aria-hidden="true">{trUi("Require")}</span><Switch aria-label={trUi("Require API key")} checked={current.requireApiKey} disabled={busy} onCheckedChange={checked => checked ? update({ requireApiKey: Option.some(true) }) : disconnect.warn("StopRequiringKey", () => update({ requireApiKey: Option.some(false) }))} /></span></>}>
        {Option.isSome(current.apiKey) && (current.requireApiKey || current.remoteApp) && <div className="mt-2"><CopyCommand command={current.apiKey.value} label={trUi("Copy API key")} /></div>}
      </SettingsRow>
      <SettingsRow nested label={trUi("Remote web interface")}
        hint={managed ? trUi("Always on in a container. Anyone with the network API key can sign in to the web interface to manage models and chats.") : trUi("Let other devices open this web interface using the API key above. Anyone with the key can manage models and chats; bind to Tailscale or a private IP rather than all interfaces.")}
        control={<Switch aria-label={trUi("Remote web interface")} checked={current.remoteApp} disabled={busy} onCheckedChange={checked => update({ remoteApp: Option.some(checked) })} />}>
        {current.remoteApp && reachable && !managed && !current.pending && <div className="mt-2"><CopyCommand command={webAppUrl(reachable, current.port, current.tls)} label={trUi("Copy web interface URL")} /></div>}
      </SettingsRow>
      {reachable && !managed && <NetworkEndpointRow address={reachable} settings={current} trUi={trUi} />}
    </>}
  </>
}
function AutomaticUpdatesRow() {
  const trUi = useUiText()
  const { remote } = useRemoteAccess()
  const client = useAgentClient()
  const { owner, supports, observation, snapshot } = useApplicationUpdateObservation()
  const saveAutoDownload = useAtomSet(client.Application.SetApplicationAutoDownload)
  const saveUpdatePin = useAtomSet(client.Application.SetApplicationUpdatePin)
  const setAutoDownload = (enabled: boolean) => saveAutoDownload({ enabled })
  const saving = useAtomValue(client.Application.SetApplicationAutoDownload)
  const unpinning = useAtomValue(client.Application.SetApplicationUpdatePin)
  if (remote || (Result.isSuccess(owner) && !supports("Updates"))) return null
  const status = automaticUpdates(observation)
  const pinned = status._tag === "Known" ? status.pinnedVersion : Option.none<string>()
  const closed = snapshot?.transfer._tag === "Closed"
  return <SettingsRow label={trUi("Automatic updates")}
    hint={status._tag === "Reading" ? <SkeletonLine className="h-4 text-xs" width="200px" />
      : status._tag === "Known" && Option.isSome(pinned) ? trUi("Paused while pinned to {version}.", { version: pinned.value })
      : status._tag === "Known" ? trUi("Download updates in the background when they are available.")
      : status._tag === "NotInThisBuild" ? status.reason
      : undefined}
    alert={(Result.isFailure(saving) && !saving.waiting) || (Result.isFailure(unpinning) && !unpinning.waiting)
      ? <ErrorNotice title={trUi("Update preferences weren’t saved")} description={trUi("Your previous preference is still in use.")} />
      : status._tag === "ReadFailed" ? <ErrorNotice title={trUi("Couldn’t read update preferences")} description={trUi("Automatic downloads are unavailable until your preference can be read.")} />
      : status._tag === "SetupFailed" ? <ErrorNotice title={trUi("Automatic updates couldn’t be set up")} description={status.reason} />
      : undefined}
    control={snapshot && <div className="flex items-center gap-2">
      {Option.isSome(pinned) && <Button size="sm" variant="outline" disabled={unpinning.waiting || closed} onClick={() => saveUpdatePin({ version: Option.none() })}>{trUi("Unpin")}</Button>}
      <Switch aria-label={trUi("Automatic updates")} checked={status._tag === "Known" && Option.isNone(pinned) && status.autoDownload} disabled={status._tag !== "Known" || Option.isSome(pinned) || saving.waiting || unpinning.waiting || closed} onCheckedChange={checked => setAutoDownload(checked)} />
    </div>} />
}
const failedUpdatePhrase = { verify: " · It couldn’t be verified on this computer, so it isn’t downloaded automatically.", install: " · It failed to install on this computer, so it isn’t downloaded automatically.", authorization: " · It wasn’t authorized to install on this computer, so it isn’t downloaded automatically.", startup: " · It failed to start on this computer, so it isn’t downloaded automatically." } as const

function AboutRow() {
  const trUi = useUiText()
  const { remote } = useRemoteAccess()
  const client = useAgentClient()
  const health = useAtomValue(client.Connection.Health({})).result
  const runningVersion = Result.isSuccess(health) ? String(health.value.version) : undefined
  const { observation, snapshot } = useApplicationUpdateObservation()
  const { check, discard, download, restart, checking, downloading, restarting, discarding, pending, dialog } = useApplicationUpdateActions()
  const pinned = pinnedVersionOf(snapshot)
  const canManageUpdates = !remote
  const version = runningVersion
    ? Option.match(pinned, {
      onNone: () => `Magnitude ${runningVersion}`,
      onSome: value => value === runningVersion ? trUi("Magnitude {version} · Pinned", { version: runningVersion }) : trUi("Magnitude {version} · Pinned to {target}", { version: runningVersion, target: value }),
    })
    : Result.isFailure(health) ? "Magnitude" : <SkeletonLine className="h-5 text-sm" width="120px" />
  const current: UpdateTransfer | undefined = snapshot?.transfer
  const message = !current ? Result.isFailure(observation) ? trUi("Update status unavailable.") : trUi("Reading update status…")
    : current._tag === "Idle" ? Option.match(pinned, {
      onNone: () => snapshot?.check._tag === "Succeeded" ? trUi("You’re up to date.") : trUi("Checks for updates automatically."),
      onSome: () => trUi("Automatic updates are paused."),
    })
    : current._tag === "Available" ? Option.match(pinned, {
      onNone: () => trUi("Version {version} is available · {size}{detail}", { version: current.version, size: formatStorageSize(current.bytes), detail: Option.match(current.failed, { onNone: () => "", onSome: failed => trUi(failedUpdatePhrase[failed]) }) }),
      onSome: value => trUi("Pinned to {target} · Version {version} is available.", { target: value, version: current.version }),
    })
    : current._tag === "Downloading" ? trUi("Downloading version {version} · {done} of {total}", { version: current.version, done: formatStorageSize(current.completed), total: formatStorageSize(current.total) })
    : current._tag === "Cancelling" ? trUi("Stopping automatic download…")
    : current._tag === "Staging" ? trUi("Preparing version {version}…", { version: current.version })
    : current._tag === "Ready" ? trUi("Version {version} is ready. Restarting stops the running model and service.", { version: current.version })
    : current._tag === "ImageAvailable" ? trUi("Version {version} is available. Pull the new image and recreate the container.", { version: current.version })
    : current._tag === "Closed" ? trUi("Magnitude is quitting…") : current._tag === "Unavailable" ? trUi("Updates aren’t available right now.") : undefined
  const actionFailure = firstFailure([checking, downloading, restarting, discarding])
  const checkFailed = snapshot?.check._tag === "Failed"
  const installable = current?._tag === "Ready" || current?._tag === "InstallationFailed"
  const hasFailure = Boolean(actionFailure || checkFailed || current?._tag === "Failed" || current?._tag === "InstallationFailed")
  const busy = pending || checking.waiting || snapshot?.check._tag === "Checking"
  const actions = <>
    {canManageUpdates && installable ? <><NoticeAction disabled={busy} onClick={() => restart()}>{trUi("Retry update")}</NoticeAction><NoticeAction disabled={busy} onClick={() => discard()}>{trUi("Discard download")}</NoticeAction></>
      : canManageUpdates && current?._tag === "Available" && Option.isNone(pinned) ? <NoticeAction disabled={busy} onClick={() => download()}>{trUi("Download update")}</NoticeAction>
      : current && !["Unavailable", "Closed"].includes(current._tag) ? <NoticeAction disabled={busy} onClick={() => check()}>{trUi("Check for updates")}</NoticeAction> : null}
  </>
  const restartLabel = installable && current.explicit ? trUi("Restart to install {version}", { version: current.version }) : trUi("Restart to update")
  return <>{dialog}<SettingsRow label={version} hint={Result.isInitial(observation) ? <SkeletonLine className="h-4 text-xs" width="160px" /> : message}
    children={current?._tag === "ImageAvailable" && <div className="mt-2"><CopyCommand command={`docker pull ${current.image}`} label={trUi("Copy pull command")} /></div>}
    alert={hasFailure && !busy ? <ErrorNotice
      title={Result.isFailure(discarding) && !discarding.waiting ? trUi("Couldn’t discard the update") : current?._tag === "InstallationFailed" ? trUi("Update {version} wasn’t completed", { version: current.version }) : checkFailed ? trUi("Couldn’t check for updates") : trUi("The update couldn’t finish")}
      description={updateAlertDescription(snapshot, trUi)}
      actions={actions} /> : undefined}
    control={hasFailure ? busy ? <span className="text-xs text-slate-500">{trUi("Working…")}</span> : null : <>
      {canManageUpdates && installable && <Button size="sm" variant="ghost" disabled={pending} onClick={() => discard()}>{trUi("Discard download")}</Button>}
      {canManageUpdates && installable ? <Button size="sm" disabled={pending} onClick={() => restart()}>{restartLabel}</Button>
        : canManageUpdates && current?._tag === "Available" && Option.isNone(pinned) ? <Button size="sm" disabled={pending} onClick={() => download()}>{trUi("Download update")}</Button>
        : current && !["Unavailable", "Closed"].includes(current._tag) ? <Button size="sm" variant="outline" disabled={busy} onClick={() => check()}>{busy ? trUi("Checking…") : trUi("Check for updates")}</Button>
        : null}
    </>} /></>
}

function VersionRow() {
  const trUi = useUiText()
  const { remote } = useRemoteAccess()
  const client = useAgentClient()
  const health = useAtomValue(client.Connection.Health({})).result
  const runningVersion = Result.isSuccess(health) ? String(health.value.version) : undefined
  const { supports, snapshot } = useApplicationUpdateObservation()
  const { setPin, installVersion, refresh, settingPin, installingVersion, pending } = useApplicationUpdateActions()
  const [selectedTarget, setSelectedTarget] = useState<string | null>(null)
  useEffect(() => { if (!remote) refresh() }, [client, remote])
  if (!snapshot) return null
  const isDocker = Option.contains(snapshot.downgradeMode ?? Option.none(), "Docker")
  if (remote && !isDocker) return null
  if (!supports("Updates") && !isDocker) return null
  if (snapshot.transfer._tag === "Unavailable" && !isDocker) return null
  const pinned = pinnedVersionOf(snapshot)
  const previous = snapshot.previousVersion ?? Option.none<string>()
  const versionsState = Option.getOrElse(snapshot.availableVersions ?? Option.none(), () => ({ _tag: "Idle" as const }))
  const remoteVersions = versionsState._tag === "Loaded" ? versionsState.versions : []
  const choices = buildVersionChoices({ remoteVersions, currentVersion: runningVersion, previousVersion: previous, pinnedVersion: pinned }, trUi)
  const activeTransfer = snapshot.transfer._tag === "Downloading" || snapshot.transfer._tag === "Staging" || snapshot.transfer._tag === "Cancelling"
  const closed = snapshot.transfer._tag === "Closed"
  const disabled = pending || activeTransfer || closed
  const pinnedDiffers = selectedTarget === null && Option.isSome(pinned) && runningVersion !== undefined && pinned.value !== runningVersion
  const selectedInstruction = selectedTarget ? versionSwitchInstruction(snapshot.downgradeMode, runningVersion, selectedTarget, trUi) : Option.none()
  const pinnedInstruction = pinnedDiffers && Option.isSome(pinned)
    ? versionSwitchInstruction(snapshot.downgradeMode, runningVersion, pinned.value, trUi)
    : Option.none()
  const commandInstruction = Option.isSome(selectedInstruction) ? selectedInstruction : pinnedInstruction
  const confirmTarget = selectedTarget !== null && Option.isNone(selectedInstruction) ? selectedTarget : null
  const isRevert = confirmTarget !== null && runningVersion !== undefined && compareSemver(confirmTarget, runningVersion) < 0
  const currentValue = (selectedTarget !== null && Option.isSome(selectedInstruction) ? selectedTarget : null) ?? Option.getOrElse(pinned, () => "latest")
  const canQuickRevert = Option.isSome(previous) && runningVersion !== undefined && compareSemver(previous.value, runningVersion) < 0
    && !activeTransfer && !closed && selectedTarget !== previous.value
  const error = firstFailure([settingPin, installingVersion])
  const errorMessage = error
    ? Option.match(Cause.failureOption(error.cause), {
      onNone: () => trUi("Check your connection before trying again."),
      onSome: failure => typeof failure === "object" && failure !== null && "message" in failure && typeof failure.message === "string"
        ? failure.message
        : trUi("Check your connection before trying again."),
    })
    : undefined
  const onSelect = (next: string | null) => {
    if (!next) return
    if (next === "latest") {
      setSelectedTarget(null)
      if (!isDocker && Option.isSome(pinned)) setPin(Option.none())
      return
    }
    if (next === runningVersion) {
      setSelectedTarget(null)
      if (!isDocker) setPin(Option.some(next))
      return
    }
    setSelectedTarget(next)
  }
  const hint = versionsState._tag === "Loading" ? trUi("Loading releases…")
    : versionsState._tag === "Failed" ? trUi("Offline · saved in ~/.magnitude/config.json")
    : isDocker ? trUi("Choose a tag to copy its pull command.")
    : trUi("Saved in ~/.magnitude/config.json")
  return <>
    <ConfirmDialog
      open={confirmTarget !== null}
      onOpenChange={open => { if (!open) setSelectedTarget(null) }}
      title={confirmTarget ? (isRevert ? trUi("Revert to Magnitude {version}?", { version: confirmTarget }) : trUi("Switch to Magnitude {version}?", { version: confirmTarget })) : ""}
      description={confirmTarget ? trUi("Magnitude will download {version}, pin to it, and pause automatic updates.", { version: confirmTarget }) : undefined}
      confirmLabel={confirmTarget ? trUi("Install {version}", { version: confirmTarget }) : trUi("Install")}
      onConfirm={() => {
        if (!confirmTarget) return
        const target = confirmTarget
        setSelectedTarget(null)
        installVersion(target)
      }}
    />
    <SettingsRow label={trUi("Release")} hint={hint}
      alert={errorMessage && !pending ? <ErrorNotice title={trUi("Couldn’t change version")} description={errorMessage} /> : undefined}
      control={<div className="flex items-center gap-2">
        {canQuickRevert && Option.isSome(previous) && (
          <Button size="sm" variant="outline" disabled={disabled} onClick={() => setSelectedTarget(previous.value)}>
            {trUi("Revert to")}{" "}{previous.value}
          </Button>
        )}
        <Select items={choices} value={currentValue} onValueChange={onSelect} disabled={disabled}>
          <SelectTrigger aria-label={trUi("Magnitude release")} className="w-44 text-[13px]"><SelectValue /></SelectTrigger>
          <SelectContent>{choices.map(choice => <SelectItem key={choice.value} value={choice.value}>{choice.label}</SelectItem>)}</SelectContent>
        </Select>
      </div>}>
      {Option.isSome(commandInstruction) && (
        <div className="mt-2 space-y-1.5">
          <p className="text-xs text-slate-500 dark:text-slate-400">{commandInstruction.value.hint}</p>
          <CopyCommand command={commandInstruction.value.command} label={commandInstruction.value.label} />
        </div>
      )}
    </SettingsRow>
  </>
}
function SignOutRow() {
  const trUi = useUiText()
  const { origin } = useRemoteAccess()
  const action = useMemo(() => Atom.fn((_: void) => signOut(origin)), [origin])
  const run = useAtomSet(action)
  const signingOut = useAtomValue(action)
  return <SettingsRow label={trUi("Signed in from another device")} hint={trUi("This browser controls Magnitude at {host}.", { host: new URL(origin).host })}
    alert={Result.isFailure(signingOut) && !signingOut.waiting ? <ErrorNotice title={trUi("Couldn’t sign out")} description={trUi("Check that this device can still reach Magnitude, then try again.")} /> : undefined}
    control={<Button size="sm" variant="outline" disabled={signingOut.waiting} onClick={() => run()}>{trUi("Sign out")}</Button>} />
}
type SettingsTab = "general" | "appearance" | "chat" | "skills" | "storage" | "network" | "usage" | "about"
const settingsTabs: ReadonlyArray<{ readonly key: SettingsTab; readonly label: string; readonly icon: Icon }> = [
  { key: "general", label: "General", icon: SlidersIcon },
  { key: "appearance", label: "Appearance", icon: PaletteIcon },
  { key: "chat", label: "Chat", icon: ChatCircleIcon },
  { key: "skills", label: "Skills", icon: LightningIcon },
  { key: "storage", label: "Storage", icon: HardDrivesIcon },
  { key: "network", label: "Network", icon: WifiHighIcon },
  { key: "usage", label: "Usage", icon: ChartBarIcon },
  { key: "about", label: "About", icon: InfoIcon },
]
const settingsTabFor = (page: ApplicationPage): SettingsTab => page === "usage" ? page : "general"

/**
 * Settings in its modal: its sections listed on the left, or in a menu above them in a narrow window, and the chosen
 * one beside them. Model locations replaces the section, with a back arrow over it.
 */
function SettingsModal({ observation, initial, onClose }: { observation: ServiceObservation; initial: SettingsTab; onClose: () => void }) {
  const trUi = useUiText()
  // A fresh mount observes hand edits; writes refresh in their own Effect actions.
  const client = useAgentClient()
  const navigate = useNavigate()
  const { remote } = useRemoteAccess()
  const narrow = useNarrowViewport()
  // A model's "Chat settings" shortcut opens Settings on Chat with that model chosen; opening spends the shortcut.
  const target = useAtomValue(chatSettingsTarget)
  const setTarget = useAtomSet(chatSettingsTarget)
  const [shortcut] = useState(target)
  useEffect(() => { if (target !== null) setTarget(null) }, [target])
  const [tab, setTab] = useState<SettingsTab>(shortcut !== null ? "chat" : initial)
  const [locations, setLocations] = useState(false)
  const refreshUpdateState = useAtomSet(client.Application.RefreshApplicationUpdateState)
  useEffect(() => { if (!remote) refreshUpdateState({}) }, [client, remote])
  useAtomMount(useMemo(() => Atom.make(Effect.all([Atom.refresh(client.Configuration.GetModelStorage({})), Atom.refresh(client.Configuration.GetModelIdleTimeout({})), Atom.refresh(client.Configuration.GetMaxToolCallsPerTurn({})), Atom.refresh(client.Configuration.GetChatInstructions({})), Atom.refresh(client.Configuration.GetChatFontSize({})), Atom.refresh(client.Configuration.GetNetworkAccess({})), Atom.refresh(client.Models.ListModelLocations({}))], { discard: true })), [client]))
  const locale = useLocale(); const preference = useLanguagePreference(); const t = (key: import("./i18n/draft").MessageKey) => translate(locale, key); const localizedTabs = settingsTabs.map(item => ({ ...item, label: t(item.key) })); const choose = (next: SettingsTab) => { setLocations(false); setTab(next) }
  return <AppModal kind="settings" title={t("settings")} onClose={onClose}>
    <div className={narrow ? "flex min-h-0 flex-1 flex-col" : "flex min-h-0 flex-1"}>
      {narrow
        ? <div className="shrink-0 border-b border-slate-200 px-6 py-3 dark:border-slate-750">
            <Select items={localizedTabs.map(({ key, label }) => ({ value: key, label }))} value={tab} onValueChange={next => { if (next) choose(next as SettingsTab) }}>
              <SelectTrigger aria-label={t("settingsSection")} className="w-full text-[13px]"><SelectValue /></SelectTrigger>
              <SelectContent>{localizedTabs.map(({ key, label }) => <SelectItem key={key} value={key}>{label}</SelectItem>)}</SelectContent>
            </Select>
          </div>
        : <nav data-ui-region="settings-sections" aria-label={t("settingsSections")} className="flex w-44 shrink-0 flex-col gap-0.5 border-r border-slate-200 p-3 dark:border-slate-750">
            {localizedTabs.map(({ key, label, icon: TabIcon }) =>
              <button key={key} type="button" aria-current={tab === key ? "page" : undefined} onClick={() => choose(key)}
                className={`flex h-8 items-center gap-2.5 rounded-md px-2.5 text-left text-[13px] font-medium ${tab === key ? "bg-slate-100 text-slate-900 dark:bg-slate-800 dark:text-slate-100" : "text-slate-600 hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-slate-800"}`}>
                <TabIcon className="size-4 shrink-0" />{label}
              </button>)}
          </nav>}
      <div className="flex min-h-0 min-w-0 flex-1 flex-col">
        {locations ? <>
          <div className="flex shrink-0 items-center gap-2 border-b border-slate-200 px-6 py-3 dark:border-slate-750">
            <Button variant="ghost" size="icon-sm" aria-label={t("back")} className="-ml-2" onClick={() => setLocations(false)}><ArrowLeftIcon /></Button>
            <h2 className="truncate text-sm font-semibold">{trUi("Model locations")}</h2>
          </div>
          <ModalBody>
            <ErrorBoundary
              resetKey="locations"
              title={trUi("This section couldn’t be displayed")}
              description={trUi("Try again, or switch to another Settings section.")}
              actionLabel={trUi("Try again")}
            >
              <ModelLocationsView />
            </ErrorBoundary>
          </ModalBody>
        </> : <ModalBody>
          <ErrorBoundary
            resetKey={tab}
            title={trUi("This section couldn’t be displayed")}
            description={trUi("Try again, or switch to another Settings section.")}
            actionLabel={trUi("Try again")}
          >
            {tab === "general" && <><SettingsGroup><SettingsRow label={t("language")} control={<select aria-label={t("language")} value={preference} onChange={event => setLanguagePreference(event.currentTarget.value as LanguagePreference)}><option value="system">{t("system")}</option><option value="en">{trUi("English")}</option><option value="ko">한국어</option></select>} /></SettingsGroup><ThisMachine /><div className="mt-4" /><SettingsStatus observation={observation} /><SettingsGroup><LaunchAtLoginRow /><AutomaticUpdatesRow /><HuggingFaceRow /><ModelIdleTimeoutRow /></SettingsGroup></>}
            {tab === "appearance" && <><SettingsGroup label={trUi("Theme")}><ThemeRow /></SettingsGroup><SettingsGroup label={trUi("Display")}><UiZoomRow /><ChatFontSizeRow /></SettingsGroup><SettingsGroup label={trUi("Layout")}><ChatWidthRow /><ResetLayoutRow /></SettingsGroup></>}
            {tab === "chat" && <ChatModelSettings initialModel={shortcut ?? undefined} onOpenModels={() => { onClose(); navigate("models") }} />}
            {tab === "skills" && <SkillsSettings onOpenChat={() => navigate("chat")} />}
            {tab === "storage" && <SettingsGroup><ModelStorageRow /><ModelLocationsRow onManage={() => setLocations(true)} /></SettingsGroup>}
            {tab === "network" && <SettingsGroup><NetworkAccessRows /></SettingsGroup>}
            {tab === "usage" && <ServingUsage />}
            {tab === "about" && <><SettingsGroup><AboutRow /><VersionRow /></SettingsGroup>{remote && <SettingsGroup label={trUi("This browser")}><SignOutRow /></SettingsGroup>}</>}
          </ErrorBoundary>
        </ModalBody>}
      </div>
    </div>
  </AppModal>
}
export function App() {
  const trUi = useUiText()
  const client = useAgentClient()
  const session = useSession()
  const observation = useServiceObservation()
  const chatFontSizeResult = useAtomValue(client.Configuration.GetChatFontSize({})).result
  const chatFontSize = Result.isSuccess(chatFontSizeResult) ? chatFontSizeResult.value.chatFontSize : DEFAULT_CHAT_FONT_SIZE
  const page = useAtomValue(session.page)
  const main = useAtomValue(session.mainPage)
  const visit = useAtomValue(session.visit)
  const known = useAtomValue(session.onboardingPending)
  useEffect(() => { if (Option.isSome(known)) recordOnboardingCompleted(!known.value) }, [known])
  const onboarding = Option.getOrElse(known, () => !onboardingCompletedHere())
  const navigate = useNavigate()
  const service = Result.isSuccess(observation.service) ? observation.service.value : null
  const sidebarServiceState: SidebarServiceState = service?._tag === "Ready" ? "ready"
    : (service === null && !Result.isFailure(observation.service)) || service?._tag === "Starting" ? "starting"
    : "unavailable"
  const platform = Option.getOrUndefined(Option.map(session.clientWindow, window => window.platform))
  return <><HostNotices /><QuitFailureDialog />{service?._tag === "Ready" && (onboarding || main !== "models") && <PopularModelsPreloader />}{onboarding && <OnboardingScreen />}<SidebarUpdateProvider><AppShell page={main} chatFontSize={chatFontSize} covered={onboarding || page !== main} navigate={navigate} platform={platform} serviceState={sidebarServiceState} footer={<RestartRequiredBar />}>
      {service?._tag === "Unreachable" ? <CannotReachMagnitude />
      : service?._tag === "Reconnecting" ? <ReconnectingToMagnitude />
      : service?._tag === "Failed" || service?._tag === "CleanupFailed" ? <MagnitudeCouldNotStart service={service} canRetry={observation.canRetry} onOpenStatus={() => navigate("settings")} />
      : service?._tag === "Starting" && service.retry ? <MagnitudeStartupRetrying retry={service.retry} onOpenStatus={() => navigate("settings")} />
      : main === "chat" ? <ChatPage observation={observation} />
      : main === "connections" ? <><h1 className={`${pageLayout.pageTitle} workspace-page-head mb-4`}>{trUi("Connections")}</h1><Connections serviceReady={service?._tag === "Ready"} selectedModel={Option.none()} /></>
      : <ModelsPage key={visit} observation={observation} occluded={onboarding} />}
    </AppShell>
    {page !== main && <SettingsModal key={page} observation={observation} initial={settingsTabFor(page)} onClose={() => navigate(main)} />}
  </SidebarUpdateProvider></>
}
/** Shown while a browser's own retries run after its connection drops, as it does when Magnitude restarts. */
function ReconnectingToMagnitude() {
  const trUi = useUiText()
  return <ErrorNotice className="mt-8" severity="info" title={trUi("Reconnecting to Magnitude…")}
    description={trUi("The connection to the Magnitude service was interrupted, as it is when Magnitude restarts.")} />
}
/** Shown while startup hit a retriable failure (e.g. corporate TLS CA or proxy error) instead of infinite skeletons. */
export function MagnitudeStartupRetrying({ retry, onOpenStatus }: {
  readonly retry: StartupRetry
  readonly onOpenStatus: () => void
}) {
  const trUi = useUiText()
  const now = useRetryNowMillis(true)
  return <ErrorNotice className="mt-8" severity="warning"
    title={trUi("Magnitude is having trouble starting")}
    description={formatStartupRetryDescription(retry, now, trUi)}
    actions={<NoticeAction onClick={onOpenStatus}>{trUi("See status")}</NoticeAction>} />
}
/**
 * In place of the page when the desktop's service failed to start: every request would fail the same way, so one
 * notice says why, with the first line of the failure (Settings → General shows all of it), and offers a retry.
 */
function MagnitudeCouldNotStart({ service, canRetry, onOpenStatus }: {
  service: Extract<ServiceView, { readonly _tag: "Failed" | "CleanupFailed" }>
  canRetry: boolean
  onOpenStatus: () => void
}) {
  const trUi = useUiText()
  const session = useSession()
  const retry = useAtomSet(session.retryService)
  const retrying = useAtomValue(session.retryService)
  const reason = service.message.split("\n").map(line => line.trim()).find(line => line !== "") ?? ""
  return <ErrorNotice className="mt-8"
    title={service._tag === "CleanupFailed" ? trUi("Magnitude couldn’t confirm its service stopped") : trUi("Magnitude’s service couldn’t start")}
    description={service._tag === "CleanupFailed" ? trUi("Some background work may still be running. Quit Magnitude to retry cleanup.") : reason.length > 240 ? `${reason.slice(0, 240)}…` : reason || undefined}
    actions={<>
      {service._tag === "Failed" && canRetry && <NoticeAction disabled={retrying.waiting} onClick={() => retry()}>{retrying.waiting ? trUi("Retrying…") : trUi("Retry")}</NoticeAction>}
      <NoticeAction onClick={onOpenStatus}>{trUi("See status")}</NoticeAction>
    </>} />
}
/** A browser cannot restart the service; it keeps retrying in the background, and Reconnect tries at once. */
function CannotReachMagnitude() {
  const trUi = useUiText()
  const attempt = useReconnectAttempt()
  const reconnectAction = useMemo(() => Atom.fn((_: void) => attempt), [attempt])
  const reconnect = useAtomSet(reconnectAction)
  const reconnecting = useAtomValue(reconnectAction)
  return <ErrorNotice className="mt-8" title={trUi("Can’t reach Magnitude")}
    description={trUi("This page can’t connect to the Magnitude service and keeps trying. Check that Magnitude is running on that computer and that this device can reach it.")}
    actions={<NoticeAction disabled={reconnecting.waiting} onClick={() => reconnect()}>{trUi("Reconnect")}</NoticeAction>} />
}
/** Electron main couldn't confirm background work stopped while quitting; the user decides what happens next. */
function QuitFailureDialog() {
  const trUi = useUiText()
  const session = useSession()
  const open = useAtomValue(session.quitFailed)
  const resolve = useAtomSet(session.resolveQuitFailure)
  const resolving = useAtomValue(session.resolveQuitFailure)
  return <AlertDialog open={open} onOpenChange={next => { if (!next && open) resolve("KeepOpen") }}>
    <AlertDialogContent>
      <AlertDialogHeader>
        <AlertDialogTitle>{trUi("Magnitude could not finish quitting")}</AlertDialogTitle>
        <AlertDialogDescription>{trUi("Background processes could not be confirmed stopped. Retry Quit tries to stop background work again. Force Quit closes Magnitude even though some background processes may still be running.")}</AlertDialogDescription>
      </AlertDialogHeader>
      <AlertDialogFooter>
        <AlertDialogCancel disabled={resolving.waiting} onClick={() => resolve("KeepOpen")}>{trUi("Keep Magnitude Open")}</AlertDialogCancel>
        <Button variant="outline" disabled={resolving.waiting} onClick={() => resolve("ForceQuit")}>{trUi("Force Quit")}</Button>
        <AlertDialogAction disabled={resolving.waiting} onClick={() => resolve("RetryQuit")}>{trUi("Retry Quit")}</AlertDialogAction>
      </AlertDialogFooter>
    </AlertDialogContent>
  </AlertDialog>
}
/** Models on this computer: installed, external, or downloading. */
const modelsOnComputer = (state: LocalModelsState) =>
  state.models.filter(model => Option.isSome(model.origin) || model.acquisitionState._tag !== "NotInstalled").length

function subscribeResize(update: () => void) {
  window.addEventListener("resize", update)
  return () => window.removeEventListener("resize", update)
}

/** The sidebar's right edge: drag it, double-click to reset, or use arrow keys to adjust the sidebar width. */
function SidebarResizeHandle({
  width,
  max,
  onResize,
  onReset,
  onResizingChange,
}: {
  width: number
  max: number
  onResize: (width: number) => void
  onReset: () => void
  onResizingChange: (resizing: boolean) => void
}) {
  const trUi = useUiText()
  const clamp = (next: number) => Math.min(Math.max(MIN_SIDEBAR_WIDTH, next), max)
  return (
    <div
      className="workspace-sidebar-resize"
      role="separator"
      aria-orientation="vertical"
      aria-label={trUi("Resize sidebar")}
      aria-valuemin={MIN_SIDEBAR_WIDTH}
      aria-valuemax={max}
      aria-valuenow={Math.round(width)}
      tabIndex={0}
      onDoubleClick={onReset}
      onPointerDown={(event) => {
        event.preventDefault()
        const startX = event.clientX
        const startWidth = width
        onResizingChange(true)
        const move = (moved: PointerEvent) => onResize(clamp(startWidth + moved.clientX - startX))
        const up = () => {
          onResizingChange(false)
          window.removeEventListener("pointermove", move)
          window.removeEventListener("pointerup", up)
          window.removeEventListener("pointercancel", up)
        }
        window.addEventListener("pointermove", move)
        window.addEventListener("pointerup", up)
        window.addEventListener("pointercancel", up)
      }}
      onKeyDown={(event) => {
        if (event.key === "ArrowRight") { event.preventDefault(); onResize(clamp(width + 24)) }
        if (event.key === "ArrowLeft") { event.preventDefault(); onResize(clamp(width - 24)) }
      }}
    />
  )
}

export function AppShell({ page, chatFontSize = DEFAULT_CHAT_FONT_SIZE, navigate, platform, serviceState, footer, children, covered = false }: { page: MainPage; chatFontSize?: ChatFontSize; covered?: boolean; navigate?: (page: ApplicationPage) => void; platform: string | undefined; serviceState?: SidebarServiceState; footer?: ReactNode; children: ReactNode }) {
  const [panel] = usePanel()
  const width = useSyncExternalStore(subscribeResize, () => window.innerWidth, () => 1120)
  const narrow = width < 720 || (page === "chat" && panel.open && width < (platform === "win32" ? 980 : 925))
  const [collapsed, setCollapsed] = useState(false)
  const [drawer, setDrawer] = useState(false)
  const [preferredSidebar, saveSidebar] = useSidebarWidth()
  const [chatWidth] = useChatWidth()
  const [resizingSidebar, setResizingSidebar] = useState(false)
  useEffect(() => { if (!narrow) setDrawer(false) }, [narrow])
  const hidden = narrow ? !drawer : collapsed
  const effectiveSidebar = sidebarWidthFor(preferredSidebar, width)
  const sidebarMax = maxSidebarWidth(width)
  const pending = useSidebarUpdate().update._tag !== "None"
  const locale = useLocale(); const t = (key: import("./i18n/draft").MessageKey) => translate(locale, key); const label = hidden ? (pending ? t("expandSidebarUpdate") : t("expandSidebar")) : t("collapseSidebar")
  const select = useAtomSet(selectedSession)
  const open = (target: ApplicationPage) => { setDrawer(false); navigate?.(target) }
  const link = (target: ApplicationPage, name: string, Glyph: Icon) => (
    <button aria-label={name} disabled={!navigate} className="workspace-destination"
      aria-current={page === target ? "page" : undefined} onClick={() => open(target)}>
      <Glyph size={18} weight={page === target ? "fill" : "regular"} />{name}
    </button>
  )
  return <div
    className="relative flex h-screen overflow-hidden font-sans"
    data-resizing-sidebar={resizingSidebar || undefined}
    data-chat-font-size={chatFontSize}
    style={{ "--sidebar": `${effectiveSidebar}px`, "--chat-max-width": CHAT_WIDTH_CSS[chatWidth] } as CSSProperties}
    onKeyDown={event => {
      if (drawer && event.key === "Escape" && !composingKey(event.nativeEvent.isComposing, event.keyCode)) setDrawer(false)
    }}>
    {narrow && drawer && <button aria-label={t("dismissNavigation")} className="absolute inset-0 z-[6] bg-black/40" onClick={() => setDrawer(false)} />}
    <nav id="workspace-sidebar" className="workspace-nav" data-drawer={narrow} aria-label={t("workspace")} inert={hidden} aria-hidden={hidden}>
      <div className="workspace-strip">
        <div className="workspace-nav-head" data-window-drag-region />
        <button className="workspace-compose" disabled={!navigate || serviceState !== "ready"}
          onClick={() => { select(null); open("chat") }}>
          <PlusIcon aria-hidden="true" size={16} weight="bold" />{t("newChat")}
        </button>
        {link("chat", t("chat"), ChatCircleIcon)}
        {link("models", t("models"), CubeIcon)}
        {link("connections", t("connections"), PlugsIcon)}
        <SidebarChats page={page} covered={covered || drawer || (panel.open && panel.expanded)} navigate={navigate} onNavigate={() => setDrawer(false)} serviceState={serviceState ?? "unavailable"} />
        <div className="mt-auto empty:hidden"><SidebarUpdatePill navigate={navigate} onNavigate={() => setDrawer(false)} /></div>
        {link("settings", t("settings"), GearSixIcon)}
      </div>
    </nav>
    <div className="flex min-h-0 min-w-0 flex-1 flex-col" inert={narrow && drawer}>
      <div className="relative flex min-h-0 flex-1">
        <main key={page} className="min-h-0 min-w-0 flex-1 overflow-y-auto">
          <div data-page-content className={page === "chat" ? "mx-auto flex h-full flex-col" : "mx-auto pb-9"}>
            {children}
          </div>
        </main>
        {page === "chat" && serviceState === "ready" && <SidePanel platform={platform} sidebarHidden={hidden || narrow} />}
      </div>
      {footer}
    </div>
    {!hidden && !narrow && (
      <SidebarResizeHandle
        width={effectiveSidebar}
        max={sidebarMax}
        onResize={saveSidebar}
        onReset={() => saveSidebar(null)}
        onResizingChange={setResizingSidebar}
      />
    )}
    {/* Electron applies drag regions in document order. Keep this hit area after both title bars. */}
    <button className="workspace-toggle workspace-icon" title={label} aria-label={label} aria-expanded={!hidden}
      aria-controls="workspace-sidebar" onClick={() => narrow ? setDrawer(!drawer) : setCollapsed(!collapsed)}>
      <svg viewBox="0 0 20 20" width="20" height="20" fill="none" stroke="currentColor" strokeWidth="1.45" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
        <rect x="1.75" y="3" width="16.5" height="14" rx="2.5" />
        <path d="M7.2 3v14" />
        <path className="workspace-toggle-arrow" d="m13.8 7.6-2.4 2.4 2.4 2.4" />
      </svg>
      {hidden && pending && <span data-update-dot aria-hidden="true" className="absolute right-0 top-0 size-2 rounded-full bg-blue-500" />}
    </button>
  </div>
}

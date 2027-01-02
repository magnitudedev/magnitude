import { sharedUiText, useUiText, type UiTranslator, translateUi } from "../../i18n/draft"
import { useState, type ReactNode } from "react"
import { Option } from "effect"
import { Result, useAtomSet } from "@effect-atom/atom-react"
import { ArrowRightIcon, CircleNotchIcon, FolderOpenIcon, InfoIcon, PlayIcon, StopIcon } from "@phosphor-icons/react"
import type { LocalModel } from "@magnitudedev/sdk"
import { deriveHardwareRoles, formatContext, modelDownloadFailureMessage, modelFailureLabel, useLocalInferenceHardware, useLocalModelCommandStatuses, useLocalModelMutations, useLocalModels } from "@magnitudedev/client-common"
import { Button } from "../ui/button"
import { ActionTooltip, TooltipProvider } from "../ui/tooltip"
import { ErrorNotice } from "../error-notice"
import { chatSettingsTarget } from "../chat/model-settings"
import { useChatModels } from "../chat/served-models"
import { useNavigate } from "../../session"
import { ModelsSkeleton } from "./skeletons"
import { cn } from "@/lib/utils"
import { Badge, cardClass, fitLabel } from "./parts"
import { ownedModel, transferLabel, unrunnableFile } from "./data"
import { ExploreKickoutCard, Hidden, Unrunnable, YourModels, type OwnedModel, type UnrunnableFile } from "./your-models"
import { HuggingFaceLogo } from "../model-logo"
import { DrafterDialog } from "./drafter-picker"
import { LiveContextDialog } from "./context-picker"
import { LiveVisionDialog } from "./vision-picker"

const residencyOf = (model: LocalModel) => "residencyState" in model.acquisitionState ? model.acquisitionState.residencyState : undefined


function Status({ tone = "muted", busy = false, title, children }: { tone?: "muted" | "running" | "failed" | "warning"; busy?: boolean; title?: string; children: ReactNode }) {
  return <span title={title} className={cn(
    "inline-flex items-center gap-1.5 whitespace-nowrap text-xs",
    tone === "failed" ? "text-red-600 dark:text-red-400"
      : tone === "warning" ? "text-orange-700 dark:text-orange-300"
      : tone === "running" ? "text-green-700 dark:text-green-400"
      : "text-slate-500",
  )}>
    {busy ? <CircleNotchIcon className="size-3.5 motion-safe:animate-spin" /> : tone === "running" && <span className="size-1.5 rounded-full bg-green-600 dark:bg-green-400" />}
    {children}
  </span>
}

export function modelRowAction(
  view: OwnedModel,
  model: LocalModel,
  { loadPending, onLoad, onStop, onCancel, onRetryInstall, onQuickContext, onDisableDrafter, onDisableVision }: {
    readonly loadPending: boolean
    readonly onLoad: () => void
    readonly onStop: () => void
    readonly onCancel: () => void
    readonly onRetryInstall: () => void
    readonly onQuickContext?: (tokens: number) => void
    readonly onDisableDrafter?: () => void
    readonly onDisableVision?: () => void
  },
  trUi: UiTranslator = (source, params) => translateUi("en", source, params),
): ReactNode {
  const state = model.acquisitionState
  const stop = <Button size="sm" variant="outline" onClick={onStop}><StopIcon />{trUi("Stop")}</Button>
  const load = <Button size="sm" variant="outline" disabled={view.managementPending} onClick={onLoad}><PlayIcon />{trUi("Load")}</Button>
  if (state._tag === "Installing" || state._tag === "Updating") {
    const { text, fraction } = transferLabel(state.progress, trUi)
    return <span className="flex items-center gap-2">
      <span className="flex w-28 flex-col items-end gap-1">
        <span className="text-xs tabular-nums text-slate-500">{text}</span>
        <span className="h-1 w-full overflow-hidden rounded-full bg-slate-150 dark:bg-slate-750">{fraction !== null && <span className="block h-full bg-blue-600 dark:bg-blue-400" style={{ width: `${fraction * 100}%` }} />}</span>
      </span>
      <Button size="sm" variant="ghost" onClick={onCancel}>{trUi("Cancel")}</Button>
    </span>
  }
  if (state._tag === "Optimizing") return <Status busy>{trUi("Optimizing…")}</Status>
  const residency = residencyOf(model)
  switch (residency?._tag) {
    case "Requested": return <span className="flex items-center gap-2"><Status busy>{trUi("Loading…")}</Status>{stop}</span>
    case "Loading": return <span className="flex items-center gap-2"><Status busy>{trUi("Loading {percent}%", { percent: Math.round(residency.fraction * 100) })}</Status>{stop}</span>
    case "Ready": {
      const gpuCount = residency.devices?.length ?? residency.mesh?.gpuCount ?? 1
      return <span className="flex items-center gap-2">
        <Status tone="running">{trUi("Running")}</Status>
        {gpuCount > 1 && <Badge>{trUi("{count} GPUs", { count: gpuCount })}</Badge>}
        {stop}
      </span>
    }
    case "Stopping": return <Status busy>{trUi("Stopping…")}</Status>
  }
  if (state._tag === "InstallFailed" || state._tag === "UpdateFailed") {
    return <span className="flex items-center gap-2">
      <Status tone="failed" title={modelDownloadFailureMessage(state.failure, sharedUiText(trUi))}>{trUi("Download failed")}</Status>
      <Button size="sm" variant="outline" onClick={onRetryInstall}>{trUi("Retry")}</Button>
    </span>
  }
  if (view.unsupported !== null) {
    return <Status>
      {trUi("Not supported")}
      <ActionTooltip
        label={view.unsupported}
        trigger={<button type="button" aria-label={view.unsupported} className="inline-flex rounded-sm text-slate-400 hover:text-slate-600 focus-visible:outline-2 focus-visible:outline-blue-500 dark:text-slate-500 dark:hover:text-slate-300"><InfoIcon aria-hidden="true" className="size-3.5" /></button>}
      />
    </Status>
  }
  if (state._tag === "Unavailable") return <Status tone="failed" title={state.failure.message}>{trUi("Files unavailable")}</Status>
  if (view.assessmentFailure !== null) {
    return <Status tone="failed">
      {trUi("Assessment failed")}
      <ActionTooltip
        label={view.assessmentFailure}
        trigger={<button type="button" aria-label={view.assessmentFailure} className="inline-flex rounded-sm text-red-500 hover:text-red-700 focus-visible:outline-2 focus-visible:outline-blue-500 dark:text-red-400 dark:hover:text-red-300"><InfoIcon aria-hidden="true" className="size-3.5" /></button>}
      />
    </Status>
  }
  if (state._tag === "NotInstalled" && view.quant.assessmentStatus !== "DoesNotFit") {
    return <span className="flex items-center gap-2">
      <Status>{trUi("Not downloaded")}</Status>
      <Button size="sm" variant="outline" onClick={onRetryInstall}>{trUi("Download")}</Button>
    </span>
  }
  if (!view.quant.fits) {
    if (!view.quant.measuring && view.quant.assessmentStatus === "DoesNotFit") {
      if (view.quant.tightFitContext != null) {
        const tokens = view.quant.tightFitContext.tokens
        return <span className="flex items-center gap-2">
          <Status>{trUi("Fits at {context}", { context: formatContext(tokens) })}</Status>
          {onQuickContext && <Button size="sm" variant="outline" onClick={() => onQuickContext(tokens)}>{trUi("Use {context}", { context: formatContext(tokens) })}</Button>}
        </span>
      }
      if (view.drafterBlocksFit === true) {
        return <span className="flex items-center gap-2">
          <Status tone="warning">{trUi("Doesn’t fit with drafter")}</Status>
          {onDisableDrafter && <Button size="sm" variant="outline" onClick={onDisableDrafter}>{trUi("Turn off drafter")}</Button>}
        </span>
      }
      if (view.visionBlocksFit === true) {
        return <span className="flex items-center gap-2">
          <Status tone="warning">{trUi("Doesn’t fit with vision")}</Status>
          {onDisableVision && <Button size="sm" variant="outline" disabled={view.visionPending} onClick={onDisableVision}>{trUi("Turn off vision")}</Button>}
        </span>
      }
    }
    return <Status busy={view.quant.measuring}>{fitLabel(view.quant, trUi)}</Status>
  }
  if (loadPending) return <Status busy>{trUi("Loading…")}</Status>
  if (residency?._tag === "Failed" || view.failure !== null) {
    const label = view.failure?.label ?? (residency?._tag === "Failed" ? modelFailureLabel(residency.failure, sharedUiText(trUi)) : trUi("Couldn’t load"))
    return <span className="flex items-center gap-2"><Status tone={view.failure?.severity === "info" ? "muted" : "failed"} title={view.failure?.summary}>{label}</Status>{view.quant.measuring ? <Status busy>{fitLabel(view.quant, trUi)}</Status> : load}</span>
  }
  // Standing hardware measurements block engine loads with 409 prices_pending; keep Load out of reach until settled.
  if (view.quant.measuring) return <Status busy>{fitLabel(view.quant, trUi)}</Status>
  return load
}

/**
 * What finds a model's other quants on Hugging Face: its repository's name without owner or `-GGUF`, else its name,
 * led by the repository it came from.
 */
const quantSearch = (view: OwnedModel): { readonly query: string; readonly first: string | null } => {
  const repository = view.quant.repository?.split("/").pop()?.replace(/[-_.]?gguf$/i, "")
  return { query: repository && repository.length > 0 ? repository : view.name, first: view.quant.repository }
}

/**
 * The user's visible models (`list`), or `empty` while none is visible, then those hidden and the files that can't run
 * yet, so unhiding a model brings the list back in the empty state's place.
 */
export function OwnedModels({ list, empty, hidden, unrunnable, onUnhide, onDeleteHidden, hiddenDefaultOpen = false }: {
  list: ReactNode | null
  empty: ReactNode
  hidden: readonly OwnedModel[]
  unrunnable: readonly UnrunnableFile[]
  onUnhide: (model: OwnedModel) => void
  onDeleteHidden?: (model: OwnedModel) => void
  hiddenDefaultOpen?: boolean
}) {
  return <TooltipProvider>
    {list ?? empty}
    <Hidden models={hidden} onUnhide={onUnhide} onDelete={onDeleteHidden} defaultOpen={hiddenDefaultOpen} />
    <Unrunnable files={unrunnable} />
  </TooltipProvider>
}

/** Models: the user's models, or a calm empty prompt with direct paths to Explore or Model folders. */
export function ModelsScreen({ onExplore, onOpenFolders, empty }: {
  onExplore: (search: { readonly query: string; readonly first: string | null }) => void
  onOpenFolders?: () => void
  empty?: ReactNode
}) {
  const trUi = useUiText()
  const models = useLocalModels()
  const hardware = useLocalInferenceHardware()
  const mutations = useLocalModelMutations()
  const commandStatuses = useLocalModelCommandStatuses()
  const [picking, setPicking] = useState<OwnedModel | null>(null)
  const [pickingContext, setPickingContext] = useState<OwnedModel | null>(null)
  const [pickingVision, setPickingVision] = useState<OwnedModel | null>(null)
  const navigate = useNavigate()
  const setChatSettingsTarget = useAtomSet(chatSettingsTarget)
  // The models chat can use, the same list Settings → Chat offers, by local model id: only these get a settings shortcut.
  const chat = useChatModels()
  const chatModels = new Set(chat.models.flatMap(model => { const found = chat.localFor(model.id); return found ? [String(found.modelId)] : [] }))
  if (Result.isFailure(models)) return <ErrorNotice title={trUi("Couldn’t load your models")} description={trUi("Model information is unavailable. Check the service in Settings.")} />
  if (!Result.isSuccess(models) || !Result.isSuccess(hardware)) return <ModelsSkeleton />
  const memory = deriveHardwareRoles(hardware.value).servingMemory
  const onComputer = models.value.models.filter(model => Option.isSome(model.origin) || model.acquisitionState._tag !== "NotInstalled")
  const hiddenSource = models.value.hidden
  const byId = new Map<string, LocalModel>([...onComputer, ...hiddenSource].map(model => [model.modelId, model]))
  const owned = onComputer.map(model => ownedModel(model, memory, commandStatuses.get(model.modelId), "visible", trUi))
  const hidden = hiddenSource.map(model => ownedModel(model, memory, commandStatuses.get(model.modelId), "hidden", trUi))
  const action = (view: OwnedModel) => {
    const model = byId.get(view.modelId)
    if (!model) return null
    return modelRowAction(view, model, {
      loadPending: commandStatuses.get(model.modelId)?.pendingOperations.includes("load") ?? false,
      onLoad: () => mutations.load(model.modelId),
      onStop: () => mutations.stop(),
      onCancel: () => mutations.cancel(model.modelId),
      onRetryInstall: () => mutations.install(model.modelId),
      onQuickContext: tokens => mutations.setContext(model.modelId, { _tag: "Fixed", tokens }),
      onDisableDrafter: () => mutations.setDrafter(model.modelId, { _tag: "None" }),
      onDisableVision: () => mutations.setVision(model.modelId, { _tag: "Disabled" }),
    }, trUi)
  }
  const hide = (view: OwnedModel) => {
    const model = byId.get(view.modelId)
    if (model) mutations.hide(model.modelId)
  }
  const remove = (view: OwnedModel) => {
    const model = byId.get(view.modelId)
    if (!model) return
    if (Option.exists(model.origin, origin => origin._tag === "Found")) {
      mutations.hide(model.modelId)
    } else {
      mutations.remove(model.modelId)
    }
  }
  const unhide = (view: OwnedModel) => {
    const model = models.value.hidden.find(hiddenModel => hiddenModel.modelId === view.modelId)
    if (model) mutations.unhide(model.modelId)
  }
  const choosing = picking === null ? undefined : byId.get(picking.modelId)
  const choosingContext = pickingContext === null ? undefined : byId.get(pickingContext.modelId)
  const choosingVision = pickingVision === null ? undefined : byId.get(pickingVision.modelId)
  const defaultEmpty = (
    <div className={cn(cardClass, "flex flex-col items-center gap-3 px-6 py-12 text-center")}>
      <span className="flex size-10 items-center justify-center rounded-xl bg-slate-100 dark:bg-slate-800">
        <HuggingFaceLogo className="size-6" />
      </span>
      <div className="space-y-1">
        <p className="text-sm font-medium text-slate-900 dark:text-slate-100">{trUi("No models on this computer yet")}</p>
        <p className="text-xs text-slate-500">{trUi("Download a Magnitude Pick, search Hugging Face, or point to an existing GGUF folder")}</p>
      </div>
      <div className="mt-1 flex flex-wrap items-center justify-center gap-2">
        <Button size="sm" onClick={() => onExplore({ query: "", first: null })}>
          {trUi("Explore models")}
          <ArrowRightIcon aria-hidden="true" />
        </Button>
        {onOpenFolders && (
          <Button size="sm" variant="outline" onClick={onOpenFolders}>
            <FolderOpenIcon aria-hidden="true" />
            {trUi("Model folders")}
          </Button>
        )}
      </div>
    </div>
  )
  return <div>
    <OwnedModels list={owned.length === 0 ? null : <YourModels models={owned} action={action}
        onExploreQuants={view => onExplore(quantSearch(view))} onHide={hide} onRemove={remove} onDrafter={setPicking}
        onDisableDrafter={view => {
          const model = byId.get(view.modelId)
          if (model) mutations.setDrafter(model.modelId, { _tag: "None" })
        }}
        onChatSettings={view => { setChatSettingsTarget(view.modelId); navigate("settings") }}
        hasChatSettings={view => chatModels.has(view.modelId)}
        onContext={setPickingContext}
        onOpenFolders={onOpenFolders}
        onQuickContext={(view, tokens) => {
          const model = byId.get(view.modelId)
          if (model) mutations.setContext(model.modelId, { _tag: "Fixed", tokens })
        }}
        onVision={setPickingVision}
        onDisableVision={view => {
          const model = byId.get(view.modelId)
          if (model) mutations.setVision(model.modelId, { _tag: "Disabled" })
        }}
        onDownloadProjector={view => {
          const model = byId.get(view.modelId)
          if (model) mutations.downloadPart(model.modelId, "Projector")
        }} />}
      empty={empty ?? defaultEmpty}
      hidden={hidden}
      unrunnable={models.value.unsupported.map(unrunnableFile)}
      onUnhide={unhide}
      onDeleteHidden={remove} />
    {owned.length > 0 && <ExploreKickoutCard onExplore={() => onExplore({ query: "", first: null })} />}
    {picking && choosing && <DrafterDialog model={choosing} bits={picking.quant.bits} onClose={() => setPicking(null)}
      onChoose={choice => mutations.setDrafter(choosing.modelId, choice)} />}
    {pickingContext && choosingContext && <LiveContextDialog model={choosingContext} bits={pickingContext.quant.bits} memory={memory}
      onClose={() => setPickingContext(null)} onChoose={choice => mutations.setContext(choosingContext.modelId, choice)} />}
    {pickingVision && choosingVision && <LiveVisionDialog model={choosingVision} bits={pickingVision.quant.bits} memory={memory}
      onClose={() => setPickingVision(null)} onChoose={choice => mutations.setVision(choosingVision.modelId, choice)} />}
  </div>
}

import { sharedUiText, useUiText } from "../../i18n/draft"
import { Fragment, useEffect, useRef, useState, type ReactNode } from "react"
import { ArrowRightIcon, CaretDownIcon, CaretRightIcon, ChatCircleIcon, CheckIcon, CubeIcon, DotsThreeIcon, EyeIcon, EyeSlashIcon, FolderOpenIcon, FunnelSimpleIcon, MagnifyingGlassIcon, PlusIcon, TrashIcon, WarningCircleIcon } from "@phosphor-icons/react"
import { filterAndSortModels, formatContext, formatStorageSize, PENDING_DRAFTER_LABEL, type LocalModelSort, type ModelMetrics } from "@magnitudedev/client-common"
import { Button } from "../ui/button"
import { Input } from "../ui/input"
import { Dialog, DialogContent, DialogTitle } from "../ui/dialog"
import { HuggingFaceLogo, LabLogo, modelLabs, type ModelLab } from "../model-logo"
import { cn } from "@/lib/utils"
import { ContextText, LabMark, PlacementBar, RepositoryLink, Speed, cardClass } from "./parts"
import { ActiveControlDot, formatSortSummary, LOCAL_SORT_OPTIONS, ModelSortMenu } from "./sort-filter"
import type { QuantView } from "./view"
import { FailureDetails } from "../failure-details"
import { composingKey } from "../chat/keyboard"
import type { NoticeContent } from "../error-notice"

/** A model on this computer, with where it lives and what Magnitude could tell about its source. */
export interface OwnedModel {
  readonly modelId: string
  readonly name: string
  readonly lab: ModelLab | undefined
  readonly country: string | null
  readonly developer: string | null
  readonly license: string | null
  readonly quant: QuantView
  readonly contextLimit: number | null
  readonly location: string | null
  readonly found: boolean
  readonly drafter: { readonly method: string; readonly sizeBytes: number | null; readonly attached: boolean } | null
  readonly drafterPending?: boolean
  readonly drafterWithheldNote?: string | null
  readonly drafterBlocksFit?: boolean
  readonly drafterChoosable: boolean
  readonly vision?: OwnedModelVision | null
  readonly visionPending?: boolean
  readonly visionBlocksFit?: boolean
  readonly searchText: string
  readonly unsupported: string | null
  readonly assessmentFailure: string | null
  readonly failure: { readonly label: string; readonly summary: string; readonly detail: string | null; readonly severity: "error" | "warning" | "info" } | null
  readonly managementPending: boolean
  readonly managementNotices: readonly NoticeContent[]
  readonly downloadFailure: string | null
  /** Optional multi-GPU execution summary shown in expanded Details (e.g. "2 GPUs · 50% / 50% · PCIe"). */
  readonly activeDevices?: string | null
}

export type OwnedModelVision =
  | { readonly state: "on"; readonly sizeBytes: number }
  | { readonly state: "off"; readonly onDisk: boolean; readonly sizeBytes: number | null }
  | { readonly state: "downloading"; readonly text: string }
  | { readonly state: "missing"; readonly sizeBytes: number }
  | { readonly state: "unsupported" }

export interface UnrunnableFile {
  readonly name: string
  readonly reason: string
}

export interface ModelFilters {
  readonly lab: ModelLab | null
  readonly usOnly: boolean
  readonly fitsOnly?: boolean
}

const ownedModelMetrics = (model: OwnedModel): ModelMetrics => ({
  name: model.name,
  sizeBytes: model.quant.sizeBytes,
  fits: model.quant.fits,
  measuring: model.quant.measuring,
  speed: model.quant.speed,
})

const passes = (filters: ModelFilters, model: OwnedModel) =>
  (filters.lab === null || model.lab?.name === filters.lab.name) && (!filters.usOnly || model.country === "US")

/** The models the list shows: those passing its filters whose text contains what was typed to find, ordered by `sort`. */
export const matchingModels = (
  models: readonly OwnedModel[],
  filters: ModelFilters,
  find: string,
  sort: LocalModelSort = "default",
): readonly OwnedModel[] => {
  const needle = find.trim().toLowerCase()
  const matched = models.filter(model => passes(filters, model) && model.searchText.toLowerCase().includes(needle))
  return filterAndSortModels(matched, { fitsOnly: filters.fitsOnly === true, minSpeed: null }, sort, ownedModelMetrics)
}

function useDismiss(open: boolean, close: () => void) {
  const ref = useRef<HTMLSpanElement>(null)
  useEffect(() => {
    if (!open) return
    const listener = (event: MouseEvent) => { if (!ref.current?.contains(event.target as Node)) close() }
    document.addEventListener("mousedown", listener)
    return () => document.removeEventListener("mousedown", listener)
  }, [open, close])
  return ref
}

/** Explore models, beside the Models page title whether or not any are downloaded. */
export function ExploreModelsButton({ onClick }: { onClick: () => void }) {
  const trUi = useUiText()
  return <Button variant="outline" onClick={onClick}>
    <HuggingFaceLogo className="size-[18px]" />
    {trUi("Explore models")}
    <ArrowRightIcon className="size-4" />
  </Button>
}

/** Finding in a list: a magnifier that opens into a field, and closes again when left empty or on Escape. */
function FindToggle({ value, onChange, placeholder }: { value: string; onChange: (value: string) => void; placeholder: string }) {
  const [open, setOpen] = useState(false)
  if (!open && value === "") return <Button size="icon-sm" variant="ghost" aria-label={placeholder} title={placeholder} onClick={() => setOpen(true)}><MagnifyingGlassIcon /></Button>
  return <span className="relative">
    <MagnifyingGlassIcon className="pointer-events-none absolute left-2.5 top-1/2 size-3.5 -translate-y-1/2 text-slate-400" />
    <Input autoFocus value={value} onChange={event => onChange(event.target.value)} placeholder={placeholder} className="h-7 w-44 pl-8 text-xs"
      onBlur={() => { if (value === "") setOpen(false) }}
      onKeyDown={event => { if (event.key === "Escape" && !composingKey(event.nativeEvent.isComposing, event.keyCode)) { event.stopPropagation(); onChange(""); setOpen(false) } }} />
  </span>
}

/** One small menu for filters; what's chosen stays shown in the menu and as a count on the button. */
function FilterMenu({ filters, setFilters, labs }: { filters: ModelFilters; setFilters: (filters: ModelFilters) => void; labs: readonly ModelLab[] }) {
  const trUi = useUiText()
  const [open, setOpen] = useState(false)
  const ref = useDismiss(open, () => setOpen(false))
  const active = (filters.lab ? 1 : 0) + (filters.usOnly ? 1 : 0) + (filters.fitsOnly ? 1 : 0)
  return <span ref={ref} className="relative inline-flex">
    <Button size="icon-sm" variant={active > 0 ? "secondary" : "ghost"} data-testid="local-models-filter" aria-label={active > 0 ? trUi("Filter ({count} on)", { count: active }) : trUi("Filter")} aria-haspopup="menu" aria-expanded={open} title={trUi("Filter")} onClick={() => setOpen(value => !value)} className="relative">
      <FunnelSimpleIcon />
      {active > 0 && <ActiveControlDot />}
    </Button>
    {open && <div role="menu" aria-label={trUi("Filter your models")} className="absolute right-0 top-8 z-30 w-56 rounded-lg border border-slate-200 bg-white p-1.5 text-[13px] text-slate-800 shadow-lg dark:border-slate-750 dark:bg-slate-850 dark:text-slate-200">
      <p className="px-2 pb-1 pt-1.5 text-[11px] font-medium text-slate-500">{trUi("Lab")}</p>
      {[null, ...labs].map(lab => <button key={lab?.name ?? "any"} type="button" onClick={() => setFilters({ ...filters, lab })} className="flex w-full items-center gap-2 rounded px-2 py-1.5 text-left hover:bg-slate-100 dark:hover:bg-slate-800">
        {lab ? <LabLogo lab={lab} className="size-4" /> : <CubeIcon className="size-4 text-slate-400" />}{lab?.name ?? trUi("Any lab")}{(filters.lab?.name ?? null) === (lab?.name ?? null) && <CheckIcon className="ml-auto size-3.5 text-blue-600" />}
      </button>)}
      <div className="my-1 border-t border-slate-200 dark:border-slate-750" />
      <label className="flex cursor-pointer items-center gap-2 rounded px-2 py-1.5 hover:bg-slate-100 dark:hover:bg-slate-800"><input type="checkbox" checked={filters.fitsOnly === true} onChange={event => setFilters({ ...filters, fitsOnly: event.target.checked })} className="accent-blue-600" />{trUi("Fits on this machine")}</label>
      <label className="flex cursor-pointer items-center gap-2 rounded px-2 py-1.5 hover:bg-slate-100 dark:hover:bg-slate-800"><input type="checkbox" checked={filters.usOnly} onChange={event => setFilters({ ...filters, usOnly: event.target.checked })} className="accent-blue-600" />{trUi("Only US developers")}</label>
    </div>}
  </span>
}

function DeleteModelDialog({ model, open, onOpenChange, onDelete }: {
  model: OwnedModel
  open: boolean
  onOpenChange: (open: boolean) => void
  onDelete: () => void
}) {
  const trUi = useUiText()
  return <Dialog open={open} onOpenChange={onOpenChange}>
    <DialogContent showCloseButton={false}>
      <DialogTitle className="font-heading text-base font-semibold">{trUi("Delete {name}?", { name: model.name + (model.quant.bits > 0 ? " " + model.quant.bits + "-bit" : "") })}</DialogTitle>
      <p className="text-[13px] text-slate-600 dark:text-slate-400">{trUi("This removes its {size} of files from this computer.", { size: formatStorageSize(model.quant.sizeBytes) })}{model.unsupported === null && trUi(" You can download it again later.")}</p>
      <div className="flex justify-end gap-2">
        <Button variant="ghost" onClick={() => onOpenChange(false)}>{trUi("Cancel")}</Button>
        <Button variant="destructive" disabled={model.managementPending} onClick={() => { onOpenChange(false); onDelete() }}><TrashIcon />{trUi("Delete")}</Button>
      </div>
    </DialogContent>
  </Dialog>
}

/**
 * A model's ⋯ menu: its chat settings, other quants of it on Hugging Face, hiding it from model selection
 * without deleting its files, and (for models Magnitude downloaded) deleting its files once confirmed.
 */
function ModelMenu({ model, onChatSettings, onExploreQuants, onHide, onRemove }: {
  model: OwnedModel
  onChatSettings?: () => void
  onExploreQuants: () => void
  onHide: () => void
  onRemove: () => void
}) {
  const trUi = useUiText()
  const [open, setOpen] = useState(false)
  const [confirming, setConfirming] = useState(false)
  const ref = useDismiss(open, () => setOpen(false))
  const item = "flex w-full items-center gap-2 rounded px-2 py-1.5 text-left hover:bg-slate-100 dark:hover:bg-slate-800"
  return <span ref={ref} className="relative">
    <Button size="icon-sm" variant="ghost" aria-label={trUi("More")} onClick={() => setOpen(value => !value)}><DotsThreeIcon className="size-4" /></Button>
    {open && <div className="absolute right-0 top-8 z-20 w-48 rounded-lg border border-slate-200 bg-white p-1 text-[13px] text-slate-800 shadow-lg dark:border-slate-750 dark:bg-slate-850 dark:text-slate-200">
      {onChatSettings && <button type="button" onClick={() => { setOpen(false); onChatSettings() }} className={item}><ChatCircleIcon className="size-3.5" />{trUi("Chat settings")}</button>}
      <button type="button" onClick={() => { setOpen(false); onExploreQuants() }} className={item}><MagnifyingGlassIcon className="size-3.5" />{trUi("Explore other quants")}</button>
      <button type="button" disabled={model.managementPending} onClick={() => { setOpen(false); onHide() }} className={cn(item, "disabled:opacity-50")}><EyeSlashIcon className="size-3.5" />{trUi("Hide model")}</button>
      {!model.found && <>
        <div className="my-1 border-t border-slate-200 dark:border-slate-750" />
        <button type="button" disabled={model.managementPending} onClick={() => { setOpen(false); setConfirming(true) }} className={cn(item, "text-red-600 disabled:opacity-50 dark:text-red-400")}><TrashIcon className="size-3.5" />{trUi("Delete…")}</button>
      </>}
    </div>}
    {!model.found && <DeleteModelDialog model={model} open={confirming} onOpenChange={setConfirming} onDelete={onRemove} />}
  </span>
}

function QuantLine({ model }: { model: OwnedModel }) {
  return <span className="block truncate text-xs text-slate-500">
    {model.quant.bits > 0 && <><span className="font-medium text-slate-700 dark:text-slate-300">{model.quant.bits}-bit</span>{" · "}</>}
    {model.quant.publisher ? `${model.quant.publisher} ` : ""}{model.quant.name}
    {model.quant.servedContext !== null && <> · <ContextText quant={model.quant} limit={model.contextLimit} modelName={model.name} /></>}
  </span>
}

/** What opening a model shows: how it runs here, then where it came from and what goes with it. */
function Details({ model, onDrafter, onDisableDrafter, onContext, onQuickContext, onVision, onDisableVision, onDownloadProjector }: {
  model: OwnedModel
  onDrafter: () => void
  onDisableDrafter?: () => void
  onContext?: () => void
  onQuickContext?: (tokens: number) => void
  onVision?: () => void
  onDisableVision?: () => void
  onDownloadProjector?: () => void
}) {
  const trUi = useUiText()
  const tightFit = !model.quant.fits ? model.quant.tightFitContext : null
  const pinnedDrafterDoesNotFit = !model.quant.fits
    && !model.quant.measuring
    && model.quant.assessmentStatus === "DoesNotFit"
    && tightFit == null
    && model.drafterBlocksFit === true
  const visionDoesNotFit = !model.quant.fits
    && !model.quant.measuring
    && model.quant.assessmentStatus === "DoesNotFit"
    && tightFit == null
    && !pinnedDrafterDoesNotFit
    && model.visionBlocksFit === true
  const contextLabel = model.quant.customContext != null
    ? <span className="inline-flex items-center gap-1.5 text-slate-700 dark:text-slate-300">
        <span className="tabular-nums">
          {formatContext(model.quant.customContext)}
        </span>
        {model.contextLimit !== null && model.quant.customContext < model.contextLimit && (
          <span className="text-slate-500">{trUi("of {context}", { context: formatContext(model.contextLimit) })}</span>
        )}
      </span>
    : model.quant.servedContext !== null
      ? <span className="inline-flex items-center gap-1.5 text-slate-700 dark:text-slate-300">
          <span>{trUi("Auto")}</span>
          <span className="text-slate-400">·</span>
          <span className="tabular-nums text-slate-600 dark:text-slate-300">
            {formatContext(model.quant.servedContext)}
            {model.contextLimit !== null && model.quant.servedContext < model.contextLimit && (
              <span className="text-slate-500">{trUi(" of {context}", { context: formatContext(model.contextLimit) })}</span>
            )}
          </span>
        </span>
      : <span className="text-slate-500">{trUi("Auto (32K min)")}</span>

  const rows: readonly (readonly [string, ReactNode])[] = [
    ...(model.activeDevices ? [["GPUs", <span className="text-slate-700 dark:text-slate-300">{model.activeDevices}</span>] as const] : []),
    ["Source", model.quant.repository ? <span className="inline-flex min-w-0 items-center gap-1 text-slate-700 dark:text-slate-300"><HuggingFaceLogo className="size-3.5" /><RepositoryLink repository={model.quant.repository} /></span> : <span className="text-slate-500">{trUi("Not matched to a Hugging Face repo")}</span>],
    ...(model.location ? [["Location", <span className="truncate font-mono text-[11px] text-slate-600 dark:text-slate-400">{model.location}</span>] as const] : []),
    ...(model.unsupported === null ? [["Context", tightFit ? (
      <span className="inline-flex flex-wrap items-center gap-2 rounded-md border border-orange-200 bg-orange-200/10 px-2.5 py-1 dark:border-orange-700/50 dark:bg-orange-700/10">
        <WarningCircleIcon aria-hidden="true" className="size-3.5 shrink-0 text-orange-600 dark:text-orange-400" />
        <span className="text-slate-800 dark:text-slate-200">
          {trUi("Needs {context} or less to fit", { context: formatContext(tightFit.tokens) })}
        </span>
        {onQuickContext && (
          <Button size="xs" variant="outline" onClick={event => { event.stopPropagation(); onQuickContext(tightFit.tokens) }}>
            {trUi("Use {context}", { context: formatContext(tightFit.tokens) })}
          </Button>
        )}
        {onContext && <Button size="xs" variant="ghost" onClick={event => { event.stopPropagation(); onContext() }}>{trUi("Change…")}</Button>}
      </span>
    ) : (
      <span className="flex flex-wrap items-center gap-2">
        {contextLabel}
        {onContext && <Button size="xs" variant="ghost" onClick={event => { event.stopPropagation(); onContext() }}>{trUi("Change…")}</Button>}
      </span>
    )] as const] : []),
    ["Drafter", <span className="flex flex-wrap items-center gap-2">
      {model.drafter !== null
        ? model.drafter.attached
          ? <span className="inline-flex items-center gap-1.5 text-slate-700 dark:text-slate-300">
              <span>{model.drafter.method}</span>
              {model.drafter.sizeBytes !== null && model.drafter.sizeBytes > 0 && <>
                <span className="text-slate-400">·</span>
                <span className="tabular-nums text-slate-600 dark:text-slate-300">{formatStorageSize(model.drafter.sizeBytes)}</span>
              </>}
            </span>
          : model.drafterChoosable && <Button size="xs" variant="outline" onClick={event => { event.stopPropagation(); onDrafter() }}><PlusIcon />{trUi("Add {method} drafter", { method: model.drafter.method })}{model.drafter.sizeBytes !== null && model.drafter.sizeBytes > 0 && ` · ${formatStorageSize(model.drafter.sizeBytes)}`}</Button>
        : model.drafterPending
          ? <span className="text-slate-500">{PENDING_DRAFTER_LABEL}</span>
          : model.drafterWithheldNote
            ? <span className="text-slate-500">{model.drafterWithheldNote}</span>
            : <span className="text-slate-500">{trUi("None")}</span>}
      {model.drafterChoosable && (model.drafter === null || model.drafter.attached) && !model.drafterPending && <Button size="xs" variant="ghost" onClick={event => { event.stopPropagation(); onDrafter() }}>{model.drafter === null ? trUi("Choose…") : trUi("Change…")}</Button>}
    </span>],
    ...(model.vision ? [["Vision", <span className="flex flex-wrap items-center gap-2">
      {model.vision.state === "on" ? <>
        <span className="inline-flex items-center gap-1.5 text-slate-700 dark:text-slate-300">
          <span>{trUi("On")}</span>
          {model.vision.sizeBytes > 0 && <>
            <span className="text-slate-400">·</span>
            <span className="tabular-nums text-slate-600 dark:text-slate-300">{formatStorageSize(model.vision.sizeBytes)}</span>
          </>}
        </span>
        {onVision && (
          <Button size="xs" variant="ghost" disabled={model.visionPending} onClick={event => { event.stopPropagation(); onVision() }}>
            {trUi("Change…")}
          </Button>
        )}
      </> : model.vision.state === "off" ? <>
        <span className="text-slate-500">{trUi("Off")}</span>
        {onVision && (
          <Button size="xs" variant="ghost" disabled={model.visionPending} onClick={event => { event.stopPropagation(); onVision() }}>
            {trUi("Change…")}
          </Button>
        )}
      </> : model.vision.state === "downloading" ? (
        <span className="text-slate-500">{model.vision.text}</span>
      ) : model.vision.state === "missing" ? <>
        <span className="text-slate-500">{trUi("Not downloaded")}</span>
        {onDownloadProjector && (
          <Button size="xs" variant="outline" disabled={model.visionPending} onClick={event => { event.stopPropagation(); onDownloadProjector() }}>
            <PlusIcon />{trUi("Download vision")}{model.vision.sizeBytes > 0 && ` · ${formatStorageSize(model.vision.sizeBytes)}`}
          </Button>
        )}
      </> : (
        <span className="text-slate-500">{trUi("Unsupported projector")}</span>
      )}
    </span>] as const] : []),
    ...(model.failure ? [["Last failure", <span className="block min-w-0 flex-1"><span className={model.failure.severity === "info" ? "text-slate-600 dark:text-slate-400" : "text-red-600 dark:text-red-400"}>{model.failure.summary}</span>{model.failure.detail && <FailureDetails text={model.failure.detail} />}</span>] as const] : []),
    ...(model.developer ? [["Developer", <span className="text-slate-700 dark:text-slate-300">{model.developer}{model.license && <span className="text-slate-500"> · {model.license}</span>}</span>] as const] : []),
  ]
  return <div className="space-y-4">
    {model.quant.fits ? <PlacementBar quant={model.quant} />
      : model.unsupported !== null ? <p className="text-xs text-slate-500">{model.unsupported}</p>
      : model.assessmentFailure !== null ? <p className="text-xs text-red-600 dark:text-red-400">{model.assessmentFailure}</p>
      : pinnedDrafterDoesNotFit ? (
        <div className="inline-flex flex-wrap items-center gap-2 rounded-md border border-orange-200 bg-orange-200/10 px-2.5 py-1.5 text-xs dark:border-orange-700/50 dark:bg-orange-700/10">
          <WarningCircleIcon aria-hidden="true" className="size-3.5 shrink-0 text-orange-600 dark:text-orange-400" />
          <span className="text-slate-800 dark:text-slate-200">{trUi("Doesn’t fit with this drafter.")}</span>
          <Button size="xs" variant="outline" onClick={event => { event.stopPropagation(); (onDisableDrafter ?? onDrafter)() }}>
            {trUi("Turn off drafter")}
          </Button>
        </div>
      )
      : visionDoesNotFit ? (
        <div className="inline-flex flex-wrap items-center gap-2 rounded-md border border-orange-200 bg-orange-200/10 px-2.5 py-1.5 text-xs dark:border-orange-700/50 dark:bg-orange-700/10">
          <WarningCircleIcon aria-hidden="true" className="size-3.5 shrink-0 text-orange-600 dark:text-orange-400" />
          <span className="text-slate-800 dark:text-slate-200">{trUi("Doesn’t fit with vision.")}</span>
          {(onDisableVision || onVision) && (
            <Button size="xs" variant="outline" disabled={model.visionPending} onClick={event => { event.stopPropagation(); (onDisableVision ?? onVision)?.() }}>
              {trUi("Turn off vision")}
            </Button>
          )}
        </div>
      )
      : <p className="text-xs text-slate-500">{model.quant.measuring
          ? trUi("Measuring how it runs on your machine…")
          : model.quant.assessmentStatus === "Unassessed"
            ? trUi("Not assessed yet.")
            : model.quant.assessmentStatus === "Unsupported"
              ? trUi("Unsupported on this computer.")
              : tightFit ? trUi("Doesn’t fit at {context} context.", { context: formatContext(model.quant.customContext ?? 32_768) }) : trUi("Doesn’t fit on this computer")}</p>}
    <dl className="grid grid-cols-[80px_minmax(0,1fr)] items-center gap-x-4 gap-y-2 text-xs">
      {rows.map(([label, value]) => <Fragment key={label}><dt className="text-slate-500">{sharedUiText(trUi)(label)}</dt><dd className="flex min-w-0 items-center">{value}</dd></Fragment>)}
    </dl>
  </div>
}

export function Unrunnable({ files, title = "Doesn’t run in Magnitude yet" }: { files: readonly UnrunnableFile[]; title?: string }) {
  const [open, setOpen] = useState(false)
  if (files.length === 0) return null
  return <div className="mt-3">
    <button type="button" onClick={() => setOpen(value => !value)} className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-500 hover:text-slate-800 dark:hover:text-slate-200">
      {open ? <CaretDownIcon className="size-3" /> : <CaretRightIcon className="size-3" />}{title} ({files.length})
    </button>
    {open && <div className="mt-2 divide-y divide-slate-200 overflow-hidden rounded-xl border border-slate-200 bg-white dark:divide-slate-750 dark:border-slate-750 dark:bg-slate-850">
      {files.map(file => <div key={file.name} className="flex items-center justify-between gap-3 px-4 py-2.5 text-[13px]">
        <span className="truncate text-slate-600 dark:text-slate-400">{file.name}</span>
        <span className="shrink-0 text-xs text-slate-500">{file.reason}</span>
      </div>)}
    </div>}
  </div>
}

function ModelManagementNotices({ notices }: { notices: readonly NoticeContent[] }) {
  return notices.map(notice => <span key={notice.title} role="alert" className="mt-0.5 block text-xs text-red-600 dark:text-red-400">
    {notice.title}{notice.description ? `. ${notice.description}` : null}
  </span>)
}

function HiddenRow({ model, onUnhide, onDelete }: {
  model: OwnedModel
  onUnhide: (model: OwnedModel) => void
  onDelete?: (model: OwnedModel) => void
}) {
  const trUi = useUiText()
  const [confirming, setConfirming] = useState(false)
  return <div className="flex items-center gap-4 px-4 py-2.5">
    <LabMark lab={model.lab} className="size-7 opacity-60" />
    <span className="min-w-0 flex-1">
      <span className="flex items-center gap-2">
        <span className="truncate text-[13px] font-medium text-slate-600 dark:text-slate-400">{model.name}</span>
        <span className="shrink-0 rounded bg-slate-100 px-1.5 py-0.5 text-[11px] font-medium text-slate-500 dark:bg-slate-800 dark:text-slate-400">{trUi("Hidden")}</span>
      </span>
      <span className="block truncate text-xs text-slate-500">
        {model.quant.bits > 0 && <>{trUi("{bits}-bit", { bits: model.quant.bits })} · </>}
        {model.quant.publisher ? `${model.quant.publisher} ` : ""}{model.quant.name}
        {model.found && model.location && <> · {model.location}</>}
      </span>
      <ModelManagementNotices notices={model.managementNotices} />
    </span>
    {model.quant.sizeBytes > 0 && (
      <span className="shrink-0 text-right text-[13px] tabular-nums text-slate-500">{formatStorageSize(model.quant.sizeBytes)}</span>
    )}
    <span className="flex shrink-0 items-center gap-1.5">
      <Button size="sm" variant="outline" disabled={model.managementPending} onClick={() => onUnhide(model)}><EyeIcon />{trUi("Show")}</Button>
      {!model.found && onDelete && (
        <Button size="icon-sm" variant="ghost" disabled={model.managementPending} aria-label={trUi("Delete {name}", { name: model.name })} title={trUi("Delete…")} className="text-slate-400 hover:text-red-600 dark:hover:text-red-400" onClick={() => setConfirming(true)}>
          <TrashIcon className="size-3.5" />
        </Button>
      )}
    </span>
    {!model.found && onDelete && (
      <DeleteModelDialog model={model} open={confirming} onOpenChange={setConfirming} onDelete={() => onDelete(model)} />
    )}
  </div>
}

export function Hidden({ models, onUnhide, onDelete, defaultOpen = false }: {
  models: readonly OwnedModel[]
  onUnhide: (model: OwnedModel) => void
  onDelete?: (model: OwnedModel) => void
  defaultOpen?: boolean
}) {
  const trUi = useUiText()
  const [open, setOpen] = useState(defaultOpen)
  if (models.length === 0) return null
  return <div className="mt-3">
    <button type="button" aria-expanded={open} onClick={() => setOpen(value => !value)} className="inline-flex cursor-pointer items-center gap-1.5 text-xs font-medium text-slate-500 hover:text-slate-800 dark:hover:text-slate-200">
      {open ? <CaretDownIcon className="size-3" /> : <CaretRightIcon className="size-3" />}{trUi("Hidden ({count})", { count: models.length })}
    </button>
    {open && <div className="mt-2 divide-y divide-slate-200 overflow-hidden rounded-xl border border-slate-200 bg-white dark:divide-slate-750 dark:border-slate-750 dark:bg-slate-850">
      {models.map(model => <HiddenRow key={model.modelId} model={model} onUnhide={onUnhide} onDelete={onDelete} />)}
    </div>}
  </div>
}

/** Calm bottom-of-page kick-out card on Your models leading users directly to Explore on Hugging Face. */
export function ExploreKickoutCard({ onExplore }: { onExplore: () => void }) {
  const trUi = useUiText()
  return (
    <div className={cn(cardClass, "mt-5 flex flex-wrap items-center justify-between gap-4 px-5 py-4")}>
      <div className="flex min-w-0 items-center gap-3.5">
        <span className="flex size-9 shrink-0 items-center justify-center rounded-lg bg-slate-100 dark:bg-slate-800">
          <HuggingFaceLogo className="size-5" />
        </span>
        <div className="min-w-0">
          <p className="text-[13px] font-medium text-slate-900 dark:text-slate-100">
            {trUi("Explore more models on Hugging Face")}
          </p>
          <p className="text-xs text-slate-500">
            {trUi("Search any GGUF quant, finetune, or uncensored variant — assessed for your machine")}
          </p>
        </div>
      </div>
      <Button variant="outline" size="sm" onClick={onExplore}>
        {trUi("Explore")}
        <ArrowRightIcon aria-hidden="true" />
      </Button>
    </div>
  )
}

/**
 * The user's visible models: one row each, opened in place, with search and filters for this list only. It is shown
 * only while some model is visible, so "No models match." means the search or filters left none.
 */
export function YourModels({ models, action, onChatSettings, hasChatSettings, onExploreQuants, onHide, onRemove, onDrafter, onDisableDrafter, onContext, onQuickContext, onVision, onDisableVision, onDownloadProjector, onOpenFolders, defaultOpen = null }: {
  models: readonly OwnedModel[]; action: (model: OwnedModel) => ReactNode; onExploreQuants: (model: OwnedModel) => void
  /** Opens a model's chat settings; offered only where hasChatSettings says chat can use the model. */
  onChatSettings?: (model: OwnedModel) => void
  hasChatSettings?: (model: OwnedModel) => boolean
  onHide?: (model: OwnedModel) => void
  onRemove: (model: OwnedModel) => void; onDrafter: (model: OwnedModel) => void
  onDisableDrafter?: (model: OwnedModel) => void
  onContext?: (model: OwnedModel) => void
  onQuickContext?: (model: OwnedModel, tokens: number) => void
  onVision?: (model: OwnedModel) => void
  onDisableVision?: (model: OwnedModel) => void
  onDownloadProjector?: (model: OwnedModel) => void
  onOpenFolders?: () => void
  defaultOpen?: string | null
}) {
  const trUi = useUiText()
  const [open, setOpen] = useState<string | null>(defaultOpen)
  const [find, setFind] = useState("")
  const [filters, setFilters] = useState<ModelFilters>({ lab: null, usOnly: false, fitsOnly: false })
  const [sort, setSort] = useState<LocalModelSort>("default")
  const labs = modelLabs.filter(lab => models.some(model => model.lab?.name === lab.name))
  const shown = matchingModels(models, filters, find, sort)
  const sortSummary = formatSortSummary(sort, trUi)
  const countLabel = shown.length === models.length
    ? (shown.length === 1 ? "1 downloaded model" : `${shown.length} downloaded models`)
    : `Showing ${shown.length} of ${models.length} models`
  return <section data-ui-region="your-models" aria-label={trUi("Your models")}>
    <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-500">
      <span className="tabular-nums">{sortSummary ? `${countLabel} · ${sortSummary}` : countLabel}</span>
      <div className="flex items-center gap-1">
        {onOpenFolders && (
          <Button size="sm" variant="ghost" onClick={onOpenFolders} className="h-7 gap-1.5 px-2 text-xs text-slate-500 hover:text-slate-800 dark:hover:text-slate-200">
            <FolderOpenIcon aria-hidden="true" className="size-3.5" />
            {trUi("Model folders")}
          </Button>
        )}
        <FindToggle value={find} onChange={setFind} placeholder={trUi("Find in your models")} />
        <ModelSortMenu value={sort} onChange={setSort} options={LOCAL_SORT_OPTIONS} label={trUi("Sort your models")} testId="local-models-sort" />
        <FilterMenu filters={filters} setFilters={setFilters} labs={labs} />
      </div>
    </div>
    <div className="divide-y divide-slate-200 rounded-xl border border-slate-200 bg-white dark:divide-slate-750 dark:border-slate-750 dark:bg-slate-850">
      {shown.length === 0 && <p className="px-4 py-3 text-[13px] text-slate-500">{trUi("No models match.")}</p>}
      {shown.map(model => {
        const isOpen = open === model.modelId
        return <div key={model.modelId} className={cn("first:rounded-t-xl last:rounded-b-xl", isOpen && "bg-slate-50 dark:bg-slate-800/40")}>
          {/* The row's opener spans its first columns, so its actions sit beside it rather than inside it. */}
          <div className="grid grid-cols-[28px_minmax(0,1fr)_64px_96px_auto_28px] items-center gap-4 rounded-[inherit] px-4 py-3 hover:bg-slate-50 dark:hover:bg-slate-800/40 max-lg:grid-cols-[28px_minmax(0,1fr)_64px_auto_28px]">
            <button type="button" aria-expanded={isOpen} onClick={() => setOpen(isOpen ? null : model.modelId)}
              className="col-span-4 grid cursor-pointer grid-cols-subgrid items-center rounded-md text-left focus-visible:outline-2 focus-visible:outline-blue-500 max-lg:col-span-3">
              <LabMark lab={model.lab} className="size-7" />
              <span className="min-w-0">
                <span className="flex items-center gap-2"><span className="truncate text-[13px] font-medium">{model.name}</span></span>
                <QuantLine model={model} />
                {model.downloadFailure && <span role="alert" className="mt-0.5 block text-xs text-red-600 dark:text-red-400">{model.downloadFailure}</span>}
                {model.failure && <span role={model.failure.severity === "info" ? "status" : "alert"} className={cn("mt-0.5 block text-xs", model.failure.severity === "info" ? "text-slate-500" : "text-red-600 dark:text-red-400")}>{model.failure.summary}</span>}
                <ModelManagementNotices notices={model.managementNotices} />
              </span>
              <span className="text-right text-[13px] tabular-nums text-slate-700 dark:text-slate-300">{formatStorageSize(model.quant.sizeBytes)}</span>
              <span className="text-right max-lg:hidden">{model.quant.fits && !model.quant.measuring && <Speed quant={model.quant} />}</span>
            </button>
            <span className="flex justify-end">{action(model)}</span>
            <ModelMenu
              model={model}
              onChatSettings={onChatSettings && hasChatSettings?.(model) ? () => onChatSettings(model) : undefined}
              onExploreQuants={() => onExploreQuants(model)}
              onHide={() => (onHide ?? onRemove)(model)}
              onRemove={() => onRemove(model)}
            />
          </div>
          {isOpen && <div className="px-4 pb-5 pl-[60px] pr-16"><Details model={model} onDrafter={() => onDrafter(model)} onDisableDrafter={onDisableDrafter ? () => onDisableDrafter(model) : undefined} onContext={onContext ? () => onContext(model) : undefined} onQuickContext={onQuickContext ? (tokens) => onQuickContext(model, tokens) : undefined} onVision={onVision ? () => onVision(model) : undefined} onDisableVision={onDisableVision ? () => onDisableVision(model) : undefined} onDownloadProjector={onDownloadProjector ? () => onDownloadProjector(model) : undefined} /></div>}
        </div>
      })}
    </div>
  </section>
}

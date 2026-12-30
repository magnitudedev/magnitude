import { useUiText, type UiTranslator, translateUi } from "../../i18n/draft"
import { Fragment, useEffect, useRef, useState, type ReactNode } from "react"
import {
  ArrowRightIcon,
  ArrowUpRightIcon,
  CaretDownIcon,
  CaretRightIcon,
  CheckIcon,
  CircleNotchIcon,
  InfoIcon,
  LightningIcon,
  MagnifyingGlassIcon,
  StarIcon,
  WarningCircleIcon,
  XIcon,
} from "@phosphor-icons/react"
import { huggingFaceRepositoryUrl } from "@magnitudedev/sdk"
import {
  EMPTY_PERFORMANCE_FILTER,
  filterAndSortModels,
  formatContext,
  formatStorageSize,
  isPerformanceFilterActive,
  matchesPerformanceFilter,
  type ExploreModelSort,
  type ModelMetrics,
  type ModelPerformanceFilter,
} from "@magnitudedev/client-common"
import { cn } from "@/lib/utils"
import { Button, buttonVariants } from "../ui/button"
import { Input } from "../ui/input"
import { DeviceCodePanel, type DeviceCode } from "../hugging-face"
import type { NoticeContent } from "../error-notice"
import { HuggingFaceLogo, type ModelLab } from "../model-logo"
import {
  Badge,
  InteractiveMiniPlacementBar,
  LabMark,
  PlacementBar,
  QuantLadder,
  QuantList,
  RankBadge,
  RepositoryLink,
  bitWidthLabel,
  cardClass,
  fitLabel,
  formatEstSpeed,
} from "./parts"
import {
  describePerformanceFilter,
  EXPLORE_SORT_OPTIONS,
  ExploreFilterMenu,
  formatSortSummary,
  ModelSortMenu,
} from "./sort-filter"
import { OfferedModelsSkeleton, PicksLoading } from "./skeletons"
import { ExpandingModel, type OfferedModel } from "./expanding-model"
import { RANKING_MODELS_TITLE, localizeBenchmarkText, type HardwareBenchmarkView } from "./benchmark"
import type { Recommendation } from "./recommendations"
import type { QuantView } from "./view"

/** A family Magnitude runs, as the Supported families dropdown names it. */
export interface RunnableFamily {
  readonly lab: ModelLab | undefined
  readonly models: string
  readonly comingSoon: boolean
}

/** Clean Hugging Face search query derived from a catalog family display name (e.g. `Qwen 3.5–4` → `Qwen`). */
export const familySearchQuery = (models: string): string => {
  const trimmed = models.trim()
  if (/\d\s*[–—-]\s*\d/.test(trimmed)) {
    return trimmed.replace(/\s+\d[\d.]*\s*[–—-]\s*[\d.]*.*$/, "").trim()
  }
  if (/\s+and\s+/i.test(trimmed)) {
    return trimmed.replace(/\s+\d[\d.]*\s+and\s+.*$/i, "").trim()
  }
  return trimmed
}

export const runnableSummary = (families: readonly RunnableFamily[], trUi: UiTranslator = (source, params) => translateUi("en", source, params)) =>
  trUi("Magnitude runs models built on {families}, including their finetunes.", { families: families.filter(family => !family.comingSoon).map(family => family.models).join(", ") })

/** The quant displayed on a collapsed Explore card: its recommended quant, else the first fitting quant, else the first quant. */
export const recommendedQuantOf = (model: OfferedModel): QuantView | undefined =>
  model.quants.find(quant => quant.key === model.recommended)
  ?? model.quants.find(quant => quant.fits || quant.tightFitContext != null)
  ?? model.quants[0]

/** Comparable fit, estimated speed, and size metrics for an offered Explore model. */
export const offeredModelMetrics = (model: OfferedModel): ModelMetrics | null => {
  const quant = recommendedQuantOf(model)
  if (!quant) return null
  return {
    name: model.name,
    sizeBytes: quant.sizeBytes,
    fits: quant.fits,
    measuring: quant.measuring,
    speed: quant.speed,
  }
}

/** Metrics for an Explore row; unchecked rows have no settled hardware assessment yet. */
export const exploreRowMetrics = (row: ExploreRow): ModelMetrics | null =>
  row._tag === "Offered" ? offeredModelMetrics(row.model) : null

/** Applies Explore's performance filters and sort order to Hugging Face rows. */
export const exploreRowsView = (
  rows: readonly ExploreRow[],
  filter: ModelPerformanceFilter,
  sort: ExploreModelSort,
): readonly ExploreRow[] => filterAndSortModels(rows, filter, sort, exploreRowMetrics)

/** Filters pinned search Magnitude Picks through the active performance filter when one is set. */
export const matchingExplorePicks = (
  picks: readonly Recommendation[],
  filter: ModelPerformanceFilter,
): readonly Recommendation[] =>
  isPerformanceFilterActive(filter)
    ? picks.filter(({ model }) => matchesPerformanceFilter(offeredModelMetrics(model), filter))
    : picks

/** Minimum matching models a filtered Explore feed tries to backfill up to before pausing for manual pagination. */
export const FILTER_BACKFILL_TARGET = 6

/** Maximum automatic pagination steps taken per `(query, filter)` before requiring an explicit user click. */
export const MAX_FILTER_BACKFILL_PAGES = 3

export interface FilterBackfillState {
  readonly scopeKey: string
  readonly steps: number
  /** Settled batch snapshot we already triggered `onMore` for, preventing duplicate triggers before loading starts. */
  readonly pendingTriggerKey: string | null
}

export const initialFilterBackfillState = (scopeKey = ""): FilterBackfillState => ({
  scopeKey,
  steps: 0,
  pendingTriggerKey: null,
})

/** Pure predicate: whether a filtered Explore feed should automatically load the next batch now. */
export const shouldAutoBackfillFiltered = (input: {
  readonly filterActive: boolean
  readonly visibleCount: number
  readonly more: ExploreMore
  readonly backfillSteps: number
}): boolean =>
  input.filterActive
  && input.visibleCount < FILTER_BACKFILL_TARGET
  && (input.more?._tag === "Auto" || input.more?._tag === "Manual")
  && input.backfillSteps < MAX_FILTER_BACKFILL_PAGES

/**
 * Pure bounded auto-backfill state transition:
 * - Resets when `scopeKey` (query/tab or active filter) changes.
 * - Clears `pendingTriggerKey` once the feed enters `Loading`/`Checking` or settles on a new batch.
 * - Triggers at most `MAX_FILTER_BACKFILL_PAGES` automatic `onMore` steps while `visibleCount < FILTER_BACKFILL_TARGET`.
 */
export const advanceFilterBackfill = (
  state: FilterBackfillState,
  input: {
    readonly scopeKey: string
    readonly filterActive: boolean
    readonly visibleCount: number
    readonly totalCount: number
    readonly more: ExploreMore
  },
): { readonly state: FilterBackfillState; readonly triggerMore: boolean } => {
  const base = state.scopeKey === input.scopeKey ? state : initialFilterBackfillState(input.scopeKey)
  if (!input.filterActive || input.more === null) {
    return { state: base.pendingTriggerKey === null ? base : { ...base, pendingTriggerKey: null }, triggerMore: false }
  }
  if (input.more._tag === "Loading" || input.more._tag === "Checking") {
    return { state: base.pendingTriggerKey === null ? base : { ...base, pendingTriggerKey: null }, triggerMore: false }
  }
  const snapshotKey = `${input.totalCount}:${input.more._tag}`
  if (base.pendingTriggerKey === snapshotKey) {
    return { state: base, triggerMore: false }
  }
  if (!shouldAutoBackfillFiltered({
    filterActive: input.filterActive,
    visibleCount: input.visibleCount,
    more: input.more,
    backfillSteps: base.steps,
  })) {
    return { state: base.pendingTriggerKey === null ? base : { ...base, pendingTriggerKey: null }, triggerMore: false }
  }
  return {
    state: { scopeKey: input.scopeKey, steps: base.steps + 1, pendingTriggerKey: snapshotKey },
    triggerMore: true,
  }
}

/**
 * Runs bounded auto-backfill when a performance filter eliminates most of page 1: loads up to
 * `MAX_FILTER_BACKFILL_PAGES` additional batches until at least `FILTER_BACKFILL_TARGET` matching rows are visible,
 * then hands off cleanly to manual pagination.
 */
function useFilteredAutoBackfill(input: {
  readonly scopeKey: string
  readonly filterActive: boolean
  readonly visibleCount: number
  readonly totalCount: number
  readonly more: ExploreMore
}): number {
  const stateRef = useRef<FilterBackfillState>(initialFilterBackfillState(input.scopeKey))
  const [steps, setSteps] = useState(0)
  const onMoreRef = useRef<(() => void) | null>(null)
  onMoreRef.current = input.more && "onMore" in input.more ? input.more.onMore : null
  const moreTag = input.more?._tag ?? null

  useEffect(() => {
    const next = advanceFilterBackfill(stateRef.current, {
      scopeKey: input.scopeKey,
      filterActive: input.filterActive,
      visibleCount: input.visibleCount,
      totalCount: input.totalCount,
      more: input.more,
    })
    stateRef.current = next.state
    setSteps(current => current === next.state.steps ? current : next.state.steps)
    if (next.triggerMore) {
      onMoreRef.current?.()
    }
  }, [input.scopeKey, input.filterActive, input.visibleCount, input.totalCount, moreTag])

  return stateRef.current.scopeKey === input.scopeKey ? steps : 0
}

/** Supported families dropdown beside the search bar: hover a family to reveal Search →, click to search Hugging Face. */
export function SupportedFamiliesDropdown({
  families,
  onSelectFamily,
}: {
  families: readonly RunnableFamily[]
  onSelectFamily: (query: string) => void
}) {
  const trUi = useUiText()
  const [open, setOpen] = useState(false)
  const [hovered, setHovered] = useState<string | null>(null)
  const ref = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (!open) return
    const close = (event: MouseEvent) => { if (!ref.current?.contains(event.target as Node)) setOpen(false) }
    const onKey = (event: KeyboardEvent) => { if (event.key === "Escape") setOpen(false) }
    document.addEventListener("mousedown", close)
    document.addEventListener("keydown", onKey)
    return () => {
      document.removeEventListener("mousedown", close)
      document.removeEventListener("keydown", onKey)
    }
  }, [open])

  return (
    <div ref={ref} className="relative shrink-0">
      <Button
        variant="outline"
        aria-expanded={open}
        aria-haspopup="menu"
        onClick={() => setOpen(value => !value)}
        className="h-11 gap-2 rounded-lg border-slate-200 bg-white px-3.5 text-xs font-medium text-slate-600 hover:text-slate-900 dark:border-slate-750 dark:bg-slate-850 dark:text-slate-300 dark:hover:text-slate-100"
      >
        <InfoIcon aria-hidden="true" className="size-4 text-slate-400" />
        <span>{trUi("Supported families")}</span>
        <CaretDownIcon aria-hidden="true" className={cn("size-3 text-slate-400 transition-transform", open && "rotate-180")} />
      </Button>
      {open && (
        <div
          role="menu"
          className="absolute right-0 top-12 z-30 w-80 rounded-xl border border-slate-200 bg-white p-2 shadow-xl dark:border-slate-750 dark:bg-slate-850"
        >
          <p className="px-2 pb-1.5 pt-1 text-[11px] font-medium uppercase tracking-wide text-slate-500">
            {trUi("Click a family to search Hugging Face")}
          </p>
          <div className="space-y-0.5" onMouseLeave={() => setHovered(null)}>
            {families.map(family => {
              const isHovered = hovered === family.models
              if (family.comingSoon) {
                return (
                  <div
                    key={family.models}
                    className="flex w-full items-center gap-2.5 rounded-lg px-2 py-1.5 text-[13px] text-slate-500"
                  >
                    <LabMark lab={family.lab} className="size-4 opacity-70" />
                    <span className="min-w-0 flex-1 truncate">{family.models}</span>
                    <Badge tone="amber">{trUi("Coming soon")}</Badge>
                  </div>
                )
              }
              return (
                <button
                  key={family.models}
                  type="button"
                  role="menuitem"
                  onMouseEnter={() => setHovered(family.models)}
                  onFocus={() => setHovered(family.models)}
                  onClick={() => {
                    onSelectFamily(familySearchQuery(family.models))
                    setOpen(false)
                  }}
                  className={cn(
                    "flex w-full cursor-pointer items-center gap-2.5 rounded-lg px-2 py-1.5 text-left text-[13px] transition-colors",
                    isHovered
                      ? "bg-slate-100 text-slate-900 dark:bg-slate-800 dark:text-white"
                      : "text-slate-700 dark:text-slate-300",
                  )}
                >
                  <LabMark lab={family.lab} className="size-4" />
                  <span className="min-w-0 flex-1 truncate">{family.models}</span>
                  <span
                    className={cn(
                      "inline-flex shrink-0 items-center gap-1 text-[11px] font-medium text-blue-600 transition-opacity dark:text-blue-400",
                      isHovered ? "opacity-100" : "opacity-0",
                    )}
                  >
                    {trUi("Search")}
                    <ArrowRightIcon aria-hidden="true" className="size-3" />
                  </span>
                </button>
              )
            })}
          </div>
          <p className="mt-2 border-t border-slate-200 px-2 pb-1 pt-2.5 text-xs text-slate-500 dark:border-slate-750">
            {trUi("Any GGUF quant, finetune, or uncensored variant built on these families runs too.")}
          </p>
        </div>
      )}
    </div>
  )
}

/** Backwards-compatible alias for tests or callers referencing WhatRuns. */
export function WhatRuns({ families, onSelectFamily = () => {} }: { families: readonly RunnableFamily[]; onSelectFamily?: (query: string) => void }) {
  return <SupportedFamiliesDropdown families={families} onSelectFamily={onSelectFamily} />
}

/** What search is doing now: a spinner and a status line read out as it changes. */
function SearchStatus({ children, className }: { children: ReactNode; className?: string }) {
  return <p role="status" aria-live="polite" className={cn("mb-3 flex items-center gap-1.5 text-xs font-medium text-slate-500", className)}>
    <CircleNotchIcon aria-hidden="true" className="size-3.5 shrink-0 motion-safe:animate-spin" />{children}
  </p>
}

/** A settled search result as its row shows it: offered with its best quant, or unchecked to retry. */
export type ExploreRow =
  | { readonly _tag: "Unchecked"; readonly key: string; readonly name: string; readonly lab: ModelLab | undefined; readonly gated: boolean; readonly retrying: boolean; readonly retry: () => void }
  | { readonly _tag: "Offered"; readonly model: OfferedModel; readonly prefetched: boolean }

/** A Hugging Face search result that the engine explicitly reported as unsupported. */
export interface UnsupportedSearchResult {
  readonly repository: string
  readonly name: string
  readonly reason: string
}

/** What follows the settled rows: checking/loading more, scrolling for more (`Auto`), clicking for more (`Manual`), or the end (`null`). */
export type ExploreMore =
  | { readonly _tag: "Loading" }
  | { readonly _tag: "Checking" }
  | { readonly _tag: "Auto"; readonly onMore: () => void }
  | { readonly _tag: "Manual"; readonly onMore: () => void }
  | null

export type PopularHuggingFaceTab = "popular" | "uncensored" | "finetunes"

export type PopularHuggingFaceState =
  | { readonly _tag: "Loading" }
  | { readonly _tag: "Failed"; readonly message: string }
  | {
      readonly _tag: "Ready"
      readonly rows: readonly ExploreRow[]
      readonly tooLargeRows?: readonly ExploreRow[]
      readonly checking: boolean
      readonly more: ExploreMore
    }

export type ExploreResults =
  | {
      readonly _tag: "Idle"
      readonly picks?: readonly Recommendation[]
      readonly loadingPicks?: boolean
      readonly benchmark?: HardwareBenchmarkView | null
      readonly roomNote?: string | null
      readonly popular?: PopularHuggingFaceState
    }
  | { readonly _tag: "Searching"; readonly picks?: readonly Recommendation[] }
  | {
      readonly _tag: "Results"
      readonly picks?: readonly Recommendation[]
      readonly rows: readonly ExploreRow[]
      readonly tooLargeRows?: readonly ExploreRow[]
      readonly unsupported?: readonly UnsupportedSearchResult[]
      readonly more: ExploreMore
    }
  | { readonly _tag: "Failed"; readonly picks?: readonly Recommendation[]; readonly message: string }

/** The end of a batch of results: reaching it asks for the next batch. */
function NextPage({ onReach }: { onReach: () => void }) {
  const trUi = useUiText()
  const ref = useRef<HTMLDivElement>(null)
  const reach = useRef(onReach)
  reach.current = onReach
  useEffect(() => {
    const target = ref.current
    if (!target) return
    const observer = new IntersectionObserver(entries => { if (entries.some(entry => entry.isIntersecting)) reach.current() })
    observer.observe(target)
    return () => observer.disconnect()
  }, [])
  return <div ref={ref} className="mt-2 flex justify-center"><Button variant="ghost" size="sm" onClick={() => reach.current()}>{trUi("More results")}</Button></div>
}

/** Hover dwell before warming a collapsed repository's full quant list. */
const HOVER_PREFETCH_MS = 120

/**
 * An offered model as opened: what opening it brings (a search result's every quant) is the model it shows. A
 * `prefetched` model is opened before it is shown open. Hovering or focusing a collapsed Hugging Face card warms its
 * quant list ahead of a click.
 */
function OfferedCard({ model, expanded, prefetched, onPrefetch, download, drafters, contexts, visions, placements, notices, useOpened, ...rest }: Omit<Parameters<typeof ExpandingModel>[0], "footer" | "drafter" | "context" | "vision" | "placement" | "notice"> & {
  prefetched: boolean; onPrefetch?: ((key: string) => void) | undefined; download: (model: OfferedModel, quant: QuantView) => ReactNode; useOpened: (model: OfferedModel, open: boolean, inspectCatalogRepo?: boolean) => OfferedModel
  drafters: ((model: OfferedModel, quant: QuantView) => ReactNode) | undefined
  contexts: ((model: OfferedModel, quant: QuantView) => ReactNode) | undefined
  visions: ((model: OfferedModel, quant: QuantView) => ReactNode) | undefined
  placements: ((model: OfferedModel, quant: QuantView) => ReactNode) | undefined
  notices: ((model: OfferedModel, quant: QuantView) => ReactNode) | undefined
}) {
  const trUi = useUiText()
  const [showAllRepoQuants, setShowAllRepoQuants] = useState(false)
  const canViewAllRepoQuants = model.catalog && model.quants.some(quant => quant.repository !== null)
  const opened = useOpened(model, model.catalog ? (expanded && showAllRepoQuants) : (expanded || prefetched), model.catalog && showAllRepoQuants)
  const hoverTimer = useRef<ReturnType<typeof setTimeout> | null>(null)
  const cancelHover = () => {
    if (hoverTimer.current !== null) {
      clearTimeout(hoverTimer.current)
      hoverTimer.current = null
    }
  }
  useEffect(() => cancelHover, [])
  useEffect(() => { if (!expanded) setShowAllRepoQuants(false) }, [expanded])
  const warm = () => {
    if (model.catalog || expanded || prefetched || !onPrefetch) return
    cancelHover()
    hoverTimer.current = setTimeout(() => {
      hoverTimer.current = null
      onPrefetch(model.key)
    }, HOVER_PREFETCH_MS)
  }
  const warmNow = () => {
    if (model.catalog || expanded || prefetched || !onPrefetch) return
    cancelHover()
    onPrefetch(model.key)
  }
  return <div onPointerEnter={warm} onPointerLeave={cancelHover} onFocus={warmNow}>
    <ExpandingModel {...rest} model={opened} expanded={expanded}
      headerExtra={canViewAllRepoQuants ? (
        <div className="mb-2.5 flex justify-end">
          <button
            type="button"
            onClick={() => setShowAllRepoQuants(value => !value)}
            className="cursor-pointer text-xs font-medium text-blue-600 hover:underline dark:text-blue-400"
          >
            {showAllRepoQuants ? trUi("Show recommended quants") : trUi("View all repo quants")}
          </button>
        </div>
      ) : undefined}
      notice={notices && (quant => notices(opened, quant))}
      placement={placements && (quant => placements(opened, quant))}
      drafter={drafters && (quant => drafters(opened, quant))}
      context={contexts && (quant => contexts(opened, quant))}
      vision={visions && (quant => visions(opened, quant))}
      footer={quant => download(opened, quant)} />
  </div>
}

/**
 * In-place expanded details panel directly beneath the 3-card Magnitude Picks grid:
 * switches cleanly between the curated QuantLadder and every quant in the Hugging Face repo,
 * and links directly to finetunes & uncensored versions via search.
 */
function ExpandedPickPanel({
  model,
  owned,
  quantChoice,
  onQuantChoice,
  showAllQuants,
  onToggleAllQuants,
  onClose,
  onExploreFinetunes,
  useOpened,
  download,
  drafters,
  contexts,
  visions,
  placements,
  notices,
}: {
  model: OfferedModel
  owned: ReadonlySet<string>
  quantChoice: string | null
  onQuantChoice: (key: string) => void
  showAllQuants: boolean
  onToggleAllQuants: () => void
  onClose: () => void
  onExploreFinetunes: (modelName: string) => void
  useOpened: (model: OfferedModel, open: boolean, inspectCatalogRepo?: boolean) => OfferedModel
  download: (model: OfferedModel, quant: QuantView) => ReactNode
  drafters?: ((model: OfferedModel, quant: QuantView) => ReactNode) | undefined
  contexts?: ((model: OfferedModel, quant: QuantView) => ReactNode) | undefined
  visions?: ((model: OfferedModel, quant: QuantView) => ReactNode) | undefined
  placements?: ((model: OfferedModel, quant: QuantView) => ReactNode) | undefined
  notices?: ((model: OfferedModel, quant: QuantView) => ReactNode) | undefined
}) {
  const trUi = useUiText()
  const activeModel = useOpened(model, showAllQuants, true)
  const displayModel = showAllQuants ? activeModel : model
  const current = displayModel.quants.find(quant => quant.key === quantChoice)
    ?? displayModel.quants.find(quant => quant.key === displayModel.recommended)
    ?? displayModel.quants[0]
  if (!current) return null

  const hasRepo = model.quants.some(quant => quant.repository !== null)
  const subtitleParts = [
    model.contextLimit !== null ? `Up to ${formatContext(model.contextLimit)} context` : null,
    model.drafter && !current.drafterWithheld ? `${model.drafter.method} drafter` : null,
    current.repository,
  ].filter(Boolean)

  return (
    <div className="mt-3 overflow-hidden rounded-xl border border-blue-500/70 bg-white dark:border-blue-400/60 dark:bg-slate-850">
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-200 px-5 py-3.5 dark:border-slate-750">
        <div className="flex min-w-0 items-center gap-3">
          <LabMark lab={model.lab} className="size-7" />
          <div className="min-w-0">
            <p className="truncate text-[14px] font-semibold text-slate-900 dark:text-slate-100">{model.name}</p>
            {subtitleParts.length > 0 && (
              <p className="truncate text-xs text-slate-500">{subtitleParts.join(" · ")}</p>
            )}
          </div>
        </div>
        <div className="flex shrink-0 items-center gap-3">
          {hasRepo && (
            <button
              type="button"
              onClick={onToggleAllQuants}
              className="cursor-pointer text-xs font-medium text-blue-600 hover:underline dark:text-blue-400"
            >
              {showAllQuants ? trUi("Show recommended quants") : trUi("View all repo quants")}
            </button>
          )}
          <button
            type="button"
            onClick={onClose}
            aria-label={trUi("Close details")}
            className="cursor-pointer rounded p-0.5 text-slate-400 transition-colors hover:text-slate-700 dark:hover:text-slate-200"
          >
            <XIcon className="size-4" />
          </button>
        </div>
      </div>

      <div className="bg-slate-50/60 px-5 py-4 dark:bg-slate-900/40">
        {showAllQuants && displayModel.checking ? (
          <p role="status" className="flex items-center gap-2 py-4 text-xs text-slate-500">
            <CircleNotchIcon aria-hidden="true" className="size-4 motion-safe:animate-spin" />
            {trUi("Checking every quant in this repository…")}
          </p>
        ) : showAllQuants ? (
          <QuantList
            quants={displayModel.quants}
            selected={current.key}
            recommended={displayModel.recommended}
            owned={owned}
            onSelect={onQuantChoice}
          />
        ) : (
          <QuantLadder
            quants={displayModel.quants}
            selected={current.key}
            recommended={displayModel.recommended}
            owned={owned}
            limit={displayModel.contextLimit}
            onSelect={onQuantChoice}
          />
        )}

        {notices && <div className="mt-3 empty:hidden">{notices(displayModel, current)}</div>}
        {placements ? placements(displayModel, current) : (current.fits && <div className="mt-4"><PlacementBar quant={current} /></div>)}

        <div className="mt-4 flex flex-wrap items-center gap-x-5 gap-y-3">
          <Fragment key="drafter">{drafters?.(displayModel, current)}</Fragment>
          <Fragment key="context">{contexts?.(displayModel, current)}</Fragment>
          <Fragment key="vision">{visions?.(displayModel, current)}</Fragment>
          <div key="footer" className="ml-auto">{download(displayModel, current)}</div>
        </div>

        <div className="mt-4 border-t border-slate-200 pt-3 dark:border-slate-750">
          <button
            type="button"
            onClick={() => onExploreFinetunes(model.name)}
            className="inline-flex cursor-pointer items-center gap-1.5 text-xs font-medium text-blue-600 transition-colors hover:text-blue-700 hover:underline dark:text-blue-400 dark:hover:text-blue-300"
          >
            <span>{trUi("Explore finetunes & uncensored versions")}</span>
            <ArrowRightIcon aria-hidden="true" className="size-3" />
          </button>
        </div>
      </div>
    </div>
  )
}

/** Model lab mark with an optional green corner check badge + hover tooltip when already downloaded. */
function PickLabMark({ lab, downloaded }: { lab: ModelLab | undefined; downloaded: boolean }) {
  const trUi = useUiText()
  const [hovered, setHovered] = useState(false)
  return (
    <span className="relative mt-0.5 shrink-0">
      <LabMark lab={lab} className="size-8" />
      {downloaded && (
        <>
          <span
            aria-label={trUi("Downloaded")}
            onMouseEnter={() => setHovered(true)}
            onMouseLeave={() => setHovered(false)}
            className="absolute -bottom-1 -right-1 inline-flex cursor-pointer items-center justify-center"
          >
            <span
              className={cn(
                "inline-flex size-4 items-center justify-center rounded-full bg-green-600 text-white ring-2 ring-white transition-transform duration-150 dark:bg-green-500 dark:text-slate-925 dark:ring-slate-850",
                hovered && "scale-110 bg-green-500 dark:bg-green-400",
              )}
            >
              <CheckIcon weight="bold" aria-hidden="true" className="size-2.5" />
            </span>
          </span>
          {hovered && (
            <span
              role="tooltip"
              className="pointer-events-none absolute bottom-full left-0 z-30 mb-2 inline-flex items-center gap-1.5 whitespace-nowrap rounded-md border border-slate-200 bg-slate-900 px-2 py-1 text-[11px] font-medium text-slate-100 shadow-lg dark:border-slate-700 dark:bg-slate-925"
            >
              <span aria-hidden="true" className="size-1.5 shrink-0 rounded-full bg-green-400" />
              {trUi("Downloaded")}
            </span>
          )}
        </>
      )}
    </span>
  )
}

/** 3-card Magnitude Picks grid with rank badges, prominent quant, dedicated speed/drafter band, aligned interactive placement bar, and in-place expansion. */
function MagnitudePicksSection({
  picks,
  roomNote,
  owned,
  expandedKey,
  onTogglePick,
  showAllQuants,
  onToggleAllQuants,
  quantChoice,
  onQuantChoice,
  onExploreFinetunes,
  useOpened,
  download,
  drafters,
  contexts,
  visions,
  placements,
  notices,
}: {
  picks: readonly Recommendation[]
  roomNote?: string | null | undefined
  owned: ReadonlySet<string>
  expandedKey: string | null
  onTogglePick: (key: string) => void
  showAllQuants: boolean
  onToggleAllQuants: () => void
  quantChoice: string | null
  onQuantChoice: (key: string) => void
  onExploreFinetunes: (modelName: string) => void
  useOpened: (model: OfferedModel, open: boolean, inspectCatalogRepo?: boolean) => OfferedModel
  download: (model: OfferedModel, quant: QuantView) => ReactNode
  drafters?: ((model: OfferedModel, quant: QuantView) => ReactNode) | undefined
  contexts?: ((model: OfferedModel, quant: QuantView) => ReactNode) | undefined
  visions?: ((model: OfferedModel, quant: QuantView) => ReactNode) | undefined
  placements?: ((model: OfferedModel, quant: QuantView) => ReactNode) | undefined
  notices?: ((model: OfferedModel, quant: QuantView) => ReactNode) | undefined
}) {
  const trUi = useUiText()
  if (picks.length === 0 && !roomNote) return null
  const activePick = expandedKey ? picks.find(entry => entry.model.key === expandedKey)?.model ?? null : null
  const gridCols = picks.length === 1 ? "grid-cols-1" : picks.length === 2 ? "grid-cols-1 md:grid-cols-2" : "grid-cols-1 md:grid-cols-3"

  return (
    <section className="mb-7" data-ui-region="magnitude-picks" aria-label={trUi("Magnitude Picks")}>
      <div className="mb-2.5 flex items-center justify-between">
        <span className="inline-flex items-center gap-1.5 font-heading text-sm font-semibold text-slate-900 dark:text-slate-100">
          <StarIcon weight="fill" aria-hidden="true" className="size-3.5 text-blue-500" />
          {trUi("Magnitude Picks")}
        </span>
      </div>

      <div className={cn("grid gap-3", gridCols)}>
        {picks.map(({ model }, index) => {
          const best = recommendedQuantOf(model)
          if (!best) return null
          const isExpanded = expandedKey === model.key
          const bits = bitWidthLabel(best.bits)
          const drafterMethod = model.drafter && !best.drafterWithheld ? model.drafter.method : null
          const isOwned = owned.has(best.key)
          return (
            <button
              key={model.key}
              type="button"
              aria-expanded={isExpanded}
              onClick={() => onTogglePick(model.key)}
              className={cn(
                "relative flex cursor-pointer flex-col justify-between rounded-xl border bg-white p-4 text-left transition-colors focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-blue-500 dark:bg-slate-850",
                isExpanded
                  ? "border-blue-500 ring-1 ring-blue-500/30 dark:border-blue-400"
                  : "border-slate-200 hover:border-slate-300 dark:border-slate-750 dark:hover:border-slate-600",
              )}
            >
              <span className="flex w-full items-start gap-2.5">
                <PickLabMark lab={model.lab} downloaded={isOwned} />
                <span className="min-w-0 flex-1">
                  <span className="flex items-center justify-between gap-2">
                    <span className="truncate text-[14px] font-medium text-slate-900 dark:text-slate-100">{model.name}</span>
                    <RankBadge rank={index + 1} active={isExpanded} />
                  </span>
                  <span className="mt-0.5 block truncate text-xs text-slate-600 dark:text-slate-300">
                    {bits ? `${bits} ` : ""}
                    <span className="font-mono text-[11px] text-slate-500 dark:text-slate-400">{best.name}</span>
                  </span>
                </span>
              </span>

              <span className="mt-4 block w-full space-y-2 tabular-nums">
                <span className="flex min-h-5 items-center justify-between gap-2">
                  <span className="whitespace-nowrap text-xs font-semibold text-slate-900 dark:text-slate-100">
                    {best.fits && best.speed !== null ? formatEstSpeed(best.speed, trUi) : fitLabel(best, trUi)}
                  </span>
                  {drafterMethod && (
                    <span className="inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded bg-slate-100 px-1.5 py-0.5 text-[11px] font-medium text-slate-600 dark:bg-slate-800 dark:text-slate-300">
                      <LightningIcon weight="fill" aria-hidden="true" className="size-2.5 text-blue-500 dark:text-blue-400" />
                      {drafterMethod}
                    </span>
                  )}
                </span>

                <span className="block">
                  {best.fits && best.placement.length > 0 ? (
                    <InteractiveMiniPlacementBar tiers={best.placement} gpuCount={best.gpuCount} />
                  ) : (
                    <span className="my-1 block h-1.5 rounded-full bg-slate-100 dark:bg-slate-800" />
                  )}
                  <span className="mt-1 flex items-baseline justify-between gap-2 text-[11px]">
                    <span className="truncate text-slate-500 dark:text-slate-400">{best.phrase ?? fitLabel(best, trUi)}</span>
                    <span className="shrink-0 whitespace-nowrap font-medium text-slate-700 dark:text-slate-300">{formatStorageSize(best.sizeBytes)}</span>
                  </span>
                </span>
              </span>
            </button>
          )
        })}
      </div>

      {activePick && (
        <ExpandedPickPanel
          model={activePick}
          owned={owned}
          quantChoice={quantChoice}
          onQuantChoice={onQuantChoice}
          showAllQuants={showAllQuants}
          onToggleAllQuants={onToggleAllQuants}
          onClose={() => onTogglePick(activePick.key)}
          onExploreFinetunes={onExploreFinetunes}
          useOpened={useOpened}
          download={download}
          drafters={drafters}
          contexts={contexts}
          visions={visions}
          placements={placements}
          notices={notices}
        />
      )}
      {roomNote && (
        <p className="mt-2.5 flex items-center gap-2 px-1 text-xs text-slate-500 dark:text-slate-400">
          <InfoIcon aria-hidden="true" className="size-3.5 shrink-0" />
          {roomNote}
        </p>
      )}
    </section>
  )
}

/** Hugging Face account state and sign-in trigger for gated search result cards. */
export interface ExploreHuggingFaceAccess {
  readonly state: "SignedOut" | "SigningIn" | "SignedIn"
  readonly starting: boolean
  readonly failure?: NoticeContent | undefined
  readonly deviceCode?: DeviceCode | undefined
  readonly onSignIn: () => void
  readonly onCopyCode?: () => Promise<boolean>
  readonly onOpenVerification?: () => void
}

/** A search result whose check failed or ran out of time: its name, why when it is gated, and the action to unblock it. */
function UncheckedCard({ repository, name, lab, gated, retrying, retry, huggingFace, showSignInFeedback, onStartSignIn }: {
  repository: string; name: string; lab: ModelLab | undefined; gated: boolean; retrying: boolean; retry: () => void
  huggingFace?: ExploreHuggingFaceAccess | undefined
  showSignInFeedback: boolean
  onStartSignIn: () => void
}) {
  const trUi = useUiText()
  const hfState = huggingFace?.state ?? "SignedIn"
  const description = !gated
    ? trUi("Couldn't check how this runs here.")
    : hfState === "SignedOut"
      ? <>{trUi("Gated on Hugging Face. Sign in and ")}<RepositoryLink repository={repository}>{trUi("accept its terms")}</RepositoryLink>{trUi(" to check this model.")}</>
      : hfState === "SigningIn"
        ? <>{trUi("Gated on Hugging Face. Finish signing in, then ")}<RepositoryLink repository={repository}>{trUi("accept its terms")}</RepositoryLink>{trUi(" to check this model.")}</>
        : trUi("Gated on Hugging Face. Accept its terms on Hugging Face to check this model.")
  const actions = !gated
    ? <Button size="sm" variant="outline" disabled={retrying} onClick={retry}>
        {retrying ? <><CircleNotchIcon aria-hidden="true" className="motion-safe:animate-spin" />{trUi("Checking…")}</> : trUi("Try again")}
      </Button>
    : hfState === "SignedOut" && huggingFace
      ? <Button size="sm" variant="outline" disabled={retrying || huggingFace.starting} onClick={onStartSignIn}>
          {retrying
            ? <><CircleNotchIcon aria-hidden="true" className="motion-safe:animate-spin" />{trUi("Checking…")}</>
            : huggingFace.starting
              ? <><CircleNotchIcon aria-hidden="true" className="motion-safe:animate-spin" />{trUi("Signing in…")}</>
              : trUi("Sign in")}
        </Button>
      : hfState === "SigningIn"
        ? <Button size="sm" variant="outline" disabled>
            <CircleNotchIcon aria-hidden="true" className="motion-safe:animate-spin" />{trUi("Signing in…")}
          </Button>
        : <span className="flex shrink-0 items-center gap-1.5">
            <a href={huggingFaceRepositoryUrl(repository)} target="_blank" rel="noreferrer" className={buttonVariants({ variant: "outline", size: "sm" })}>
              {trUi("Accept terms")}<ArrowUpRightIcon aria-hidden="true" />
            </a>
            <Button size="sm" variant="ghost" disabled={retrying} onClick={retry}>
              {retrying ? <><CircleNotchIcon aria-hidden="true" className="motion-safe:animate-spin" />{trUi("Checking…")}</> : trUi("Check again")}
            </Button>
          </span>
  return <div className={cn(cardClass, "px-4 py-3")}>
    <div className="grid grid-cols-[auto_minmax(0,1fr)_auto] items-center gap-4">
      <LabMark lab={lab} className="size-10" />
      <span className="min-w-0">
        <span className="block truncate text-[14px] font-medium">{name}</span>
        <span className="mt-0.5 block text-xs text-slate-500">{description}</span>
      </span>
      {actions}
    </div>
    {gated && showSignInFeedback && hfState === "SignedOut" && huggingFace?.failure && (
      <p role="alert" className="mt-2 pl-14 text-xs text-red-600 dark:text-red-400">
        {huggingFace.failure.title}. {huggingFace.failure.description}
      </p>
    )}
    {gated && showSignInFeedback && hfState === "SigningIn" && huggingFace?.deviceCode && huggingFace.onCopyCode && huggingFace.onOpenVerification && (
      <div className="pl-14">
        <DeviceCodePanel key={huggingFace.deviceCode.attemptId} code={huggingFace.deviceCode} onCopy={huggingFace.onCopyCode} onOpen={huggingFace.onOpenVerification} />
      </div>
    )}
  </div>
}

/** Quiet collapsible disclosure for search results whose architecture or format doesn't run in Magnitude yet. */
function UnsupportedResultsDisclosure({ items }: { items: readonly UnsupportedSearchResult[] }) {
  const trUi = useUiText()
  const [open, setOpen] = useState(false)
  if (items.length === 0) return null
  return (
    <div className="pt-3">
      <button
        type="button"
        onClick={() => setOpen(value => !value)}
        className="inline-flex cursor-pointer items-center gap-1.5 text-xs text-slate-500 transition-colors hover:text-slate-800 dark:hover:text-slate-200"
      >
        {open ? <CaretDownIcon aria-hidden="true" className="size-3" /> : <CaretRightIcon aria-hidden="true" className="size-3" />}
        <span>
          {trUi(items.length === 1 ? "{count} result doesn’t run in Magnitude yet" : "{count} results don’t run in Magnitude yet", { count: items.length })}
        </span>
      </button>
      {open && (
        <div className="mt-2 divide-y divide-slate-200 rounded-xl border border-slate-200 bg-white/70 dark:divide-slate-750 dark:border-slate-750 dark:bg-slate-850/60">
          {items.map(item => (
            <div key={item.repository} className="flex items-center justify-between gap-4 px-4 py-2.5 text-xs">
              <span className="truncate font-mono text-slate-600 dark:text-slate-400">
                <RepositoryLink repository={item.repository}>{item.repository}</RepositoryLink>
              </span>
              <span className="shrink-0 text-slate-500">{item.reason}</span>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}

/** Before a search when no live Popular feed is supplied: fallback prompt. */
export function ExploreIdle({ withPicks = false }: { withPicks?: boolean }) {
  const trUi = useUiText()
  if (withPicks) {
    return <div className="mt-3 flex flex-col items-center gap-2 rounded-xl border border-dashed border-slate-200 px-6 py-8 text-center dark:border-slate-750">
      <HuggingFaceLogo className="size-6" />
      <p className="text-[13px] text-slate-500">{trUi("Or search for anything else — Hugging Face results show here")}</p>
    </div>
  }
  return <div className={cn(cardClass, "flex flex-col items-center gap-3 px-6 py-12 text-center")}>
    <HuggingFaceLogo className="size-8" />
    <p className="text-[13px] text-slate-500">{trUi("Results from Hugging Face show here")}</p>
  </div>
}

const POPULAR_TABS: readonly { readonly id: PopularHuggingFaceTab; readonly label: string }[] = [
  { id: "popular", label: "Popular" },
  { id: "uncensored", label: "Uncensored" },
  { id: "finetunes", label: "Finetunes" },
]

/** Hardware benchmark & model-ranking progress centered inside the dimmed Magnitude Picks skeleton grid (zero layout shift). */
function ExploreBenchmarkOverlay({ benchmark }: { benchmark: HardwareBenchmarkView }) {
  const trUi = useUiText()
  const showDeterminate = benchmark.fraction !== null && benchmark.fraction > 0
  const width = showDeterminate ? `${Math.max(0.04, benchmark.fraction!) * 100}%` : null
  const icon = benchmark.failed
    ? <WarningCircleIcon aria-hidden="true" className="size-4 shrink-0 text-orange-600 dark:text-orange-400" />
    : <CircleNotchIcon aria-hidden="true" className="size-4 shrink-0 text-blue-600 motion-safe:animate-spin dark:text-blue-400" />

  return (
    <div
      role="status"
      aria-live="polite"
      className="pointer-events-none absolute inset-0 flex items-center justify-center p-4"
    >
      <div
        className={cn(
          "w-full max-w-sm rounded-xl border bg-white/95 px-4 py-3.5 shadow-sm backdrop-blur-xs dark:bg-slate-850/95",
          benchmark.failed
            ? "border-orange-300/80 dark:border-orange-500/40"
            : "border-slate-200 dark:border-slate-700",
        )}
      >
        <div className="flex items-center justify-between gap-3 text-[13px]">
          <span className="flex min-w-0 items-center gap-2 font-medium text-slate-900 dark:text-slate-100">
            {icon}
            <span className="truncate">{localizeBenchmarkText(benchmark.title, trUi)}</span>
          </span>
          {showDeterminate && benchmark.percent !== null && (
            <span className="shrink-0 text-xs tabular-nums text-slate-500 dark:text-slate-400">{benchmark.percent}%</span>
          )}
        </div>
        <p className="mt-1 truncate pl-6 text-xs text-slate-500 dark:text-slate-400">{localizeBenchmarkText(benchmark.subtitle, trUi)}</p>
        {width !== null ? (
          <div aria-hidden="true" className="mt-2.5 h-1.5 w-full overflow-hidden rounded-full bg-slate-200/80 dark:bg-slate-750/90">
            <div className="h-full rounded-full bg-blue-600 transition-[width] duration-300 dark:bg-blue-400" style={{ width }} />
          </div>
        ) : !benchmark.failed ? (
          <div aria-hidden="true" className="mt-2.5 h-1.5 w-full overflow-hidden rounded-full bg-slate-200/80 dark:bg-slate-750/90">
            <div className="h-full w-1/3 rounded-full bg-blue-600/70 motion-safe:animate-pulse dark:bg-blue-400/70" />
          </div>
        ) : null}
      </div>
    </div>
  )
}

const popularWaitingLabel = (benchmark: HardwareBenchmarkView | null | undefined, trUi: UiTranslator): string => {
  if (!benchmark || benchmark.failed) return trUi("Loading…")
  if (benchmark.title === RANKING_MODELS_TITLE) return trUi("Waiting for picks…")
  if (benchmark.percent === null) return trUi("Waiting for hardware check…")
  return trUi("Waiting for hardware benchmark…")
}

/** Explore tab of the unified Models hub: Search + Supported families dropdown, 2-section Idle (Magnitude Picks + Popular on HF), or live search results. */
export function ExploreView({
  query,
  setQuery,
  results,
  families,
  owned,
  download,
  drafters,
  contexts,
  visions,
  placements,
  notices,
  useOpened,
  huggingFace,
  onExpand,
  onPrefetch,
  popularTab = "popular",
  onPopularTabChange,
  defaultSort = "default",
  defaultFilter = EMPTY_PERFORMANCE_FILTER,
}: {
  query: string
  setQuery: (value: string) => void
  results: ExploreResults
  families: readonly RunnableFamily[]
  owned: ReadonlySet<string>
  download: (model: OfferedModel, quant: QuantView) => ReactNode
  drafters?: (model: OfferedModel, quant: QuantView) => ReactNode
  contexts?: (model: OfferedModel, quant: QuantView) => ReactNode
  visions?: (model: OfferedModel, quant: QuantView) => ReactNode
  placements?: (model: OfferedModel, quant: QuantView) => ReactNode
  notices?: (model: OfferedModel, quant: QuantView) => ReactNode
  useOpened: (model: OfferedModel, open: boolean, inspectCatalogRepo?: boolean) => OfferedModel
  huggingFace?: ExploreHuggingFaceAccess | undefined
  onExpand?: (key: string | null) => void
  onPrefetch?: (key: string) => void
  popularTab?: PopularHuggingFaceTab
  onPopularTabChange?: (tab: PopularHuggingFaceTab) => void
  defaultSort?: ExploreModelSort
  defaultFilter?: ModelPerformanceFilter
}) {
  const trUi = useUiText()
  const [chosen, setExpanded] = useState<string | null | undefined>(undefined)
  const [expandedPick, setExpandedPick] = useState<string | null>(null)
  const [showAllPickQuants, setShowAllPickQuants] = useState(false)
  const [quantChoices, setQuantChoices] = useState<Readonly<Record<string, string>>>({})
  const [signInSource, setSignInSource] = useState<string | null>(null)
  const [sort, setSort] = useState<ExploreModelSort>(defaultSort)
  const [performanceFilter, setPerformanceFilter] = useState<ModelPerformanceFilter>(defaultFilter)
  const expanded = chosen ?? null
  const toggleExpanded = (model: OfferedModel) => {
    const next = expanded === model.key ? null : model.key
    setExpanded(next)
    onExpand?.(next !== null && !model.catalog ? next : null)
  }
  const togglePick = (key: string) => {
    if (expandedPick === key) {
      setExpandedPick(null)
      setShowAllPickQuants(false)
      return
    }
    setExpandedPick(key)
    setShowAllPickQuants(false)
  }
  const card = (model: OfferedModel, note?: string, prefetched = false, featured = false) => (
    <OfferedCard
      key={model.key}
      model={model}
      note={note}
      featured={featured}
      expanded={expanded === model.key}
      owned={owned}
      prefetched={prefetched}
      onPrefetch={onPrefetch}
      onToggle={() => toggleExpanded(model)}
      quantChoice={quantChoices[model.key] ?? null}
      onQuantChoice={key => setQuantChoices(choices => ({ ...choices, [model.key]: key }))}
      download={download}
      drafters={drafters}
      contexts={contexts}
      visions={visions}
      placements={placements}
      notices={notices}
      useOpened={useOpened}
    />
  )
  const picks = results.picks ?? []
  const filteredPicks = results._tag === "Results" ? matchingExplorePicks(picks, performanceFilter) : picks
  const searchPickCards = filteredPicks.length > 0
    ? <div className="space-y-2">{filteredPicks.map(({ model, note }) => card(model, note, false, true))}</div>
    : null
  const renderFilteredEmpty = (more: ExploreMore, itemLabel: "models" | "results") => {
    const summary = describePerformanceFilter(performanceFilter, trUi)
    return (
      <div className={cn(cardClass, "flex flex-col items-center gap-2.5 px-6 py-8 text-center")}>
        <p className="text-[13px] font-medium text-slate-800 dark:text-slate-200">
          {trUi("No loaded {items} match {summary}", { items: trUi(itemLabel), summary })}
        </p>
        <p className="max-w-md text-xs text-slate-500">
          {trUi("Try lowering the speed threshold, resetting filters, or checking more models from Hugging Face.")}
        </p>
        <div className="mt-1 flex flex-wrap items-center justify-center gap-2">
          <Button size="sm" variant="outline" onClick={() => setPerformanceFilter(EMPTY_PERFORMANCE_FILTER)}>
            {trUi("Reset filters")}
          </Button>
          {(more?._tag === "Auto" || more?._tag === "Manual") && (
            <Button size="sm" variant="ghost" onClick={more.onMore}>
              {trUi("Check more {items}", { items: trUi(itemLabel) })}
            </Button>
          )}
        </div>
      </div>
    )
  }
  const selectQuery = (next: string) => {
    setQuery(next)
    setExpanded(undefined)
    setExpandedPick(null)
    setShowAllPickQuants(false)
    onExpand?.(null)
  }

  const renderRows = (rows: readonly ExploreRow[]) => (
    <div className="space-y-2">
      {rows.map(row => row._tag === "Unchecked"
        ? <UncheckedCard
            key={row.key}
            repository={row.key}
            name={row.name}
            lab={row.lab}
            gated={row.gated}
            retrying={row.retrying}
            retry={row.retry}
            huggingFace={huggingFace}
            showSignInFeedback={signInSource === row.key}
            onStartSignIn={() => { setSignInSource(row.key); huggingFace?.onSignIn() }}
          />
        : card(row.model, undefined, row.prefetched))}
    </div>
  )

  const hasActiveFilter = isPerformanceFilterActive(performanceFilter)
  const sortSummary = formatSortSummary(sort, trUi)
  const filterSummary = describePerformanceFilter(performanceFilter, trUi)
  const filterScopeSuffix = `${performanceFilter.fitsOnly ? "1" : "0"}:${performanceFilter.minSpeed ?? "any"}`

  const activeFeed = results._tag === "Results"
    ? {
        scopeKey: `search:${query.trim()}|${filterScopeSuffix}`,
        rows: results.rows,
        visibleRows: exploreRowsView(results.rows, performanceFilter, sort),
        more: results.more,
      }
    : results._tag === "Idle" && results.popular?._tag === "Ready"
      ? {
          scopeKey: `popular:${popularTab}|${filterScopeSuffix}`,
          rows: results.popular.rows,
          visibleRows: exploreRowsView(results.popular.rows, performanceFilter, sort),
          more: results.popular.more,
        }
      : null

  const backfillSteps = useFilteredAutoBackfill({
    scopeKey: activeFeed?.scopeKey ?? `idle|${filterScopeSuffix}`,
    filterActive: hasActiveFilter && activeFeed !== null && activeFeed.rows.length > 0,
    visibleCount: activeFeed?.visibleRows.length ?? 0,
    totalCount: activeFeed?.rows.length ?? 0,
    more: activeFeed?.more ?? null,
  })
  const willAutoBackfill = (visibleCount: number, more: ExploreMore) =>
    shouldAutoBackfillFiltered({ filterActive: hasActiveFilter, visibleCount, more, backfillSteps })

  const resetOrdering = () => {
    setPerformanceFilter(EMPTY_PERFORMANCE_FILTER)
    setSort("default")
  }
  const renderOrderCaption = (shownCount: number, totalCount: number, noun: "model" | "result") => {
    const plural = (count: number) => `${count} ${count === 1 ? noun : `${noun}s`}`
    const base = hasActiveFilter ? `Showing ${shownCount} of ${totalCount} ${noun}s` : plural(totalCount)
    const details = [filterSummary, sortSummary].filter(Boolean)
    return (
      <span className="inline-flex flex-wrap items-center gap-x-2 gap-y-1 text-xs tabular-nums text-slate-500">
        <span>{details.length > 0 ? `${base} · ${details.join(" · ")}` : base}</span>
        {(hasActiveFilter || sort !== "default") && (
          <button
            type="button"
            onClick={resetOrdering}
            className="cursor-pointer font-medium text-blue-600 hover:underline dark:text-blue-400"
          >
            {trUi("Reset")}
          </button>
        )}
      </span>
    )
  }

  const idleBenchmark = results._tag === "Idle" ? (results.benchmark ?? null) : null

  const renderPopularSection = (popular: PopularHuggingFaceState | undefined) => {
    if (!popular) {
      return <ExploreIdle withPicks={picks.length > 0} />
    }
    const readyRows = popular._tag === "Ready" ? popular.rows : []
    const tooLargeRows = popular._tag === "Ready" ? (popular.tooLargeRows ?? []) : []
    const hasPopularRows = popular._tag === "Ready" && (readyRows.length > 0 || tooLargeRows.length > 0)
    const showTooLargeDivider = !hasActiveFilter && sort === "default" && tooLargeRows.length > 0
    const allRows = !hasActiveFilter && sort !== "default" ? [...readyRows, ...tooLargeRows] : readyRows
    const visiblePopular = popular._tag === "Ready" ? exploreRowsView(allRows, performanceFilter, sort) : []
    const popularBusy = popular._tag === "Ready" && (popular.more?._tag === "Loading" || popular.more?._tag === "Checking")
    const popularBackfilling = popular._tag === "Ready" && (popularBusy || willAutoBackfill(visiblePopular.length, popular.more))
    const inlineStatusLabel = popular._tag === "Loading"
      ? popularWaitingLabel(idleBenchmark, trUi)
      : popular._tag === "Ready" && readyRows.length === 0 && popular.checking
        ? trUi("Checking…")
        : null
    const renderTooLargeSection = () => showTooLargeDivider ? (
      <div className={readyRows.length > 0 || (popular._tag === "Ready" && popular.checking) ? "mt-5" : undefined}>
        <div className="mb-2.5 flex items-center gap-3">
          <span className="text-xs font-medium text-slate-500">{trUi("Needs more memory")}</span>
          <span aria-hidden="true" className="h-px flex-1 bg-slate-200 dark:bg-slate-750" />
        </div>
        {renderRows(tooLargeRows)}
      </div>
    ) : null
    return (
      <section data-ui-region="popular-hugging-face" aria-label={trUi("Popular on Hugging Face")}>
        <div className="mb-2.5 flex min-h-7 flex-wrap items-center justify-between gap-2">
          <span className="inline-flex items-center gap-2 font-heading text-sm font-semibold leading-5 text-slate-900 dark:text-slate-100">
            <HuggingFaceLogo className="size-4 shrink-0" />
            <span>{trUi("Popular on Hugging Face")}</span>
            {inlineStatusLabel && (
              <span
                role="status"
                aria-live="polite"
                className="inline-flex items-center gap-1.5 font-sans text-xs font-normal text-slate-500"
              >
                <CircleNotchIcon aria-hidden="true" className="size-3.5 shrink-0 motion-safe:animate-spin" />
                {inlineStatusLabel}
              </span>
            )}
          </span>
          <div className="flex items-center gap-1">
            <div role="tablist" data-ui-region="popular-category" aria-label={trUi("Popular on Hugging Face category")} className="flex items-center gap-1">
              {POPULAR_TABS.map(tab => (
                <button
                  key={tab.id}
                  type="button"
                  role="tab"
                  aria-selected={popularTab === tab.id}
                  onClick={() => {
                    setExpanded(null)
                    onPopularTabChange?.(tab.id)
                  }}
                  className={cn(
                    "cursor-pointer rounded-full px-2.5 py-0.5 text-xs transition-colors",
                    popularTab === tab.id
                      ? "bg-blue-50 font-medium text-blue-700 dark:bg-blue-900/35 dark:text-blue-300"
                      : "text-slate-500 hover:text-slate-800 dark:hover:text-slate-200",
                  )}
                >
                  {tab.label}
                </button>
              ))}
            </div>
            <span aria-hidden="true" className="mx-1 h-3.5 w-px bg-slate-200 dark:bg-slate-750" />
            <ModelSortMenu
              value={sort}
              onChange={setSort}
              options={EXPLORE_SORT_OPTIONS}
              label={trUi("Sort models")}
              disabled={!hasPopularRows}
              testId="explore-sort"
            />
            <ExploreFilterMenu
              filter={performanceFilter}
              onChange={setPerformanceFilter}
              disabled={!hasPopularRows}
              testId="explore-filter"
            />
          </div>
        </div>

        {hasPopularRows && (hasActiveFilter || sort !== "default") && (
          <div className="mb-2.5">{renderOrderCaption(visiblePopular.length, allRows.length, "model")}</div>
        )}

        {popular._tag === "Loading" ? (
          <OfferedModelsSkeleton count={4} />
        ) : popular._tag === "Failed" ? (
          <p className="text-[13px] text-slate-500">{popular.message}</p>
        ) : allRows.length > 0 ? (
          <>
            {visiblePopular.length > 0
              ? renderRows(visiblePopular)
              : popularBackfilling
                ? <>
                    <SearchStatus>{trUi("Checking more models…")}</SearchStatus>
                    <OfferedModelsSkeleton count={2} />
                  </>
                : renderFilteredEmpty(popular.more, "models")}
            {visiblePopular.length > 0 && (
              popular.more?._tag === "Loading" ? (
                <div className="mt-2"><SearchStatus className="mt-4">{trUi("Loading more models…")}</SearchStatus><OfferedModelsSkeleton count={2} /></div>
              ) : popular.more?._tag === "Checking" || popularBackfilling ? (
                <div className="mt-2"><SearchStatus className="mt-3">{trUi("Checking more models…")}</SearchStatus></div>
              ) : (popular.more?._tag === "Auto" || popular.more?._tag === "Manual") ? (
                <div className="mt-3 flex justify-center">
                  <Button variant="ghost" size="sm" onClick={popular.more.onMore}>
                    {hasActiveFilter ? trUi("Check more models") : trUi("More models")}
                  </Button>
                </div>
              ) : null
            )}
            {renderTooLargeSection()}
          </>
        ) : popular.checking ? (
          <>
            <OfferedModelsSkeleton count={4} />
            {renderTooLargeSection()}
          </>
        ) : showTooLargeDivider ? (
          <>
            {renderTooLargeSection()}
            {(popular.more?._tag === "Auto" || popular.more?._tag === "Manual") && (
              <div className="mt-3 flex justify-center">
                <Button variant="ghost" size="sm" onClick={popular.more.onMore}>
                  {trUi("More models")}
                </Button>
              </div>
            )}
          </>
        ) : (
          <p className="text-[13px] text-slate-500">
            {trUi("No runnable models found in this category right now. Try searching Hugging Face above.")}
          </p>
        )}
    </section>
    )
  }

  const body = <>
    {results._tag === "Idle" && (
      <>
        {results.loadingPicks ? (
          <div className="mb-7">
            <PicksLoading overlay={idleBenchmark ? <ExploreBenchmarkOverlay benchmark={idleBenchmark} /> : undefined} />
          </div>
        ) : (
          <MagnitudePicksSection
            picks={picks}
            roomNote={results.roomNote}
            owned={owned}
            expandedKey={expandedPick}
            onTogglePick={togglePick}
            showAllQuants={showAllPickQuants}
            onToggleAllQuants={() => setShowAllPickQuants(value => !value)}
            quantChoice={expandedPick ? quantChoices[expandedPick] ?? null : null}
            onQuantChoice={key => {
              if (expandedPick) setQuantChoices(choices => ({ ...choices, [expandedPick]: key }))
            }}
            onExploreFinetunes={name => selectQuery(name)}
            useOpened={useOpened}
            download={download}
            drafters={drafters}
            contexts={contexts}
            visions={visions}
            placements={placements}
            notices={notices}
          />
        )}
        {renderPopularSection(results.popular)}
      </>
    )}
    {results._tag === "Searching" && <>
      {searchPickCards && <div className="mb-4">{searchPickCards}</div>}
      <SearchStatus>{trUi("Searching Hugging Face…")}</SearchStatus>
      <OfferedModelsSkeleton count={searchPickCards ? 2 : 3} />
    </>}
    {results._tag === "Failed" && <>
      {searchPickCards && <div className="mb-4">{searchPickCards}</div>}
      <p className="text-[13px] text-red-600 dark:text-red-400">{results.message === "Hugging Face search failed. Check your connection and try again." || results.message === "This search is longer than Hugging Face accepts. Shorten it." ? trUi(results.message) : results.message}</p>
    </>}
    {results._tag === "Results" && (() => {
      const visibleRows = exploreRowsView(results.rows, performanceFilter, sort)
      const hasAnyResults = results.rows.length > 0
      const searchBusy = results.more?._tag === "Loading" || results.more?._tag === "Checking"
      const searchBackfilling = hasAnyResults && (searchBusy || willAutoBackfill(visibleRows.length, results.more))
      return <>
        {hasAnyResults && (
          <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-500">
            {renderOrderCaption(visibleRows.length, results.rows.length, "result")}
            <div className="flex items-center gap-1">
              <ModelSortMenu value={sort} onChange={setSort} options={EXPLORE_SORT_OPTIONS} label={trUi("Sort results")} testId="explore-sort" />
              <ExploreFilterMenu filter={performanceFilter} onChange={setPerformanceFilter} testId="explore-filter" />
            </div>
          </div>
        )}
        {searchPickCards && <div className={visibleRows.length > 0 ? "mb-2" : "mb-4"}>{searchPickCards}</div>}
        {hasAnyResults ? <>
          {visibleRows.length > 0
            ? renderRows(visibleRows)
            : searchBackfilling
              ? <>
                  <SearchStatus>{trUi("Checking more models…")}</SearchStatus>
                  <OfferedModelsSkeleton count={2} />
                </>
              : renderFilteredEmpty(results.more, "results")}
          {visibleRows.length > 0 && (
            results.more?._tag === "Loading" ? <div className="mt-2"><SearchStatus className="mt-4">{trUi("Loading more results…")}</SearchStatus><OfferedModelsSkeleton count={2} /></div>
              : results.more?._tag === "Checking" || searchBackfilling ? <div className="mt-2"><SearchStatus className="mt-4">{trUi("Checking more models…")}</SearchStatus><OfferedModelsSkeleton count={2} /></div>
              : results.more?._tag === "Auto"
                ? (hasActiveFilter
                    ? <div className="mt-3 flex justify-center"><Button variant="ghost" size="sm" onClick={results.more.onMore}>{trUi("Check more results")}</Button></div>
                    : <NextPage onReach={results.more.onMore} />)
              : results.more?._tag === "Manual" ? <div className="mt-2 flex justify-center"><Button variant="ghost" size="sm" onClick={results.more.onMore}>{hasActiveFilter ? trUi("Check more results") : trUi("More results")}</Button></div>
              : null
          )}
        </> : results.more?._tag === "Loading" || results.more?._tag === "Checking" ? <>
          <SearchStatus>{searchPickCards ? trUi("Checking Hugging Face models…") : trUi("Checking models…")}</SearchStatus>
          <OfferedModelsSkeleton count={searchPickCards ? 2 : 3} />
        </> : results.more?._tag === "Manual" ? <div>
          <p className="max-w-lg text-[13px] text-slate-500">
            {searchPickCards
              ? trUi("No other models in the most downloaded Hugging Face results for “{query}” run in Magnitude yet.", { query: query.trim() })
              : trUi("No models in the most downloaded Hugging Face results for “{query}” run in Magnitude yet.", { query: query.trim() }) + " " + runnableSummary(families, trUi)}
          </p>
          <div className="mt-3"><Button variant="outline" size="sm" onClick={results.more.onMore}>{trUi("Check more results")}</Button></div>
        </div> : <p className="max-w-lg text-[13px] text-slate-500">
          {searchPickCards
            ? trUi("No other models on Hugging Face match “{query}”.", { query: query.trim() })
            : trUi("No models on Hugging Face that run in Magnitude match “{query}”.", { query: query.trim() }) + " " + runnableSummary(families, trUi)}
        </p>}
        {results.unsupported && results.unsupported.length > 0 && (
          <UnsupportedResultsDisclosure items={results.unsupported} />
        )}
      </>
    })()}
  </>

  return <div>
    <div className="mb-7 flex flex-wrap items-center gap-2.5">
      <div className="relative min-w-60 flex-1">
        <MagnifyingGlassIcon aria-hidden="true" className="pointer-events-none absolute left-3.5 top-1/2 size-4 -translate-y-1/2 text-slate-400" />
        <Input
          value={query}
          onChange={event => selectQuery(event.target.value)}
          placeholder={trUi("Search Hugging Face for any model, quant, or finetune — or paste a link")}
          className="h-11 bg-white pl-10 pr-9 text-sm dark:bg-slate-850"
        />
        {query && (
          <button
            type="button"
            aria-label={trUi("Clear search")}
            onClick={() => selectQuery("")}
            className="absolute right-3 top-1/2 -translate-y-1/2 cursor-pointer text-slate-400 hover:text-slate-700 dark:hover:text-slate-200"
          >
            <XIcon className="size-4" />
          </button>
        )}
      </div>
      {families.length > 0 && (
        <SupportedFamiliesDropdown families={families} onSelectFamily={familyQuery => selectQuery(familyQuery)} />
      )}
    </div>
    {body}
  </div>
}

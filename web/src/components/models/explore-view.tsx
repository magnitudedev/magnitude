import { Fragment, useEffect, useRef, useState, type ReactNode } from "react"
import {
  ArrowRightIcon,
  ArrowUpRightIcon,
  ArrowsDownUpIcon,
  CaretDownIcon,
  CaretRightIcon,
  CheckIcon,
  CircleNotchIcon,
  GaugeIcon,
  InfoIcon,
  LightningIcon,
  MagnifyingGlassIcon,
  StarIcon,
  XIcon,
} from "@phosphor-icons/react"
import { huggingFaceRepositoryUrl } from "@magnitudedev/sdk"
import { formatContext, formatStorageSize } from "@magnitudedev/client-common"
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
import { OfferedModelsSkeleton } from "./skeletons"
import { ExpandingModel, type OfferedModel } from "./expanding-model"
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

export const runnableSummary = (families: readonly RunnableFamily[]) =>
  `Magnitude runs models built on ${families.filter(family => !family.comingSoon).map(family => family.models).join(", ")}, including their finetunes.`

/** Supported families dropdown beside the search bar: hover a family to reveal Search →, click to search Hugging Face. */
export function SupportedFamiliesDropdown({
  families,
  onSelectFamily,
}: {
  families: readonly RunnableFamily[]
  onSelectFamily: (query: string) => void
}) {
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
        <span>Supported families</span>
        <CaretDownIcon aria-hidden="true" className={cn("size-3 text-slate-400 transition-transform", open && "rotate-180")} />
      </Button>
      {open && (
        <div
          role="menu"
          className="absolute right-0 top-12 z-30 w-80 rounded-xl border border-slate-200 bg-white p-2 shadow-xl dark:border-slate-750 dark:bg-slate-850"
        >
          <p className="px-2 pb-1.5 pt-1 text-[11px] font-medium uppercase tracking-wide text-slate-500">
            Click a family to search Hugging Face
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
                    <Badge tone="amber">Coming soon</Badge>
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
                    Search
                    <ArrowRightIcon aria-hidden="true" className="size-3" />
                  </span>
                </button>
              )
            })}
          </div>
          <p className="mt-2 border-t border-slate-200 px-2 pb-1 pt-2.5 text-xs text-slate-500 dark:border-slate-750">
            Any GGUF quant, finetune, or uncensored variant built on these families runs too.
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

export type ExploreSort = "default" | "fastest" | "smallest"

export interface ExploreSelection {
  readonly sort: ExploreSort
  readonly minSpeed: number | null
  readonly fitsOnly: boolean
}

export const DEFAULT_EXPLORE_SELECTION: ExploreSelection = {
  sort: "default",
  minSpeed: null,
  fitsOnly: false,
}

const EXPLORE_SORTS: readonly { readonly id: ExploreSort; readonly label: string }[] = [
  { id: "default", label: "Default" },
  { id: "fastest", label: "Fastest" },
  { id: "smallest", label: "Smallest" },
]

const MIN_SPEED_PRESETS: readonly { readonly value: number | null; readonly label: string }[] = [
  { value: null, label: "Any speed" },
  { value: 20, label: "20+ tok/s" },
  { value: 40, label: "40+ tok/s" },
  { value: 60, label: "60+ tok/s" },
]

const offeredRowQuant = (row: Extract<ExploreRow, { readonly _tag: "Offered" }>): QuantView | null =>
  row.model.quants.find(quant => quant.key === row.model.recommended) ?? row.model.quants[0] ?? null

const offeredRowSpeed = (row: Extract<ExploreRow, { readonly _tag: "Offered" }>): number | null => {
  const quant = offeredRowQuant(row)
  return quant && quant.fits && !quant.measuring ? quant.speed : null
}

/** Filters and orders Hugging Face Explore rows by estimated decode speed, fit, or download size. */
export const selectExploreRows = (
  rows: readonly ExploreRow[],
  selection: ExploreSelection,
): readonly ExploreRow[] => {
  const filtered = rows.filter(row => {
    if (selection.minSpeed === null && !selection.fitsOnly) return true
    if (row._tag !== "Offered") return false
    const quant = offeredRowQuant(row)
    if (!quant || !quant.fits) return false
    if (selection.minSpeed !== null) {
      return !quant.measuring && quant.speed !== null && quant.speed >= selection.minSpeed
    }
    return true
  })

  if (selection.sort === "default" || filtered.length <= 1) return filtered

  const indexed = filtered.map((row, index) => ({ row, index }))
  indexed.sort((left, right) => {
    if (left.row._tag !== "Offered" && right.row._tag !== "Offered") return left.index - right.index
    if (left.row._tag !== "Offered") return 1
    if (right.row._tag !== "Offered") return -1

    if (selection.sort === "fastest") {
      const leftSpeed = offeredRowSpeed(left.row)
      const rightSpeed = offeredRowSpeed(right.row)
      if (leftSpeed !== null && rightSpeed !== null && leftSpeed !== rightSpeed) return rightSpeed - leftSpeed
      if (leftSpeed !== null && rightSpeed === null) return -1
      if (leftSpeed === null && rightSpeed !== null) return 1
      return left.index - right.index
    }

    const leftSize = offeredRowQuant(left.row)?.sizeBytes ?? Number.POSITIVE_INFINITY
    const rightSize = offeredRowQuant(right.row)?.sizeBytes ?? Number.POSITIVE_INFINITY
    return leftSize !== rightSize ? leftSize - rightSize : left.index - right.index
  })
  return indexed.map(entry => entry.row)
}

/** Compact toolbar for sorting and speed-filtering Hugging Face Explore rows. */
function ExploreSelectionControls({
  selection,
  onChange,
  shownCount,
  totalCount,
}: {
  selection: ExploreSelection
  onChange: (next: ExploreSelection) => void
  shownCount: number
  totalCount: number
}) {
  const isFiltered = selection.minSpeed !== null || selection.fitsOnly
  const isCustomized = isFiltered || selection.sort !== "default"
  const pill = (active: boolean) =>
    cn(
      "cursor-pointer rounded-full px-2 py-0.5 text-xs tabular-nums transition-colors focus-visible:outline-2 focus-visible:outline-blue-500",
      active
        ? "bg-blue-50 font-medium text-blue-700 dark:bg-blue-900/35 dark:text-blue-300"
        : "text-slate-500 hover:bg-slate-100 hover:text-slate-800 dark:hover:bg-slate-800 dark:hover:text-slate-200",
    )

  return (
    <div
      aria-label="Sort and filter results"
      className="mb-2.5 flex flex-wrap items-center justify-between gap-x-4 gap-y-2 rounded-lg border border-slate-200/80 bg-slate-50/70 px-3 py-1.5 text-xs dark:border-slate-750/80 dark:bg-slate-900/40"
    >
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5">
        <div role="group" aria-label="Sort results" className="flex items-center gap-1">
          <ArrowsDownUpIcon aria-hidden="true" className="mr-0.5 size-3.5 text-slate-400" />
          {EXPLORE_SORTS.map(option => (
            <button
              key={option.id}
              type="button"
              aria-pressed={selection.sort === option.id}
              onClick={() => onChange({ ...selection, sort: option.id })}
              className={pill(selection.sort === option.id)}
            >
              {option.label}
            </button>
          ))}
        </div>

        <span aria-hidden="true" className="hidden h-3.5 w-px bg-slate-200 sm:block dark:bg-slate-750" />

        <div role="group" aria-label="Minimum estimated speed" className="flex flex-wrap items-center gap-1">
          <GaugeIcon aria-hidden="true" className="mr-0.5 size-3.5 text-slate-400" />
          {MIN_SPEED_PRESETS.map(preset => (
            <button
              key={preset.label}
              type="button"
              aria-pressed={selection.minSpeed === preset.value}
              onClick={() => onChange({
                ...selection,
                minSpeed: preset.value,
                fitsOnly: preset.value !== null ? false : selection.fitsOnly,
              })}
              className={pill(selection.minSpeed === preset.value)}
            >
              {preset.label}
            </button>
          ))}
          {selection.minSpeed === null && (
            <button
              type="button"
              aria-pressed={selection.fitsOnly}
              onClick={() => onChange({ ...selection, fitsOnly: !selection.fitsOnly })}
              className={pill(selection.fitsOnly)}
            >
              Fits here
            </button>
          )}
        </div>
      </div>

      {isCustomized && (
        <div className="flex items-center gap-2 text-slate-500">
          {isFiltered && <span className="tabular-nums">Showing {shownCount} of {totalCount}</span>}
          <button
            type="button"
            onClick={() => onChange(DEFAULT_EXPLORE_SELECTION)}
            className="cursor-pointer font-medium text-blue-600 hover:underline dark:text-blue-400"
          >
            Reset
          </button>
        </div>
      )}
    </div>
  )
}

export type PopularHuggingFaceState =
  | { readonly _tag: "Loading" }
  | { readonly _tag: "Failed"; readonly message: string }
  | { readonly _tag: "Ready"; readonly rows: readonly ExploreRow[]; readonly checking: boolean; readonly more: ExploreMore }

export type ExploreResults =
  | { readonly _tag: "Idle"; readonly picks?: readonly Recommendation[]; readonly loadingPicks?: boolean; readonly popular?: PopularHuggingFaceState }
  | { readonly _tag: "Searching"; readonly picks?: readonly Recommendation[] }
  | { readonly _tag: "Results"; readonly picks?: readonly Recommendation[]; readonly rows: readonly ExploreRow[]; readonly unsupported?: readonly UnsupportedSearchResult[]; readonly more: ExploreMore }
  | { readonly _tag: "Failed"; readonly picks?: readonly Recommendation[]; readonly message: string }

/** The end of a batch of results: reaching it asks for the next batch. */
function NextPage({ onReach }: { onReach: () => void }) {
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
  return <div ref={ref} className="mt-2 flex justify-center"><Button variant="ghost" size="sm" onClick={() => reach.current()}>More results</Button></div>
}

/** Hover dwell before warming a collapsed repository's full quant list. */
const HOVER_PREFETCH_MS = 120

/**
 * An offered model as opened: what opening it brings (a search result's every quant) is the model it shows. A
 * `prefetched` model is opened before it is shown open. Hovering or focusing a collapsed Hugging Face card warms its
 * quant list ahead of a click.
 */
function OfferedCard({ model, expanded, prefetched, onPrefetch, download, drafters, contexts, notices, useOpened, ...rest }: Omit<Parameters<typeof ExpandingModel>[0], "footer" | "drafter" | "context" | "notice"> & {
  prefetched: boolean; onPrefetch?: ((key: string) => void) | undefined; download: (model: OfferedModel, quant: QuantView) => ReactNode; useOpened: (model: OfferedModel, open: boolean, inspectCatalogRepo?: boolean) => OfferedModel
  drafters: ((model: OfferedModel, quant: QuantView) => ReactNode) | undefined
  contexts: ((model: OfferedModel, quant: QuantView) => ReactNode) | undefined
  notices: ((model: OfferedModel, quant: QuantView) => ReactNode) | undefined
}) {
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
            {showAllRepoQuants ? "Show recommended quants" : "View all repo quants"}
          </button>
        </div>
      ) : undefined}
      notice={notices && (quant => notices(opened, quant))}
      drafter={drafters && (quant => drafters(opened, quant))}
      context={contexts && (quant => contexts(opened, quant))}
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
  notices?: ((model: OfferedModel, quant: QuantView) => ReactNode) | undefined
}) {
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
              {showAllQuants ? "Show recommended quants" : "View all repo quants"}
            </button>
          )}
          <button
            type="button"
            onClick={onClose}
            aria-label="Close details"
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
            Checking every quant in this repository…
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
        {current.fits && <div className="mt-4"><PlacementBar quant={current} /></div>}

        <div className="mt-4 flex flex-wrap items-center gap-x-5 gap-y-3">
          <Fragment key="drafter">{drafters?.(displayModel, current)}</Fragment>
          <Fragment key="context">{contexts?.(displayModel, current)}</Fragment>
          <div key="footer" className="ml-auto">{download(displayModel, current)}</div>
        </div>

        <div className="mt-4 border-t border-slate-200 pt-3 dark:border-slate-750">
          <button
            type="button"
            onClick={() => onExploreFinetunes(model.name)}
            className="inline-flex cursor-pointer items-center gap-1.5 text-xs font-medium text-blue-600 transition-colors hover:text-blue-700 hover:underline dark:text-blue-400 dark:hover:text-blue-300"
          >
            <span>Explore finetunes &amp; uncensored versions</span>
            <ArrowRightIcon aria-hidden="true" className="size-3" />
          </button>
        </div>
      </div>
    </div>
  )
}

/** Model lab mark with an optional green corner check badge + hover tooltip when already downloaded. */
function PickLabMark({ lab, downloaded }: { lab: ModelLab | undefined; downloaded: boolean }) {
  const [hovered, setHovered] = useState(false)
  return (
    <span className="relative mt-0.5 shrink-0">
      <LabMark lab={lab} className="size-8" />
      {downloaded && (
        <>
          <span
            aria-label="Downloaded"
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
              Downloaded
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
  notices,
}: {
  picks: readonly Recommendation[]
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
  notices?: ((model: OfferedModel, quant: QuantView) => ReactNode) | undefined
}) {
  if (picks.length === 0) return null
  const activePick = expandedKey ? picks.find(entry => entry.model.key === expandedKey)?.model ?? null : null
  const gridCols = picks.length === 1 ? "grid-cols-1" : picks.length === 2 ? "grid-cols-1 md:grid-cols-2" : "grid-cols-1 md:grid-cols-3"

  return (
    <section className="mb-7" aria-label="Magnitude Picks">
      <div className="mb-2.5 flex items-center justify-between">
        <span className="inline-flex items-center gap-1.5 font-heading text-sm font-semibold text-slate-900 dark:text-slate-100">
          <StarIcon weight="fill" aria-hidden="true" className="size-3.5 text-blue-500" />
          Magnitude Picks
        </span>
      </div>

      <div className={cn("grid gap-3", gridCols)}>
        {picks.map(({ model }, index) => {
          const best = model.quants.find(quant => quant.key === model.recommended) ?? model.quants[0]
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
                    {best.fits && best.speed !== null ? formatEstSpeed(best.speed) : fitLabel(best)}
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
                    <span className="truncate text-slate-500 dark:text-slate-400">{best.phrase ?? fitLabel(best)}</span>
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
          notices={notices}
        />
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
  const hfState = huggingFace?.state ?? "SignedIn"
  const description = !gated
    ? "Couldn't check how this runs here."
    : hfState === "SignedOut"
      ? <>Gated on Hugging Face. Sign in and <RepositoryLink repository={repository}>accept its terms</RepositoryLink> to check this model.</>
      : hfState === "SigningIn"
        ? <>Gated on Hugging Face. Finish signing in, then <RepositoryLink repository={repository}>accept its terms</RepositoryLink> to check this model.</>
        : "Gated on Hugging Face. Accept its terms on Hugging Face to check this model."
  const actions = !gated
    ? <Button size="sm" variant="outline" disabled={retrying} onClick={retry}>
        {retrying ? <><CircleNotchIcon aria-hidden="true" className="motion-safe:animate-spin" />Checking…</> : "Try again"}
      </Button>
    : hfState === "SignedOut" && huggingFace
      ? <Button size="sm" variant="outline" disabled={retrying || huggingFace.starting} onClick={onStartSignIn}>
          {retrying
            ? <><CircleNotchIcon aria-hidden="true" className="motion-safe:animate-spin" />Checking…</>
            : huggingFace.starting
              ? <><CircleNotchIcon aria-hidden="true" className="motion-safe:animate-spin" />Signing in…</>
              : "Sign in"}
        </Button>
      : hfState === "SigningIn"
        ? <Button size="sm" variant="outline" disabled>
            <CircleNotchIcon aria-hidden="true" className="motion-safe:animate-spin" />Signing in…
          </Button>
        : <span className="flex shrink-0 items-center gap-1.5">
            <a href={huggingFaceRepositoryUrl(repository)} target="_blank" rel="noreferrer" className={buttonVariants({ variant: "outline", size: "sm" })}>
              Accept terms<ArrowUpRightIcon aria-hidden="true" />
            </a>
            <Button size="sm" variant="ghost" disabled={retrying} onClick={retry}>
              {retrying ? <><CircleNotchIcon aria-hidden="true" className="motion-safe:animate-spin" />Checking…</> : "Check again"}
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
          {items.length} {items.length === 1 ? "result doesn’t" : "results don’t"} run in Magnitude yet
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
  if (withPicks) {
    return <div className="mt-3 flex flex-col items-center gap-2 rounded-xl border border-dashed border-slate-200 px-6 py-8 text-center dark:border-slate-750">
      <HuggingFaceLogo className="size-6" />
      <p className="text-[13px] text-slate-500">Or search for anything else — Hugging Face results show here</p>
    </div>
  }
  return <div className={cn(cardClass, "flex flex-col items-center gap-3 px-6 py-12 text-center")}>
    <HuggingFaceLogo className="size-8" />
    <p className="text-[13px] text-slate-500">Results from Hugging Face show here</p>
  </div>
}

const POPULAR_TABS: readonly { readonly id: PopularHuggingFaceTab; readonly label: string }[] = [
  { id: "popular", label: "Popular" },
  { id: "uncensored", label: "Uncensored" },
  { id: "finetunes", label: "Finetunes" },
]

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
  notices,
  useOpened,
  huggingFace,
  onExpand,
  onPrefetch,
  popularTab = "popular",
  onPopularTabChange,
}: {
  query: string
  setQuery: (value: string) => void
  results: ExploreResults
  families: readonly RunnableFamily[]
  owned: ReadonlySet<string>
  download: (model: OfferedModel, quant: QuantView) => ReactNode
  drafters?: (model: OfferedModel, quant: QuantView) => ReactNode
  contexts?: (model: OfferedModel, quant: QuantView) => ReactNode
  notices?: (model: OfferedModel, quant: QuantView) => ReactNode
  useOpened: (model: OfferedModel, open: boolean, inspectCatalogRepo?: boolean) => OfferedModel
  huggingFace?: ExploreHuggingFaceAccess | undefined
  onExpand?: (key: string | null) => void
  onPrefetch?: (key: string) => void
  popularTab?: PopularHuggingFaceTab
  onPopularTabChange?: (tab: PopularHuggingFaceTab) => void
}) {
  const [chosen, setExpanded] = useState<string | null | undefined>(undefined)
  const [expandedPick, setExpandedPick] = useState<string | null>(null)
  const [showAllPickQuants, setShowAllPickQuants] = useState(false)
  const [quantChoices, setQuantChoices] = useState<Readonly<Record<string, string>>>({})
  const [signInSource, setSignInSource] = useState<string | null>(null)
  const [selection, setSelection] = useState<ExploreSelection>(DEFAULT_EXPLORE_SELECTION)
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
      notices={notices}
      useOpened={useOpened}
    />
  )
  const picks = results.picks ?? []
  const searchPickCards = picks.length > 0
    ? <div className="space-y-2">{picks.map(({ model, note }) => card(model, note, false, true))}</div>
    : null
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

  const renderPopularSection = (popular: PopularHuggingFaceState | undefined) => {
    if (!popular) {
      return <ExploreIdle withPicks={picks.length > 0} />
    }
    return (
      <section aria-label="Popular on Hugging Face">
        <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
          <span className="inline-flex items-center gap-2 font-heading text-sm font-semibold text-slate-900 dark:text-slate-100">
            <HuggingFaceLogo className="size-4" />
            Popular on Hugging Face
          </span>
          <div role="tablist" aria-label="Popular on Hugging Face category" className="flex items-center gap-1">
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
        </div>

        {popular._tag === "Loading" ? (
          <>
            <SearchStatus>Loading Hugging Face models…</SearchStatus>
            <OfferedModelsSkeleton count={4} />
          </>
        ) : popular._tag === "Failed" ? (
          <p className="text-[13px] text-slate-500">{popular.message}</p>
        ) : popular.rows.length > 0 ? (
          (() => {
            const visibleRows = selectExploreRows(popular.rows, selection)
            return <>
              <ExploreSelectionControls
                selection={selection}
                onChange={setSelection}
                shownCount={visibleRows.length}
                totalCount={popular.rows.length}
              />
              {visibleRows.length > 0 ? (
                renderRows(visibleRows)
              ) : (
                <div className={cn(cardClass, "flex flex-wrap items-center justify-between gap-3 px-4 py-3 text-[13px] text-slate-500")}>
                  <span>No loaded models match the current speed filter.</span>
                  <Button variant="outline" size="xs" onClick={() => setSelection(DEFAULT_EXPLORE_SELECTION)}>
                    Clear filters
                  </Button>
                </div>
              )}
              {popular.more?._tag === "Loading" ? (
                <div className="mt-2"><SearchStatus className="mt-4">Loading more models…</SearchStatus><OfferedModelsSkeleton count={2} /></div>
              ) : popular.more?._tag === "Checking" ? (
                <div className="mt-2"><SearchStatus className="mt-3">Checking more models…</SearchStatus></div>
              ) : popular.more?._tag === "Auto" || popular.more?._tag === "Manual" ? (
                <div className="mt-3 flex justify-center">
                  <Button variant="ghost" size="sm" onClick={popular.more.onMore}>More models</Button>
                </div>
              ) : null}
            </>
          })()
        ) : popular.checking ? (
          <>
            <SearchStatus>Checking Hugging Face models…</SearchStatus>
            <OfferedModelsSkeleton count={3} />
          </>
        ) : (
          <p className="text-[13px] text-slate-500">
            No runnable models found in this category right now. Try searching Hugging Face above.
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
            <OfferedModelsSkeleton count={3} />
          </div>
        ) : (
          <MagnitudePicksSection
            picks={picks}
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
            notices={notices}
          />
        )}
        {renderPopularSection(results.popular)}
      </>
    )}
    {results._tag === "Searching" && <>
      {searchPickCards && <div className="mb-4">{searchPickCards}</div>}
      <SearchStatus>Searching Hugging Face…</SearchStatus>
      <OfferedModelsSkeleton count={searchPickCards ? 2 : 3} />
    </>}
    {results._tag === "Failed" && <>
      {searchPickCards && <div className="mb-4">{searchPickCards}</div>}
      <p className="text-[13px] text-red-600 dark:text-red-400">{results.message}</p>
    </>}
    {results._tag === "Results" && <>
      {searchPickCards && <div className={results.rows.length > 0 ? "mb-2" : "mb-4"}>{searchPickCards}</div>}
      {results.rows.length > 0 ? (() => {
        const visibleRows = selectExploreRows(results.rows, selection)
        return <>
          <ExploreSelectionControls
            selection={selection}
            onChange={setSelection}
            shownCount={visibleRows.length}
            totalCount={results.rows.length}
          />
          {visibleRows.length > 0 ? (
            renderRows(visibleRows)
          ) : (
            <div className={cn(cardClass, "flex flex-wrap items-center justify-between gap-3 px-4 py-3 text-[13px] text-slate-500")}>
              <span>No loaded results match the current speed filter.</span>
              <Button variant="outline" size="xs" onClick={() => setSelection(DEFAULT_EXPLORE_SELECTION)}>
                Clear filters
              </Button>
            </div>
          )}
          {results.more?._tag === "Loading" ? <div className="mt-2"><SearchStatus className="mt-4">Loading more results…</SearchStatus><OfferedModelsSkeleton count={2} /></div>
            : results.more?._tag === "Checking" ? <div className="mt-2"><SearchStatus className="mt-4">Checking more models…</SearchStatus><OfferedModelsSkeleton count={2} /></div>
            : results.more?._tag === "Auto" ? <NextPage onReach={results.more.onMore} />
            : results.more?._tag === "Manual" ? <div className="mt-2 flex justify-center"><Button variant="ghost" size="sm" onClick={results.more.onMore}>More results</Button></div>
            : null}
        </>
      })() : results.more?._tag === "Loading" || results.more?._tag === "Checking" ? <>
        <SearchStatus>{searchPickCards ? "Checking Hugging Face models…" : "Checking models…"}</SearchStatus>
        <OfferedModelsSkeleton count={searchPickCards ? 2 : 3} />
      </> : results.more?._tag === "Manual" ? <div>
        <p className="max-w-lg text-[13px] text-slate-500">
          {searchPickCards
            ? `No other models in the most downloaded Hugging Face results for “${query.trim()}” run in Magnitude yet.`
            : `No models in the most downloaded Hugging Face results for “${query.trim()}” run in Magnitude yet. ${runnableSummary(families)}`}
        </p>
        <div className="mt-3"><Button variant="outline" size="sm" onClick={results.more.onMore}>Check more results</Button></div>
      </div> : <p className="max-w-lg text-[13px] text-slate-500">
        {searchPickCards
          ? `No other models on Hugging Face match “${query.trim()}”.`
          : `No models on Hugging Face that run in Magnitude match “${query.trim()}”. ${runnableSummary(families)}`}
      </p>}
      {results.unsupported && results.unsupported.length > 0 && (
        <UnsupportedResultsDisclosure items={results.unsupported} />
      )}
    </>}
  </>

  return <div>
    <div className="mb-7 flex flex-wrap items-center gap-2.5">
      <div className="relative min-w-60 flex-1">
        <MagnifyingGlassIcon aria-hidden="true" className="pointer-events-none absolute left-3.5 top-1/2 size-4 -translate-y-1/2 text-slate-400" />
        <Input
          value={query}
          onChange={event => selectQuery(event.target.value)}
          placeholder="Search Hugging Face for any model, quant, or finetune — or paste a link"
          className="h-11 bg-white pl-10 pr-9 text-sm dark:bg-slate-850"
        />
        {query && (
          <button
            type="button"
            aria-label="Clear search"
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

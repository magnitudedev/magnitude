import { useUiText, translateUi, sharedUiText, type UiTranslator } from "../../i18n/draft"
import { useEffect, useRef, useState } from "react"
import { ArrowsDownUpIcon, CheckIcon, FunnelSimpleIcon } from "@phosphor-icons/react"
import {
  EMPTY_PERFORMANCE_FILTER,
  isPerformanceFilterActive,
  SPEED_FILTER_THRESHOLDS,
  type ExploreModelSort,
  type LocalModelSort,
  type ModelPerformanceFilter,
} from "@magnitudedev/client-common"
import { Button } from "../ui/button"

export interface SortOption<T extends string> {
  readonly value: T
  readonly label: string
  readonly hint?: string
}

export const LOCAL_SORT_OPTIONS: readonly SortOption<LocalModelSort>[] = [
  { value: "default", label: "Default" },
  { value: "speed", label: "Fastest", hint: "Est. tok/s" },
  { value: "size", label: "Smallest", hint: "Disk size" },
  { value: "name", label: "Name (A–Z)" },
]

export const EXPLORE_SORT_OPTIONS: readonly SortOption<ExploreModelSort>[] = [
  { value: "default", label: "Popular", hint: "Most downloaded" },
  { value: "speed", label: "Fastest", hint: "Est. tok/s" },
  { value: "size", label: "Smallest", hint: "File size" },
]

/** Short inline label describing an active non-default sort, or null for default order. */
export const formatSortSummary = (sort: LocalModelSort, trUi: UiTranslator = (source, params) => translateUi("en", source, params)): string | null => {
  switch (sort) {
    case "default": return null
    case "speed": return trUi("Fastest first")
    case "size": return trUi("Smallest first")
    case "name": return trUi("Name (A–Z)")
  }
}

/** Human-readable summary of active performance filters for inline captions and empty states. */
export const describePerformanceFilter = (filter: ModelPerformanceFilter, trUi: UiTranslator = (source, params) => translateUi("en", source, params)): string => {
  const parts: string[] = []
  if (filter.fitsOnly) parts.push(trUi("Fits on this machine"))
  if (filter.minSpeed !== null) parts.push(`≥ ${filter.minSpeed} tok/s`)
  return parts.join(" · ")
}

function useMenuDismiss(open: boolean, close: () => void) {
  const ref = useRef<HTMLSpanElement>(null)
  useEffect(() => {
    if (!open) return
    const onMouseDown = (event: MouseEvent) => {
      if (!ref.current?.contains(event.target as Node)) close()
    }
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") close()
    }
    document.addEventListener("mousedown", onMouseDown)
    document.addEventListener("keydown", onKeyDown)
    return () => {
      document.removeEventListener("mousedown", onMouseDown)
      document.removeEventListener("keydown", onKeyDown)
    }
  }, [open, close])
  return ref
}

/** Subtle corner indicator dot for minimal icon-sm toolbar buttons when a sort or filter is active. */
export function ActiveControlDot() {
  return <span aria-hidden="true" className="pointer-events-none absolute right-1 top-1 size-1.5 rounded-full bg-blue-600 dark:bg-blue-400" />
}

/** Minimal borderless icon-button sort popover matching Your models' search and filter controls. */
export function ModelSortMenu<T extends string>({
  value,
  onChange,
  options,
  label = "Sort models",
  disabled = false,
  testId,
}: {
  readonly value: T
  readonly onChange: (next: T) => void
  readonly options: readonly SortOption<T>[]
  readonly label?: string
  readonly disabled?: boolean
  readonly testId?: string
}) {
  const trUi = useUiText()
  const [open, setOpen] = useState(false)
  const ref = useMenuDismiss(open, () => setOpen(false))
  useEffect(() => {
    if (disabled && open) setOpen(false)
  }, [disabled, open])

  const selected = options.find(option => option.value === value) ?? options[0]!
  const isCustom = value !== options[0]?.value

  return (
    <span ref={ref} className="relative inline-flex">
      <Button
        size="icon-sm"
        variant={isCustom ? "secondary" : "ghost"}
        disabled={disabled}
        data-testid={testId}
        aria-label={`${label}: ${sharedUiText(trUi)(selected.label)}`}
        aria-haspopup="menu"
        aria-expanded={!disabled && open}
        title={`${label}: ${sharedUiText(trUi)(selected.label)}`}
        onClick={() => setOpen(current => !current)}
        className="relative"
      >
        <ArrowsDownUpIcon />
        {isCustom && <ActiveControlDot />}
      </Button>
      {!disabled && open && (
        <div
          role="menu"
          aria-label={label}
          className="absolute right-0 top-8 z-30 w-48 rounded-lg border border-slate-200 bg-white p-1.5 text-[13px] text-slate-800 shadow-lg dark:border-slate-750 dark:bg-slate-850 dark:text-slate-200"
        >
          <p className="px-2 pb-1 pt-1 text-[11px] font-medium text-slate-500">{trUi("Sort by")}</p>
          {options.map(option => {
            const active = option.value === value
            return (
              <button
                key={option.value}
                type="button"
                role="menuitemradio"
                aria-checked={active}
                onClick={() => {
                  onChange(option.value)
                  setOpen(false)
                }}
                className="flex w-full cursor-pointer items-center justify-between gap-2 rounded px-2 py-1.5 text-left hover:bg-slate-100 dark:hover:bg-slate-800"
              >
                <span className="min-w-0">
                  <span className="block truncate">{sharedUiText(trUi)(option.label)}</span>
                  {option.hint && <span className="block text-[11px] text-slate-500">{sharedUiText(trUi)(option.hint)}</span>}
                </span>
                {active && <CheckIcon aria-hidden="true" className="size-3.5 shrink-0 text-blue-600 dark:text-blue-400" />}
              </button>
            )
          })}
        </div>
      )}
    </span>
  )
}

/** Minimal borderless icon-button filter popover for Explore / Hugging Face performance filters. */
export function ExploreFilterMenu({
  filter,
  onChange,
  disabled = false,
  testId = "explore-filter",
}: {
  readonly filter: ModelPerformanceFilter
  readonly onChange: (next: ModelPerformanceFilter) => void
  readonly disabled?: boolean
  readonly testId?: string
}) {
  const trUi = useUiText()
  const [open, setOpen] = useState(false)
  const ref = useMenuDismiss(open, () => setOpen(false))
  useEffect(() => {
    if (disabled && open) setOpen(false)
  }, [disabled, open])

  const activeCount = (filter.fitsOnly ? 1 : 0) + (filter.minSpeed !== null ? 1 : 0)
  const active = isPerformanceFilterActive(filter)

  return (
    <span ref={ref} className="relative inline-flex">
      <Button
        size="icon-sm"
        variant={active ? "secondary" : "ghost"}
        disabled={disabled}
        data-testid={testId}
        aria-label={activeCount > 0 ? trUi("Filter ({count} on)", { count: activeCount }) : trUi("Filter")}
        aria-haspopup="menu"
        aria-expanded={!disabled && open}
        title={active ? trUi("Filter: {summary}", { summary: describePerformanceFilter(filter, trUi) }) : trUi("Filter")}
        onClick={() => setOpen(current => !current)}
        className="relative"
      >
        <FunnelSimpleIcon />
        {active && <ActiveControlDot />}
      </Button>
      {!disabled && open && (
        <div
          role="menu"
          aria-label={trUi("Filter results")}
          className="absolute right-0 top-8 z-30 w-56 rounded-lg border border-slate-200 bg-white p-1.5 text-[13px] text-slate-800 shadow-lg dark:border-slate-750 dark:bg-slate-850 dark:text-slate-200"
        >
          <p className="px-2 pb-1 pt-1 text-[11px] font-medium text-slate-500">{trUi("Minimum speed")}</p>
          <button
            type="button"
            role="menuitemradio"
            aria-checked={filter.minSpeed === null}
            data-testid="explore-min-speed-any"
            onClick={() => onChange({ ...filter, minSpeed: null })}
            className="flex w-full cursor-pointer items-center justify-between gap-2 rounded px-2 py-1.5 text-left hover:bg-slate-100 dark:hover:bg-slate-800"
          >
            <span>{trUi("Any speed")}</span>
            {filter.minSpeed === null && <CheckIcon aria-hidden="true" className="size-3.5 shrink-0 text-blue-600 dark:text-blue-400" />}
          </button>
          {SPEED_FILTER_THRESHOLDS.map(threshold => {
            const selected = filter.minSpeed === threshold
            return (
              <button
                key={threshold}
                type="button"
                role="menuitemradio"
                aria-checked={selected}
                data-testid={`explore-min-speed-${threshold}`}
                onClick={() => onChange({ ...filter, minSpeed: selected ? null : threshold })}
                className="flex w-full cursor-pointer items-center justify-between gap-2 rounded px-2 py-1.5 text-left tabular-nums hover:bg-slate-100 dark:hover:bg-slate-800"
              >
                <span>≥ {threshold} tok/s</span>
                {selected && <CheckIcon aria-hidden="true" className="size-3.5 shrink-0 text-blue-600 dark:text-blue-400" />}
              </button>
            )
          })}
          <div className="my-1 border-t border-slate-200 dark:border-slate-750" />
          <label className="flex cursor-pointer items-center gap-2 rounded px-2 py-1.5 hover:bg-slate-100 dark:hover:bg-slate-800">
            <input
              type="checkbox"
              data-testid="explore-fits-only"
              checked={filter.fitsOnly}
              onChange={event => onChange({ ...filter, fitsOnly: event.target.checked })}
              className="accent-blue-600"
            />
            <span>{trUi("Fits on this machine")}</span>
          </label>
          {active && (
            <>
              <div className="my-1 border-t border-slate-200 dark:border-slate-750" />
              <button
                type="button"
                onClick={() => {
                  onChange(EMPTY_PERFORMANCE_FILTER)
                  setOpen(false)
                }}
                className="w-full cursor-pointer rounded px-2 py-1.5 text-left text-xs font-medium text-blue-600 hover:bg-slate-100 dark:text-blue-400 dark:hover:bg-slate-800"
              >
                {trUi("Reset filters")}
              </button>
            </>
          )}
        </div>
      )}
    </span>
  )
}

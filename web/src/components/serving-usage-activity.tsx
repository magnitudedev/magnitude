import { useUiText, useLocale, type Locale } from "../i18n/draft"
import { FireIcon } from "@phosphor-icons/react"
import { useEffect, useRef, useState, type FocusEvent, type KeyboardEvent, type MouseEvent } from "react"
import type { ServingUsageSnapshot } from "@magnitudedev/sdk"
import { useNarrowViewport } from "../lib/viewport"
import { Tooltip, TooltipContent, TooltipProvider } from "./ui/tooltip"

type Activity = Extract<ServingUsageSnapshot, { _tag: "Available" }>["dailyActivity"]
const colors = [
  "bg-slate-100 dark:bg-slate-800",
  "bg-blue-100 dark:bg-blue-900",
  "bg-blue-300 dark:bg-blue-700",
  "bg-blue-500 dark:bg-blue-500",
  "bg-blue-700 dark:bg-blue-300",
] as const
const weekdays = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"] as const
const localizedFormats = (locale: Locale) => {
  const tag = locale === "ko" ? "ko-KR" : "en-US"
  return {
    fullDate: new Intl.DateTimeFormat(tag, { timeZone: "UTC", month: "long", day: "numeric", year: "numeric" }),
    month: new Intl.DateTimeFormat(tag, { timeZone: "UTC", month: "short" }),
    number: new Intl.NumberFormat(tag),
  }
}
const formats = { en: localizedFormats("en"), ko: localizedFormats("ko") }

export function activitySummary(days: Activity) {
  const totalTokens = days.reduce((total, day) => total + day.totalTokens, 0)
  // An unfinished today does not break yesterday's streak.
  let currentStreak = 0
  for (let index = days.length - (days.at(-1)?.totalTokens ? 1 : 2); index >= 0 && days[index]!.totalTokens > 0; index--) currentStreak++
  return { totalTokens, currentStreak }
}
export function activityLevel(tokens: number, maximum: number): 0 | 1 | 2 | 3 | 4 {
  return tokens === 0 ? 0 : Math.min(4, Math.max(1, Math.ceil(tokens / maximum * 4))) as 1 | 2 | 3 | 4
}
export function shouldStartScrolledToLatest(scrollWidth: number, clientWidth: number, narrowViewport: boolean): boolean {
  return narrowViewport && scrollWidth > clientWidth
}

export function UsageActivity({ days }: { days: Activity | null }) {
  const trUi = useUiText()
  const locale = useLocale()
  const format = formats[locale]
  const numberFormatter = format.number
  const monthLabel = (date: string) => format.month.format(new Date(date + "T12:00:00Z"))
  const dayLabel = (day: Activity[number]) => trUi(day.totalTokens === 1 ? "{count} token on {date}" : "{count} tokens on {date}", { count: format.number.format(day.totalTokens), date: format.fullDate.format(new Date(day.date + "T12:00:00Z")) })
  const weekdayLabels = locale === "ko" ? ["일", "월", "화", "수", "목", "금", "토"] : weekdays
  const scrollContainer = useRef<HTMLDivElement>(null)
  const grid = useRef<HTMLDivElement>(null)
  const narrow = useNarrowViewport()
  const [focusedDate, setFocusedDate] = useState<string | null>(null)
  const [tooltip, setTooltip] = useState<{ readonly open: boolean; readonly anchor: HTMLButtonElement; readonly index: number } | null>(null)
  const summary = days ? activitySummary(days) : null
  const maximum = Math.max(1, ...(days?.map(day => day.totalTokens) ?? []))
  const weeks = Array.from({ length: 53 }, (_, index) => days?.slice(index * 7, index * 7 + 7) ?? [])
  const focusDate = days?.some(day => day.date === focusedDate) ? focusedDate : days?.at(-1)?.date
  const activeDay = tooltip && days ? days[tooltip.index] : undefined
  const tooltipOpen = Boolean(tooltip?.open && activeDay)

  // On narrow viewports (< md), start scrolled to the latest week on the right without CSS direction flipping.
  useEffect(() => {
    const element = scrollContainer.current
    if (element && shouldStartScrolledToLatest(element.scrollWidth, element.clientWidth, narrow)) {
      element.scrollLeft = element.scrollWidth
    }
  }, [narrow])

  const showCellTooltip = (button: HTMLButtonElement) => {
    const raw = button.dataset.dayIndex
    if (raw === undefined) return
    const index = Number(raw)
    if (!Number.isInteger(index)) return
    setTooltip(current => (current?.open && current.anchor === button && current.index === index ? current : { open: true, anchor: button, index }))
  }
  const hideTooltip = () => setTooltip(current => (current?.open ? { ...current, open: false } : current))

  const handleMouseOver = (event: MouseEvent<HTMLDivElement>) => {
    const target = event.target as Element | null
    const button = target?.closest<HTMLButtonElement>("button[data-day-index]")
    if (button) showCellTooltip(button)
    else if (target?.closest("[data-activity-label]")) hideTooltip()
  }
  const handleFocus = (event: FocusEvent<HTMLDivElement>) => {
    const button = (event.target as Element | null)?.closest<HTMLButtonElement>("button[data-day-index]")
    if (!button || !days) return
    const index = Number(button.dataset.dayIndex)
    const day = days[index]
    if (!day) return
    setFocusedDate(day.date)
    showCellTooltip(button)
  }
  const handleBlur = (event: FocusEvent<HTMLDivElement>) => {
    if (!event.currentTarget.contains(event.relatedTarget as Node | null)) hideTooltip()
  }

  const navigate = (event: KeyboardEvent<HTMLButtonElement>, index: number) => {
    if (!days) return
    if (event.key === "Escape") {
      hideTooltip()
      return
    }
    const row = index % 7
    const lastInRow = row + Math.floor((days.length - 1 - row) / 7) * 7
    const target = { ArrowLeft: index - 7, ArrowRight: index + 7, ArrowUp: index - 1, ArrowDown: index + 1,
      Home: row, End: lastInRow, PageUp: index - row, PageDown: Math.min(index - row + 6, days.length - 1) }[event.key]
    if (target === undefined) return
    event.preventDefault()
    const next = Math.max(0, Math.min(days.length - 1, target))
    setFocusedDate(days[next]!.date)
    const nextButton = grid.current?.querySelector<HTMLButtonElement>(`[data-day-index="${next}"]`)
    if (nextButton) {
      nextButton.focus()
      showCellTooltip(nextButton)
    }
  }

  const cell = "block aspect-square w-full rounded-[3px]"
  return <section aria-label={trUi("Token activity")} aria-busy={!days} data-skeleton-pulse={!days ? "" : undefined} className={!days ? "motion-safe:animate-pulse" : undefined}>
    <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
      <h2 className="text-sm font-medium">{trUi("Token activity")}</h2>
      <div className="flex flex-wrap items-center gap-x-5 gap-y-2 text-sm">
        {summary ? <span aria-label={trUi(summary.currentStreak === 1 ? "Current streak: {count} day" : "Current streak: {count} days", { count: summary.currentStreak })} className="flex items-center gap-1.5 text-slate-500"><FireIcon aria-hidden="true" weight="fill" className="size-4 text-orange-500" /><span className="font-medium tabular-nums text-slate-900 dark:text-slate-100">{summary.currentStreak}</span> {summary.currentStreak === 1 ? trUi("day") : trUi("days")}{" "}{trUi("streak")}</span> : <span aria-hidden="true" data-slot="skeleton" className="block h-5 w-28 rounded-md bg-slate-200 dark:bg-slate-750" />}
        {summary ? <p className="text-slate-500"><strong className="font-medium tabular-nums text-slate-900 dark:text-slate-100">{numberFormatter.format(summary.totalTokens)}</strong>{" "}{trUi("tokens · Past year")}</p> : <span aria-hidden="true" data-slot="skeleton" className="block h-5 w-40 rounded-md bg-slate-200 dark:bg-slate-750" />}
      </div>
    </div>
    <div ref={scrollContainer} className="overflow-x-auto pb-2">
      <div
        ref={grid}
        role="grid"
        aria-label={trUi("Daily token activity, Sunday through Saturday; use arrow keys to navigate")}
        onMouseOver={days ? handleMouseOver : undefined}
        onMouseLeave={days ? hideTooltip : undefined}
        onFocus={days ? handleFocus : undefined}
        onBlur={days ? handleBlur : undefined}
        className="grid w-full min-w-[640px] grid-cols-[2rem_repeat(53,minmax(0,1fr))] gap-[3px]"
      >
        <div role="row" className="contents">
          <span aria-hidden="true" data-activity-label="" />
          {weeks.map((week, column) => {
            const month = week.find(day => day.date.endsWith("-01"))
            return <div key={column} role="columnheader" data-activity-label="" className="relative h-6 whitespace-nowrap text-left text-xs font-normal text-slate-500">
              {month && <span className={column >= 51 ? "absolute right-0" : "absolute left-0"}>{monthLabel(month.date)}</span>}
            </div>
          })}
        </div>
        {weekdays.map((weekday, row) => <div key={weekday} role="row" className="contents">
          <div role="rowheader" data-activity-label="" className="flex items-center text-left text-[10px] font-normal leading-none text-slate-500"><span className={row % 2 === 0 ? "sr-only" : ""}>{weekdayLabels[row]}</span></div>
          {weeks.map((week, column) => {
            const day = week[row]
            if (!days) return <span key={column} aria-hidden="true" data-slot="skeleton" className={`${cell} bg-slate-200 dark:bg-slate-750`} />
            if (!day) return <span key={column} aria-hidden="true" className={`${cell} invisible`} />
            const index = column * 7 + row
            const level = activityLevel(day.totalTokens, maximum)
            const label = dayLabel(day)
            return <div key={column} role="gridcell">
              <button
                type="button"
                aria-label={label}
                data-day-index={index}
                data-activity-level={level}
                tabIndex={day.date === focusDate ? 0 : -1}
                onKeyDown={event => navigate(event, index)}
                className={`${cell} ${colors[level]} outline-offset-2 focus-visible:outline-2 focus-visible:outline-blue-500`}
              />
            </div>
          })}
        </div>)}
      </div>
      {days && <TooltipProvider>
        <Tooltip open={tooltipOpen} onOpenChange={open => { if (!open) hideTooltip() }} disableHoverablePopup>
          <TooltipContent anchor={tooltip?.anchor ?? null}>
            {activeDay ? dayLabel(activeDay) : null}
          </TooltipContent>
        </Tooltip>
      </TooltipProvider>}
    </div>
    <div className="mt-2 flex justify-end text-xs text-slate-500">
      <div className="flex shrink-0 items-center gap-1.5" aria-label={trUi("Activity scale: no tokens, then four increasing levels relative to the busiest day")}><span className="mr-1">{trUi("Less")}</span>{colors.map(color => <span key={color} aria-hidden="true" className={`size-3 rounded-[3px] ${color}`} />)}<span className="ml-1">{trUi("More")}</span></div>
    </div>
  </section>
}

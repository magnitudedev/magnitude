import { renderToStaticMarkup } from "react-dom/server"
import { expect, it, vi } from "vitest"
import { Schema } from "effect"
import { ServingUsageSnapshot } from "@magnitudedev/sdk"
import * as TooltipModule from "./ui/tooltip"
import { activityLevel, activitySummary, shouldStartScrolledToLatest, UsageActivity } from "./serving-usage-activity"

const days = (tokens: number[], start = Date.UTC(2024, 1, 25)) =>
  Schema.decodeUnknownSync(ServingUsageSnapshot.members[1].fields.dailyActivity)(
    tokens.map((totalTokens, index) => ({
      date: new Date(start + index * 86_400_000).toISOString().slice(0, 10),
      totalTokens,
    })),
  )

it("keeps yesterday's streak alive today and breaks it after a missed day", () => {
  expect(activitySummary(days([2, 3, 4, 0, 5, 6, 0]))).toEqual({ totalTokens: 20, currentStreak: 2 })
  expect(activitySummary(days([2, 3, 0, 0])).currentStreak).toBe(0)
  expect(activitySummary(days([2, 3, 4])).currentStreak).toBe(3)
  expect(activitySummary(days([0, 0, 0]))).toEqual({ totalTokens: 0, currentStreak: 0 })
})
it("uses a zero level and four bounded nonzero blue levels", () => {
  expect([0, 1, 25, 26, 50, 51, 75, 76, 100].map(value => activityLevel(value, 100))).toEqual([0, 1, 1, 2, 2, 3, 3, 4, 4])
})
it("exposes exact dates and tokens, one tab stop, and no future days", () => {
  const html = renderToStaticMarkup(<UsageActivity days={days([1, 2, 3, 4, 5, 6])} />)
  expect(html).toContain('5 tokens on February 29, 2024')
  expect(html.match(/tabindex="0"/g)).toHaveLength(1)
  expect(html.match(/data-day-index=/g)).toHaveLength(6)
  expect(html).toContain('bg-blue-700')
})
it("keeps unobserved totals and streaks unknown inside a single pulsing skeleton container", () => {
  const html = renderToStaticMarkup(<UsageActivity days={null} />)
  expect(html).toContain('aria-busy="true"')
  expect(html).not.toContain('0 tokens')
  expect(html).not.toContain('<button')
  expect(html).toContain('data-skeleton-pulse=""')
  expect(html.match(/animate-pulse/g)).toHaveLength(1)
  expect(html.match(/data-slot="skeleton"/g)).toHaveLength(373)
  expect(html).not.toContain('[direction:rtl]')
  expect(html).not.toContain('<table')
})
it("mounts one shared tooltip root instead of one per day across a full year", () => {
  const tooltipSpy = vi.spyOn(TooltipModule, "Tooltip")
  const contentSpy = vi.spyOn(TooltipModule, "TooltipContent")
  const triggerSpy = vi.spyOn(TooltipModule, "TooltipTrigger")
  try {
    const year = days(Array.from({ length: 368 }, (_, index) => index * 10))
    const html = renderToStaticMarkup(<UsageActivity days={year} />)
    expect(html.match(/data-day-index=/g)).toHaveLength(368)
    expect(html).toContain('role="grid"')
    expect(html).not.toContain('[direction:rtl]')
    expect(html).not.toContain('<table')
    expect(tooltipSpy).toHaveBeenCalledTimes(1)
    expect(contentSpy).toHaveBeenCalledTimes(1)
    expect(triggerSpy).toHaveBeenCalledTimes(0)
  } finally {
    tooltipSpy.mockRestore()
    contentSpy.mockRestore()
    triggerSpy.mockRestore()
  }
})
it("anchors rightmost month labels flush right and auto-scrolls only on narrow overflowing viewports", () => {
  // 368 days starting 2025-11-30 (Sun) puts 2026-12-01 in the final week column (column 52).
  const yearEndingInNewMonth = days(Array.from({ length: 368 }, () => 10), Date.UTC(2025, 10, 30))
  const html = renderToStaticMarkup(<UsageActivity days={yearEndingInNewMonth} />)
  expect(html).toContain('<span class="absolute right-0">Dec</span>')

  // Desktop widths (>= md) must never auto-scroll horizontally, even if overflowing.
  expect(shouldStartScrolledToLatest(670, 670, false)).toBe(false)
  expect(shouldStartScrolledToLatest(683, 670, false)).toBe(false)
  // Narrow viewports (< md) start scrolled to the latest week only when overflowing.
  expect(shouldStartScrolledToLatest(640, 380, true)).toBe(true)
  expect(shouldStartScrolledToLatest(380, 380, true)).toBe(false)
})

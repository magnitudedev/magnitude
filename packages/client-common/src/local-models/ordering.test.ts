import { Option } from "effect"
import { describe, expect, it } from "vitest"
import { makeSetupModel } from "../application/fixtures/model"
import {
  assessmentMetrics,
  EMPTY_PERFORMANCE_FILTER,
  filterAndSortModels,
  isExploreModelSort,
  isLocalModelSort,
  isPerformanceFilterActive,
  matchesPerformanceFilter,
  sortModelsBy,
  SPEED_FILTER_THRESHOLDS,
  type ModelMetrics,
} from "./ordering"

interface Entry {
  readonly id: string
  readonly metrics: ModelMetrics | null
}

const makeEntry = (id: string, metrics: Partial<ModelMetrics> | null): Entry => ({
  id,
  metrics: metrics === null
    ? null
    : {
        name: id,
        sizeBytes: 8e9,
        fits: true,
        measuring: false,
        speed: 30,
        ...metrics,
      },
})

describe("model sorting and performance filtering", () => {
  it("preserves exact input order for default sort", () => {
    const items = [
      makeEntry("slow", { speed: 12 }),
      makeEntry("fast", { speed: 80 }),
      makeEntry("unchecked", null),
    ]
    expect(sortModelsBy(items, "default", item => item.metrics).map(item => item.id)).toEqual([
      "slow",
      "fast",
      "unchecked",
    ])
  })

  it("sorts fastest first, breaks ties by input order, and sinks pending, speedless, non-fitting, and unchecked models to the bottom", () => {
    const items = [
      makeEntry("unchecked", null),
      makeEntry("does-not-fit", { fits: false, speed: null }),
      makeEntry("fits-no-speed", { fits: true, speed: null }),
      makeEntry("measuring", { fits: true, measuring: true, speed: null }),
      makeEntry("tie-a", { speed: 47 }),
      makeEntry("slow", { speed: 19 }),
      makeEntry("fastest", { speed: 92 }),
      makeEntry("tie-b", { speed: 47 }),
    ]
    expect(sortModelsBy(items, "speed", item => item.metrics).map(item => item.id)).toEqual([
      "fastest",
      "tie-a",
      "tie-b",
      "slow",
      "measuring",
      "fits-no-speed",
      "does-not-fit",
      "unchecked",
    ])
  })

  it("sorts smallest first with ties preserved and missing sizes at the bottom", () => {
    const items = [
      makeEntry("unknown-size", { sizeBytes: null }),
      makeEntry("large", { sizeBytes: 24e9 }),
      makeEntry("tie-a", { sizeBytes: 8e9 }),
      makeEntry("unchecked", null),
      makeEntry("small", { sizeBytes: 1.9e9 }),
      makeEntry("tie-b", { sizeBytes: 8e9 }),
    ]
    expect(sortModelsBy(items, "size", item => item.metrics).map(item => item.id)).toEqual([
      "small",
      "tie-a",
      "tie-b",
      "large",
      "unknown-size",
      "unchecked",
    ])
  })

  it("sorts by name case-insensitively with natural numeric ordering", () => {
    const items = [
      makeEntry("qwen-14b", { name: "Qwen4 14B" }),
      makeEntry("unchecked", null),
      makeEntry("qwen-4b", { name: "Qwen4 4B" }),
      makeEntry("gemma", { name: "gemma 4 12B" }),
      makeEntry("lfm", { name: "LFM3 1.7B" }),
    ]
    expect(sortModelsBy(items, "name", item => item.metrics).map(item => item.id)).toEqual([
      "gemma",
      "lfm",
      "qwen-4b",
      "qwen-14b",
      "unchecked",
    ])
  })

  it("filters by fitsOnly and excludes non-fitting and unchecked items", () => {
    const items = [
      makeEntry("fits", { fits: true, speed: 18 }),
      makeEntry("measuring", { fits: true, measuring: true, speed: null }),
      makeEntry("too-big", { fits: false, speed: null }),
      makeEntry("unchecked", null),
    ]
    const result = filterAndSortModels(items, { fitsOnly: true, minSpeed: null }, "default", item => item.metrics)
    expect(result.map(item => item.id)).toEqual(["fits", "measuring"])
  })

  it("filters by minSpeed inclusively and excludes pending, non-fitting, speedless, and unchecked items", () => {
    expect(SPEED_FILTER_THRESHOLDS).toEqual([10, 30, 60])
    const items = [
      makeEntry("below", { fits: true, speed: 29.9 }),
      makeEntry("exact", { fits: true, speed: 30 }),
      makeEntry("above", { fits: true, speed: 47 }),
      makeEntry("measuring", { fits: true, measuring: true, speed: 99 }),
      makeEntry("no-speed", { fits: true, speed: null }),
      makeEntry("no-fit", { fits: false, speed: 100 }),
      makeEntry("unchecked", null),
    ]
    const result = filterAndSortModels(items, { fitsOnly: false, minSpeed: 30 }, "speed", item => item.metrics)
    expect(result.map(item => item.id)).toEqual(["above", "exact"])
  })

  it("passes every item when no performance filter is active", () => {
    expect(isPerformanceFilterActive(EMPTY_PERFORMANCE_FILTER)).toBe(false)
    expect(matchesPerformanceFilter(null, EMPTY_PERFORMANCE_FILTER)).toBe(true)
    expect(matchesPerformanceFilter(makeEntry("x", { fits: false, speed: null }).metrics, EMPTY_PERFORMANCE_FILTER)).toBe(true)
  })

  it("extracts metrics accurately from SDK LocalModelAssessment values", () => {
    const setup = makeSetupModel(true)
    const fitsAssessment = setup.servingState._tag === "Assessed" ? setup.servingState.assessment : null
    expect(fitsAssessment?._tag).toBe("Fits")
    const settled = assessmentMetrics(fitsAssessment, false, setup.storageBytes, setup.presentation.displayName)
    expect(settled.fits).toBe(true)
    expect(settled.measuring).toBe(false)
    expect(settled.speed).toBeGreaterThan(0)

    const pendingAssessment = fitsAssessment && fitsAssessment._tag === "Fits"
      ? {
          ...fitsAssessment,
          residency: {
            _tag: "Resident" as const,
            performance: { _tag: "Pending" as const, measurement: { _tag: "Measuring" as const, progress: Option.none() } },
          },
        }
      : null
    const pending = assessmentMetrics(pendingAssessment, false, setup.storageBytes, setup.presentation.displayName)
    expect(pending.fits).toBe(true)
    expect(pending.measuring).toBe(true)
    expect(pending.speed).toBeNull()

    const unassessed = assessmentMetrics(null, true, 12e9, "Pending Model")
    expect(unassessed).toEqual({
      name: "Pending Model",
      sizeBytes: 12e9,
      fits: false,
      measuring: true,
      speed: null,
    })
  })

  it("validates local and explore sort keys", () => {
    expect(isLocalModelSort("speed")).toBe(true)
    expect(isLocalModelSort("name")).toBe(true)
    expect(isLocalModelSort("unknown")).toBe(false)
    expect(isExploreModelSort("speed")).toBe(true)
    expect(isExploreModelSort("name")).toBe(false)
  })
})

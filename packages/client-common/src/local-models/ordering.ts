import { Option } from "effect"
import { comparisonTokensPerSecond, type LocalModelAssessment } from "@magnitudedev/sdk"

/** Hardware-assessed metrics used to filter and order local or Hugging Face models. */
export interface ModelMetrics {
  readonly name: string
  readonly sizeBytes: number | null
  readonly fits: boolean
  readonly measuring: boolean
  readonly speed: number | null
}

export const LOCAL_MODEL_SORTS = ["default", "speed", "size", "name"] as const
export type LocalModelSort = (typeof LOCAL_MODEL_SORTS)[number]

export const EXPLORE_MODEL_SORTS = ["default", "speed", "size"] as const
export type ExploreModelSort = (typeof EXPLORE_MODEL_SORTS)[number]

/** Minimum estimated decode speed thresholds (tok/s) offered as quick performance filters. */
export const SPEED_FILTER_THRESHOLDS = [10, 30, 60] as const
export type SpeedFilterThreshold = (typeof SPEED_FILTER_THRESHOLDS)[number]

export interface ModelPerformanceFilter {
  readonly fitsOnly: boolean
  readonly minSpeed: number | null
}

export const EMPTY_PERFORMANCE_FILTER: ModelPerformanceFilter = {
  fitsOnly: false,
  minSpeed: null,
}

export const isLocalModelSort = (value: string): value is LocalModelSort =>
  (LOCAL_MODEL_SORTS as readonly string[]).includes(value)

export const isExploreModelSort = (value: string): value is ExploreModelSort =>
  (EXPLORE_MODEL_SORTS as readonly string[]).includes(value)

export const isPerformanceFilterActive = (filter: ModelPerformanceFilter): boolean =>
  filter.fitsOnly || filter.minSpeed !== null

/** Extracts comparable performance and fit metrics from a hardware assessment. */
export const assessmentMetrics = (
  assessment: LocalModelAssessment | null | undefined,
  measuring: boolean,
  sizeBytes: number | null,
  name: string,
): ModelMetrics => {
  if (assessment?._tag !== "Fits") {
    return {
      name,
      sizeBytes,
      fits: false,
      measuring,
      speed: null,
    }
  }
  const pending = measuring || assessment.residency.performance._tag === "Pending"
  return {
    name,
    sizeBytes,
    fits: true,
    measuring: pending,
    speed: pending
      ? null
      : Option.getOrNull(comparisonTokensPerSecond(assessment.residency.performance, assessment.served.contextLength)),
  }
}

/**
 * Whether a model satisfies the active performance filter.
 * When no performance filter is active, every item passes (including unchecked or pending items).
 * When `fitsOnly` or `minSpeed` is active, items without settled matching metrics are excluded.
 */
export const matchesPerformanceFilter = (
  metrics: ModelMetrics | null,
  filter: ModelPerformanceFilter,
): boolean => {
  if (!isPerformanceFilterActive(filter)) return true
  if (metrics === null) return false
  if (filter.fitsOnly && !metrics.fits) return false
  if (filter.minSpeed !== null) {
    if (!metrics.fits || metrics.measuring || metrics.speed === null) return false
    if (metrics.speed < filter.minSpeed) return false
  }
  return true
}

/**
 * Priority tier for speed-sorted models so settled estimates lead and pending, non-fitting, or unchecked models
 * settle cleanly at the bottom without breaking sort stability.
 */
const speedTier = (metrics: ModelMetrics | null): number => {
  if (metrics === null) return 4
  if (metrics.fits && !metrics.measuring && metrics.speed !== null) return 0
  if (metrics.measuring) return 1
  if (metrics.fits) return 2
  return 3
}

/**
 * Sorts models by the selected metric while preserving relative input order on ties and placing unassessed,
 * pending, or non-fitting models cleanly at the bottom.
 */
export const sortModelsBy = <T>(
  items: readonly T[],
  sort: LocalModelSort,
  metricsOf: (item: T) => ModelMetrics | null,
): readonly T[] => {
  if (sort === "default") return [...items]
  return items
    .map((item, index) => ({ item, index, metrics: metricsOf(item) }))
    .sort((left, right) => {
      switch (sort) {
        case "speed": {
          const tierDiff = speedTier(left.metrics) - speedTier(right.metrics)
          if (tierDiff !== 0) return tierDiff
          if (tierDiff === 0 && speedTier(left.metrics) === 0) {
            const speedDiff = right.metrics!.speed! - left.metrics!.speed!
            if (speedDiff !== 0) return speedDiff
          }
          return left.index - right.index
        }
        case "size": {
          const leftSize = left.metrics?.sizeBytes ?? null
          const rightSize = right.metrics?.sizeBytes ?? null
          if (leftSize === null && rightSize === null) return left.index - right.index
          if (leftSize === null) return 1
          if (rightSize === null) return -1
          const sizeDiff = leftSize - rightSize
          return sizeDiff !== 0 ? sizeDiff : left.index - right.index
        }
        case "name": {
          if (left.metrics === null && right.metrics === null) return left.index - right.index
          if (left.metrics === null) return 1
          if (right.metrics === null) return -1
          const nameDiff = left.metrics.name.localeCompare(right.metrics.name, undefined, {
            sensitivity: "base",
            numeric: true,
          })
          return nameDiff !== 0 ? nameDiff : left.index - right.index
        }
      }
    })
    .map(({ item }) => item)
}

/** Filters models by hardware fit / minimum estimated speed, then applies the selected sort order. */
export const filterAndSortModels = <T>(
  items: readonly T[],
  filter: ModelPerformanceFilter,
  sort: LocalModelSort,
  metricsOf: (item: T) => ModelMetrics | null,
): readonly T[] => {
  const filtered = isPerformanceFilterActive(filter)
    ? items.filter(item => matchesPerformanceFilter(metricsOf(item), filter))
    : items
  return sortModelsBy(filtered, sort, metricsOf)
}

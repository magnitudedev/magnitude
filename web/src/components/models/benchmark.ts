import { Option } from "effect"
import { sharedUiText, type UiTranslator } from "../../i18n/draft"
import type { MachineMeasurement, MachineMeasurementPhase } from "@magnitudedev/sdk"

export function localizeBenchmarkText(source: string, trUi: UiTranslator): string {
  const ranking = /^(\d+) of (\d+) models assessed$/.exec(source)
  if (ranking) return trUi("{measured} of {total} models assessed", { measured: ranking[1]!, total: ranking[2]! })
  const retry = /^Could not benchmark hardware · retrying at (.+)$/.exec(source)
  if (retry) return trUi("Could not benchmark hardware · retrying at {time}", { time: retry[1]! })
  const found = /^(\d+) models? found$/.exec(source)
  if (found) return trUi(source.endsWith("model found") ? "{count} model found" : "{count} models found", { count: found[1]! })
  return sharedUiText(trUi)(source)
}

export const HARDWARE_BENCHMARK_TITLE = "Benchmarking your hardware"
export const RANKING_MODELS_TITLE = "Ranking models for your machine"

const phaseSubtitle: Record<MachineMeasurementPhase, string> = {
  Baseline: "Testing baseline compute",
  MemoryAndStorage: "Testing memory and SSD speed",
  TokenGeneration: "Testing token generation speed",
  PromptProcessing: "Testing prompt processing speed",
  LongContextAttention: "Testing long-context attention",
}

/** Shared status view for the hardware benchmark across onboarding and the Models empty state. */
export interface HardwareBenchmarkView {
  readonly title: string
  readonly subtitle: string
  readonly percent: number | null
  readonly fraction: number | null
  readonly failed: boolean
}

const retryLabel = (retryAt: number): string => {
  const formatted = new Date(retryAt).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" })
  return `Could not benchmark hardware · retrying at ${formatted}`
}

/** Live catalog ranking progress once hardware measurement has finished (`measured` of `rungs`). */
export interface RankingProgress {
  readonly measured: number
  readonly rungs: number
}

/**
 * Standardized benchmark state while recommendations are still settling. Returns `null` once recommendations are
 * settled (`picksComplete` or full `complete`).
 */
export const hardwareBenchmarkView = (
  measurement: MachineMeasurement | null,
  settled: boolean,
  hasGpu = true,
  ranking?: RankingProgress,
): HardwareBenchmarkView | null => {
  if (settled) return null
  if (measurement === null) {
    return {
      title: HARDWARE_BENCHMARK_TITLE,
      subtitle: phaseSubtitle.Baseline,
      percent: 0,
      fraction: 0,
      failed: false,
    }
  }
  switch (measurement._tag) {
    case "Unmeasured":
      return {
        title: HARDWARE_BENCHMARK_TITLE,
        subtitle: hasGpu ? "Waiting for your GPU to be free" : "Waiting for your machine to be ready",
        percent: null,
        fraction: null,
        failed: false,
      }
    case "Measuring": {
      const progress = Option.getOrNull(measurement.progress)
      const fraction = progress ? Math.min(1, Math.max(0, progress.completed / progress.total)) : 0
      return {
        title: HARDWARE_BENCHMARK_TITLE,
        subtitle: progress ? phaseSubtitle[progress.phase] : phaseSubtitle.Baseline,
        percent: Math.round(fraction * 100),
        fraction,
        failed: false,
      }
    }
    case "Measured": {
      const hasCounts = ranking !== undefined && ranking.rungs > 0
      const measured = hasCounts ? Math.min(ranking.rungs, Math.max(0, ranking.measured)) : 0
      const fraction = hasCounts ? measured / ranking.rungs : 1
      return {
        title: RANKING_MODELS_TITLE,
        subtitle: hasCounts
          ? `${measured} of ${ranking.rungs} models assessed`
          : "Picking the best models for your machine",
        percent: Math.round(fraction * 100),
        fraction,
        failed: false,
      }
    }
    case "Failed":
      return {
        title: HARDWARE_BENCHMARK_TITLE,
        subtitle: retryLabel(measurement.retryAt),
        percent: null,
        fraction: null,
        failed: true,
      }
  }
}

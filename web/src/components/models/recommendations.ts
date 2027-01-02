import { translateUi, type UiTranslator } from "../../i18n/draft"
import { useMemo } from "react"
import { Option } from "effect"
import { Result, useAtomValue } from "@effect-atom/atom-react"
import { CountryCodeSchema, type LocalModel, type RecommendedModel, type RoomShortfall } from "@magnitudedev/sdk"
import { useAgentClient, useLocalInferenceHardware, useLocalModels, type ServingMemory } from "@magnitudedev/client-common"
import { hardwareBenchmarkView, type HardwareBenchmarkView } from "./benchmark"
import { offeredFromRecommendation, runnableFamily } from "./data"
import type { OfferedModel } from "./expanding-model"
import type { RunnableFamily } from "./explore-view"

export interface OfferedRecommendation {
  readonly recommendation: RecommendedModel
  readonly model: OfferedModel
}

/**
 * The recommendations with a size to offer: one that fits this machine and has room to download, which the service
 * chose. The rest rank last and can't run here. Onboarding further keeps those fast enough to start with.
 */
export const downloadableRecommendations = (offered: readonly OfferedRecommendation[]): readonly OfferedRecommendation[] =>
  offered.filter(entry => Option.isSome(entry.recommendation.chosen))

/**
 * What onboarding offers: up to three downloadable models fast enough to start with. When none meets the speed floor
 * (for example, on a CPU-only machine), fall back to the fastest fitting measured models (up to three) before falling
 * back to fitting models whose speed could not be measured at all. Models still being measured are never offered.
 */
export const onboardingChoices = (offered: readonly OfferedRecommendation[]): { readonly choices: readonly OfferedRecommendation[]; readonly speedUnknown: boolean } => {
  const downloadable = downloadableRecommendations(offered)
  const fast = downloadable.filter(entry => entry.recommendation.meetsTarget).slice(0, 3)
  if (fast.length > 0) return { choices: fast, speedUnknown: false }
  const recommendedQuant = (entry: OfferedRecommendation) =>
    entry.model.quants.find(candidate => candidate.key === entry.model.recommended)
  const measured = downloadable
    .filter(entry => {
      const quant = recommendedQuant(entry)
      return quant !== undefined && quant.fits !== false && quant.speed !== null && !quant.measuring
    })
    .sort((left, right) => (recommendedQuant(right)?.speed ?? 0) - (recommendedQuant(left)?.speed ?? 0))
    .slice(0, 3)
  if (measured.length > 0) return { choices: measured, speedUnknown: false }
  const unknown = downloadable.filter(entry => {
    const quant = recommendedQuant(entry)
    return quant !== undefined && quant.fits !== false && quant.speed === null && !quant.measuring
  }).slice(0, 3)
  return { choices: unknown, speedUnknown: unknown.length > 0 }
}

/** One offered model with what is said beside its name. */
export interface Recommendation {
  readonly model: OfferedModel
  readonly note: string | undefined
}

/**
 * What "Recommended for your machine" offers, on onboarding and on an empty Models page alike: onboarding's choices,
 * each with its note. A model with a quant already here says so; otherwise the first is the smartest that runs well
 * and the fastest is named, or, where none meets the speed floor, the first is named fastest on this computer, or,
 * where no speed can be measured, the first says it fits with its speed unknown.
 */
export const recommendedForYourMachine = (offered: readonly OfferedRecommendation[], owned: ReadonlySet<string>, trUi: UiTranslator = (source, params) => translateUi("en", source, params)): readonly Recommendation[] => {
  const { choices, speedUnknown } = onboardingChoices(offered)
  const speed = (entry: OfferedRecommendation) => entry.model.quants.find(quant => quant.key === entry.model.recommended)?.speed ?? 0
  const fastest = choices.reduce<OfferedRecommendation | undefined>((best, entry) => best && speed(best) >= speed(entry) ? best : entry, undefined)
  const belowFloor = choices.length > 0 && !speedUnknown && !choices.some(entry => entry.recommendation.meetsTarget)
  return choices.map((entry, index) => {
    const have = entry.model.quants.find(quant => owned.has(quant.key))
    const ownedNote = have ? (have.bits > 0 ? trUi("You have the {bits}-bit quant", { bits: have.bits }) : trUi("You have {name}", { name: have.name })) : undefined
    return {
      model: entry.model,
      note: ownedNote
        ?? (speedUnknown ? (index === 0 ? trUi("Fits this computer; its speed can’t be measured here") : undefined)
          : belowFloor ? (index === 0 ? trUi("Fastest on this computer") : undefined)
          : index === 0 ? trUi("Smartest that runs well here") : entry === fastest ? trUi("Fastest") : undefined),
    }
  })
}

/** Whether "Recommended for your machine" can show its list: once the recommendations are read and the Picks frontier (`picksComplete`) has settled. */
export const recommendationsSettled = (view: RecommendationsView): boolean => view.ready && view.benchmark === null

export interface RecommendationsView {
  readonly ready: boolean
  readonly benchmark: HardwareBenchmarkView | null
  readonly offered: readonly OfferedRecommendation[]
  readonly roomShortfall: RoomShortfall | null
  readonly families: readonly RunnableFamily[]
}

/**
 * The service's recommendations for this machine as offered models, optionally only US developers', and the families
 * it runs. While the machine benchmark or ranking is still running, `benchmark` describes the live phase and progress.
 */
export function useRecommendations(usOnly: boolean, memory: ServingMemory): RecommendationsView {
  const client = useAgentClient()
  const developerCountry = usOnly ? Option.some(CountryCodeSchema.make("US")) : Option.none()
  const recommendations = useAtomValue(client.Models.GetRecommendations({ developerCountry })).result
  const hardware = useLocalInferenceHardware()
  const freeDiskBytes = Result.isSuccess(hardware) ? Option.getOrNull(Option.map(hardware.value.modelStorage, storage => storage.freeBytes)) : null
  const hasGpu = Result.isSuccess(hardware)
    && hardware.value.accelerators.some(accelerator => accelerator.executors.some(executor => executor.deviceId === hardware.value.activeDeviceId))
  const models = useLocalModels()
  return useMemo(() => {
    if (!Result.isSuccess(recommendations) || !Result.isSuccess(models)) return { ready: false, benchmark: null, offered: [], roomShortfall: null, families: [] }
    const { picksComplete, measured, rungs } = recommendations.value
    const byId = new Map<string, LocalModel>(models.value.models.map(model => [model.modelId, model]))
    return {
      ready: true,
      benchmark: hardwareBenchmarkView(
        models.value.preparation.measurement,
        picksComplete,
        hasGpu,
        { measured, rungs },
      ),
      offered: recommendations.value.models.flatMap(recommendation => {
        const model = offeredFromRecommendation(recommendation, byId, memory, freeDiskBytes)
        return model ? [{ recommendation, model }] : []
      }),
      roomShortfall: Option.getOrNull(recommendations.value.roomShortfall),
      families: recommendations.value.families.map(runnableFamily),
    }
  }, [recommendations, models, memory, freeDiskBytes, hasGpu])
}

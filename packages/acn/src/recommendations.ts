import { Array, Context, Effect, Layer, Option, Order, Schema, Stream } from "effect"
import {
  HuggingFaceFormModelIdSchema,
  LocalModelFamilySchema,
  RecommendationsSchema,
  TARGET_TOKENS_PER_SECOND,
  Models,
  comparisonTokensPerSecond,
  localModelCapabilities,
  localModelIntelligence,
  type CountryCode,
  type ExploreGroupId,
  type ExploreQuant,
  type HuggingFaceFormModelId,
  type LocalInferenceHardware as LocalInferenceHardwareState,
  type LocalModel,
  type LocalModelFamily,
  type LocalModelsState,
  type RecommendedModel,
  type Recommendations as RecommendationsState,
  type RoomShortfall,
} from "@magnitudedev/acn-protocol"
import type { ModelFamily as NativeModelFamily } from "@magnitudedev/icn-protocol/schemas"
import { AcnChanges } from "./changes"
import { LocalInferenceHardware } from "./local-inference-hardware"
import { LocalModelSources, type ExploreModelSource } from "./local-model-sources"
import { LocalModels } from "./local-models"

/** The decode speed below which a fitting model is practically unusable (e.g. 0 tok/s). */
export const USABLE_TOKENS_PER_SECOND = 1

export interface RecommendationInputs {
  readonly models: LocalModelsState["models"]
  readonly explore: readonly ExploreModelSource[]
  readonly families: readonly LocalModelFamily[]
  readonly hardware: LocalInferenceHardwareState
  readonly developerCountry: Option.Option<CountryCode>
}

interface Rung {
  readonly model: LocalModel
  readonly modelId: HuggingFaceFormModelId
  readonly quant: ExploreQuant
  readonly measured: boolean
  readonly fits: boolean
  readonly resident: boolean
  readonly speed: Option.Option<number>
  readonly roomOnDisk: boolean
}

const decodeFamilies = Schema.decodeUnknownSync(Schema.Array(LocalModelFamilySchema))
const isHfModelId = Schema.is(HuggingFaceFormModelIdSchema)

export const projectModelFamilies = (families: readonly NativeModelFamily[]): readonly LocalModelFamily[] =>
  decodeFamilies(families)

const remainingDownloadBytes = (model: LocalModel): number => {
  switch (model.acquisitionState._tag) {
    case "NotInstalled":
    case "InstallFailed":
      return model.storageBytes
    default:
      return 0
  }
}

const rung = (
  model: LocalModel,
  modelId: HuggingFaceFormModelId,
  quant: ExploreQuant,
  freeBytes: Option.Option<number>,
): Rung => {
  const serving = model.servingState
  const fits = serving._tag === "Assessed" && serving.assessment._tag === "Fits" ? serving.assessment : undefined
  return {
    model,
    modelId,
    quant,
    measured: serving._tag !== "Assessing" && fits?.residency.performance._tag !== "Pending",
    fits: fits !== undefined,
    resident: fits?.residency._tag === "Resident",
    speed: fits === undefined
      ? Option.none()
      : comparisonTokensPerSecond(fits.residency.performance, fits.served.contextLength),
    roomOnDisk: Option.match(freeBytes, {
      onNone: () => true,
      onSome: (free) => remainingDownloadBytes(model) <= free,
    }),
  }
}

const reaches = (rung: Rung, tokensPerSecond: number): boolean =>
  Option.exists(rung.speed, (speed) => speed >= tokensPerSecond)

const isTwoBit = (name: string): boolean => /(?:^|[-_])(?:IQ|TQ|EQ|Q)2(?:$|[-_])/i.test(name)
const isNativeFp4 = (name: string): boolean => /(?:^|[-_])(?:NVFP4|MXFP4)(?:$|[-_])/i.test(name)
const isGsqRcoRepository = (repository: string): boolean => {
  const lower = repository.toLowerCase()
  return lower.startsWith("ista-daslab/") || lower.includes("-gsq-rco-")
}

const rungTier = (rung: Rung): number => {
  const { repository, name } = rung.quant
  if (isGsqRcoRepository(repository) && isTwoBit(name)) return 0
  if (isNativeFp4(name)) return 1
  if (isTwoBit(name)) return 2
  return 3
}

const byTier = Order.mapInput(Order.number, rungTier)

const chooseRung = (ladder: readonly Rung[]): Option.Option<Rung> => {
  const fitting = ladder.filter((candidate) => candidate.fits && candidate.roomOnDisk && candidate.measured)
  const target = fitting.filter((candidate) => reaches(candidate, TARGET_TOKENS_PER_SECOND))
  if (target.length > 0) return Array.head(Array.sort(target, byTier))
  const resident = fitting.filter((candidate) => candidate.resident)
  if (resident.length > 0) return Array.head(Array.sort(resident, byTier))
  return Array.head(fitting)
}

interface RankedModel {
  readonly model: RecommendedModel
  readonly speed: Option.Option<number>
  readonly settled: boolean
  readonly comingSoon: boolean
}

const byIntelligence = Order.mapInput(
  Order.reverse(Option.getOrder(Order.number)),
  ({ model }: RankedModel) => model.intelligence,
)

const standing = ({ model, speed }: RankedModel): number =>
  model.meetsTarget
    ? 0
    : Option.exists(speed, (tokensPerSecond) => tokensPerSecond >= USABLE_TOKENS_PER_SECOND)
      ? 1
      : Option.isSome(model.chosen)
        ? 2
        : 3

const recommendationOrder = Order.combine(
  Order.mapInput(Order.number, standing),
  byIntelligence,
)

export const projectRecommendations = (inputs: RecommendationInputs): RecommendationsState => {
  const familyStatus = new Map(inputs.families.flatMap((family) =>
    family.architectures.map((architecture) => [architecture, family.status] as const)))
  const architectures = new Map(inputs.explore.map((entry) =>
    [entry.id as string, entry.source.desired.metadata.architecture] as const))
  const comingSoon = (model: LocalModel): boolean =>
    familyStatus.get(architectures.get(model.modelId) ?? "") === "ComingSoon"

  const exploreModels = inputs.models.flatMap((model) => {
    if (Option.isNone(model.explore) || !isHfModelId(model.modelId)) return []
    const explore = model.explore.value
    if (Option.exists(localModelCapabilities(model), (capabilities) => !capabilities.tools)) return []
    if (Option.isSome(inputs.developerCountry) && explore.developer.country !== inputs.developerCountry.value) return []
    return [{ model, modelId: model.modelId, explore }]
  })

  const ladders = Array.groupBy(exploreModels, ({ explore }) => explore.groupId)
  const ranked = (freeBytes: Option.Option<number>) => {
    let measured = 0
    let rungs = 0
    const models = Object.entries(ladders).flatMap(([base, variants]): readonly RankedModel[] => {
      const sorted = [...variants].sort((a, b) => a.model.storageBytes - b.model.storageBytes)
      const ladder = sorted.map(({ model, modelId, explore }) => rung(model, modelId, explore.quant, freeBytes))
      if (!Array.isNonEmptyReadonlyArray(ladder)) return []
      const first = ladder[0].model
      const firstExplore = Option.getOrThrow(first.explore)
      const isComingSoon = comingSoon(first)
      if (!isComingSoon) {
        rungs += ladder.length
        measured += ladder.filter((candidate) => candidate.measured).length
      }
      const chosen = isComingSoon ? Option.none() : chooseRung(ladder)
      return [{
        model: {
          base: base as ExploreGroupId,
          name: first.presentation.displayName,
          developer: firstExplore.developer,
          intelligence: localModelIntelligence(first),
          chosen: Option.map(chosen, ({ modelId }) => modelId),
          rungs: Array.map(ladder, ({ modelId }) => modelId),
          meetsTarget: Option.exists(chosen, (candidate) => reaches(candidate, TARGET_TOKENS_PER_SECOND)),
        },
        speed: Option.flatMap(chosen, (candidate) => candidate.speed),
        settled: ladder.every((candidate) => candidate.measured),
        comingSoon: isComingSoon,
      }]
    })
    return {
      measured,
      rungs,
      rankedModels: models,
      models: Array.sort(models, recommendationOrder).map(({ model }) => model),
    }
  }

  const freeBytes = Option.map(inputs.hardware.modelStorage, ({ freeBytes }) => freeBytes)
  const { measured, rungs, rankedModels, models } = ranked(freeBytes)
  const complete = measured === rungs

  // Provably final Picks frontier: walk non-ComingSoon ladders grouped by descending intelligence
  // (tie groups of equal intelligence). Stop at the first tie group containing any unsettled
  // ladder. Once at least 3 ladders in the contiguous settled prefix meet the speed target, the
  // top-3 Picks (and any disk-space roomShortfall leader) cannot change as lower-intelligence
  // ladders finish measuring.
  const activeLadders = rankedModels.filter((entry) => !entry.comingSoon)
  const tieGroups = new Map<number | null, RankedModel[]>()
  for (const entry of activeLadders) {
    const key = Option.getOrNull(entry.model.intelligence)
    const group = tieGroups.get(key)
    if (group) group.push(entry)
    else tieGroups.set(key, [entry])
  }
  const orderedKeys = [...tieGroups.keys()].sort((left, right) => {
    if (left === right) return 0
    if (left === null) return 1
    if (right === null) return -1
    return right - left
  })
  let settledPrefixMeetsTargetCount = 0
  for (const key of orderedKeys) {
    const group = tieGroups.get(key)!
    if (!group.every((entry) => entry.settled)) break
    for (const entry of group) {
      if (entry.model.meetsTarget) settledPrefixMeetsTargetCount += 1
    }
  }
  const picksComplete = complete || settledPrefixMeetsTargetCount >= 3

  const byId = new Map(exploreModels.map(({ model }) => [model.modelId as string, model] as const))
  const leader = (ranking: readonly RecommendedModel[]) => Array.findFirst(ranking, (model) => model.meetsTarget)
  const leading = Option.map(leader(models), ({ base }) => base)
  const roomShortfall = Option.flatMap(freeBytes, (free) =>
    leader(ranked(Option.none()).models).pipe(
      Option.filter((model) => !Option.contains(leading, model.base)),
      Option.flatMap((model) => Option.flatMap(model.chosen, (rung): Option.Option<RoomShortfall> => {
        const missingBytes = remainingDownloadBytes(byId.get(rung)!) - free
        return missingBytes > 0 ? Option.some({ base: model.base, name: model.name, rung, missingBytes }) : Option.none()
      })),
    ))
  return { complete, picksComplete, measured, rungs, models, roomShortfall, families: inputs.families }
}

export const recommendationViews = (inputs: Omit<RecommendationInputs, "developerCountry">): readonly RecommendationsState[] => {
  const countries = [...new Set(inputs.models.flatMap((model) =>
    Option.match(model.explore, { onNone: () => [], onSome: (e) => [e.developer.country] })))].sort()
  return [Option.none<CountryCode>(), ...countries.map((country) => Option.some(country))]
    .map((developerCountry) => projectRecommendations({ ...inputs, developerCountry }))
}

export const sameRecommendationViews = Schema.equivalence(Schema.Array(RecommendationsSchema))

export interface RecommendationsApi {
  readonly get: (developerCountry: Option.Option<CountryCode>) => Effect.Effect<RecommendationsState>
}
export class Recommendations extends Context.Tag("Recommendations")<Recommendations, RecommendationsApi>() {}

export const RecommendationsLive: Layer.Layer<
  Recommendations,
  never,
  LocalModels | LocalModelSources | LocalInferenceHardware | AcnChanges
> = Layer.scoped(Recommendations, Effect.gen(function* () {
  const local = yield* LocalModels
  const sources = yield* LocalModelSources
  const hardware = yield* LocalInferenceHardware
  const changes = yield* AcnChanges
  const inputs = Effect.all({ local: local.state, source: sources.state, hardware: hardware.state }).pipe(
    Effect.map(({ local, source, hardware }) => ({
      models: local.models,
      explore: source.exploreModels,
      families: projectModelFamilies(source.families),
      hardware,
    })),
  )
  yield* Stream.merge(local.changes, hardware.changes.pipe(Stream.as(undefined))).pipe(
    Stream.mapEffect(() => Effect.map(inputs, recommendationViews)),
    Stream.changesWith(sameRecommendationViews),
    Stream.runForEach(() => changes.publish({ operation: Models.getRecommendations._tag })),
    Effect.forkScoped,
  )
  return Recommendations.of({
    get: (developerCountry) => Effect.map(inputs, (current) => projectRecommendations({ ...current, developerCountry })),
  })
}))

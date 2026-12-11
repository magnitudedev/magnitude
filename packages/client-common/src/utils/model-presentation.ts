import { Option } from "effect"
import {
  formatModelDisplayName,
  installedAcquisition,
  localModelServingState,
  localModelSourceLabel,
  parseModelId,
  type ExploreGroupId,
  type HuggingFaceFormModelId,
  type LocalInferenceBackend,
  type LocalModel,
  type ModelParameterization,
  type ModelReleaseDate,
  ModelVariantLabelSchema,
  type SpeculativeMethod,
  type UnsupportedLocalModel,
} from "@magnitudedev/sdk"

export { formatModelDisplayName }

export const formatLocalInferenceBackend = (backend: LocalInferenceBackend): string => {
  switch (backend) {
    case "cpu": return "CPU"
    case "metal": return "Metal"
    case "cuda": return "CUDA"
    case "vulkan": return "Vulkan"
  }
}

/**
 * A model's quant by its full name, the same wherever it is named: an Explore model's quant as published
 * ("UD-Q4_K_XL", "QAD-Q4_0"), or any other model's variant label.
 */
export const localModelQuantName = (model: LocalModel): string =>
  Option.match(model.explore, {
    onSome: (explore) => explore.quant.name,
    onNone: () => model.presentation.variantLabel,
  })

export const formatLocalModelDisplayName = (model: LocalModel): string => formatModelDisplayName(
  model.presentation.displayName,
  Option.some(ModelVariantLabelSchema.make(localModelQuantName(model))),
)

/** Whether a model's weights were trained at the precision they ship in. */
export const localModelQuantizationAware = (model: LocalModel): boolean =>
  Option.exists(model.explore, (explore) => explore.quantizationAware)

/** The explanation behind a quantization-aware model's info icon. */
export const quantizationAwareTooltip =
  "QAT (quantization-aware training): trained at this precision, so it keeps close to full quality at a smaller size."

export const formatSpeculativeMethod = (method: SpeculativeMethod): string =>
  method._tag === "Mtp" ? "MTP" : method._tag

export const localModelSpeculativeMethodLabel = (model: LocalModel): Option.Option<string> =>
  Option.flatMap(localModelServingState(model), (serving) =>
    serving._tag === "Assessed"
      ? Option.map(serving.speculativeMethod, formatSpeculativeMethod)
      : Option.none())

/** The tag showing where a model's files came from. */
export const localModelSourceTag = (model: LocalModel): Option.Option<string> =>
  Option.orElse(
    model.presentation.sourceLabel,
    () => installedAcquisition(model.acquisitionState)?.installation.ownership === "Magnitude"
      ? Option.some("Magnitude")
      : Option.none(),
  )

export const unsupportedLocalModelSourceTag = (model: UnsupportedLocalModel): string =>
  localModelSourceLabel(model.origin)

/** The recommended catalog family a variant belongs to. */
export interface CatalogVariantFamily {
  readonly displayName: string
  readonly groupId: ExploreGroupId
}

/** The recommended catalog family for "Variant of <model>", matched by model ID, alias, or repository. */
export const catalogVariantOfFamily = (
  models: readonly LocalModel[],
  variantOf: Option.Option<HuggingFaceFormModelId>,
): Option.Option<CatalogVariantFamily> => Option.flatMap(variantOf, (modelId) => {
  const familyOf = (model: LocalModel | undefined): Option.Option<CatalogVariantFamily> =>
    model === undefined
      ? Option.none()
      : Option.map(model.explore, (explore) => ({
          displayName: model.presentation.displayName,
          groupId: explore.groupId,
        }))
  const exact = models.find((model) =>
    Option.isSome(model.explore) && (model.modelId === modelId || model.legacyAliases.includes(modelId)))
  if (exact !== undefined) return familyOf(exact)
  const parsed = parseModelId(modelId)
  if (parsed._tag !== "HuggingFace") return Option.none()
  const repo = parsed.repositoryId.toLowerCase()
  return familyOf(models.find((model) =>
    Option.exists(model.explore, (explore) => explore.quant.repository.toLowerCase() === repo)))
})

/** The recommended model's name for "Variant of <model>", matched by model ID, alias, or repository. */
export const catalogVariantOfName = (
  models: readonly LocalModel[],
  variantOf: Option.Option<HuggingFaceFormModelId>,
): Option.Option<string> =>
  Option.map(catalogVariantOfFamily(models, variantOf), ({ displayName }) => displayName)

const MILLISECONDS_PER_DAY = 24 * 60 * 60 * 1_000

/** How long ago a model was released, in whole local calendar days ("93 days ago"). */
export const formatModelReleaseAge = (releaseDate: ModelReleaseDate, now = new Date()): string => {
  const [year, month, day] = releaseDate.split("-").map(Number) as [number, number, number]
  const elapsed = Math.max(0, Math.round((Date.UTC(now.getFullYear(), now.getMonth(), now.getDate()) - Date.UTC(year, month - 1, day)) / MILLISECONDS_PER_DAY))
  return elapsed === 0 ? "Today" : elapsed === 1 ? "1 day ago" : `${elapsed} days ago`
}

const formatParameterCount = (parameters: number): string => {
  const billions = parameters / 1_000_000_000
  return `${billions >= 10 ? Math.round(billions) : Math.round(billions * 10) / 10}B`
}

/** A model's size in parameters: "27B" for a dense model, "26B total · 4B active" for a mixture of experts. */
export const formatModelParameters = (parameterization: ModelParameterization): string =>
  parameterization.architecture === "dense"
    ? formatParameterCount(parameterization.totalParameters)
    : `${formatParameterCount(parameterization.totalParameters)} total · ${formatParameterCount(parameterization.activeParameters)} active`

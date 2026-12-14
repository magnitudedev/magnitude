import { Option } from "effect"
import type { ProviderModelId } from "@magnitudedev/ai/provider/model"
import {
  installedAcquisition,
  type DrafterCandidate,
  type LocalModel,
  type LocalModelAcquisitionState,
  type LocalModelAssessment,
  type LocalModelOrigin,
  type LocalModelsState,
  type ModelCapabilities,
  type ModelInstallation,
  type ModelResidency,
  type LocalModelServingState,
  type ServingProfile,
  type SpeculativeMethod,
  sameModelId,
} from "./model-state"

/**
 * Pure projections over `LocalModelsState` shared by the contract's mutation
 * synchronization and by client presentation.
 */

export const localModelServingState = (
  model: LocalModel,
): Option.Option<LocalModelServingState> => Option.some(model.servingState)

/** The profile an assessment was made for; an unreadable model's has none. */
export const localModelAssessmentProfile = (
  assessment: LocalModelAssessment,
): Option.Option<ServingProfile> => assessment._tag === "Unsupported"
  ? assessment.profile
  : Option.some(assessment.profile)

/** The context a fitting model is served at on this computer; one that doesn't fit is served at none. */
export const localModelAssessmentServedProfile = (
  assessment: LocalModelAssessment,
): Option.Option<ServingProfile> => assessment._tag === "Fits"
  ? Option.some(assessment.served)
  : Option.none()

/**
 * The context clients show: the one a fitting model is served at, otherwise the profile its
 * assessment was made for. Until the model is assessed (still downloading, or assessing) its
 * serving state names only the profile it will be assessed for, a placeholder for a model whose
 * files aren't read yet, so there is none to show.
 */
export const localModelServingProfile = (
  model: LocalModel,
): Option.Option<ServingProfile> => {
  if (model.servingState._tag !== "Assessed") return Option.none()
  const { assessment } = model.servingState
  return assessment._tag === "Fits" ? Option.some(assessment.served) : localModelAssessmentProfile(assessment)
}

/** The model's own context, which a fitting model may be served below on this computer. */
export const localModelContextLimit = (
  model: LocalModel,
): Option.Option<ServingProfile> => model.servingState._tag === "Assessed"
  ? localModelAssessmentProfile(model.servingState.assessment)
  : Option.none()

export const localModelCapabilities = (
  model: LocalModel,
): Option.Option<ModelCapabilities> => Option.flatMap(localModelServingState(model), (serving) =>
  serving._tag === "Assessed"
    ? Option.some(serving.capabilities)
    : Option.none())

/** Whether a model is a curated Explore recommendation. */
export const localModelIsRecommended = (model: LocalModel): boolean => Option.isSome(model.explore)

/** A recommended Explore model's rated intelligence; other models have none. */
export const localModelIntelligence = (model: LocalModel): Option.Option<number> =>
  Option.map(model.explore, ({ intelligence }) => intelligence)

/** The managed lifecycle of an added or Explore model; found-only models have none. */
export const localModelManagedAcquisition = (
  model: LocalModel,
): Option.Option<Exclude<LocalModelAcquisitionState, { readonly _tag: "External" | "Unavailable" }>> => {
  const state = model.acquisitionState
  return state._tag === "External" || state._tag === "Unavailable" ? Option.none() : Option.some(state)
}

const localModelInstallation = (model: LocalModel): Option.Option<ModelInstallation> =>
  Option.map(Option.fromNullable(installedAcquisition(model.acquisitionState)), ({ installation }) => installation)

/** The runtime residency of a model whose files are present and readable. */
export const localModelResidency = (model: LocalModel): Option.Option<ModelResidency> => {
  const state = model.acquisitionState
  if (state._tag === "Unavailable") return Option.none()
  const installed = installedAcquisition(state)
  return installed === undefined || installed._tag === "Unavailable"
    ? Option.none()
    : Option.some(installed.residencyState)
}

export const localModelProviderModelId = (
  model: LocalModel,
): Option.Option<ProviderModelId> => {
  const serving = Option.getOrUndefined(localModelServingState(model))
  if (serving?._tag !== "Assessed" || serving.assessment._tag !== "Fits") return Option.none()
  if (model.acquisitionState._tag === "External") return Option.some(model.modelId)
  return Option.exists(localModelManagedAcquisition(model), (state) =>
    installedAcquisition(state) !== undefined && state._tag !== "Removing")
    ? Option.some(model.modelId)
    : Option.none()
}

/** Legacy `<base>:<variant>` IDs that resolve to this model at ingress. */
export const localModelAliases = (model: LocalModel): readonly string[] => model.legacyAliases

/**
 * The model an ID names: the model with that identity (a `local:` ID stored with an older label included), or the
 * model whose legacy aliases include it.
 */
export const findLocalModelById = (
  models: readonly LocalModel[],
  modelId: string,
): Option.Option<LocalModel> => Option.fromNullable(models.find((model) => sameModelId(model.modelId, modelId))
  ?? models.find((model) => model.legacyAliases.some((alias) => alias === modelId)))

/**
 * The ID a stored ID now names: a model's canonical ID for one of its legacy aliases, a listed model's own for its
 * identity under an older `local:` label, and otherwise the ID itself.
 */
export const canonicalLocalModelId = <Id extends string>(
  models: readonly LocalModel[],
  modelId: Id,
): Id | LocalModel["modelId"] => Option.match(findLocalModelById(models, modelId), {
  onNone: () => modelId,
  onSome: (model) => model.modelId,
})

export const localModelInstalledBytes = (model: LocalModel): Option.Option<number> =>
  Option.map(localModelInstallation(model), ({ installedBytes }) => installedBytes)

export const localModelStorageBytes = (model: LocalModel): Option.Option<number> =>
  Option.orElse(localModelInstalledBytes(model), () => Option.some(model.storageBytes))

/** A model's size: its files' once known, else the size of the first download in progress. */
export const localModelSizeBytes = (model: LocalModel): number => {
  if (model.storageBytes > 0) return model.storageBytes
  const state = model.acquisitionState
  return state._tag === "Installing" || state._tag === "Updating" ? state.progress.totalBytes : 0
}

export const localModelIsInstalled = (model: LocalModel): boolean => Option.isSome(localModelInstallation(model))

/** Whether Magnitude itself downloaded files for this model (not merely found in another app's folder). */
export const localModelIsOwnedByMagnitude = (model: LocalModel): boolean =>
  Option.exists(localModelInstallation(model), ({ ownership }) => ownership === "Magnitude" || ownership === "Mixed")

export const installedLocalModels = (
  state: LocalModelsState,
): readonly LocalModel[] =>
  state.models.filter(localModelIsInstalled)

/** The name of a curated drafter, such as "Magnitude DFlash for Qwen3.5 4B". */
export const curatedDrafterName = (displayName: string, method: Option.Option<SpeculativeMethod>): string =>
  Option.match(method, {
    onNone: () => `Magnitude drafter for ${displayName}`,
    onSome: (value) => `Magnitude ${value._tag === "Mtp" ? "MTP" : value._tag} for ${displayName}`,
  })

/** The tag naming where a local model's files came from. */
export const localModelSourceLabel = (origin: LocalModelOrigin): string => {
  switch (origin._tag) {
    case "Added": return "Hugging Face"
    case "Found":
      switch (origin.source._tag) {
        case "HuggingFaceCache": return "Hugging Face cache"
        case "LmStudio": return "LM Studio"
        case "LlamaCpp": return "llama.cpp"
        case "Ollama": return "Ollama"
        case "Folder": return origin.source.path.split(/[\\/]/).filter((part) => part.length > 0).at(-1)
          ?? origin.source.path
      }
  }
}

/**
 * The preselected drafter: the first candidate, in ICN's order, that automatic choice may take. It
 * binds, the user didn't enter it, and it never makes a model that fits without a drafter not fit.
 */
export const preselectedDrafterCandidate = (
  candidates: readonly DrafterCandidate[],
): Option.Option<DrafterCandidate> => Option.fromNullable(candidates.find(({ automatic }) => automatic))

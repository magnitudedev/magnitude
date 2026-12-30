import { sharedUiText, translateUi, type UiTranslator } from "../../i18n/draft"
import { Option } from "effect"
import { comparisonTokensPerSecond, localModelResidency, type DrafterTarget, type LocalModel, type LocalModelAssessment, type LocalModelDeveloper, type LocalModelFamily, type ModelResidency, type ModelTransferProgress, type RecommendedModel, type SpeculativeMethod, type UnsupportedLocalModel } from "@magnitudedev/sdk"
import { describeModelLoadFailure, drafterCandidateSelectable, drafterWithheldNote, fitPlacementPhrase, modelDownloadFailureMessage, modelFailureLabel, formatStorageSize, ladderBitWidths, localModelQuantName, localModelSizeBytes, quantBitWidth, unsupportedReasonMessages, type LocalModelCommandStatus, type ServingMemory } from "@magnitudedev/client-common"
import { labForDeveloper } from "../model-logo"
import { modelCommandNotice, modelRemovalNotice } from "../model-error"
import type { DiscoveredModel } from "./onboarding"
import type { OfferedModel } from "./expanding-model"
import type { RunnableFamily } from "./explore-view"
import type { OwnedModel, OwnedModelVision, UnrunnableFile } from "./your-models"
import type { GpuSplitSlice, PlacementPhrase, PlacementTier, QuantAssessmentStatus, QuantView } from "./view"
import { interconnectLabel } from "./parts"

export const methodName: Record<SpeculativeMethod["_tag"], string> = { Mtp: "MTP", DFlash: "DFlash", DFlash2: "DFlash 2", DSpark: "DSpark", LiLiCorr: "LiLiCorr" }

const foundSourceName = { HuggingFaceCache: "HF cache", LmStudio: "LM Studio", LlamaCpp: "llama.cpp", Ollama: "Ollama", Folder: "Folder" } as const

const developerOf = (model: LocalModel): Option.Option<LocalModelDeveloper> =>
  Option.match(model.explore, { onSome: explore => Option.some(explore.developer), onNone: () => model.presentation.developer })

/** The Hugging Face repository a model comes from: its Explore quant, added origin, or `hf:owner/repo/…` id. */
const repositoryOf = (model: LocalModel): string | null => {
  if (Option.isSome(model.explore)) return model.explore.value.quant.repository
  if (Option.isSome(model.origin) && model.origin.value._tag === "Added") return model.origin.value.repository
  const [form, owner, repo] = model.modelId.split(/[:/]/)
  return form === "hf" && owner && repo ? `${owner}/${repo}` : null
}

const quantNameOf = localModelQuantName

const assessmentOf = (model: LocalModel): LocalModelAssessment | null =>
  model.servingState._tag === "Assessed" ? model.servingState.assessment : null

export const phraseOf = (assessment: Extract<LocalModelAssessment, { _tag: "Fits" }>, memory: ServingMemory): PlacementPhrase =>
  fitPlacementPhrase(assessment, memory)

export const placementTiers = (
  placement: { readonly deviceBytes: number; readonly hostBytes: number; readonly diskBytes: number; readonly lookupDiskBytes: number },
  memory: ServingMemory,
): readonly PlacementTier[] => [
  { kind: memory === "Device" ? "Device" : memory === "Unified" ? "Unified" : "Host", bytes: placement.deviceBytes },
  { kind: "Host", bytes: placement.hostBytes },
  { kind: "Disk", bytes: placement.diskBytes },
  { kind: "Lookup", bytes: placement.lookupDiskBytes },
]

const tiersOf = (assessment: Extract<LocalModelAssessment, { _tag: "Fits" }>, memory: ServingMemory): readonly PlacementTier[] =>
  placementTiers(assessment.placement, memory)

/** The estimate at the context the speed figure stands for: the sample nearest min(50K, served). */
const speedOf = (assessment: Extract<LocalModelAssessment, { _tag: "Fits" }>): number | null =>
  Option.getOrNull(comparisonTokensPerSecond(assessment.residency.performance, assessment.served.contextLength))

const meshSplitsOf = (assessment: Extract<LocalModelAssessment, { _tag: "Fits" }>): readonly GpuSplitSlice[] => {
  const mesh = assessment.placement.mesh
  if (!mesh || mesh.gpuCount <= 1) return []
  const totalBytes = assessment.placement.deviceBytes
  return Array.from({ length: mesh.gpuCount }, (_, index) => {
    const percent = mesh.splitPercents[index] ?? Math.round(100 / mesh.gpuCount)
    const bytes = mesh.gpuSplitBytes[index] ?? Math.round((totalBytes * percent) / 100)
    return {
      label: `GPU ${index + 1}`,
      name: `GPU ${index + 1}`,
      bytes,
      percent,
    }
  })
}

const activeDevicesLabel = (model: LocalModel): string | null => {
  const residency = Option.getOrUndefined(localModelResidency(model))
  if (residency?._tag !== "Ready") return null
  const mesh = residency.mesh
  const count = residency.devices?.length ?? mesh?.gpuCount ?? 1
  if (count <= 1) return null
  const parts: string[] = [`${count} GPUs`]
  if (mesh && mesh.splitPercents.length === count) {
    parts.push(`${mesh.splitPercents.map(p => `${p}%`).join(" / ")} split`)
  }
  const link = interconnectLabel(mesh?.interconnect)
  if (link) parts.push(link)
  return parts.join(" · ")
}

/** One quant as this machine would run it, from its assessment. */
export const quantView = (
  quant: { readonly key: string; readonly name: string; readonly repository: string | null; readonly sizeBytes: number; readonly downloadBytes: number; readonly drafterBytes?: number; readonly projectorBytes?: number; readonly drafterTarget?: DrafterTarget; readonly customContext?: number | null; readonly onThisComputer?: string | null },
  assessment: LocalModelAssessment | null,
  memory: ServingMemory,
  measuring = false,
): QuantView => {
  const assessmentStatus: QuantAssessmentStatus = assessment?._tag ?? "Unassessed"
  const fits = assessment?._tag === "Fits" ? assessment : null
  const mesh = fits?.placement.mesh
  const gpuSplits = fits ? meshSplitsOf(fits) : []
  const tightFitContext = assessment?._tag === "DoesNotFit"
    ? Option.match(assessment.tightFitContext, {
        onNone: () => null,
        onSome: ({ tokens, estimatedTokensPerSecond }) => ({
          tokens,
          speed: Option.getOrNull(estimatedTokensPerSecond),
        }),
      })
    : null
  return {
    key: quant.key,
    bits: Option.getOrElse(quantBitWidth(quant.name), () => 0),
    publisher: quant.repository?.split("/")[0] ?? null,
    name: quant.name,
    repository: quant.repository,
    sizeBytes: quant.sizeBytes,
    downloadBytes: quant.downloadBytes,
    drafterBytes: quant.drafterBytes ?? 0,
    projectorBytes: quant.projectorBytes ?? Math.max(0, quant.downloadBytes - quant.sizeBytes),
    drafterTarget: quant.drafterTarget ?? null,
    assessmentStatus,
    fits: fits !== null,
    measuring: measuring || (fits !== null && fits.residency.performance._tag === "Pending"),
    speed: fits ? speedOf(fits) : null,
    phrase: fits ? phraseOf(fits, memory) : null,
    placement: fits ? tiersOf(fits, memory) : [],
    ...(mesh && mesh.gpuCount > 1 ? { gpuCount: mesh.gpuCount, gpuSplits } : {}),
    ...(mesh?.singleGpuReason ? { singleGpuReason: mesh.singleGpuReason } : {}),
    ...(quant.onThisComputer ? { onThisComputer: quant.onThisComputer } : {}),
    servedContext: fits?.served.contextLength ?? null,
    customContext: quant.customContext ?? null,
    tightFitContext,
    fitsWithoutVision: assessment?._tag === "DoesNotFit" && assessment.fitsWithoutVision === true,
    quality: null,
    missingDiskBytes: 0,
  }
}

/**
 * What a quant's download brings beside the model itself, when it brings anything: its drafter, and a vision projector
 * the model's size leaves out; `"Includes 2.06 GB DFlash 2 drafter"`. None when it is the model alone.
 */
export const downloadContents = (model: Pick<OfferedModel, "drafter">, quant: Pick<QuantView, "sizeBytes" | "downloadBytes" | "drafterBytes" | "projectorBytes">, trUi: UiTranslator = (source, params) => translateUi("en", source, params)): string | null => {
  const projector = quant.projectorBytes ?? Math.max(0, quant.downloadBytes - quant.sizeBytes)
  const parts = [
    ...(quant.drafterBytes > 0 && model.drafter ? [trUi("{size} {method} drafter", { size: formatStorageSize(quant.drafterBytes), method: model.drafter.method })] : []),
    ...(projector > 0 ? [trUi("{size} vision projector", { size: formatStorageSize(projector) })] : []),
  ]
  return parts.length === 0 ? null : trUi("Includes {parts}", { parts: parts.length === 2 ? trUi("{first} and {second}", { first: parts[0]!, second: parts[1]! }) : parts[0]! })
}

/** A transfer in progress for a model: its first download or an update. */
const transferStage = { queued: "Queued…", resolving: "Preparing…", checking_space: "Checking space…", downloading: "Downloading…", verifying: "Verifying…", publishing: "Finishing…" } as const

/**
 * A transfer as its row says it: a percentage only while bytes are downloading against a known total; before that
 * (queued, preparing, or resuming after a restart until the service reports the bytes already here) only its stage,
 * never a 0% that isn't so.
 */
export const transferLabel = (progress: ModelTransferProgress, trUi: UiTranslator = (source, params) => translateUi("en", source, params)): { readonly text: string; readonly fraction: number | null } =>
  progress.stage === "downloading" && progress.totalBytes > 0
    ? { text: trUi("Downloading {percent}%", { percent: Math.round(progress.completedBytes / progress.totalBytes * 100) }), fraction: progress.completedBytes / progress.totalBytes }
    : { text: trUi(transferStage[progress.stage]), fraction: null }

export const transferOf = (model: LocalModel) => {
  const state = model.acquisitionState
  return state._tag === "Installing" || state._tag === "Updating" ? state.progress : undefined
}

/** Whether a model's files are on this computer to run: downloaded (updating or not) or found in another app's folder. */
export const onThisComputer = (model: LocalModel) => {
  switch (model.acquisitionState._tag) {
    case "Installed": case "UpdateAvailable": case "Updating": case "UpdateFailed": case "Optimizing": case "External": return true
    default: return false
  }
}

/** A model on this computer as a quant this machine runs; while its first download runs, its size is the download's. */
export const quantOf = (model: LocalModel, memory: ServingMemory): QuantView => {
  const sizeBytes = localModelSizeBytes(model)
  const customContext = model.contextChoice?._tag === "Fixed" ? model.contextChoice.tokens : null
  const projectorBytes = Option.getOrUndefined(model.projectorBytes)
    ?? Option.getOrUndefined(Option.flatMap(model.explore, explore => Option.map(explore.projector, projector => projector.sizeBytes)))
    ?? 0
  return quantView({ key: model.modelId, name: quantNameOf(model), repository: repositoryOf(model), sizeBytes, downloadBytes: sizeBytes, projectorBytes, customContext }, assessmentOf(model), memory, model.servingState._tag === "Assessing")
}

const directoryOf = (path: string) => path.replace(/[\\/][^\\/]*$/, "")

const locationOf = (model: LocalModel): string | null => {
  const state = model.acquisitionState
  return "installation" in state && state.installation._tag === "Resolved" ? directoryOf(state.installation.primaryPath) : null
}

const drafterOf = (model: LocalModel): OwnedModel["drafter"] => {
  const attached = Option.getOrNull(model.drafter)
  if (attached) return { method: attached.verdict._tag === "Bound" ? methodName[attached.verdict.method._tag] : attached.label, sizeBytes: attached.sizeBytes, attached: true }
  if (model.drafterChoice._tag === "None" || model.drafterWithheld || model.drafterPending) return null
  const recommended = Option.getOrNull(model.recommendedDrafter)
  if (recommended && drafterCandidateSelectable(recommended)) {
    return { method: Option.match(recommended.method, { onNone: () => recommended.label, onSome: method => methodName[method._tag] }), sizeBytes: recommended.sizeBytes, attached: false }
  }
  return Option.match(Option.flatMap(model.explore, explore => explore.drafter), {
    onNone: () => null,
    onSome: drafter => ({ method: methodName[drafter.method._tag], sizeBytes: drafter.sizeBytes, attached: false }),
  })
}

const isActiveResidency = (residency: ModelResidency | undefined) =>
  residency?._tag === "Requested" || residency?._tag === "Loading" || residency?._tag === "Ready" || residency?._tag === "Stopping"

/** How the model last failed, from a rejected Load click or residency failure, with any diagnostic report kept for Details. */
const failureOf = (model: LocalModel, commandStatus: LocalModelCommandStatus | undefined, trUi: UiTranslator): OwnedModel["failure"] => {
  const residency = Option.getOrUndefined(localModelResidency(model))
  if (isActiveResidency(residency)) return null
  const loadFailure = commandStatus?.failures.find(failure => failure.operation === "load")
  if (loadFailure) {
    const notice = modelCommandNotice(loadFailure, trUi)
    const severity = notice.severity ?? "error"
    return {
      label: severity === "info" ? notice.title : trUi("Couldn’t load"),
      summary: notice.description ? `${notice.title}. ${notice.description}` : notice.title,
      detail: Option.match(loadFailure.rejection, { onNone: () => null, onSome: rejection => rejection.message || null }),
      severity,
    }
  }
  return residency?._tag === "Failed"
    ? { label: modelFailureLabel(residency.failure, sharedUiText(trUi)), summary: describeModelLoadFailure(residency.failure, sharedUiText(trUi)), detail: residency.failure.message || null, severity: "error" }
    : null
}

/** Why the engine cannot run an added local model, in user-facing words. */
const unsupportedOf = (assessment: LocalModelAssessment | null): string | null => {
  if (assessment?._tag !== "Unsupported") return null
  const reasons = unsupportedReasonMessages(assessment.reasons).join(". ")
  return reasons || assessment.detail.trim() || "Magnitude can’t run this model"
}

/**
 * Whether an explicitly pinned, bound drafter is implicated in a `DoesNotFit` verdict:
 * the model doesn't fit at its current context, has no verified `tightFitContext` recovery option,
 * and carries an attached `Bound` drafter whose memory overhead can account for the shortfall
 * (`assessment.deficitBytes <= drafter.verdict.memoryBytes`).
 */
export const pinnedDrafterBlocksFit = (model: LocalModel): boolean => {
  if (model.drafterChoice._tag !== "Reference") return false
  const assessment = assessmentOf(model)
  if (assessment?._tag !== "DoesNotFit") return false
  if (Option.isSome(assessment.tightFitContext)) return false
  const attached = Option.getOrNull(model.drafter)
  if (attached === null || attached.verdict._tag !== "Bound") return false
  return attached.verdict.memoryBytes > 0 && assessment.deficitBytes <= attached.verdict.memoryBytes
}

const visionOf = (model: LocalModel, trUi: UiTranslator): OwnedModelVision | null => {
  const exploreProjectorBytes = Option.getOrNull(Option.flatMap(model.explore, explore => Option.map(explore.projector, projector => projector.sizeBytes)))
  if (model.visionChoice._tag === "Disabled") {
    const onDisk = Option.isSome(model.projectorBytes)
    return {
      state: "off",
      onDisk,
      sizeBytes: Option.getOrNull(model.projectorBytes) ?? exploreProjectorBytes,
    }
  }
  if (Option.isSome(model.projectorBytes)) {
    if (model.projectorRejected) return { state: "unsupported" }
    return { state: "on", sizeBytes: model.projectorBytes.value }
  }
  if (Option.isSome(model.missingProjectorBytes)) {
    if (model.acquisitionState._tag === "Updating") {
      return { state: "downloading", text: transferLabel(model.acquisitionState.progress, trUi).text }
    }
    return { state: "missing", sizeBytes: model.missingProjectorBytes.value }
  }
  return null
}

export const visionBlocksFit = (model: LocalModel): boolean => {
  if (model.visionChoice._tag !== "Auto") return false
  const assessment = assessmentOf(model)
  if (assessment?._tag !== "DoesNotFit") return false
  if (Option.isSome(assessment.tightFitContext)) return false
  return assessment.fitsWithoutVision === true
}

/** A model on this computer as the Your models list shows it. */
export const ownedModel = (
  model: LocalModel,
  memory: ServingMemory,
  commandStatus?: LocalModelCommandStatus,
  section: "visible" | "hidden" = "visible",
  trUi: UiTranslator = (source, params) => translateUi("en", source, params),
): OwnedModel => {
  const developer = Option.getOrNull(developerOf(model))
  const assessment = assessmentOf(model)
  const assessed = quantOf(model, memory)
  // The service may leave a model whose files aren't here in Assessing for good, so its row never waits on that.
  const quant = model.acquisitionState._tag === "NotInstalled" ? { ...assessed, measuring: false } : assessed
  const acquisition = model.acquisitionState
  const removalPending = acquisition._tag === "Removing" || (commandStatus?.pendingOperations.includes("remove") ?? false)
  const managementPending = removalPending || (commandStatus?.pendingOperations.some(
    operation => operation === "hide" || operation === "unhide",
  ) ?? false)
  const visibilityOperation = section === "hidden" ? "unhide" : "hide"
  const removalFailure = commandStatus?.failures.find(({ operation }) => operation === "remove")
  const visibilityFailure = commandStatus?.failures.find(({ operation }) => operation === visibilityOperation)
  const removalNotice = removalPending ? undefined
    : acquisition._tag === "RemoveFailed" ? modelRemovalNotice(acquisition.failure, trUi)
    : removalFailure ? modelCommandNotice(removalFailure, trUi) : undefined
  const visibilityNotice = visibilityFailure ? modelCommandNotice(visibilityFailure, trUi) : undefined
  const managementNotices = [removalNotice, visibilityNotice].filter(notice => notice !== undefined)
  return {
    modelId: model.modelId,
    name: model.presentation.displayName,
    lab: developer ? labForDeveloper(developer.lab) : undefined,
    country: developer?.country ?? null,
    developer: developer?.name ?? null,
    license: Option.getOrNull(model.presentation.license),
    quant,
    contextLimit: assessment?._tag === "Fits" || assessment?._tag === "DoesNotFit" ? assessment.profile.contextLength : null,
    location: locationOf(model),
    found: Option.exists(model.origin, origin => origin._tag === "Found"),
    drafter: drafterOf(model),
    drafterPending: model.drafterPending && Option.isNone(model.drafter),
    drafterWithheldNote: Option.getOrNull(drafterWithheldNote(model)),
    drafterBlocksFit: pinnedDrafterBlocksFit(model),
    drafterChoosable: true,
    vision: visionOf(model, trUi),
    visionPending: commandStatus?.pendingOperations.includes("vision") ?? false,
    visionBlocksFit: visionBlocksFit(model),
    searchText: `${model.presentation.displayName} ${quant.repository ?? ""} ${quant.name}`,
    unsupported: unsupportedOf(assessment),
    assessmentFailure: model.servingState._tag === "Failed" ? (model.servingState.failure.message || "Couldn’t check how this model runs") : null,
    failure: failureOf(model, commandStatus, trUi),
    managementPending,
    managementNotices,
    downloadFailure: model.acquisitionState._tag === "InstallFailed" || model.acquisitionState._tag === "UpdateFailed" ? modelDownloadFailureMessage(model.acquisitionState.failure, sharedUiText(trUi)) : null,
    activeDevices: activeDevicesLabel(model),
  }
}

/** A model found in another app's folder, as onboarding lists it. */
export const discoveredModel = (model: LocalModel): DiscoveredModel | null => {
  const origin = Option.getOrUndefined(model.origin)
  if (origin?._tag !== "Found") return null
  const developer = Option.getOrNull(developerOf(model))
  return {
    key: model.modelId,
    name: model.presentation.displayName,
    lab: developer ? labForDeveloper(developer.lab) : undefined,
    bits: Option.getOrElse(quantBitWidth(model.presentation.variantLabel), () => 0),
    source: origin.source._tag === "Folder" ? directoryOf(origin.source.path).split(/[\\/]/).pop() ?? "Folder" : foundSourceName[origin.source._tag],
    fromHuggingFaceCache: origin.source._tag === "HuggingFaceCache",
    warning: model.modelId.startsWith("local:")
      ? Option.isSome(model.presentation.variantOf) ? "Source unknown: Magnitude knows which model this is but not which Hugging Face repo it came from." : "Unknown model: Magnitude can’t tell which model this file is."
      : null,
  }
}

/** A file Magnitude found but can't run, and why. */
export const unrunnableFile = (model: UnsupportedLocalModel): UnrunnableFile => {
  const architecture = model.reasons.find(reason => reason._tag === "Architecture")
  return {
    name: model.displayName,
    reason: architecture && "architecture" in architecture ? `${architecture.architecture} architecture` : model.detail,
  }
}

/** A recommended tested model as an offered model: its ladder's rungs as this machine would run them, the chosen one marked. */
/**
 * The free disk a catalog rung still lacks to download, as the service counts room when it chooses a rung: its stored
 * bytes, unless it is here already. None when free disk is unknown.
 */
const missingDiskBytes = (model: LocalModel, freeDiskBytes: number | null): number => {
  const remaining = model.acquisitionState._tag === "NotInstalled" || model.acquisitionState._tag === "InstallFailed" ? model.storageBytes : 0
  return freeDiskBytes === null ? 0 : Math.max(0, remaining - freeDiskBytes)
}

export const offeredFromRecommendation = (recommendation: RecommendedModel, models: ReadonlyMap<string, LocalModel>, memory: ServingMemory, freeDiskBytes: number | null = null): OfferedModel | null => {
  const rungs = recommendation.rungs.flatMap(id => { const model = models.get(id); return model ? [model] : [] })
  const first = rungs[0]
  if (!first || Option.isNone(first.explore)) return null
  const drafter = Option.getOrNull(first.explore.value.drafter)
  const assessment = rungs.map(assessmentOf).find(entry => entry?._tag === "Fits")
  return {
    key: recommendation.base,
    catalog: true,
    name: recommendation.name,
    lab: labForDeveloper(recommendation.developer.lab),
    country: recommendation.developer.country,
    fineTuneOf: null,
    drafter: drafter ? { method: methodName[drafter.method._tag], sizeBytes: drafter.sizeBytes } : null,
    contextLimit: assessment?._tag === "Fits" ? assessment.profile.contextLength : null,
    quants: ladderOf(rungs.map(model => ({
      ...quantOf(model, memory),
      drafterBytes: Option.isSome(model.explore) && !model.drafterWithheld ? drafter?.sizeBytes ?? 0 : 0,
      drafterWithheld: model.drafterWithheld,
      drafterWithheldNote: Option.getOrNull(drafterWithheldNote(model)),
      missingDiskBytes: missingDiskBytes(model, freeDiskBytes),
    }))),
    recommended: Option.getOrNull(recommendation.chosen),
    checking: false,
  }
}

/** A ladder's rungs, smallest first, with bit widths that tell two rungs of the same width apart. */
export const ladderOf = (quants: readonly QuantView[]): readonly QuantView[] => {
  const sorted = [...quants].sort((left, right) => left.sizeBytes - right.sizeBytes)
  const widths = ladderBitWidths(sorted.map(quant => quant.name))
  return sorted.map((quant, index) => ({ ...quant, bits: Option.getOrElse(widths[index] ?? Option.none(), () => quant.bits) }))
}

/** A family Magnitude runs, for the "What runs in Magnitude" list. */
export const runnableFamily = (family: LocalModelFamily): RunnableFamily => ({
  lab: labForDeveloper(family.developer.lab),
  models: family.name,
  comingSoon: family.status === "ComingSoon",
})

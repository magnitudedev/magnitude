import { Context, Effect, Layer, Option, Schema, Stream } from "effect"
import { dataEquivalence } from "@magnitudedev/utils/data-equivalence"
import {
  ExploreDrafterSchema,
  ExploreGroupIdSchema,
  ExploreProjectorSchema,
  ExploreQuantSchema,
  LocalModelAssessmentSchema,
  LocalModelDeveloperSchema,
  LocalModelOriginSchema,
  LocalModelSchema,
  DrafterVerdictSchema,
  HuggingFaceFormModelIdSchema,
  ModelReleaseDateSchema,
  ModelVariantLabelSchema,
  ModelCapabilitiesSchema,
  UnsupportedLocalModelSchema,
  identityMemoryDomainFold,
  localModelSourceLabel,
  memoryDomainFoldFromHardware,
  parseModelId,
  projectInferenceMemoryAssessments,
  projectInferencePlacement,
  projectInferenceResidency,
  type AttachedDrafter,
  type ContextChoice,
  type DrafterChoice,
  type DrafterVerdict,
  type ExploreModelData,
  type LocalModel,
  type LocalModelAcquisitionState,
  type LocalModelAssessment,
  type LocalModelOrigin,
  type LocalModelPreparation,
  type LocalModelServingState,
  type LocalModelsState,
  type MachineMeasurement,
  type MemoryDomainFold,
  type ModelCapabilities,
  type ModelFailure,
  type ModelId,
  type ModelResidency,
  type ResolvedModelInstallation,
  type UnsupportedLocalModel,
  type VisionChoice,
} from "@magnitudedev/acn-protocol"
import { IcnDownloads, IcnHardware, IcnInstances, IcnModelAssessments } from "@magnitudedev/icn"
import type {
  DrafterVerdict as NativeDrafterVerdict,
  MeasurementState,
  ModelAssessment,
  ModelAssessmentDomainSnapshot,
  ModelAssessmentsSnapshot,
  ModelDownload,
  ModelInstance,
  ModelPerformance,
  ModelResidency as NativeModelResidency,
  ReadyModel,
  ResolvedModelInstallation as NativeResolvedModelInstallation,
  UnsupportedLocalModel as NativeUnsupportedLocalModel,
} from "@magnitudedev/icn-protocol/schemas"
import type { CustomModelsConfig } from "@magnitudedev/storage"
import {
  LocalModelSources,
  type ExploreModelSource,
  type LocalModelSource,
  type LocalModelSourcesState,
} from "./local-model-sources"
import { configuredContextChoice, configuredDrafterChoice, configuredVisionChoice, CustomModels } from "./custom-models"
import {
  drafterReferenceKey,
  drafterReferenceNaming,
  productDrafterCandidate,
  productDrafterReference,
} from "./drafter-references"
import { productUnsupportedReasons } from "./unsupported-reasons"
import {
  acquisitionFailure,
  currentDownload,
  downloadIsActive,
  modelDownloadsFor,
  optimizationStatus,
  transferProgress,
  type RelatedDownload,
} from "./custom-model-downloads"
import { materializeProjection } from "./materialized-projection"

const decodeLocalModelAssessment = Schema.decodeUnknownSync(LocalModelAssessmentSchema)
const decodeDrafterVerdict = Schema.decodeUnknownOption(DrafterVerdictSchema)
const validateModelCapabilities = Schema.validateOption(ModelCapabilitiesSchema)
const validateLocalModel = Schema.validateSync(LocalModelSchema)
const validateUnsupportedLocalModel = Schema.validateOption(UnsupportedLocalModelSchema)
const decodeUnsupportedLocalModel = Schema.decodeUnknownOption(UnsupportedLocalModelSchema)
const decodeVariantLabel = Schema.decodeUnknownSync(ModelVariantLabelSchema)
const decodeReleaseDate = Schema.decodeUnknownSync(ModelReleaseDateSchema)
const decodeDeveloper = Schema.decodeUnknownSync(LocalModelDeveloperSchema)
const decodeOptionalDeveloper = Schema.decodeUnknownOption(LocalModelDeveloperSchema)
const decodeExploreGroupId = Schema.decodeUnknownSync(ExploreGroupIdSchema)
const decodeExploreQuant = Schema.decodeUnknownSync(ExploreQuantSchema)
const decodeExploreProjector = Schema.decodeUnknownSync(ExploreProjectorSchema)
const decodeExploreDrafter = Schema.decodeUnknownSync(ExploreDrafterSchema)
const decodeHuggingFaceFormModelId = Schema.decodeUnknownOption(HuggingFaceFormModelIdSchema)
const decodeLocalModelOrigin = Schema.decodeUnknownSync(LocalModelOriginSchema)

const failure = (code: string, message: string, retryable = false): ModelFailure => ({ code, message, retryable })

const unavailableAssessment = failure(
  "model_assessment_failed",
  "Magnitude could not assess this model on this computer.",
  true,
)

const assessmentDomainProgress = (
  domain: ModelAssessmentDomainSnapshot,
): { readonly complete: boolean; readonly settledModels: number; readonly totalModels: number } => {
  switch (domain._tag) {
    case "Available": {
      const totalModels = domain.entries.length
      const settledModels = domain.entries.filter(({ state }) => state._tag !== "Assessing").length
      return {
        complete: settledModels === totalModels,
        settledModels,
        totalModels,
      }
    }
    case "Pending": return { complete: false, settledModels: 0, totalModels: 0 }
  }
}

export const projectLocalModelPreparation = (
  source: LocalModelSourcesState,
  assessments: ModelAssessmentsSnapshot,
): LocalModelPreparation => {
  const models = assessmentDomainProgress(assessments.models)
  return {
    discovery: {
      complete: source.reconciliationComplete,
      modelsFound: source.localModels.length,
    },
    assessment: models,
    measurement: projectMeasurement(assessments.measurement),
  }
}

type CoordinatedLocalModelAssessment =
  | { readonly _tag: "Assessing" }
  | {
      readonly _tag: "Assessed"
      readonly assessment: LocalModelAssessment
      readonly capabilities: ModelCapabilities
      readonly drafter: DrafterVerdict | undefined
      readonly drafterWithheld: boolean
      readonly drafterWithheldReason?: "DoesNotFit" | undefined
      readonly projectorRejected?: boolean | undefined
    }
  | { readonly _tag: "Dropped" }

type VisibleCoordinatedLocalModelAssessment = Exclude<CoordinatedLocalModelAssessment, { readonly _tag: "Dropped" }>

const projectMeasurement = (measurement: MeasurementState): MachineMeasurement => {
  switch (measurement._tag) {
    case "Failed":
      return { _tag: "Failed", retryAt: measurement.retryAt }
    case "Measuring":
      return {
        _tag: "Measuring",
        progress: Option.filter(measurement.progress, ({ completed, total }) => total > 0 && completed <= total),
      }
    case "Unmeasured":
      return { _tag: "Unmeasured" }
    case "Measured":
      return { _tag: "Measured" }
  }
}

const encodeMeasurement = (measurement: MeasurementState) => {
  const projected = projectMeasurement(measurement)
  if (projected._tag !== "Measuring") return projected
  return Option.match(projected.progress, {
    onNone: () => ({ _tag: "Measuring" as const }),
    onSome: (progress) => ({ _tag: "Measuring" as const, progress }),
  })
}

const projectPerformance = <Performance extends ModelPerformance>(
  performance: Performance,
  measurement: MeasurementState,
) =>
  performance._tag === "Pending"
    ? { _tag: "Pending" as const, measurement: encodeMeasurement(measurement) }
    : performance as Exclude<Performance, { readonly _tag: "Pending" }>

export const projectFitResidency = (residency: NativeModelResidency, measurement: MeasurementState) =>
  residency._tag === "Streamed"
    ? {
        _tag: "Streamed" as const,
        bank: residency.bank,
        performance: projectPerformance(residency.performance, measurement),
        floorPerformance: projectPerformance(residency.floorPerformance, measurement),
      }
    : { _tag: "Resident" as const, performance: projectPerformance(residency.performance, measurement) }

export const projectAssessment = (
  snapshot: ModelAssessmentsSnapshot,
  assessment: ModelAssessment,
  memoryDomainFold: MemoryDomainFold = identityMemoryDomainFold,
): LocalModelAssessment => {
  const environmentId = snapshot.environmentId
  if (assessment._tag === "Fits") {
    const domains = projectInferenceMemoryAssessments(assessment.memory, memoryDomainFold)
    const totalRequiredBytes = domains.reduce((total, item) => total + item.requiredBytes, 0)
    const requiredSystemMemoryBytes = domains.filter((item) => item.memoryDomainId === "system")
      .reduce((total, item) => total + item.requiredBytes, 0)
    return decodeLocalModelAssessment({
      _tag: "Fits", assessmentId: assessment.assessmentId, environmentId,
      profile: assessment.profile,
      served: assessment.served,
      memory: {
        domains, totalRequiredBytes, requiredSystemMemoryBytes,
        breakdown: assessment.memoryBreakdown,
      },
      placement: projectInferencePlacement(assessment.placement),
      residency: projectFitResidency(assessment.residency, snapshot.measurement),
    })
  }
  if (assessment._tag === "DoesNotFit") {
    const memoryDomains = projectInferenceMemoryAssessments(assessment.memory, memoryDomainFold)
    return decodeLocalModelAssessment({
      _tag: "DoesNotFit", assessmentId: assessment.assessmentId, environmentId,
      profile: assessment.profile,
      shortfall: assessment.shortfall,
      memoryDomains,
      totalRequiredBytes: memoryDomains.reduce((total, item) => total + item.requiredBytes, 0),
      deficitBytes: assessment.deficitBytes, limitingResource: assessment.limitingResource,
      ...Option.match(assessment.tightFitContext, {
        onNone: () => ({}),
        onSome: (tightFit) => ({
          tightFitContext: {
            tokens: tightFit.tokens,
            ...Option.match(tightFit.estimatedTokensPerSecond, {
              onNone: () => ({}),
              onSome: (estimatedTokensPerSecond) => ({ estimatedTokensPerSecond }),
            }),
          },
        }),
      }),
      ...(assessment.fitsWithoutVision !== undefined && Option.getOrElse(assessment.fitsWithoutVision, () => false) ? { fitsWithoutVision: true } : {}),
    })
  }
  return decodeLocalModelAssessment({
    _tag: "Unsupported", environmentId,
    ...Option.match(assessment.profile, { onNone: () => ({}), onSome: (profile) => ({ profile }) }),
    reasons: productUnsupportedReasons(assessment.reasons, assessment.detail), detail: assessment.detail,
  })
}

export const productDrafterVerdict = (verdict: NativeDrafterVerdict): DrafterVerdict | undefined =>
  Option.getOrUndefined(decodeDrafterVerdict(
    verdict._tag === "Rejected" ? { ...verdict, reasons: productUnsupportedReasons(verdict.reasons, verdict.detail) } : verdict,
  ))

export const coordinatedAssessment = (
  snapshot: ModelAssessmentsSnapshot,
  modelId: ModelId,
  memoryDomainFold: MemoryDomainFold = identityMemoryDomainFold,
): CoordinatedLocalModelAssessment | undefined => {
  const domain = snapshot.models
  if (domain._tag === "Pending") return undefined
  const entry = domain.entries.find(({ subject }) => subject.modelId === modelId)
  if (entry === undefined || entry.state._tag === "Assessing") return undefined
  if (entry.state._tag === "Dropped") return { _tag: "Dropped" }
  const assessment = entry.state.profiles[0]
  const capabilities = validateModelCapabilities(entry.state.capabilities)
  return assessment === undefined || Option.isNone(capabilities)
    ? { _tag: "Dropped" }
    : {
        _tag: "Assessed",
        assessment: projectAssessment(snapshot, assessment, memoryDomainFold),
        capabilities: capabilities.value,
        drafter: assessment._tag === "Unsupported" ? undefined : productDrafterVerdict(assessment.drafter),
        drafterWithheld: Option.getOrElse(entry.state.drafterWithheld, () => false),
        drafterWithheldReason: entry.state.drafterWithheldReason !== undefined
          ? Option.getOrUndefined(entry.state.drafterWithheldReason)
          : undefined,
        projectorRejected: assessment._tag !== "Unsupported" && assessment.projector?._tag === "Rejected",
      }
}

const residencyFor = (
  modelId: string,
  instances: readonly ModelInstance[],
  memoryDomainFold: MemoryDomainFold = identityMemoryDomainFold,
): ModelResidency => {
  const instance = instances.findLast((candidate) => candidate.modelId === modelId)
  return instance === undefined ? { _tag: "Unloaded" } : projectInferenceResidency(instance, memoryDomainFold)
}

export const productInstallation = (installation: NativeResolvedModelInstallation): ResolvedModelInstallation => ({
  _tag: "Resolved",
  installedBytes: installation.installedBytes,
  primaryPath: installation.primaryPath,
  ownership: installation.ownership,
})

const projectExploreData = (entry: ExploreModelSource): ExploreModelData => ({
  groupId: decodeExploreGroupId(entry.source.groupId),
  description: entry.source.description,
  releaseDate: decodeReleaseDate(entry.source.releaseDate),
  parameterization: entry.source.parameterization,
  developer: decodeDeveloper(entry.source.developer),
  quant: decodeExploreQuant({
    repository: entry.source.quant.repository,
    revision: entry.source.quant.revision,
    path: entry.source.quant.path,
    name: entry.source.quant.name,
    downloadBytes: entry.source.quant.downloadBytes,
  }),
  projector: Option.map(entry.source.quant.projector, decodeExploreProjector),
  drafter: Option.flatMap(entry.source.drafter, (drafter) =>
    drafter.reference._tag === "HuggingFace"
      ? Option.some(decodeExploreDrafter({
          method: drafter.method,
          repository: drafter.repository,
          commit: drafter.reference.commit,
          path: drafter.reference.path,
          sizeBytes: drafter.sizeBytes,
        }))
      : Option.none()),
  quantizationAware: entry.source.quantizationAware,
  intelligence: entry.source.intelligence,
})

const sourceUrls = (modelId: ModelId): readonly string[] => {
  const parsed = parseModelId(modelId)
  return parsed._tag === "HuggingFace" ? [`https://huggingface.co/${parsed.repositoryId}`] : []
}

const fileStem = (path: string) => (path.split(/[\\/]/).at(-1) ?? path).replace(/\.gguf$/i, "")

const exploreStorageBytes = (entry: ExploreModelSource, drafterWithheld: boolean): number =>
  drafterWithheld ? entry.source.quant.downloadBytes : entry.source.desired.metadata.storageBytes

const exploreDesiredModel = (entry: ExploreModelSource, drafterWithheld: boolean): ReadyModel => {
  const storageBytes = exploreStorageBytes(entry, drafterWithheld)
  return drafterWithheld
    ? { ...entry.source.desired, metadata: { ...entry.source.desired.metadata, storageBytes } }
    : entry.source.desired
}

const localModelServingState = (
  profile: ReadyModel["profile"],
  ready: ReadyModel | undefined,
  unavailable: ModelFailure | undefined,
  assessment: VisibleCoordinatedLocalModelAssessment | undefined,
  drafterWithheld: boolean,
  visionChoice: VisionChoice,
): LocalModelServingState => {
  if (unavailable !== undefined) return { _tag: "Failed", profile: Option.some(profile), failure: unavailable }
  if (ready === undefined || assessment === undefined || assessment._tag === "Assessing") {
    return { _tag: "Assessing", profile: ready?.profile ?? profile }
  }
  const capabilities = visionChoice._tag === "Disabled"
    ? { ...assessment.capabilities, vision: false }
    : assessment.capabilities
  return {
    _tag: "Assessed",
    metadata: ready.metadata,
    capabilities,
    speculativeMethod: !drafterWithheld && assessment.drafter?._tag === "Bound"
      ? Option.some(assessment.drafter.method)
      : Option.none(),
    assessment: assessment.assessment,
  }
}

export interface LocalModelInputs {
  readonly entry: LocalModelSource
  readonly explore: Option.Option<ExploreModelSource>
  readonly allExplore: readonly ExploreModelSource[]
  readonly assessment: CoordinatedLocalModelAssessment | undefined
  readonly instances: readonly ModelInstance[]
  readonly related: readonly RelatedDownload[]
  readonly drafterChoice: DrafterChoice
  readonly contextChoice?: ContextChoice
  readonly visionChoice?: VisionChoice
  readonly memoryDomainFold?: MemoryDomainFold
}

export const attachedDrafter = (inputs: LocalModelInputs): Option.Option<AttachedDrafter> => {
  const { entry, assessment, related, allExplore, drafterChoice } = inputs
  const added = entry.source.origin._tag === "Added"
  return Option.flatMap(entry.source.drafter, (native) => Option.flatMap(productDrafterReference(native.reference), (reference) => {
    const drafterDownload = currentDownload(related, "Drafter")
    const targetDownload = currentDownload(related, "Target")
    const notDownloaded = native.state._tag === "NotInstalled" && Option.isNone(drafterDownload)
    if (notDownloaded && !added && drafterChoice._tag === "Auto") return Option.none()
    const recommended = Option.flatMap(entry.source.recommendedDrafter, (candidate) => productDrafterCandidate(candidate, allExplore))
      .pipe(Option.filter((candidate) => drafterReferenceKey(candidate.reference) === drafterReferenceKey(reference)))
    const assessedVerdict = Option.fromNullable(assessment?._tag === "Assessed" && native.state._tag === "Ready"
      ? assessment.drafter
      : undefined).pipe(Option.filter((verdict) => verdict._tag === "Bound"
        && Option.exists(native.method, (method) => method._tag === verdict.method._tag)))
    const verdict: DrafterVerdict = native.state._tag === "Rejected"
      ? productDrafterVerdict(native.state as NativeDrafterVerdict) ?? { _tag: "None" }
      : Option.getOrElse(
          Option.orElse(assessedVerdict, () => Option.map(recommended, (candidate) => candidate.verdict)),
          (): DrafterVerdict => Option.match(native.method, {
            onNone: () => ({ _tag: "None" }),
            onSome: (method) => ({ _tag: "Bound", method, memoryBytes: 0 }),
          }),
        )
    const availability: AttachedDrafter["availability"] = Option.match(drafterDownload, {
      onSome: (download) => {
        const progress = transferProgress(download)
        if (Option.isSome(progress)) return { _tag: "Downloading", progress: progress.value }
        if (download.state._tag === "Optimizing") return { _tag: "Present" }
        return { _tag: "DownloadFailed", failure: Option.getOrThrow(acquisitionFailure(download)) }
      },
      onNone: () => {
        if (native.state._tag !== "NotInstalled") return { _tag: "Present" }
        return Option.match(Option.flatMap(targetDownload, transferProgress), {
          onSome: (progress) => ({ _tag: "Downloading", progress }),
          onNone: () => ({ _tag: "DownloadFailed", failure: Option.getOrElse(
            Option.flatMap(targetDownload, acquisitionFailure),
            () => ({ _tag: "Interrupted" as const }),
          ) }),
        })
      },
    })
    const { name, label } = Option.match(recommended, {
      onNone: () => drafterReferenceNaming(reference, allExplore, native.method),
      onSome: (candidate) => candidate,
    })
    return Option.some({
      reference,
      name,
      label,
      sizeBytes: Option.match(recommended, { onNone: () => 0, onSome: ({ sizeBytes }) => sizeBytes }),
      verdict,
      availability,
      updateAvailable: native.updateAvailable,
    })
  }))
}

export const projectLocalAcquisition = (
  origin: LocalModelOrigin,
  source: LocalModelSource["source"],
  related: readonly RelatedDownload[],
  residencyState: ModelResidency,
): Option.Option<LocalModelAcquisitionState> => {
  const state = source.state
  const installation: ResolvedModelInstallation | undefined = state._tag === "NotInstalled"
    ? undefined
    : productInstallation(state.installation)
  if (origin._tag !== "Added") {
    if (installation === undefined) return Option.none()
    const projectorDownload = currentDownload(related, "Projector")
    if (Option.isSome(projectorDownload)) {
      const progress = transferProgress(projectorDownload.value)
      if (Option.isSome(progress)) {
        return Option.some({ _tag: "Updating", installation, residencyState, progress: progress.value })
      }
      const failed = acquisitionFailure(projectorDownload.value)
      if (Option.isSome(failed)) {
        return Option.some({ _tag: "UpdateFailed", installation, residencyState, failure: failed.value })
      }
    }
    return Option.some(state._tag === "Unavailable"
      ? { _tag: "Unavailable", installation, failure: state.failure }
      : { _tag: "External", installation, residencyState })
  }
  const installed = installation === undefined ? undefined : { installation, residencyState }
  return Option.some(Option.match(currentDownload(related, "Target"), {
    onNone: (): LocalModelAcquisitionState => {
      if (installed === undefined) return { _tag: "NotInstalled" }
      return Option.isSome(source.updateCommit)
        ? { _tag: "UpdateAvailable", ...installed, parts: ["Model"] }
        : { _tag: "Installed", ...installed }
    },
    onSome: (download): LocalModelAcquisitionState => {
      const opt = optimizationStatus(download)
      if (Option.isSome(opt)) {
        if (installed === undefined) {
          return {
            _tag: "Installing",
            progress: {
              stage: "publishing",
              completedBytes: source.sizeBytes,
              totalBytes: source.sizeBytes,
              bytesPerSecond: Option.none(),
            },
          }
        }
        return opt.value._tag === "Waiting"
          ? { _tag: "OptimizationPending", ...installed }
          : { _tag: "Optimizing", ...installed, progress: opt.value.progress }
      }
      return Option.match(transferProgress(download), {
        onSome: (progress): LocalModelAcquisitionState => installed === undefined
          ? { _tag: "Installing", progress }
          : { _tag: "Updating", ...installed, progress },
        onNone: (): LocalModelAcquisitionState => {
          const failed = Option.getOrThrow(acquisitionFailure(download))
          return installed === undefined
            ? { _tag: "InstallFailed", failure: failed }
            : { _tag: "UpdateFailed", ...installed, failure: failed }
        },
      })
    },
  }))
}

const externalUnsupportedAssessment = (inputs: LocalModelInputs, origin: LocalModelOrigin) => {
  const { assessment } = inputs
  return origin._tag !== "Added" && assessment?._tag === "Assessed" && assessment.assessment._tag === "Unsupported"
    ? Option.some(assessment.assessment)
    : Option.none()
}

/** One present/added local model row (possibly enriched with Explore metadata). */
export const projectPresentLocalModel = (inputs: LocalModelInputs): Option.Option<LocalModel> => {
  const { entry, explore, allExplore, assessment, instances, related } = inputs
  const origin = decodeLocalModelOrigin(entry.source.origin)
  if (assessment?._tag === "Dropped" && origin._tag !== "Added") return Option.none()
  if (Option.isSome(externalUnsupportedAssessment(inputs, origin))) return Option.none()
  const visible = assessment?._tag === "Dropped" ? undefined : assessment
  const acquisitionState = projectLocalAcquisition(
    origin,
    entry.source,
    related,
    residencyFor(entry.id, instances, inputs.memoryDomainFold),
  )
  if (Option.isNone(acquisitionState)) return Option.none()
  const unavailable = entry.source.state._tag === "Unavailable" ? entry.source.state.failure : undefined
  const drafter = attachedDrafter(inputs)
  const drafterWithheld = Option.isNone(drafter)
    && (Option.getOrElse(entry.source.drafterWithheld, () => false)
      || (visible?._tag === "Assessed" && visible.drafterWithheld))
  const drafterWithheldReason = drafterWithheld
    ? ((entry.source.drafterWithheldReason !== undefined
        ? Option.getOrUndefined(entry.source.drafterWithheldReason)
        : undefined)
      ?? (visible?._tag === "Assessed" ? visible.drafterWithheldReason : undefined))
    : undefined
  const ready = entry.source.state._tag === "Ready"
    ? entry.source.state.model
    : Option.isSome(explore) && entry.source.state._tag === "NotInstalled"
      ? exploreDesiredModel(explore.value, drafterWithheld)
      : undefined
  const visionChoice = inputs.visionChoice ?? { _tag: "Auto" as const }
  const servingState: LocalModelServingState = assessment?._tag === "Dropped"
    ? { _tag: "Failed", profile: Option.some(entry.source.profile), failure: unavailableAssessment }
    : localModelServingState(entry.source.profile, ready, unavailable, visible, drafterWithheld, visionChoice)
  const exploreData = Option.map(explore, projectExploreData)
  const legacyAliases = [...new Set([
    ...Option.getOrElse(entry.source.legacyAliases, () => []),
    ...Option.match(explore, { onNone: () => [], onSome: (e) => Option.getOrElse(e.source.legacyAliases, () => []) }),
  ])]
  const projectorBytes = Option.map(entry.source.projector, (p) => p.sizeBytes)
  const projectorRejected = visible?._tag === "Assessed" && (visible.projectorRejected ?? false)
  const projectorDownload = currentDownload(related, "Projector")
  const missingProjectorBytes = visionChoice._tag === "Disabled" || Option.isSome(entry.source.projector)
    ? Option.none<number>()
    : Option.orElse(
        Option.flatMap(exploreData, (e) => Option.map(e.projector, (p) => p.sizeBytes)),
        () => Option.flatMap(projectorDownload, (download) =>
          "totalBytes" in download.state && typeof download.state.totalBytes === "number"
            ? Option.some(download.state.totalBytes)
            : Option.none(),
        ),
      )
  const exploreUrls = Option.match(explore, { onNone: () => [], onSome: (e) => e.source.sourceUrls })
  return Option.some(validateLocalModel({
    modelId: entry.id,
    legacyAliases,
    origin: Option.some(origin),
    explore: exploreData,
    presentation: {
      displayName: Option.match(explore, {
        onSome: (e) => e.source.displayName,
        onNone: () => entry.source.displayName.trim().length > 0
          ? entry.source.displayName
          : fileStem(entry.source.files[0]?.path ?? entry.id),
      }),
      variantLabel: decodeVariantLabel(Option.match(explore, {
        onSome: (e) => e.source.variantLabel,
        onNone: () => Option.getOrElse(
          Option.filter(entry.source.variantLabel, (label) => label.length > 0),
          () => ready !== undefined && ready.metadata.quantizationName.length > 0 ? ready.metadata.quantizationName : "GGUF",
        ),
      })),
      description: Option.match(explore, { onNone: () => "", onSome: (e) => e.source.description }),
      sourceLabel: Option.some(localModelSourceLabel(origin)),
      variantOf: Option.flatMap(entry.source.variantOf, decodeHuggingFaceFormModelId),
      developer: Option.orElse(
        Option.map(exploreData, (e) => e.developer),
        () => Option.flatMap(entry.source.developer, decodeOptionalDeveloper),
      ),
      license: Option.orElse(
        Option.map(explore, (e) => e.source.license),
        () => Option.filter(Option.map(entry.source.license, (license) => license.trim()), (license) => license.length > 0),
      ),
      sourceUrls: exploreUrls.length > 0 ? exploreUrls : sourceUrls(entry.id),
    },
    drafter,
    drafterPending: entry.source.drafterPending,
    drafterWithheld,
    ...(drafterWithheldReason !== undefined ? { drafterWithheldReason } : {}),
    drafterChoice: inputs.drafterChoice,
    contextChoice: inputs.contextChoice ?? { _tag: "Auto" },
    visionChoice,
    projectorBytes,
    projectorRejected,
    recommendedDrafter: Option.flatMap(entry.source.recommendedDrafter, (candidate) =>
      productDrafterCandidate(candidate, allExplore)),
    missingProjectorBytes,
    acquisitionState: acquisitionState.value,
    servingState,
    storageBytes: entry.source.sizeBytes > 0
      ? entry.source.sizeBytes
      : Option.match(explore, { onNone: () => 0, onSome: (e) => exploreStorageBytes(e, drafterWithheld) }),
  }))
}

/** One uninstalled Explore recommendation row. */
const projectUninstalledExploreModel = (
  entry: ExploreModelSource,
  assessment: CoordinatedLocalModelAssessment | undefined,
  related: readonly RelatedDownload[],
  drafterChoice: DrafterChoice,
  contextChoice: ContextChoice,
  visionChoice: VisionChoice,
): Option.Option<LocalModel> => {
  if (assessment?._tag === "Dropped") return Option.none()
  const exploreData = projectExploreData(entry)
  const drafterWithheld = assessment?._tag === "Assessed" ? assessment.drafterWithheld : false
  const drafterWithheldReason = drafterWithheld && assessment?._tag === "Assessed"
    ? assessment.drafterWithheldReason
    : undefined
  const storageBytes = exploreStorageBytes(entry, drafterWithheld)
  const desired = exploreDesiredModel(entry, drafterWithheld)
  const targetDownload = currentDownload(related, "Target")
  const acquisitionState: LocalModelAcquisitionState = Option.match(targetDownload, {
    onNone: (): LocalModelAcquisitionState => ({ _tag: "NotInstalled" }),
    onSome: (download): LocalModelAcquisitionState => {
      const progress = transferProgress(download)
      if (Option.isSome(progress)) return { _tag: "Installing", progress: progress.value }
      const opt = optimizationStatus(download)
      if (Option.isSome(opt)) {
        return {
          _tag: "Installing",
          progress: { stage: "publishing", completedBytes: storageBytes, totalBytes: storageBytes, bytesPerSecond: Option.none() },
        }
      }
      return { _tag: "InstallFailed", failure: Option.getOrThrow(acquisitionFailure(download)) }
    },
  })
  const servingState = localModelServingState(
    desired.profile,
    desired,
    undefined,
    assessment,
    drafterWithheld,
    visionChoice,
  )
  return Option.some(validateLocalModel({
    modelId: entry.id,
    legacyAliases: Option.getOrElse(entry.source.legacyAliases, () => []),
    origin: Option.none(),
    explore: Option.some(exploreData),
    presentation: {
      displayName: entry.source.displayName,
      variantLabel: decodeVariantLabel(entry.source.variantLabel),
      description: entry.source.description,
      sourceLabel: Option.none(),
      variantOf: Option.none(),
      developer: Option.some(exploreData.developer),
      license: Option.some(entry.source.license),
      sourceUrls: entry.source.sourceUrls,
    },
    drafter: Option.none(),
    drafterPending: false,
    drafterWithheld,
    ...(drafterWithheldReason !== undefined ? { drafterWithheldReason } : {}),
    drafterChoice,
    contextChoice,
    visionChoice,
    projectorBytes: Option.none(),
    projectorRejected: false,
    recommendedDrafter: Option.none(),
    missingProjectorBytes: Option.none(),
    acquisitionState,
    servingState,
    storageBytes,
  }))
}

export const unsupportedCustomModel = (inputs: LocalModelInputs): Option.Option<UnsupportedLocalModel> => {
  const { entry } = inputs
  const origin = decodeLocalModelOrigin(entry.source.origin)
  return Option.flatMap(externalUnsupportedAssessment(inputs, origin), (unsupported) => {
    const path = entry.source.files[0]?.path ?? entry.id
    return validateUnsupportedLocalModel({
      modelId: Option.some(entry.id),
      displayName: entry.source.displayName.trim().length > 0 ? entry.source.displayName : fileStem(path),
      origin,
      path,
      reasons: unsupported.reasons,
      detail: unsupported.detail,
    })
  })
}

export const unsupportedLocalModel = (model: NativeUnsupportedLocalModel): Option.Option<UnsupportedLocalModel> =>
  decodeUnsupportedLocalModel({
    ...model,
    displayName: model.displayName.trim().length > 0 ? model.displayName : fileStem(model.path),
    reasons: productUnsupportedReasons(model.reasons, model.detail),
  })

export interface LocalModelsApi {
  readonly state: Effect.Effect<LocalModelsState>
  readonly changes: Stream.Stream<void>
  readonly states: Stream.Stream<LocalModelsState>
  readonly refresh: Effect.Effect<void>
}
export class LocalModels extends Context.Tag("LocalModels")<LocalModels, LocalModelsApi>() {}

export const LocalModelsLive: Layer.Layer<
  LocalModels,
  never,
  LocalModelSources | IcnModelAssessments | IcnHardware | IcnInstances | IcnDownloads | CustomModels
> = Layer.scoped(LocalModels, Effect.gen(function* () {
  const sources = yield* LocalModelSources
  const assessments = yield* IcnModelAssessments
  const hardware = yield* IcnHardware
  const instances = yield* IcnInstances
  const downloads = yield* IcnDownloads
  const customModels = yield* CustomModels
  const project = Effect.gen(function* () {
    const source = yield* sources.state
    const assessment = (yield* assessments.get).state
    const memoryDomainFold = memoryDomainFoldFromHardware((yield* hardware.get).state)
    const runtime = (yield* instances.get).instances
    const config = yield* customModels.get
    const nativeDownloads = (yield* downloads.get).state.downloads
    return projectLocalModels({ source, assessment, runtime, config, downloads: nativeDownloads, memoryDomainFold })
  })
  const projection = yield* materializeProjection({
    project,
    invalidations: Stream.mergeAll([
      sources.changes.pipe(Stream.map(() => undefined)),
      assessments.changes.pipe(Stream.map(() => undefined)),
      hardware.changes.pipe(
        Stream.map(({ state }) => memoryDomainFoldFromHardware(state).key),
        Stream.changes,
        Stream.drop(1),
        Stream.map(() => undefined),
      ),
      instances.changes.pipe(Stream.map(() => undefined)),
      downloads.changes.pipe(Stream.map(() => undefined)),
      customModels.changes.pipe(Stream.map(() => undefined)),
    ], { concurrency: "unbounded" }),
    equivalent: dataEquivalence(),
  })
  return LocalModels.of({
    state: projection.get,
    changes: projection.changes.pipe(Stream.map(() => undefined)),
    states: projection.values,
    refresh: sources.refreshLocalModels.pipe(Effect.orDie),
  })
}))

export interface LocalModelsInputs {
  readonly source: LocalModelSourcesState
  readonly assessment: ModelAssessmentsSnapshot
  readonly runtime: readonly ModelInstance[]
  readonly config: CustomModelsConfig
  readonly downloads: readonly ModelDownload[]
  readonly memoryDomainFold?: MemoryDomainFold
}

export const projectLocalModels = (inputs: LocalModelsInputs): LocalModelsState => {
  const { source, assessment, runtime, config, downloads } = inputs
  const memoryDomainFold = inputs.memoryDomainFold ?? identityMemoryDomainFold
  const exploreById = new Map(source.exploreModels.map((entry) => [entry.id as string, entry] as const))
  const localById = new Map(source.localModels.map((entry) => [entry.id as string, entry] as const))
  const hiddenIds = new Set<string>(source.hiddenModels.map((entry) => entry.id))

  const buildInputs = (
    entry: LocalModelSource,
    assessed: CoordinatedLocalModelAssessment | undefined,
  ): LocalModelInputs => ({
    entry,
    explore: Option.fromNullable(exploreById.get(entry.id)),
    allExplore: source.exploreModels,
    assessment: assessed,
    instances: runtime,
    related: modelDownloadsFor(entry.id, downloads),
    drafterChoice: configuredDrafterChoice(config, entry.id),
    contextChoice: configuredContextChoice(config, entry.id),
    visionChoice: configuredVisionChoice(config, entry.id),
    memoryDomainFold,
  })

  const exploreRows: LocalModel[] = []
  for (const exploreEntry of source.exploreModels) {
    if (hiddenIds.has(exploreEntry.id)) continue
    const localEntry = localById.get(exploreEntry.id)
    if (localEntry !== undefined) {
      const row = projectPresentLocalModel(buildInputs(localEntry, coordinatedAssessment(assessment, localEntry.id, memoryDomainFold)))
      if (Option.isSome(row)) exploreRows.push(row.value)
    } else {
      const row = projectUninstalledExploreModel(
        exploreEntry,
        coordinatedAssessment(assessment, exploreEntry.id, memoryDomainFold),
        modelDownloadsFor(exploreEntry.id, downloads),
        configuredDrafterChoice(config, exploreEntry.id),
        configuredContextChoice(config, exploreEntry.id),
        configuredVisionChoice(config, exploreEntry.id),
      )
      if (Option.isSome(row)) exploreRows.push(row.value)
    }
  }

  const nonExploreInputs = source.localModels
    .filter((entry) => !exploreById.has(entry.id))
    .map((entry) => buildInputs(entry, coordinatedAssessment(assessment, entry.id, memoryDomainFold)))

  const allLocalInputs = source.localModels.map((entry) =>
    buildInputs(entry, coordinatedAssessment(assessment, entry.id, memoryDomainFold)))

  return {
    preparation: projectLocalModelPreparation(source, assessment),
    models: [
      ...exploreRows,
      ...nonExploreInputs.flatMap((modelInputs) => Option.toArray(projectPresentLocalModel(modelInputs))),
    ],
    unsupported: [
      ...source.unsupported.flatMap((model) => Option.toArray(unsupportedLocalModel(model))),
      ...allLocalInputs.flatMap((modelInputs) => Option.toArray(unsupportedCustomModel(modelInputs))),
    ],
    hidden: source.hiddenModels.flatMap((entry) => Option.toArray(projectPresentLocalModel(buildInputs(entry, undefined)))),
  }
}

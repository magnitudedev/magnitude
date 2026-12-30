import * as FileSystem from "@effect/platform/FileSystem"
import { Context, Duration, Effect, Either, Layer, Option, Schema, Stream } from "effect"
import { basename, isAbsolute, normalize } from "node:path"
import {
  CandidateInspectionSchema,
  ContextCandidatesResponseSchema,
  canonicalLocalModelId,
  DirectoryAccessDenied,
  DirectoryNotFound,
  DrafterNotUsable,
  HuggingFaceFormModelIdSchema,
  HuggingFaceRepositoryIdSchema,
  HuggingFaceSearchResultSchema,
  InvalidDirectoryPath,
  InvalidModelReference,
  LocalModelAssessmentSchema,
  DrafterCandidateSchema,
  LocalModelMutationFailed,
  localModelIsInstalled,
  ModelIdSchema,
  ModelRepositoryNotFound,
  ModelSourceUnavailable,
  HuggingFaceAccessRequired,
  ModelVersionNotRunnable,
  PathNotDirectory,
  preselectedDrafterCandidate,
  projectInferencePlacement,
  sameModelId,
  type AddedModel,
  type AutomaticModelLocationKind,
  type CandidateInspection,
  type CandidateInspectionProgress,
  type CandidateInspectionUpdate,
  type ContextCandidatesResponse,
  type ContextChoice,
  type ContextTarget,
  type CustomModelMutationError,
  type DrafterCandidate,
  type DrafterChoice,
  type DrafterReference,
  type DrafterTarget,
  type DrafterWithheldReason,
  type HuggingFaceBaseRelation,
  type HuggingFaceFormModelId,
  type HuggingFaceRepositoryId,
  type HuggingFaceSearchResponse,
  type HuggingFaceRepositoryCheck,
  HuggingFaceRepositoryCheckSchema,
  type LocalInferenceError,
  type LocalModel,
  type LocalModelPart,
  type LocalModelSyncOutcome,
  type ModelCandidateError,
  type ModelId,
  type ModelLocation,
  type ModelLocationError,
  type SamplingDefaults,
  type VisionChoice,
} from "@magnitudedev/acn-protocol"
import { formatContextArgument } from "@magnitudedev/utils"
import {
  IcnCandidates,
  IcnDownloads,
  IcnLocalModels,
  IcnModelAssessments,
  packageHoldsFile,
} from "@magnitudedev/icn"
import type * as Native from "@magnitudedev/icn-protocol/schemas"
import type { GeneratedClientError } from "@magnitudedev/openapi-effect/client-runtime"
import type { AddedModelSetting, CustomModelsConfig } from "@magnitudedev/storage"
import {
  addedModel,
  configuredContextChoice,
  configuredDrafter,
  configuredSamplingDefaults,
  configuredVisionChoice,
  CustomModels,
  drafterSettingReference,
  isHidden,
  withCanonicalReferences,
  withContextChoice,
  withDrafterChoice,
  withImageTokens,
  withLocationEnabled,
  withSamplingDefaults,
  withVisionChoice,
} from "./custom-models"
import { CustomModelReconciler } from "./custom-model-reconciler"
import {
  addedTargetPackage,
  currentDownload,
  downloadHasUnacknowledgedFailure,
  downloadIsActive,
  modelDownloadsFor,
  transferProgress,
  type RelatedDownload,
} from "./custom-model-downloads"
import {
  drafterReferenceKey,
  nativeDrafterReference,
  presentField,
  productDrafterCandidate,
  productDrafterReference,
} from "./drafter-references"
import { LocalModelSources } from "./local-model-sources"
import { LocalModels, projectAssessment, projectFitResidency } from "./local-models"
import { ModelLocations } from "./model-locations"
import { drafterInput, parseModelReference, repositoryDisplayName } from "./model-references"
import { HuggingFaceAccount } from "./hugging-face-account"
import { productUnsupportedReasons } from "./unsupported-reasons"

/** A drafter choice and whether choosing it started a drafter-only download. */
export interface ChosenDrafter {
  readonly drafter: Option.Option<DrafterCandidate>
  readonly drafterDownloadStarted: boolean
  readonly withheldReason?: DrafterWithheldReason
}

const baseRelation: Record<Native.HuggingFaceBaseRelation, HuggingFaceBaseRelation> = {
  quantized: "Quantized",
  finetune: "Finetune",
  merge: "Merge",
  adapter: "Adapter",
  unknown: "Unknown",
}

export interface DrafterChoices {
  readonly candidates: readonly DrafterCandidate[]
  readonly entered: Option.Option<DrafterCandidate>
}

export interface CustomModelCommandsApi {
  readonly searchHuggingFace: (request: {
    readonly query: string
    readonly limit: Option.Option<number>
    readonly cursor: Option.Option<string>
  }) => Effect.Effect<HuggingFaceSearchResponse, ModelCandidateError>
  readonly checkHuggingFace: (request: {
    readonly repository: HuggingFaceRepositoryId
    readonly commit: string
    readonly architecture: Option.Option<string>
    readonly restricted: boolean
    readonly background?: boolean
  }) => Effect.Effect<HuggingFaceRepositoryCheck, ModelCandidateError>
  readonly inspectCandidate: (reference: string) => Stream.Stream<CandidateInspectionUpdate, ModelCandidateError>
  readonly inspectCandidateResult: (reference: string) => Effect.Effect<CandidateInspection, ModelCandidateError>
  readonly listDrafterCandidates: (
    target: DrafterTarget,
    other: Option.Option<string>,
  ) => Effect.Effect<DrafterChoices, ModelCandidateError>
  readonly listContextRungs: (
    target: ContextTarget,
  ) => Effect.Effect<ContextCandidatesResponse, ModelCandidateError>
  readonly addHuggingFaceModel: (request: {
    readonly repository: HuggingFaceRepositoryId
    readonly revision: Option.Option<string>
    readonly version: Option.Option<string>
    readonly drafter: DrafterChoice
    readonly context?: Option.Option<ContextChoice>
    readonly vision?: Option.Option<VisionChoice>
    readonly force: boolean
  }) => Effect.Effect<AddedModel, CustomModelMutationError>
  readonly setModelDrafter: (
    modelId: ModelId,
    drafter: DrafterChoice,
  ) => Effect.Effect<ChosenDrafter, CustomModelMutationError>
  readonly setModelContext: (
    modelId: ModelId,
    context: ContextChoice,
  ) => Effect.Effect<{ readonly context: ContextChoice }, CustomModelMutationError>
  readonly setModelVision: (
    modelId: ModelId,
    vision: VisionChoice,
  ) => Effect.Effect<{ readonly vision: VisionChoice; readonly projectorDownloadStarted: boolean }, CustomModelMutationError>
  readonly getModelSampling: (
    modelId: ModelId,
  ) => Effect.Effect<{ readonly sampling: SamplingDefaults }, CustomModelMutationError>
  readonly setModelSampling: (
    modelId: ModelId,
    sampling: SamplingDefaults,
  ) => Effect.Effect<{ readonly sampling: SamplingDefaults }, CustomModelMutationError>
  readonly setModelImageTokens: (
    modelId: ModelId,
    tokens: Option.Option<number>,
  ) => Effect.Effect<{ readonly imageTokens: Option.Option<number> }, CustomModelMutationError>
  readonly hide: (modelId: ModelId) => Effect.Effect<void, LocalModelMutationFailed>
  readonly unhide: (modelId: ModelId) => Effect.Effect<void, LocalModelMutationFailed>
  readonly addFolder: (path: string) => Effect.Effect<void, ModelLocationError>
  readonly removeFolder: (path: string) => Effect.Effect<void, ModelLocationError>
  readonly setLocationEnabled: (
    kind: AutomaticModelLocationKind,
    enabled: boolean,
  ) => Effect.Effect<void, LocalModelMutationFailed>
  readonly listLocations: Effect.Effect<readonly ModelLocation[]>
  readonly remove: (modelId: ModelId) => Effect.Effect<{}, LocalInferenceError>
  readonly sync: (
    modelId: ModelId,
    context?: Option.Option<ContextChoice>,
    vision?: Option.Option<VisionChoice>,
  ) => Effect.Effect<{ readonly outcome: LocalModelSyncOutcome }, LocalInferenceError | ModelVersionNotRunnable>
  readonly downloadPart: (modelId: ModelId, part: LocalModelPart) => Effect.Effect<{ readonly started: boolean }, LocalInferenceError>
  readonly cancelSync: (modelId: ModelId) => Effect.Effect<{}, LocalInferenceError>
  readonly acknowledgeSyncFailure: (modelId: ModelId) => Effect.Effect<{}, LocalInferenceError>
}
export class CustomModelCommands extends Context.Tag("CustomModelCommands")<
  CustomModelCommands,
  CustomModelCommandsApi
>() {}

const remoteRetryable = (cause: GeneratedClientError<unknown> & { readonly _tag: "GeneratedClientRemoteError" }): boolean => {
  const body = cause.body as { readonly error?: { readonly retryable?: unknown } } | undefined
  return typeof body?.error?.retryable === "boolean" ? body.error.retryable : cause.status >= 500
}

const remoteMessage = (cause: GeneratedClientError<unknown>): string => {
  if (cause._tag === "GeneratedClientRemoteError") {
    const body = cause.body as { readonly error?: { readonly message?: unknown } } | undefined
    if (typeof body?.error?.message === "string" && body.error.message.length > 0) return body.error.message
  }
  return "The inference service could not read this model."
}

export const signInRequiredMessage = "Sign in to Hugging Face to use this model."
export const termsRequiredMessage = "Accept this model's terms on Hugging Face, then try again. "
  + "Some models also need the author's approval."
export const repositoryNotFoundMessage = (signedIn: boolean): string => signedIn
  ? "Repository not found, or your Hugging Face account doesn't have access to it. Check the name."
  : "Repository not found, or it's private or gated. Check the name, or sign in to Hugging Face if you have access."
export const referencedRepository = (reference: string): string =>
  /^(?:https?:\/\/(?:www\.)?(?:huggingface\.co|hf\.co)\/)?([\w.-]+\/[\w.-]+)/.exec(reference.trim())?.[1] ?? reference
export const noGgufFilesMessage = "This repository has no GGUF files Magnitude can use."
export const unreadableFileMessage = "Magnitude couldn't read this file. It may be incomplete, damaged, "
  + "or use a format Magnitude doesn't support yet."
export const assessmentFailedMessage = "Magnitude couldn't assess this model on this computer."
export const huggingFaceSearchFailedMessage = "Hugging Face search failed. Check your connection and try again."

const remoteType = (cause: GeneratedClientError<unknown>): string | undefined => {
  if (cause._tag !== "GeneratedClientRemoteError") return undefined
  const type = (cause.body as { readonly error?: { readonly type?: unknown } } | undefined)?.error?.type
  return typeof type === "string" ? type : undefined
}

const remoteCode = (cause: GeneratedClientError<unknown>): string | undefined => {
  if (cause._tag !== "GeneratedClientRemoteError") return undefined
  const code = (cause.body as { readonly error?: { readonly code?: unknown } } | undefined)?.error?.code
  return typeof code === "string" ? code : undefined
}

export const candidateFailure = (reference: string, signedIn: boolean) => (cause: GeneratedClientError<unknown>): ModelCandidateError => {
  switch (cause._tag) {
    case "GeneratedClientRemoteError": {
      if (cause.status === 400 || cause.status === 404) return new InvalidModelReference({ reference, message: remoteMessage(cause) })
      switch (remoteCode(cause)) {
        case "hugging_face_sign_in_required":
          return new HuggingFaceAccessRequired({ repository: referencedRepository(reference), access: "SignIn", message: signInRequiredMessage })
        case "hugging_face_terms_required":
          return new HuggingFaceAccessRequired({ repository: referencedRepository(reference), access: "AcceptTerms", message: termsRequiredMessage })
        case "hugging_face_access_refused":
          return new ModelSourceUnavailable({ reason: "Refused", message: remoteMessage(cause), retryable: false })
        case "hugging_face_repository_not_found":
          return new ModelRepositoryNotFound({ reference, message: repositoryNotFoundMessage(signedIn) })
        case "hugging_face_repository_without_gguf":
          return new ModelSourceUnavailable({ reason: "Unavailable", message: noGgufFilesMessage, retryable: false })
        case "integrity_failed":
          return new ModelSourceUnavailable({ reason: "Unreadable", message: unreadableFileMessage, retryable: false })
        case "assessment_failed":
          return new ModelSourceUnavailable({
            reason: "Unavailable",
            message: assessmentFailedMessage,
            retryable: remoteRetryable(cause),
          })
        default: {
          const retryable = cause.status === 409 || cause.status >= 500 || remoteType(cause) === "server_error"
          return new ModelSourceUnavailable({
            reason: retryable ? "SourceUnreachable" : "Unavailable",
            message: remoteMessage(cause),
            retryable,
          })
        }
      }
    }
    case "GeneratedClientTransportError":
    case "GeneratedClientIncompleteStreamError":
      return new ModelSourceUnavailable({
        reason: "ServiceUnreachable",
        message: "Magnitude couldn't reach its inference service. Try again in a moment.",
        retryable: true,
      })
    case "GeneratedClientInputError":
    case "GeneratedClientInvalidResponseError":
      return new ModelSourceUnavailable({
        reason: "Unreadable",
        message: "The inference service could not read this model.",
        retryable: false,
      })
  }
}

const notFound = (modelId: ModelId) => new LocalModelMutationFailed({
  code: "model_not_found",
  message: `${modelId} is not a model on this computer.`,
  retryable: false,
})

const commandFailed = (operation: string) => (cause: GeneratedClientError<unknown> | ModelCandidateError) =>
  cause._tag === "InvalidModelReference" || cause._tag === "ModelRepositoryNotFound" || cause._tag === "ModelSourceUnavailable"
    || cause._tag === "HuggingFaceAccessRequired"
    ? new LocalModelMutationFailed({ code: `local_model_${operation}_failed`, message: cause.message, retryable: true })
    : new LocalModelMutationFailed({
        code: `local_model_${operation}_failed`,
        message: remoteMessage(cause),
        retryable: cause._tag !== "GeneratedClientRemoteError" || remoteRetryable(cause),
      })

const withoutKey = <K extends string, V>(record: Readonly<Partial<Record<K, V>>>, key: K): Partial<Record<K, V>> => {
  const next = { ...record }
  delete next[key]
  return next
}

const persistedChoice = (
  requested: DrafterChoice,
  chosen: Option.Option<DrafterCandidate>,
  recommended: Option.Option<DrafterReference>,
): DrafterChoice => {
  if (requested._tag === "None") return { _tag: "None" }
  const recommendedPicked = requested._tag === "Reference" && Option.exists(recommended,
    (reference) => Option.exists(chosen, (candidate) => drafterReferenceKey(candidate.reference) === drafterReferenceKey(reference)))
  if (requested._tag === "Auto" || recommendedPicked) return { _tag: "Auto" }
  return Option.match(Option.filter(chosen, ({ verdict }) => verdict._tag === "Bound"), {
    onNone: (): DrafterChoice => ({ _tag: "Auto" }),
    onSome: ({ reference }): DrafterChoice => ({ _tag: "Reference", reference }),
  })
}

export const DEFAULT_CONTEXT_ASSESSMENT_WAIT = Duration.seconds(600)

export interface CustomModelCommandsOptions {
  readonly assessmentWait?: Duration.DurationInput
}

const assessmentIsPending = (
  snapshot: Native.ModelAssessmentsSnapshot,
  modelId?: ModelId,
): boolean => {
  const measurement = snapshot.measurement
  if (measurement !== undefined && (measurement._tag === "Unmeasured" || measurement._tag === "Measuring")) {
    return true
  }
  const models = snapshot.models
  if (models === undefined) return false
  if (models._tag === "Pending") return true
  if (modelId === undefined) return false
  const entry = models.entries.find(({ subject }) => sameModelId(subject.modelId, modelId))
  return entry === undefined || entry.state._tag === "Assessing"
}

export const makeCustomModelCommandsLive = (
  options: CustomModelCommandsOptions = {},
): Layer.Layer<
  CustomModelCommands,
  never,
  | IcnCandidates
  | IcnDownloads
  | IcnModelAssessments
  | IcnLocalModels
  | LocalModelSources
  | LocalModels
  | CustomModels
  | CustomModelReconciler
  | ModelLocations
  | HuggingFaceAccount
  | FileSystem.FileSystem
> => Layer.scoped(CustomModelCommands, Effect.gen(function* () {
  const assessmentWait = Duration.decode(options.assessmentWait ?? DEFAULT_CONTEXT_ASSESSMENT_WAIT)
  const icn = yield* IcnCandidates
  const downloads = yield* IcnDownloads
  const assessments = yield* IcnModelAssessments
  const sources = yield* LocalModelSources
  const localModels_ = yield* IcnLocalModels
  const localModels = yield* LocalModels
  const customModels = yield* CustomModels
  const reconciler = yield* CustomModelReconciler
  const locations = yield* ModelLocations
  const fs = yield* FileSystem.FileSystem
  const huggingFace = yield* HuggingFaceAccount

  const assessmentsSnapshot = assessments.get.pipe(Effect.map(({ state }) => state))

  const candidateFailed = (reference: string) => (cause: GeneratedClientError<unknown>) =>
    (remoteCode(cause) === "assessment_failed"
      ? Effect.logWarning(`Assessment failed for ${reference}: ${remoteMessage(cause)}`)
      : Effect.void
    ).pipe(
      Effect.zipRight(huggingFace.account),
      Effect.flatMap((account) => Effect.fail(candidateFailure(reference, account._tag === "SignedIn")(cause))),
    )

  const parse = (reference: string) => Either.match(parseModelReference(reference, locations.environment), {
    onLeft: (message) => Effect.fail(new InvalidModelReference({ reference, message })),
    onRight: Effect.succeed,
  })

  const productInspection = (
    native: Native.CandidateInspection,
    selection: { readonly file: Option.Option<string>; readonly quant: Option.Option<string> },
    reference: string,
  ) => Effect.gen(function* () {
    const snapshot = yield* assessmentsSnapshot
    const { exploreModels } = yield* sources.state
    const source = native.source
    const versions = yield* Effect.forEach(native.versions, (version) => Effect.gen(function* () {
      const decoded = Schema.decodeUnknownOption(ModelIdSchema)(version.modelId)
      if (Option.isNone(decoded)) {
        return yield* new ModelSourceUnavailable({
          reason: "Unreadable",
          message: "The inference service could not identify this model.",
          retryable: false,
        })
      }
      return {
        label: version.label,
        modelId: decoded.value,
        files: version.files.map(({ path }) => path),
        sizeBytes: version.sizeBytes,
        downloadBytes: version.downloadBytes,
        assessment: Option.map(version.assessment, (assessment) => projectAssessment(snapshot, assessment)),
        recommended: version.recommended,
        onThisComputer: version.onThisComputer,
        drafter: Option.flatMap(version.drafter, (drafter) => productDrafterCandidate(drafter, exploreModels)),
      }
    }))
    const named = Option.orElse(
      Option.flatMap(selection.file, (file) => Option.fromNullable(versions.find(({ files }) => files.includes(file)))),
      () => Option.flatMap(selection.quant, (quant) => Option.fromNullable(
        versions.find(({ label }) => label.toLowerCase() === quant.toLowerCase())
          ?? versions.find(({ files }) => files[0]!.toLowerCase().includes(quant.toLowerCase())),
      )),
    )
    if ((Option.isSome(selection.file) || Option.isSome(selection.quant)) && Option.isNone(named)) {
      return yield* new InvalidModelReference({ reference, message: "This repository has no such version." })
    }
    const selected = Option.orElse(named, () => Option.fromNullable(versions.find(({ recommended }) => recommended)))
    return yield* Schema.decodeUnknown(CandidateInspectionSchema)({
      source,
      displayName: native.displayName.trim().length > 0
        ? native.displayName
        : source._tag === "HuggingFace" ? repositoryDisplayName(source.repository) : basename(source.path),
      ...presentField("license", native.license),
      ...presentField("variantOf", native.variantOf),
      ...presentField("developer", native.developer),
      versions: versions.map(({ assessment, onThisComputer, drafter, ...version }) => ({
        ...version,
        ...presentField("assessment", Option.map(assessment, (value) => Schema.encodeSync(LocalModelAssessmentSchema)(value))),
        ...presentField("onThisComputer", onThisComputer),
        ...presentField("drafter", Option.map(drafter, (value) => Schema.encodeSync(DrafterCandidateSchema)(value))),
      })),
      ...presentField("selectedVersion", Option.map(selected, ({ label }) => label)),
      ...presentField("projector", native.projector),
      ...presentField("unsupportedArchitecture", Option.filter(native.unsupportedArchitecture, (reasons) => reasons.length > 0)
        .pipe(Option.map((reasons) => productUnsupportedReasons(reasons, "")))),
    }).pipe(Effect.mapError(() => new ModelSourceUnavailable({
      reason: "Unreadable",
      message: "The inference service described this model in a form Magnitude doesn't understand.",
      retryable: false,
    })))
  })

  const productProgress = (snapshot: Native.ModelAssessmentsSnapshot, native: Native.CandidateInspectionProgress): CandidateInspectionProgress => ({
    phase: native.phase._tag === "CheckingDrafters"
      ? { _tag: "CheckingDrafters", version: native.phase.version, completed: native.phase.completed, total: native.phase.total }
      : { _tag: native.phase._tag, completed: native.phase.completed, total: native.phase.total },
    versions: native.versions.map((version) => ({
      label: version.label,
      sizeBytes: version.sizeBytes,
      assessment: Option.map(version.assessment, (assessment) => projectAssessment(snapshot, assessment)),
    })),
  })

  const inspect = (reference: string) => Stream.unwrap(Effect.gen(function* () {
    const parsed = yield* parse(reference)
    const snapshot = yield* assessmentsSnapshot
    return icn.inspectWithProgress(parsed._tag === "HuggingFace"
      ? { _tag: "HuggingFace", repository: parsed.repository, revision: parsed.revision }
      : { _tag: "Local", path: parsed.path },
    ).pipe(
      Stream.catchAll((cause) => Stream.fromEffect(candidateFailed(reference)(cause))),
      Stream.mapEffect((event): Effect.Effect<CandidateInspectionUpdate, ModelCandidateError> => event._tag === "Progress"
        ? Effect.succeed({ _tag: "Inspecting", progress: productProgress(snapshot, event.progress) })
        : productInspection(
          event.inspection,
          parsed._tag === "HuggingFace" ? parsed : { file: Option.none(), quant: Option.none() },
          reference,
        ).pipe(Effect.map((inspection) => ({ _tag: "Inspected", inspection })))),
    )
  }))

  type ResolvedNativeTarget =
    | { readonly _tag: "Candidate"; readonly candidate: Native.ModelCandidate }
    | { readonly _tag: "Model"; readonly modelId: ModelId; readonly vision: Option.Option<Native.VisionChoice> }

  /**
   * Single owner converting a product `DrafterTarget` / `ContextTarget` into the native ICN
   * candidate or model target, threading projector, active drafter, and selected context so
   * candidate previews and NotInstalled Added models match post-install assessment.
   */
  const resolveNativeTarget = (target: DrafterTarget): Effect.Effect<ResolvedNativeTarget> => Effect.gen(function* () {
    if (target._tag === "Candidate") {
      return {
        _tag: "Candidate",
        candidate: {
          source: target.source as Native.CandidateSource,
          target: [...target.files],
          projector: Option.fromNullable(target.projector),
          drafter: Option.fromNullable(target.drafter).pipe(
            Option.map(({ reference, method }): Native.CandidateDrafter => ({
              reference: nativeDrafterReference(reference),
              method,
            })),
          ),
          context: Option.fromNullable(target.context) as Option.Option<Native.ContextChoice>,
        },
      }
    }
    const [sourceState, config] = yield* Effect.all([sources.state, customModels.get])
    const local = sourceState.localModels.find(({ id }) => id === target.modelId)
    const effectiveVision = target.vision ?? configuredVisionChoice(config, target.modelId)
    if (local?.source.state._tag === "NotInstalled" && local.source.origin._tag === "Added") {
      const configuredContext = configuredContextChoice(config, target.modelId)
      const context = Option.orElse(
        local.source.contextChoice,
        () => configuredContext._tag === "Fixed"
          ? Option.some(configuredContext as unknown as Native.ContextChoice)
          : Option.none<Native.ContextChoice>(),
      )
      const drafter = Option.flatMap(local.source.drafter, (attached) =>
        Option.map(attached.method, (method): Native.CandidateDrafter => ({
          reference: attached.reference,
          method,
        })),
      )
      return {
        _tag: "Candidate",
        candidate: {
          source: {
            _tag: "HuggingFace",
            repository: local.source.origin.repository,
            commit: local.source.origin.commit,
          } as Native.CandidateSource,
          target: local.source.files.map(({ path }) => path),
          projector: effectiveVision._tag === "Disabled" ? Option.none() : local.source.projector,
          drafter,
          context,
        },
      }
    }
    return {
      _tag: "Model",
      modelId: target.modelId,
      vision: Option.fromNullable(target.vision) as Option.Option<Native.VisionChoice>,
    }
  })

  const listNativeDrafterCandidates = (target: DrafterTarget, other: Option.Option<string>) => Effect.gen(function* () {
    const resolvedTarget = yield* resolveNativeTarget(target)
    const label = Option.getOrElse(other, () => target._tag === "Model" ? target.modelId : target.files[0])
    const entered = Option.map(other, (input) => drafterInput(input, locations.environment))
    const request: Native.DrafterCandidatesRequest = resolvedTarget._tag === "Candidate"
      ? ({ _tag: "Candidate", candidate: resolvedTarget.candidate, other: entered } as Native.DrafterCandidatesRequest)
      : ({ _tag: "Model", modelId: resolvedTarget.modelId, other: entered, vision: resolvedTarget.vision } as unknown as Native.DrafterCandidatesRequest)
    const native = yield* icn.drafters(request).pipe(Effect.catchAll(candidateFailed(label)))
    const { exploreModels } = yield* sources.state
    const candidates = native.candidates.flatMap((candidate) => Option.toArray(productDrafterCandidate(candidate, exploreModels)))
    const resolved = Option.flatMap(native.entered, productDrafterReference)
    return {
      candidates,
      entered: Option.flatMap(resolved, (reference) => Option.fromNullable(
        candidates.find((candidate) => drafterReferenceKey(candidate.reference) === drafterReferenceKey(reference)))),
    }
  })

  const otherReference = (reference: DrafterReference): Option.Option<string> => {
    switch (reference._tag) {
      case "HuggingFace": return Option.some(`${reference.repository}@${reference.commit}:${reference.path}`)
      case "Local": return Option.some(reference.path)
      default: return Option.none()
    }
  }

  const withPinnedDrafter = (modelId: ModelId, target: DrafterTarget, candidates: readonly DrafterCandidate[]) => Effect.gen(function* () {
    const pinned = Option.flatMap(configuredDrafter(yield* customModels.get, modelId), drafterSettingReference)
    if (Option.isNone(pinned)) return candidates
    const listed = new Set(candidates.map(({ reference }) => drafterReferenceKey(reference)))
    if (listed.has(drafterReferenceKey(pinned.value))) return candidates
    const entered = yield* Option.match(otherReference(pinned.value), {
      onNone: () => Effect.succeed(Option.none<DrafterCandidate>()),
      onSome: (input) => listNativeDrafterCandidates(target, Option.some(input)).pipe(
        Effect.map(({ entered }) => entered),
        Effect.orElseSucceed(() => Option.none<DrafterCandidate>()),
      ),
    })
    return Option.match(Option.filter(entered, ({ reference }) => !listed.has(drafterReferenceKey(reference))), {
      onNone: () => candidates,
      onSome: (candidate) => [...candidates, candidate],
    })
  })

  const listDrafterCandidates = (target: DrafterTarget, other: Option.Option<string>) => Effect.gen(function* () {
    const listed = yield* listNativeDrafterCandidates(target, other)
    if (target._tag !== "Model" || Option.isSome(other)) return listed
    return { candidates: yield* withPinnedDrafter(target.modelId, target, listed.candidates), entered: Option.none() }
  })

  const invalidContextRungError = (rungs: readonly ContextCandidatesResponse["rungs"][number][]) => {
    const options = rungs.map((rung) => formatContextArgument(rung.tokens))
    return new LocalModelMutationFailed({
      code: "invalid_context_rung",
      message: options.length > 0
        ? `Choose one of the available context sizes for this model: ${options.join(", ")}.`
        : "Choose one of the available context sizes for this model.",
      retryable: false,
    })
  }

  const listContextRungs = (target: ContextTarget): Effect.Effect<ContextCandidatesResponse, ModelCandidateError> =>
    Effect.gen(function* () {
      const label = target._tag === "Model" ? target.modelId : target.files[0]
      const resolvedTarget = yield* resolveNativeTarget(target)
      const request: Native.ContextCandidatesRequest = resolvedTarget._tag === "Candidate"
        ? ({ _tag: "Candidate", candidate: resolvedTarget.candidate } as unknown as Native.ContextCandidatesRequest)
        : ({ _tag: "Model", modelId: resolvedTarget.modelId, vision: resolvedTarget.vision } as unknown as Native.ContextCandidatesRequest)
      const [native, snapshot] = yield* Effect.all([
        icn.contexts(request).pipe(Effect.catchAll(candidateFailed(label))),
        assessmentsSnapshot,
      ])
      return yield* Schema.decodeUnknown(ContextCandidatesResponseSchema)({
        nativeLimit: native.nativeLimit,
        ...presentField("autoRung", native.autoRung),
        ...presentField("autoShortfallBytes", native.autoShortfallBytes),
        rungs: native.rungs.map((rung) => ({
          tokens: rung.tokens,
          isNative: rung.isNative,
          fits: rung.fits,
          ...presentField("shortfallBytes", rung.shortfallBytes),
          memoryBytes: rung.memoryBytes,
          ...presentField("placement", Option.map(rung.placement, projectInferencePlacement)),
          ...presentField("residency", Option.map(rung.residency, (residency) => projectFitResidency(residency, snapshot.measurement))),
          ...presentField("drafterEffect", rung.drafterEffect),
        })),
      }).pipe(Effect.mapError(() => new ModelSourceUnavailable({
        reason: "Unreadable",
        message: "The inference service described this model's context options in a form Magnitude doesn't understand.",
        retryable: false,
      })))
    })

  const waitForSettledAssessment = (label: string, modelId?: ModelId): Effect.Effect<void, LocalModelMutationFailed> =>
    Effect.gen(function* () {
      const current = yield* assessmentsSnapshot
      if (!assessmentIsPending(current, modelId)) return
      const pendingError = () => new LocalModelMutationFailed({
        code: "assessment_pending",
        message: `${label} is still being assessed for this computer. Try again once assessment finishes.`,
        retryable: true,
      })
      if (assessments.changes === undefined) {
        return yield* pendingError()
      }
      const settled = yield* assessments.changes.pipe(
        Stream.filter(({ state }) => !assessmentIsPending(state, modelId)),
        Stream.runHead,
        Effect.timeoutOption(assessmentWait),
      )
      if (Option.isNone(settled) || Option.isNone(settled.value)) {
        return yield* pendingError()
      }
    })

  /** Single owner for validating a fixed context rung across setModelContext, addHuggingFaceModel, and sync. */
  const resolveContextRung = (
    target: ContextTarget,
    tokens: number,
    rungOptions?: { readonly allowUnfit?: boolean },
  ): Effect.Effect<{
    readonly rungsResponse: ContextCandidatesResponse
    readonly matched: ContextCandidatesResponse["rungs"][number]
  }, ModelCandidateError | LocalModelMutationFailed> =>
    Effect.gen(function* () {
      const label = target._tag === "Model" ? target.modelId : target.files[0]
      const modelId = target._tag === "Model" ? target.modelId : undefined
      let rungsResponse = yield* listContextRungs(target)
      let matched = rungsResponse.rungs.find((rung) => rung.tokens === tokens)
      if (matched === undefined) {
        return yield* invalidContextRungError(rungsResponse.rungs)
      }
      if (!matched.fits && !rungOptions?.allowUnfit) {
        const snapshot = yield* assessmentsSnapshot
        if (assessmentIsPending(snapshot, modelId)) {
          yield* waitForSettledAssessment(label, modelId)
          rungsResponse = yield* listContextRungs(target)
          matched = rungsResponse.rungs.find((rung) => rung.tokens === tokens)
          if (matched === undefined) {
            return yield* invalidContextRungError(rungsResponse.rungs)
          }
        }
      }
      return { rungsResponse, matched }
    })

  const chooseDrafterWithReason = (target: DrafterTarget, choice: DrafterChoice) => Effect.gen(function* () {
    if (choice._tag === "None") {
      return { chosen: Option.none<DrafterCandidate>(), withheldReason: undefined as DrafterWithheldReason | undefined }
    }
    const { candidates } = yield* listDrafterCandidates(target, Option.none())
    if (choice._tag === "Auto") {
      const chosen = preselectedDrafterCandidate(candidates)
      const withheldReason = Option.isNone(chosen)
        ? candidates.find((candidate) => candidate.withheldReason !== undefined)?.withheldReason
        : undefined
      return { chosen, withheldReason }
    }
    const key = drafterReferenceKey(choice.reference)
    const matching = (list: readonly DrafterCandidate[]) =>
      Option.fromNullable(list.find(({ reference }) => drafterReferenceKey(reference) === key))
    const candidate = yield* Option.match(matching(candidates), {
      onSome: Effect.succeed,
      onNone: () => Option.match(otherReference(choice.reference), {
        onNone: () => Effect.fail(new InvalidModelReference({ reference: key, message: "This drafter isn't available for this model." })),
        onSome: (other) => listNativeDrafterCandidates(target, Option.some(other)).pipe(
          Effect.flatMap(({ entered }) => Option.match(entered, {
            onNone: () => Effect.fail(new InvalidModelReference({ reference: other, message: "Magnitude couldn't check this drafter." })),
            onSome: Effect.succeed,
          })),
        ),
      }),
    })
    if (candidate.verdict._tag !== "Bound") {
      return yield* new DrafterNotUsable({
        reference: key,
        reasons: candidate.verdict._tag === "Rejected" ? candidate.verdict.reasons : [],
      })
    }
    return { chosen: Option.some(candidate), withheldReason: undefined as DrafterWithheldReason | undefined }
  })

  const chooseDrafter = (target: DrafterTarget, choice: DrafterChoice) =>
    chooseDrafterWithReason(target, choice).pipe(Effect.map(({ chosen }) => chosen))

  const startDrafterOnly = (modelId: ModelId, chosen: DrafterCandidate) =>
    chosen.onThisComputer || chosen.reference._tag === "Embedded"
      ? Effect.succeed(false)
      : downloads.start(modelId, Option.some("Drafter")).pipe(Effect.map(Option.isSome))

  const pinnedUpdate = (
    config: CustomModelsConfig,
    modelId: HuggingFaceFormModelId,
    all: readonly Native.ModelDownload[],
  ): CustomModelsConfig => {
    const added = addedModel(config, modelId)
    const latest = all.flatMap((download) => sameModelId(download.forModel, modelId)
      ? Option.toArray(Option.map(addedTargetPackage(modelId, download), (target) => ({ download, target })))
      : []).at(-1)
    if (Option.isNone(added) || latest?.download.state._tag !== "Completed") return config
    const [key, setting] = added.value
    const { download, target } = latest
    if (target.source._tag !== "HuggingFace" || target.source.revision === setting.revision) return config
    const { repository, revision: commit } = target.source
    const pinned: AddedModelSetting = {
      revision: commit,
      projector: Option.fromNullable(target.files.find(({ role }) => role === "projector")?.path),
    }
    const drafter = configuredDrafter(config, modelId)
    const fetchedDraft = download.bundle._tag === "SpeculativeDecoding" && download.bundle.draftSource._tag === "Separate"
      ? Option.some(download.bundle.draftSource.draft)
      : Option.none()
    const moved = Option.flatMap(Option.zipWith(drafter, fetchedDraft, (setting, draft) => [setting, draft] as const),
      ([setting, draft]) => setting._tag === "HuggingFace" && setting.repository === repository
        && packageHoldsFile(draft, setting.repository, commit, setting.path)
        ? Option.some({ ...setting, revision: commit })
        : Option.none())
    return {
      ...config,
      added: { ...config.added, [key]: pinned },
      drafters: Option.match(moved, {
        onNone: () => config.drafters,
        onSome: (setting) => ({ ...config.drafters, [modelId]: setting }),
      }),
    }
  }

  const pinFinishedUpdates = Effect.gen(function* () {
    const all = (yield* downloads.get).state.downloads
    const changed = yield* customModels.modify((config) => {
      const next = (Object.keys(config.added) as HuggingFaceFormModelId[])
        .reduce((current, modelId) => pinnedUpdate(current, modelId, all), config)
      return Effect.succeed([next !== config, next] as const)
    })
    if (changed) yield* settle
  })

  const persistModelChoices = (
    modelId: ModelId,
    choice: DrafterChoice,
    context: Option.Option<ContextChoice>,
    added: Option.Option<readonly [HuggingFaceFormModelId, AddedModelSetting]>,
    vision: Option.Option<VisionChoice> = Option.none(),
  ) =>
    customModels.modify((config) => {
      const withDrafter = withDrafterChoice(config, modelId, choice)
      const withContext = Option.match(context, {
        onNone: () => withDrafter,
        onSome: (value) => withContextChoice(withDrafter, modelId, value),
      })
      const withVision = Option.match(vision, {
        onNone: () => withContext,
        onSome: (value) => withVisionChoice(withContext, modelId, value),
      })
      return Effect.succeed([undefined, {
        ...withVision,
        added: Option.match(added, {
          onNone: () => config.added,
          onSome: ([id, setting]) => ({ ...config.added, [id]: setting }),
        }),
        hidden: config.hidden.filter((hidden) => !sameModelId(hidden, modelId)),
      } satisfies CustomModelsConfig] as const)
    })

  const settle = reconciler.push.pipe(Effect.catchAll((error) => Effect.logWarning(error.message)))

  const pruneDrafters = localModels_.pruneDrafters.pipe(
    Effect.asVoid,
    Effect.catchAll((error) => Effect.logWarning(`Removing unused drafters failed: ${error.message}`)),
  )

  const toMutation = (cause: GeneratedClientError<unknown> | CustomModelMutationError): Effect.Effect<never, CustomModelMutationError> =>
    cause._tag === "InvalidModelReference" || cause._tag === "ModelRepositoryNotFound" || cause._tag === "ModelSourceUnavailable"
      || cause._tag === "LocalModelMutationFailed" || cause._tag === "ModelVersionNotRunnable" || cause._tag === "DrafterNotUsable"
      || cause._tag === "HuggingFaceAccessRequired"
      ? Effect.fail(cause)
      : candidateFailed("model")(cause)

  const rowFor = (modelId: ModelId) => localModels.state.pipe(Effect.map((state) => Option.fromNullable(
    [...state.models, ...state.hidden].find((model): model is LocalModel =>
      sameModelId(model.modelId, modelId) || model.legacyAliases.includes(modelId)),
  )))

  const modelAcquisition = (modelId: ModelId) => Effect.gen(function* () {
    const config = yield* customModels.get
    const related = modelDownloadsFor(modelId, (yield* downloads.get).state.downloads)
    return { config, related }
  })

  const validateFolder = (path: string): Effect.Effect<string, ModelLocationError> => Effect.gen(function* () {
    const trimmed = path.trim()
    if (!isAbsolute(trimmed)) return yield* new InvalidDirectoryPath({ path })
    const folder = normalize(trimmed)
    const info = yield* fs.stat(folder).pipe(Effect.mapError((error) =>
      error._tag === "SystemError" && error.reason === "PermissionDenied"
        ? new DirectoryAccessDenied({ path: folder })
        : new DirectoryNotFound({ path: folder })))
    if (info.type !== "Directory") return yield* new PathNotDirectory({ path: folder })
    yield* fs.readDirectory(folder).pipe(Effect.mapError(() => new DirectoryAccessDenied({ path: folder })))
    return folder
  })

  const endDownloads = (related: readonly RelatedDownload[]) => Effect.forEach(related, ({ download }) =>
    downloadIsActive(download)
      ? downloads.cancel(download.id).pipe(Effect.ignore)
      : downloadHasUnacknowledgedFailure(download)
        ? downloads.acknowledgeFailure(download.id).pipe(Effect.ignore)
        : Effect.void,
  { discard: true })

  const removeAdded = (
    modelId: ModelId,
    addedId: Option.Option<HuggingFaceFormModelId>,
    related: readonly RelatedDownload[],
  ) => Effect.gen(function* () {
    yield* endDownloads(related)
    yield* localModels_.removeFiles(modelId).pipe(
      Effect.catchIf((error) => error._tag === "GeneratedClientRemoteError" && error.status === 404, () => Effect.void),
      Effect.mapError(commandFailed("remove")),
    )
    yield* customModels.modify((current) => Effect.succeed([undefined, {
      ...withVisionChoice(
        withContextChoice(withDrafterChoice(current, modelId, { _tag: "Auto" }), modelId, { _tag: "Auto" }),
        modelId,
        { _tag: "Auto" },
      ),
      added: Option.match(addedId, {
        onNone: () => current.added,
        onSome: (id) => withoutKey(current.added, id),
      }),
      hidden: current.hidden.filter((hidden) => !sameModelId(hidden, modelId)),
    }] as const))
    yield* settle
    yield* pruneDrafters
    return {}
  })

  const commands = CustomModelCommands.of({
    searchHuggingFace: ({ query, limit, cursor }) => icn.search({
      query,
      limit: Option.getOrElse(limit, () => 20),
      cursor,
    }).pipe(
      Effect.catchAll((cause) => candidateFailed(query)(cause).pipe(
        Effect.catchTag("ModelSourceUnavailable", (error) => Effect.fail(
          error.reason === "ServiceUnreachable"
            ? error
            : new ModelSourceUnavailable({
                reason: error.reason,
                message: huggingFaceSearchFailedMessage,
                retryable: error.retryable,
              }),
        )),
      )),
      Effect.map(({ results, nextCursor }) => ({
        nextCursor,
        results: results.flatMap((result) => {
          const repository = Schema.decodeUnknownOption(HuggingFaceRepositoryIdSchema)(result.repository)
          if (Option.isNone(repository)) return []
          return Option.toArray(Schema.decodeUnknownOption(HuggingFaceSearchResultSchema)({
            repository: repository.value,
            commit: result.commit,
            displayName: repositoryDisplayName(repository.value, Option.getOrUndefined(Option.map(result.base, ({ repository }) => repository))),
            uploader: repository.value.split("/")[0],
            ...presentField("developer", result.developer),
            downloads: Option.getOrElse(result.downloads, () => 0),
            gated: result.gated,
            private: result.private,
            ...presentField("versionCount", result.versionCount),
            ...presentField("architecture", Option.filter(result.architecture, (value) => value.length > 0)),
            ...presentField("base", Option.map(result.base, ({ repository, relation }) => ({
              repository,
              relation: baseRelation[relation],
            }))),
          }))
        }),
      })),
    ),

    checkHuggingFace: ({ repository, commit, architecture, restricted, background }) => icn.check({
      repository,
      commit,
      architecture,
      restricted,
      background: Option.fromNullable(background),
    }).pipe(
      Effect.catchAll(candidateFailed(repository)),
      Effect.zip(assessmentsSnapshot),
      Effect.flatMap(([check, snapshot]) => check._tag === "NotAModel"
        ? Effect.succeed<HuggingFaceRepositoryCheck>({ _tag: "NotAModel" })
        : Schema.decodeUnknown(HuggingFaceRepositoryCheckSchema)({
            _tag: "Model",
            ...presentField("architecture", Option.filter(check.architecture, (value) => value.length > 0)),
            ...presentField("variantOf", check.variantOf),
            ...presentField("developer", check.developer),
            ...presentField("base", Option.map(check.base, ({ repository, relation }) => ({
              repository,
              relation: baseRelation[relation],
            }))),
            ...presentField("unsupported", Option.some(check.unsupported).pipe(Option.filter((reasons) => reasons.length > 0),
              Option.map((reasons) => productUnsupportedReasons(reasons, "")))),
            ...presentField("recommended", Option.map(check.recommended, (version) => ({
              label: version.label,
              modelId: version.modelId,
              sizeBytes: version.sizeBytes,
              downloadBytes: version.downloadBytes,
              assessment: Schema.encodeSync(LocalModelAssessmentSchema)(projectAssessment(snapshot, version.assessment)),
            }))),
          }).pipe(Effect.orDie)),
    ),

    inspectCandidate: inspect,

    inspectCandidateResult: (reference) => inspect(reference).pipe(
      Stream.filterMap((update) => update._tag === "Inspected" ? Option.some(update.inspection) : Option.none()),
      Stream.runHead,
      Effect.flatMap(Option.match({
        onNone: () => Effect.fail(new ModelSourceUnavailable({
          reason: "Unreadable",
          message: `The inspection of ${reference} ended without a result.`,
          retryable: true,
        })),
        onSome: Effect.succeed,
      })),
    ),

    listDrafterCandidates,

    listContextRungs,

    addHuggingFaceModel: ({ repository, revision, version, drafter, context = Option.none(), vision = Option.none(), force }) => Effect.gen(function* () {
      const reference = Option.match(version, { onNone: () => repository, onSome: (quant) => `${repository}:${quant}` })
      const native = yield* icn.inspect({ _tag: "HuggingFace", repository, revision: Option.getOrElse(revision, () => "main") })
        .pipe(Effect.catchAll(candidateFailed(reference)))
      const inspection = yield* productInspection(native, { file: Option.none(), quant: version }, reference)
      if (Option.isSome(inspection.unsupportedArchitecture)) {
        return yield* new ModelVersionNotRunnable({
          reference,
          version: Option.getOrElse(inspection.selectedVersion, () => repository),
          verdict: { _tag: "Unsupported", reasons: inspection.unsupportedArchitecture.value },
        })
      }
      const selected = inspection.versions.find(({ label }) => Option.contains(inspection.selectedVersion, label))
      if (selected === undefined) {
        return yield* new InvalidModelReference({ reference, message: "Name a version: owner/repository:QUANT." })
      }
      const source = inspection.source
      if (source._tag !== "HuggingFace") return yield* new InvalidModelReference({ reference, message: "Not a Hugging Face repository." })
      const assessment = Option.getOrUndefined(selected.assessment)
      if (assessment?._tag === "Unsupported") {
        return yield* new ModelVersionNotRunnable({
          reference, version: selected.label, verdict: { _tag: "Unsupported", reasons: assessment.reasons },
        })
      }
      const requestedContext = Option.getOrElse(context, (): ContextChoice => ({ _tag: "Auto" }))
      const requestedVision = Option.getOrElse(vision, (): VisionChoice => ({ _tag: "Auto" }))
      const includeProjector = requestedVision._tag !== "Disabled"
      if (requestedContext._tag === "Auto" && includeProjector && !force) {
        if (assessment === undefined) {
          return yield* new LocalModelMutationFailed({
            code: "assessment_failed",
            message: `Magnitude couldn't assess ${selected.label} on this computer. Download it anyway with --force.`,
            retryable: true,
          })
        }
        if (assessment._tag === "DoesNotFit") {
          return yield* new ModelVersionNotRunnable({
            reference,
            version: selected.label,
            verdict: {
              _tag: "DoesNotFit",
              deficitBytes: assessment.deficitBytes,
              tightFitContextTokens: Option.map(assessment.tightFitContext, ({ tokens }) => tokens),
            },
          })
        }
      }
      const existing = Option.flatMap(selected.onThisComputer, Schema.decodeUnknownOption(ModelIdSchema))
      const modelId = Option.getOrElse(existing, () => selected.modelId)
      const hfId = Option.orElse(
        Option.flatMap(existing, Schema.decodeUnknownOption(HuggingFaceFormModelIdSchema)),
        () => Schema.decodeUnknownOption(HuggingFaceFormModelIdSchema)(selected.modelId),
      )
      if (Option.isNone(hfId)) {
        return yield* new InvalidModelReference({ reference, message: "Selected version does not have a Hugging Face ID." })
      }
      const candidate = {
        _tag: "Candidate",
        source,
        files: selected.files,
        ...(includeProjector && Option.isSome(inspection.projector) ? { projector: inspection.projector.value } : {}),
        ...(requestedContext._tag === "Fixed" ? { context: requestedContext } : {}),
      } satisfies DrafterTarget
      if (requestedContext._tag === "Auto" && !includeProjector && !force) {
        const rungsResponse = yield* listContextRungs(candidate)
        if (Option.isNone(rungsResponse.autoRung)) {
          return yield* new ModelVersionNotRunnable({
            reference,
            version: selected.label,
            verdict: {
              _tag: "DoesNotFit",
              deficitBytes: Option.getOrElse(rungsResponse.autoShortfallBytes, () => 0),
              tightFitContextTokens: Option.fromNullable(rungsResponse.rungs.find((rung) => rung.fits)?.tokens),
            },
          })
        }
      }
      const target: DrafterTarget = Option.isSome(existing)
        ? { _tag: "Model", modelId, ...(requestedVision._tag === "Disabled" ? { vision: requestedVision } : {}) }
        : candidate
      const chosen = yield* (drafter._tag === "Auto" && force
        ? chooseDrafter(target, drafter).pipe(
            Effect.catchIf(
              (error) => error._tag === "ModelSourceUnavailable" && error.reason !== "ServiceUnreachable",
              (error) => Effect.logWarning(
                `Skipping automatic drafter selection for ${reference} (--force): ${error.message}`,
              ).pipe(Effect.as(Option.none<DrafterCandidate>())),
            ),
          )
        : chooseDrafter(target, drafter))
      if (requestedContext._tag === "Fixed") {
        const selectedDrafter = Option.getOrUndefined(chosen)
        const candidateDrafter = selectedDrafter?.verdict._tag === "Bound"
          ? { drafter: { reference: selectedDrafter.reference, method: selectedDrafter.verdict.method } }
          : {}
        const { rungsResponse, matched } = yield* resolveContextRung(
          { ...candidate, ...candidateDrafter },
          requestedContext.tokens,
          { allowUnfit: force },
        )
        if (!matched.fits && !force) {
          return yield* new ModelVersionNotRunnable({
            reference,
            version: selected.label,
            verdict: {
              _tag: "DoesNotFit",
              deficitBytes: Option.getOrElse(matched.shortfallBytes, () => 0),
              tightFitContextTokens: Option.fromNullable(rungsResponse.rungs.find((rung) => rung.fits)?.tokens),
            },
          })
        }
      }
      const added = Option.isSome(existing)
        ? Option.none()
        : Option.some([hfId.value, {
            revision: source.commit,
            projector: Option.map(inspection.projector, ({ path }) => path),
          } satisfies AddedModelSetting] as const)
      yield* persistModelChoices(modelId, persistedChoice(drafter, chosen, Option.none()), context, added, vision)
      yield* settle
      const drafterDownloadStarted = Option.isSome(added)
        ? yield* downloads.start(modelId, Option.none()).pipe(Effect.as(false))
        : yield* Option.match(chosen, { onNone: () => Effect.succeed(false), onSome: (value) => startDrafterOnly(modelId, value) })
      return {
        modelId: hfId.value,
        version: selected.label,
        drafter: chosen,
        outcome: Option.isSome(existing) ? "AlreadyOnThisComputer" as const : "Started" as const,
        drafterDownloadStarted,
      }
    }).pipe(Effect.catchAll(toMutation)),

    /** Unified: works on EVERY model (including recommended Explore models). */
    setModelDrafter: (requested, drafter) => Effect.gen(function* () {
      const row = yield* rowFor(requested)
      if (Option.isNone(row)) return yield* notFound(requested)
      const modelId = row.value.modelId
      const { chosen, withheldReason: candidateWithheld } = yield* chooseDrafterWithReason({ _tag: "Model", modelId }, drafter)
      const recommended = Option.map(row.value.recommendedDrafter, ({ reference }) => reference)
      yield* customModels.modify((config) => Effect.succeed([undefined,
        withDrafterChoice(config, modelId, persistedChoice(drafter, chosen, recommended))] as const))
      yield* settle
      const drafterDownloadStarted = yield* Option.match(chosen, {
        onNone: () => Effect.succeed(false),
        onSome: (value) => startDrafterOnly(modelId, value),
      })
      const withheldReason = Option.isNone(chosen) && drafter._tag === "Auto"
        ? (candidateWithheld ?? row.value.drafterWithheldReason)
        : undefined
      return {
        drafter: chosen,
        drafterDownloadStarted,
        ...(withheldReason !== undefined ? { withheldReason } : {}),
      }
    }).pipe(Effect.catchAll(toMutation)),

    /** Unified: sets or resets a model's context window (Auto or Fixed rung in tokens). */
    setModelContext: (requested, context) => Effect.gen(function* () {
      const row = yield* rowFor(requested)
      if (Option.isNone(row)) return yield* notFound(requested)
      const modelId = row.value.modelId
      if (context._tag === "Fixed") {
        const { matched } = yield* resolveContextRung({ _tag: "Model", modelId }, context.tokens)
        if (!matched.fits) {
          return yield* new LocalModelMutationFailed({
            code: "context_does_not_fit",
            message: "That context size needs more memory than this computer can provide.",
            retryable: false,
          })
        }
      }
      yield* customModels.modify((config) => Effect.succeed([undefined,
        withContextChoice(config, modelId, context)] as const))
      yield* settle
      return { context }
    }).pipe(Effect.catchAll(toMutation)),

    /** Enables or disables a model's vision projector; fetches the projector on demand if skipped at download time. */
    setModelVision: (requested, vision) => Effect.gen(function* () {
      const row = yield* rowFor(requested)
      if (Option.isNone(row)) return yield* notFound(requested)
      const modelId = row.value.modelId
      const { config, related } = yield* modelAcquisition(modelId)
      if (vision._tag === "Disabled") {
        const projectorDownload = currentDownload(related, "Projector")
        if (Option.isSome(projectorDownload) && downloadIsActive(projectorDownload.value)) {
          yield* downloads.cancel(projectorDownload.value.id).pipe(Effect.ignore)
        }
      }
      yield* customModels.modify((current) => Effect.succeed([undefined,
        withVisionChoice(current, modelId, vision)] as const))
      yield* settle
      let projectorDownloadStarted = false
      if (vision._tag === "Auto" && Option.isNone(row.value.projectorBytes) && localModelIsInstalled(row.value)) {
        const added = addedModel(config, modelId)
        const hasDeclaredProjector = Option.exists(added, ([, setting]) => Option.isSome(setting.projector))
          || Option.exists(row.value.explore, (e) => Option.isSome(e.projector))
        if (hasDeclaredProjector) {
          const started = yield* downloads.start(modelId, Option.some("Projector")).pipe(
            Effect.catchAll(() => Effect.succeed(Option.none())),
          )
          projectorDownloadStarted = Option.isSome(started)
        }
      }
      return { vision, projectorDownloadStarted }
    }).pipe(Effect.catchAll(toMutation)),

    getModelSampling: (requested) => Effect.gen(function* () {
      const row = yield* rowFor(requested)
      if (Option.isNone(row)) return yield* notFound(requested)
      const config = yield* customModels.get
      return { sampling: configuredSamplingDefaults(config, row.value.modelId) }
    }).pipe(Effect.catchAll(toMutation)),

    setModelSampling: (requested, sampling) => Effect.gen(function* () {
      const row = yield* rowFor(requested)
      if (Option.isNone(row)) return yield* notFound(requested)
      const modelId = row.value.modelId
      yield* customModels.modify((config) => Effect.succeed([undefined,
        withSamplingDefaults(config, modelId, sampling)] as const))
      yield* reconciler.push
      return { sampling }
    }).pipe(Effect.catchAll(toMutation)),

    setModelImageTokens: (requested, tokens) => Effect.gen(function* () {
      const row = yield* rowFor(requested)
      if (Option.isNone(row)) return yield* notFound(requested)
      const modelId = row.value.modelId
      yield* customModels.modify((config) => Effect.succeed([undefined,
        withImageTokens(config, modelId, tokens)] as const))
      yield* settle
      return { imageTokens: tokens }
    }).pipe(Effect.catchAll(toMutation)),

    hide: (requested) => Effect.gen(function* () {
      const row = yield* rowFor(requested)
      const modelId = Option.match(row, { onNone: () => requested, onSome: (r) => r.modelId })
      if (Option.isNone(row) || Option.isNone(row.value.origin)) return yield* notFound(modelId)
      yield* customModels.modify((current) => Effect.succeed([undefined, isHidden(current, modelId)
        ? current
        : { ...current, hidden: [...current.hidden, modelId] }] as const))
      yield* settle
    }),

    unhide: (requested) => Effect.gen(function* () {
      const row = yield* rowFor(requested)
      const modelId = Option.match(row, { onNone: () => requested, onSome: (r) => r.modelId })
      yield* customModels.modify((config) => Effect.succeed([undefined, {
        ...config,
        hidden: config.hidden.filter((hidden) => !sameModelId(modelId, hidden)),
      }] as const))
      yield* settle
    }),

    addFolder: (path) => validateFolder(path).pipe(
      Effect.flatMap((folder) => customModels.modify((config) => Effect.succeed([undefined, config.paths.includes(folder)
        ? config
        : { ...config, paths: [...config.paths, folder] }] as const))),
      Effect.zipRight(reconciler.push),
    ),

    removeFolder: (path) => Effect.gen(function* () {
      const trimmed = path.trim()
      if (!isAbsolute(trimmed)) return yield* new InvalidDirectoryPath({ path })
      const folder = normalize(trimmed)
      yield* customModels.modify((config) => Effect.succeed([undefined, {
        ...config,
        paths: config.paths.filter((existing) => existing !== folder && existing !== trimmed),
      }] as const))
      yield* reconciler.push
    }),

    setLocationEnabled: (kind, enabled) => customModels.modify((config) => Effect.succeed([undefined,
      withLocationEnabled(config, kind, enabled)] as const)).pipe(Effect.zipRight(reconciler.push)),

    listLocations: customModels.get.pipe(Effect.flatMap(locations.list)),

    remove: (modelId) => Effect.gen(function* () {
      const { config, related } = yield* modelAcquisition(modelId)
      const added = addedModel(config, modelId)
      const row = yield* rowFor(modelId)
      const managed = Option.isSome(added) || Option.exists(row, ({ origin }) => Option.exists(origin, (o) => o._tag === "Added"))
      if (!managed) {
        if (Option.isNone(row) || Option.isNone(row.value.origin)) return yield* notFound(modelId)
        yield* endDownloads(related)
        yield* customModels.modify((current) => Effect.succeed([undefined, isHidden(current, modelId)
          ? current
          : { ...current, hidden: [...current.hidden, modelId] }] as const))
        yield* settle
        return {}
      }
      return yield* removeAdded(modelId, Option.map(added, ([id]) => id), related)
    }),

    /** Unified sync: installs uninstalled Explore models, resumes/retries added models, fetches updates or missing drafters. */
    sync: (modelId, context = Option.none(), vision = Option.none()) => Effect.gen(function* () {
      const row = yield* rowFor(modelId)
      const { config, related } = yield* modelAcquisition(modelId)
      const added = Option.isSome(addedModel(config, modelId))
      const sourceState = yield* sources.state
      const exploreEntry = sourceState.exploreModels.find(({ id }) => id === modelId)

      // Uninstalled Explore model: validate optional context & vision override or refuse if Auto DoesNotFit,
      // then atomically persist added + context + vision choices & start unified download.
      if (!added && Option.isSome(row) && Option.isNone(row.value.origin) && exploreEntry !== undefined) {
        const requestedContext = Option.getOrElse(context, (): ContextChoice => ({ _tag: "Auto" }))
        const requestedVision = Option.getOrElse(vision, (): VisionChoice => ({ _tag: "Auto" }))
        const modelTarget: ContextTarget = {
          _tag: "Model",
          modelId,
          ...(requestedVision._tag === "Disabled" ? { vision: requestedVision } : {}),
        }
        if (requestedContext._tag === "Fixed") {
          const { rungsResponse, matched } = yield* resolveContextRung(modelTarget, requestedContext.tokens)
          if (!matched.fits) {
            return yield* new ModelVersionNotRunnable({
              reference: modelId,
              version: row.value.presentation.variantLabel,
              verdict: {
                _tag: "DoesNotFit",
                deficitBytes: Option.getOrElse(matched.shortfallBytes, () => 0),
                tightFitContextTokens: Option.fromNullable(rungsResponse.rungs.find((rung) => rung.fits)?.tokens),
              },
            })
          }
        } else if (requestedVision._tag === "Disabled") {
          const rungsResponse = yield* listContextRungs(modelTarget).pipe(
            Effect.mapError((error) => error._tag === "ModelSourceUnavailable"
              ? new LocalModelMutationFailed({ code: "assessment_failed", message: error.message, retryable: true })
              : new LocalModelMutationFailed({ code: "assessment_failed", message: "Could not assess model without vision.", retryable: true })),
          )
          if (Option.isNone(rungsResponse.autoRung)) {
            return yield* new ModelVersionNotRunnable({
              reference: modelId,
              version: row.value.presentation.variantLabel,
              verdict: {
                _tag: "DoesNotFit",
                deficitBytes: Option.getOrElse(rungsResponse.autoShortfallBytes, () => 0),
                tightFitContextTokens: Option.fromNullable(rungsResponse.rungs.find((rung) => rung.fits)?.tokens),
              },
            })
          }
        } else {
          const serving = row.value.servingState
          if (serving._tag === "Assessed" && serving.assessment._tag === "DoesNotFit") {
            return yield* new ModelVersionNotRunnable({
              reference: modelId,
              version: row.value.presentation.variantLabel,
              verdict: {
                _tag: "DoesNotFit",
                deficitBytes: serving.assessment.deficitBytes,
                tightFitContextTokens: Option.map(serving.assessment.tightFitContext, ({ tokens }) => tokens),
              },
            })
          }
        }
        const setting: AddedModelSetting = {
          revision: exploreEntry.source.quant.revision,
          projector: Option.map(exploreEntry.source.quant.projector, ({ path }) => path),
        }
        yield* customModels.modify((current) => {
          const withCtx = Option.match(context, {
            onNone: () => current,
            onSome: (value) => withContextChoice(current, exploreEntry.id, value),
          })
          const updated = Option.match(vision, {
            onNone: () => withCtx,
            onSome: (value) => withVisionChoice(withCtx, exploreEntry.id, value),
          })
          return Effect.succeed([undefined, {
            ...updated,
            added: { ...updated.added, [exploreEntry.id]: setting },
            hidden: updated.hidden.filter((hidden) => !sameModelId(hidden, modelId)),
          }] as const)
        })
        yield* settle
        const started = yield* downloads.start(modelId, Option.none())
        return Option.isSome(started)
          ? { outcome: "Installing" as const }
          : { outcome: "AlreadyCurrent" as const }
      }

      if (Option.isNone(row) && !added) return yield* notFound(modelId)
      const isAdded = added || Option.exists(row, (r) => Option.exists(r.origin, (o) => o._tag === "Added"))
      const attached = Option.flatMap(row, ({ drafter }) => drafter)
      const acquisition = Option.map(row, ({ acquisitionState }) => acquisitionState._tag)
      const targetDownload = currentDownload(related, "Target")
      const targetActive = Option.exists(targetDownload, downloadIsActive)
      const current = { outcome: "AlreadyCurrent" as LocalModelSyncOutcome }
      if (targetActive) {
        const installed = Option.exists(row, localModelIsInstalled)
        if (installed && !Option.exists(targetDownload, (download) => Option.isSome(transferProgress(download)))) {
          return current
        }
        return { outcome: installed ? "Updating" as const : "Installing" as const }
      }
      const targetMissing = isAdded
        && Option.match(acquisition, { onNone: () => true, onSome: (tag) => tag === "NotInstalled" || tag === "InstallFailed" })
      if (targetMissing) {
        return Option.isSome(yield* downloads.start(modelId, Option.none())) ? { outcome: "Installing" as const } : current
      }
      const updateCommit = Option.flatMap(Option.fromNullable(sourceState.localModels.find(({ id }) => id === modelId)),
        ({ source }) => source.updateCommit)
      if (isAdded
        && Option.isSome(updateCommit)
        && Option.exists(acquisition, (tag) => tag === "UpdateAvailable" || tag === "UpdateFailed")) {
        yield* downloads.start(modelId, Option.some("Update"))
        return { outcome: "Updating" as const }
      }
      if (Option.exists(currentDownload(related, "Projector"), (download) => Option.isSome(transferProgress(download)))) {
        return { outcome: "Updating" as const }
      }
      const drafterUpdate = Option.exists(attached, ({ updateAvailable }) => updateAvailable)
      const drafterMissing = Option.exists(attached, ({ availability }) => availability._tag === "DownloadFailed")
      const drafterDownload = currentDownload(related, "Drafter")
      const drafterActive = Option.exists(drafterDownload, downloadIsActive)
      if (drafterActive) {
        return Option.exists(drafterDownload, (download) => Option.isSome(transferProgress(download)))
          ? { outcome: drafterUpdate ? "Updating" as const : "DownloadingDrafter" as const }
          : current
      }
      if (!drafterUpdate && !drafterMissing) return current
      const started = Option.isSome(yield* downloads.start(modelId, Option.some("Drafter")))
      return started ? { outcome: drafterUpdate ? "Updating" as const : "DownloadingDrafter" as const } : current
    }).pipe(Effect.mapError((cause) =>
      cause._tag === "LocalModelMutationFailed" || cause._tag === "ModelVersionNotRunnable"
        ? cause
        : commandFailed("sync")(cause as GeneratedClientError<unknown> | ModelCandidateError),
    )),

    downloadPart: (modelId, part) => downloads.start(modelId, Option.some(part)).pipe(
      Effect.map((download) => ({ started: Option.isSome(download) })),
      Effect.mapError(commandFailed("download_part")),
    ),

    cancelSync: (modelId) => Effect.gen(function* () {
      const { config, related } = yield* modelAcquisition(modelId).pipe(Effect.mapError(commandFailed("cancel")))
      const added = addedModel(config, modelId)
      const installed = Option.exists(yield* rowFor(modelId), localModelIsInstalled)
      if (Option.isSome(added) && !installed && Option.exists(currentDownload(related, "Target"), downloadIsActive)) {
        return yield* removeAdded(modelId, Option.some(added.value[0]), related)
      }
      yield* Effect.forEach(related.filter(({ download }) => downloadIsActive(download)), ({ download }) =>
        downloads.cancel(download.id), { discard: true }).pipe(Effect.mapError(commandFailed("cancel")))
      return {}
    }),

    acknowledgeSyncFailure: (modelId) => modelAcquisition(modelId).pipe(
      Effect.flatMap(({ related }) => Effect.forEach(
        related.filter(({ download }) => downloadHasUnacknowledgedFailure(download)),
        ({ download }) => downloads.acknowledgeFailure(download.id),
        { discard: true },
      )),
      Effect.mapError(commandFailed("acknowledge")),
      Effect.as({}),
    ),
  })

  yield* downloads.changes.pipe(
    Stream.runForEach(() => pinFinishedUpdates.pipe(Effect.catchAll((error) => Effect.logWarning(
      `Unable to pin a finished update: ${error.message}`,
    )))),
    Effect.forkScoped,
  )

  // One-time boundary migration & continuous label canonicalization for stored references in config.json.
  const migrateReferences = Effect.gen(function* () {
    const [{ models, hidden }, { legacyAliases, legacyDrafterAliases }] = yield* Effect.all([
      localModels.state,
      sources.state,
    ])
    const allModels = [...models, ...hidden]
    const decodeId = Schema.decodeUnknownOption(ModelIdSchema)
    const canonical = (raw: string): Option.Option<ModelId> => {
      const mapped = legacyAliases.get(raw)
      if (mapped !== undefined) return Option.some(mapped)
      const resolved = canonicalLocalModelId(allModels, raw)
      return decodeId(resolved)
    }
    const canonicalDrafter = (alias: string): Option.Option<DrafterReference> =>
      Option.fromNullable(legacyDrafterAliases.get(alias))
    const changed = yield* customModels.modify((config) => {
      const next = withCanonicalReferences(config, canonical, canonicalDrafter)
      return Effect.succeed([next !== config, next] as const)
    })
    if (changed) yield* settle
  }).pipe(
    Effect.catchAll((error) => Effect.logWarning(`Unable to migrate stored model references: ${error.message}`)),
  )

  yield* migrateReferences
  yield* localModels.changes.pipe(
    Stream.runForEach(() => migrateReferences),
    Effect.forkScoped,
  )
  return commands
}))

export const CustomModelCommandsLive = makeCustomModelCommandsLive()

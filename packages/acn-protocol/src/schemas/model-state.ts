import { Option, Schema } from "effect"
import {
  ModelFamilyIdSchema,
  ProviderIdSchema,
  ProviderModelIdSchema,
  ReasoningEffortSchema,
} from "./model-ids"
import { FSM } from "@magnitudedev/utils"
import { HuggingFaceAccessSchema } from "./hugging-face"

const { defineFSM } = FSM

const NonNegativeSafeInteger = Schema.Number.pipe(
  Schema.int(),
  Schema.nonNegative(),
  Schema.lessThanOrEqualTo(Number.MAX_SAFE_INTEGER),
)
const PositiveSafeInteger = NonNegativeSafeInteger.pipe(Schema.positive())
const FiniteNonNegative = Schema.Number.pipe(Schema.finite(), Schema.nonNegative())
const NonEmptyString = Schema.String.pipe(Schema.minLength(1))
const containsControlCharacter = (value: string) => /[\u0000-\u001f\u007f-\u009f]/u.test(value)

const isRealIsoCalendarDate = (value: string): boolean => {
  const match = /^(\d{4})-(\d{2})-(\d{2})$/.exec(value)
  if (match === null) return false
  const year = Number(match[1])
  const month = Number(match[2])
  const day = Number(match[3])
  const leapYear = year % 4 === 0 && (year % 100 !== 0 || year % 400 === 0)
  const daysInMonth = [31, leapYear ? 29 : 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
  return year >= 1 && month >= 1 && month <= 12 && day >= 1 && day <= daysInMonth[month - 1]!
}

export const ModelReleaseDateSchema = Schema.String.pipe(
  Schema.filter(isRealIsoCalendarDate, { message: () => "model release date must be a real YYYY-MM-DD calendar date" }),
  Schema.brand("ModelReleaseDate"),
)
export type ModelReleaseDate = typeof ModelReleaseDateSchema.Type

export const SlotIdSchema = Schema.Literal("primary", "secondary").pipe(Schema.brand("SlotId"))
export type SlotId = typeof SlotIdSchema.Type

export const PRIMARY_SLOT_ID = SlotIdSchema.make("primary")
export const SECONDARY_SLOT_ID = SlotIdSchema.make("secondary")
export const MODEL_SLOT_IDS = [PRIMARY_SLOT_ID, SECONDARY_SLOT_ID] as const

export const LocalInferenceAcceleratorIdSchema = Schema.String.pipe(
  Schema.minLength(1),
  Schema.maxLength(512),
  Schema.brand("LocalInferenceAcceleratorId"),
)
export type LocalInferenceAcceleratorId = typeof LocalInferenceAcceleratorIdSchema.Type

export const LocalInferenceMemoryDomainIdSchema = Schema.String.pipe(
  Schema.minLength(1),
  Schema.maxLength(512),
  Schema.brand("LocalInferenceMemoryDomainId"),
)
export type LocalInferenceMemoryDomainId = typeof LocalInferenceMemoryDomainIdSchema.Type

/** Stable identity of one inference execution device, including the host CPU. */
export const LocalInferenceDeviceIdSchema = Schema.String.pipe(
  Schema.minLength(1),
  Schema.maxLength(512),
  Schema.brand("LocalInferenceDeviceId"),
)
export type LocalInferenceDeviceId = typeof LocalInferenceDeviceIdSchema.Type

export const LocalInferenceBackendSchema = Schema.Literal("cpu", "metal", "cuda", "vulkan")
export type LocalInferenceBackend = typeof LocalInferenceBackendSchema.Type

export const GpuInterconnectSchema = Schema.Literal("nvlink", "pcie_p2p", "pcie")
export type GpuInterconnect = typeof GpuInterconnectSchema.Type

export const ModelMeshPlacementSchema = Schema.Struct({
  gpuCount: PositiveSafeInteger,
  devices: Schema.optionalWith(Schema.Array(LocalInferenceDeviceIdSchema), { default: () => [] }),
  splitPercents: Schema.optionalWith(Schema.Array(Schema.Number.pipe(Schema.int(), Schema.between(0, 100))), { default: () => [] }),
  gpuSplitBytes: Schema.optionalWith(Schema.Array(NonNegativeSafeInteger), { default: () => [] }),
  interconnect: Schema.optional(GpuInterconnectSchema),
  singleGpuReason: Schema.optional(NonEmptyString),
})
export type ModelMeshPlacement = typeof ModelMeshPlacementSchema.Type

export const PercentageSchema = Schema.Number.pipe(Schema.int(), Schema.between(0, 100))
export type Percentage = typeof PercentageSchema.Type

export const ModelFailureSchema = Schema.Struct({
  code: NonEmptyString,
  message: NonEmptyString,
  retryable: Schema.Boolean,
})
export type ModelFailure = typeof ModelFailureSchema.Type

/** Which memory domain could not admit a model load. */
export const MemoryShortageDomainSchema = Schema.Literal("gpu_memory", "system_memory", "storage")
export type MemoryShortageDomain = typeof MemoryShortageDomainSchema.Type

/** Why a model that fits the machine could not be given its memory. */
export const MemoryShortageSchema = Schema.Union(
  /** Memory that cannot be moved is in the way. `availableBytes` is what a load may claim. */
  Schema.TaggedStruct("Blocked", {
    requiredBytes: NonNegativeSafeInteger,
    availableBytes: NonNegativeSafeInteger,
    domain: Schema.optional(MemoryShortageDomainSchema),
  }),
)
export type MemoryShortage = typeof MemoryShortageSchema.Type

export const MemoryShortageModelInstanceFailureSchema = Schema.TaggedStruct("MemoryShortage", {
  code: Schema.Literal("memory_shortage"),
  message: Schema.String,
  retryable: Schema.Boolean,
  shortage: MemoryShortageSchema,
})
export type MemoryShortageModelInstanceFailure =
  typeof MemoryShortageModelInstanceFailureSchema.Type

export const ModelInstanceFailureSchema = Schema.Union(
  ModelFailureSchema,
  MemoryShortageModelInstanceFailureSchema,
)
export type ModelInstanceFailure = typeof ModelInstanceFailureSchema.Type

// =============================================================================
// Local model runtime facts and presentation
// =============================================================================

export const ModelVariantLabelSchema = NonEmptyString.pipe(Schema.brand("ModelVariantLabel"))
export type ModelVariantLabel = typeof ModelVariantLabelSchema.Type

export const formatModelDisplayName = (
  displayName: string,
  variantLabel: Option.Option<ModelVariantLabel>,
): string => Option.match(variantLabel, {
  onNone: () => displayName,
  onSome: (label) => `${displayName} (${label})`,
})

export const ModelLoadDeviceSchema = Schema.Struct({
  deviceId: LocalInferenceDeviceIdSchema,
  backend: LocalInferenceBackendSchema,
})
export type ModelLoadDevice = typeof ModelLoadDeviceSchema.Type

export const ModelLoadPlanSchema = Schema.Struct({
  contextWindowTokens: PositiveSafeInteger,
  /** Startup peak claim in the selected device's allocation domain; excludes context growth. */
  requiredMemoryBytes: NonNegativeSafeInteger,
  device: ModelLoadDeviceSchema,
  devices: Schema.optional(Schema.Array(ModelLoadDeviceSchema)),
})
export type ModelLoadPlan = typeof ModelLoadPlanSchema.Type

/** A memory domain holding an expert bank, and the bank's bytes there. */
export const StreamingTierStatusSchema = Schema.Struct({
  memoryDomainId: LocalInferenceMemoryDomainIdSchema,
  bytes: NonNegativeSafeInteger,
})
export type StreamingTierStatus = typeof StreamingTierStatusSchema.Type

/**
 * A holding's finished resize, in its units (slots, records or host slots), at `atUnixMs` (Unix
 * epoch milliseconds): shrunk by `by` to `to` as memory grew short, or grown by `by` from `from`
 * into free memory. The service's contract owns its shape: each changes its size by at least one.
 */
export const StreamingResizeSchema = Schema.Union(
  Schema.TaggedStruct("Shrank", {
    to: NonNegativeSafeInteger,
    by: PositiveSafeInteger,
    atUnixMs: NonNegativeSafeInteger,
  }),
  Schema.TaggedStruct("Grew", {
    from: NonNegativeSafeInteger,
    by: PositiveSafeInteger,
    atUnixMs: NonNegativeSafeInteger,
  }),
)
export type StreamingResize = typeof StreamingResizeSchema.Type

/**
 * A stored table (an n-gram table) an expert bank holds beside its experts: the records its slots
 * use now, between the floor and ceiling it resizes within (bounds the service's contract owns);
 * their bytes; and its last resize.
 */
export const StreamingTableStatusSchema = Schema.Struct({
  records: NonNegativeSafeInteger,
  floorRecords: NonNegativeSafeInteger,
  ceilingRecords: PositiveSafeInteger,
  bytes: NonNegativeSafeInteger,
  lastResize: Schema.optionalWith(StreamingResizeSchema, { as: "Option", exact: true }),
})
export type StreamingTableStatus = typeof StreamingTableStatusSchema.Type

/**
 * A discrete device's host-RAM tier in its memory domain, holding cold experts exclusive of the
 * bank: its host slots now (each an expert of every streamed layer) up to its ceiling, the host
 * memory its records take, and its last resize.
 */
export const StreamingHostStatusSchema = Schema.Struct({
  memoryDomainId: LocalInferenceMemoryDomainIdSchema,
  slots: NonNegativeSafeInteger,
  ceilingSlots: NonNegativeSafeInteger,
  bytes: NonNegativeSafeInteger,
  lastResize: Schema.optionalWith(StreamingResizeSchema, { as: "Option", exact: true }),
})
export type StreamingHostStatus = typeof StreamingHostStatusSchema.Type

/**
 * Where an elastic expert bank's routed experts are: the experts of each routed layer it holds
 * (its slots), between its floor and its ceiling, at most every expert (bounds the service's
 * contract owns); its bytes in each memory domain (device memory first); on a discrete device, the
 * host-RAM tier holding cold experts it does not; the bytes of the experts in neither, read from
 * disk on demand; the stored tables it holds beside them; and its experts' last resize.
 */
export const ModelStreamingStatusSchema = Schema.Struct({
  experts: PositiveSafeInteger,
  slots: NonNegativeSafeInteger,
  floorSlots: NonNegativeSafeInteger,
  ceilingSlots: NonNegativeSafeInteger,
  tiers: Schema.Array(StreamingTierStatusSchema),
  host: Schema.optionalWith(StreamingHostStatusSchema, { as: "Option", exact: true }),
  diskBytes: NonNegativeSafeInteger,
  tables: Schema.Array(StreamingTableStatusSchema),
  lastResize: Schema.optionalWith(StreamingResizeSchema, { as: "Option", exact: true }),
})
export type ModelStreamingStatus = typeof ModelStreamingStatusSchema.Type

/** The places granted to a load's prompt groups now, at most the most they may take. */
export const PromptGroupPlacesSchema = Schema.Struct({
  held: PositiveSafeInteger,
  capacity: PositiveSafeInteger,
})
export type PromptGroupPlaces = typeof PromptGroupPlacesSchema.Type

export const ModelInstanceAllocationSchema = Schema.Struct({
  contextWindowTokens: PositiveSafeInteger,
  memoryDomains: Schema.Array(Schema.Struct({
    memoryDomainId: LocalInferenceMemoryDomainIdSchema,
    modelBytes: NonNegativeSafeInteger,
    contextBytes: NonNegativeSafeInteger,
    computeBytes: NonNegativeSafeInteger,
    auxiliaryBytes: NonNegativeSafeInteger,
  })),
  promptGroupPlaces: PromptGroupPlacesSchema,
  /** Absent for a load without an elastic expert bank. */
  streaming: Schema.optionalWith(ModelStreamingStatusSchema, { as: "Option", exact: true }),
})
export type ModelInstanceAllocation = typeof ModelInstanceAllocationSchema.Type

export const ModelStoppingAllocationSchema = Schema.Union(
  Schema.TaggedStruct("Planned", {
    allocation: Schema.optionalWith(ModelLoadPlanSchema, { as: "Option", exact: true }),
  }),
  Schema.TaggedStruct("Resident", {
    allocation: ModelInstanceAllocationSchema,
  }),
)
export type ModelStoppingAllocation = typeof ModelStoppingAllocationSchema.Type

/** Curated model family/ladder grouping ID in Explore (e.g. `qwen3.6-35b-a3b`). */
export const ExploreGroupIdSchema = NonEmptyString.pipe(
  Schema.filter((value) => value !== "hf"
    && !value.includes(":")
    && !value.includes("/")
    && !value.includes("\\")
    && !containsControlCharacter(value)
    && value !== "."
    && value !== ".."
    && value.normalize("NFC") === value, {
    message: () => "explore group ID must contain one identity component",
  }),
  Schema.brand("ExploreGroupId"),
)
export type ExploreGroupId = typeof ExploreGroupIdSchema.Type

export const HuggingFaceRepositoryIdSchema = NonEmptyString.pipe(
  Schema.filter((value) => {
    const components = value.split("/")
    return components.length === 2 && components.every((component) => component.length > 0
      && component !== "."
      && component !== ".."
      && !component.includes("\\")
      && !containsControlCharacter(component)
      && component.normalize("NFC") === component)
  }, { message: () => "Hugging Face repository ID must be owner/repository" }),
  Schema.brand("HuggingFaceRepositoryId"),
)
export type HuggingFaceRepositoryId = typeof HuggingFaceRepositoryIdSchema.Type

export const HuggingFaceArtifactSelectorSchema = NonEmptyString.pipe(
  Schema.filter((value) => !value.startsWith("/")
    && value.toLowerCase().endsWith(".gguf")
    && value.split("/").every((component) => component.length > 0
      && component !== "."
      && component !== ".."
      && !component.includes("\\")
      && !containsControlCharacter(component)
      && component.normalize("NFC") === component), {
    message: () => "Hugging Face artifact selector must be a normalized repository-relative GGUF path",
  }),
  Schema.brand("HuggingFaceArtifactSelector"),
)
export type HuggingFaceArtifactSelector = typeof HuggingFaceArtifactSelectorSchema.Type

/** What identifies a `local:` model: the first 12 lowercase hex characters of its content digest. */
export const LocalModelHashSchema = Schema.String.pipe(
  Schema.pattern(/^[0-9a-f]{12}$/, { message: () => "local model hash must be 12 lowercase hex characters" }),
  Schema.brand("LocalModelHash"),
)
export type LocalModelHash = typeof LocalModelHashSchema.Type

/** The readable part of a `local:` ID (`<name>-<quant>`), which never identifies the model. */
export const LocalModelLabelSchema = Schema.String.pipe(
  Schema.pattern(/^[a-z0-9._-]+$/, {
    message: () => "local model label must be lowercase ASCII letters, digits, '.', '_' and '-'",
  }),
  Schema.brand("LocalModelLabel"),
)
export type LocalModelLabel = typeof LocalModelLabelSchema.Type

/** A `local:<label>:<hash>` ID's label and hash; the label can't contain `:`. */
const localParts = (value: string): { readonly label: string; readonly hash: string } | undefined => {
  if (!value.startsWith("local:")) return undefined
  const rest = value.slice(6)
  const split = rest.lastIndexOf(":")
  return split < 0 ? undefined : { label: rest.slice(0, split), hash: rest.slice(split + 1) }
}

type ModelIdForm = "HuggingFace" | "Local"

const modelIdForm = (value: string): ModelIdForm | undefined => {
  if (value.startsWith("hf:")) {
    const components = value.slice(3).split("/")
    return components.length >= 3
      && Schema.is(HuggingFaceRepositoryIdSchema)(components.slice(0, 2).join("/"))
      && Schema.is(HuggingFaceArtifactSelectorSchema)(components.slice(2).join("/"))
      ? "HuggingFace"
      : undefined
  }
  if (value.startsWith("local:")) {
    const parts = localParts(value)
    return parts !== undefined && Schema.is(LocalModelLabelSchema)(parts.label) && Schema.is(LocalModelHashSchema)(parts.hash)
      ? "Local"
      : undefined
  }
  return undefined
}

export const ModelIdSchema = ProviderModelIdSchema.pipe(
  Schema.filter((value) => modelIdForm(value) !== undefined, {
    message: () => "model ID must be a canonical Hugging Face (hf:) or local (local:) model ID",
  }),
  Schema.brand("ModelId"),
)
export type ModelId = typeof ModelIdSchema.Type

export type ParsedModelId =
  | {
      readonly _tag: "HuggingFace"
      readonly repositoryId: HuggingFaceRepositoryId
      readonly artifactSelector: HuggingFaceArtifactSelector
    }
  | { readonly _tag: "Local"; readonly label: LocalModelLabel; readonly hash: LocalModelHash }

export const parseModelId = (modelId: ModelId): ParsedModelId => {
  if (modelId.startsWith("hf:")) {
    const components = modelId.slice(3).split("/")
    return {
      _tag: "HuggingFace",
      repositoryId: Schema.decodeUnknownSync(HuggingFaceRepositoryIdSchema)(components.slice(0, 2).join("/")),
      artifactSelector: Schema.decodeUnknownSync(HuggingFaceArtifactSelectorSchema)(components.slice(2).join("/")),
    }
  }
  const local = localParts(modelId)!
  return {
    _tag: "Local",
    label: Schema.decodeUnknownSync(LocalModelLabelSchema)(local.label),
    hash: Schema.decodeUnknownSync(LocalModelHashSchema)(local.hash),
  }
}

/**
 * What names a model: a `local:` ID's hash, which its label never changes, or any other ID whole. Two IDs are the
 * same model exactly when their identities match, so an ID stored with an older label still names its model.
 */
export const modelIdentity = (modelId: string): string => {
  const local = localParts(modelId)
  return local !== undefined && Schema.is(LocalModelHashSchema)(local.hash) ? `local:${local.hash}` : modelId
}

export const sameModelId = (left: string, right: string): boolean => modelIdentity(left) === modelIdentity(right)

export const HuggingFaceFormModelIdSchema = ModelIdSchema.pipe(Schema.filter(
  (modelId) => modelIdForm(modelId) === "HuggingFace",
  { message: () => "model ID must be a Hugging Face model ID" },
), Schema.brand("HuggingFaceFormModelId"))
export type HuggingFaceFormModelId = typeof HuggingFaceFormModelIdSchema.Type

export const LocalFormModelIdSchema = ModelIdSchema.pipe(Schema.filter(
  (modelId) => modelIdForm(modelId) === "Local",
  { message: () => "model ID must be a local:<label>:<hash> model ID" },
), Schema.brand("LocalFormModelId"))
export type LocalFormModelId = typeof LocalFormModelIdSchema.Type

export const ModelAssessmentIdSchema =
  NonEmptyString.pipe(Schema.brand("ModelAssessmentId"))
export type ModelAssessmentId = typeof ModelAssessmentIdSchema.Type

export const AssessmentEnvironmentIdSchema =
  NonEmptyString.pipe(Schema.brand("AssessmentEnvironmentId"))
export type AssessmentEnvironmentId = typeof AssessmentEnvironmentIdSchema.Type

/** Reasoning is supported when some effort other than `none` (reasoning disabled) exists. */
export const reasoningSupported = (efforts: ReadonlyArray<string>): boolean =>
  efforts.some((effort) => effort !== "none")

/**
 * A model that never reasons is either `["none"]` (it accepts an explicit `none`) or `[]` (it
 * declares no reasoning control); any non-empty set carries a default drawn from it.
 */
const ModelReasoningCapabilitiesSchema = Schema.Struct({
  supported: Schema.Boolean,
  efforts: Schema.Array(ReasoningEffortSchema),
  defaultEffort: Schema.optionalWith(ReasoningEffortSchema, { as: "Option", exact: true }),
}).pipe(Schema.filter((reasoning) => {
  if (new Set(reasoning.efforts).size !== reasoning.efforts.length) return false
  if (reasoning.supported !== reasoningSupported(reasoning.efforts)) return false
  return reasoning.efforts.length === 0
    ? reasoning.defaultEffort._tag === "None"
    : reasoning.defaultEffort._tag === "Some" && reasoning.efforts.includes(reasoning.defaultEffort.value)
}, { message: () => "reasoning capabilities must have a unique, internally consistent effort set" }))

export const ModelCapabilitiesSchema = Schema.Struct({
  vision: Schema.Boolean,
  tools: Schema.Boolean,
  structuredOutput: Schema.Boolean,
  reasoning: ModelReasoningCapabilitiesSchema,
})
export type ModelCapabilities = typeof ModelCapabilitiesSchema.Type

export const ServingProfileSchema = Schema.Struct({
  contextLength: PositiveSafeInteger,
})
export type ServingProfile = typeof ServingProfileSchema.Type

export const ModelMetadataSchema = Schema.Struct({
  format: NonEmptyString,
  architecture: NonEmptyString,
  quantization: NonEmptyString,
  quantizationName: NonEmptyString,
  storageBytes: NonNegativeSafeInteger,
  maximumContextLength: Schema.optionalWith(PositiveSafeInteger, { as: "Option", exact: true }),
})
export type ModelMetadata = typeof ModelMetadataSchema.Type

const DenseModelParameterizationSchema = Schema.Struct({
  architecture: Schema.Literal("dense"),
  totalParameters: PositiveSafeInteger,
})

const MixtureOfExpertsModelParameterizationSchema = Schema.Struct({
  architecture: Schema.Literal("mixtureOfExperts"),
  totalParameters: PositiveSafeInteger,
  activeParameters: PositiveSafeInteger,
}).pipe(Schema.filter(
  ({ activeParameters, totalParameters }) => activeParameters < totalParameters,
  { message: () => "active parameters must be less than total parameters" },
))

export const ModelParameterizationSchema = Schema.Union(
  DenseModelParameterizationSchema,
  MixtureOfExpertsModelParameterizationSchema,
)
export type ModelParameterization = typeof ModelParameterizationSchema.Type

export const HttpsUrlSchema = Schema.String.pipe(
  Schema.filter((value) => {
    try {
      return new URL(value).protocol === "https:"
    } catch {
      return false
    }
  }, { message: () => "URL must be an absolute HTTPS URL" }),
  Schema.brand("HttpsUrl"),
)

/** A model's expected score on current benchmarks as a whole percentage of the frontier model's, from Epoch AI's Capabilities Index. */
export const IntelligenceScoreSchema = Schema.Int.pipe(Schema.between(0, 100))

export const MemoryAssessmentSchema = Schema.Struct({
  memoryDomainId: LocalInferenceMemoryDomainIdSchema,
  capacityBytes: NonNegativeSafeInteger,
  requiredBytes: NonNegativeSafeInteger,
  remainingBytes: Schema.Number.pipe(Schema.int()),
})
export type MemoryAssessment = typeof MemoryAssessmentSchema.Type

/** An estimated decode speed at one context depth, from this machine's measured rates and costs. */
export const GenerationPerformanceEvidenceSchema = Schema.Struct({
  contextTokens: PositiveSafeInteger,
  estimatedTokensPerSecond: Schema.Number.pipe(Schema.finite(), Schema.positive()),
})
export type GenerationPerformanceEvidence =
  typeof GenerationPerformanceEvidenceSchema.Type

export const GenerationPerformanceSamplesSchema = Schema.Array(
  GenerationPerformanceEvidenceSchema,
).pipe(Schema.filter((samples) =>
  samples.length > 0
  && samples.every((sample, index) => index === 0
    || samples[index - 1]!.contextTokens < sample.contextTokens),
{ message: () => "performance samples must be nonempty and ordered by unique context" }))
export type GenerationPerformanceSamples = typeof GenerationPerformanceSamplesSchema.Type

/** Phase of the one-time hardware benchmark job, advancing monotonically. */
export const MachineMeasurementPhaseSchema = Schema.Literal(
  "Baseline",
  "MemoryAndStorage",
  "TokenGeneration",
  "PromptProcessing",
  "LongContextAttention",
)
export type MachineMeasurementPhase = typeof MachineMeasurementPhaseSchema.Type

/** Standing progress reported while the hardware benchmark job runs. */
export const MachineMeasurementProgressSchema = Schema.Struct({
  completed: NonNegativeSafeInteger,
  total: PositiveSafeInteger,
  phase: MachineMeasurementPhaseSchema,
}).pipe(Schema.filter(({ completed, total }) => completed <= total, {
  message: () => "completed measurement points cannot exceed total measurement points",
}))
export type MachineMeasurementProgress = typeof MachineMeasurementProgressSchema.Type

/** Progress of the measurements this machine's speed estimates are computed from. */
export const MachineMeasurementSchema = Schema.Union(
  /** No measurement job has run yet: it waits for the accelerators to be free of models. */
  Schema.TaggedStruct("Unmeasured", {}),
  /** A job is measuring this machine. */
  Schema.TaggedStruct("Measuring", {
    progress: Schema.optionalWith(MachineMeasurementProgressSchema, { as: "Option", exact: true }),
  }),
  /** Every measurement an estimate reads is stored, or recorded unobtainable. */
  Schema.TaggedStruct("Measured", {}),
  /** The last job did not store every measurement; the next starts at `retryAt` (Unix epoch ms). */
  Schema.TaggedStruct("Failed", { retryAt: NonNegativeSafeInteger }),
)
export type MachineMeasurement = typeof MachineMeasurementSchema.Type

/**
 * A fitting model's decode speed: pending until this machine's measurements are stored (with
 * their progress), unavailable when one it is estimated from cannot be taken, otherwise one
 * estimate per assessed context depth.
 */
export const LocalModelPerformanceSchema = Schema.Union(
  Schema.TaggedStruct("Pending", { measurement: MachineMeasurementSchema }),
  Schema.TaggedStruct("Unavailable", { failure: ModelFailureSchema }),
  Schema.TaggedStruct("Estimated", { samples: GenerationPerformanceSamplesSchema }),
)
export type LocalModelPerformance = typeof LocalModelPerformanceSchema.Type

export const localModelPerformanceContexts = (contextLength: number): readonly number[] => [...new Set([
  ...[25_000, 50_000, 75_000].filter((value) => value <= contextLength),
  contextLength,
])].sort((left, right) => left - right)

/** The context depth models are compared at: a long agent conversation, capped at the served context. */
export const COMPARISON_CONTEXT_TOKENS = 50_000

/**
 * A fit's estimated decode speed at the comparison depth: the estimate whose depth is nearest
 * min(50K, served context); none until speed is estimated.
 */
export const comparisonTokensPerSecond = (
  performance: LocalModelPerformance,
  servedContextLength: number,
): Option.Option<number> => {
  if (performance._tag !== "Estimated") return Option.none()
  const depth = Math.min(COMPARISON_CONTEXT_TOKENS, servedContextLength)
  return Option.some(performance.samples.reduce((closest, candidate) =>
    Math.abs(candidate.contextTokens - depth) < Math.abs(closest.contextTokens - depth) ? candidate : closest,
  ).estimatedTokensPerSecond)
}

export const ResolvedModelInstallationSchema = Schema.TaggedStruct("Resolved", {
  installedBytes: NonNegativeSafeInteger,
  primaryPath: NonEmptyString,
  ownership: Schema.Literal("Magnitude", "External", "Mixed"),
})
export type ResolvedModelInstallation = typeof ResolvedModelInstallationSchema.Type

export const UnresolvedModelInstallationSchema = Schema.TaggedStruct("Unresolved", {
  installedBytes: NonNegativeSafeInteger,
  ownership: Schema.Literal("Magnitude", "External", "Mixed"),
})
export type UnresolvedModelInstallation = typeof UnresolvedModelInstallationSchema.Type

export const ModelInstallationSchema = Schema.Union(
  ResolvedModelInstallationSchema,
  UnresolvedModelInstallationSchema,
)
export type ModelInstallation = typeof ModelInstallationSchema.Type

export const ModelReleaseReasonSchema = Schema.Literal(
  "user_stop",
  "idle_timeout",
  "replacement",
  "memory_pressure",
  "failure",
)
export type ModelReleaseReason = typeof ModelReleaseReasonSchema.Type

export const ModelLoadStageSchema = Schema.Literal(
  "queued",
  "preparing",
  "compiling",
  "optimizing",
  "initializing",
  "loading_weights",
  "finalizing",
)
export type ModelLoadStage = typeof ModelLoadStageSchema.Type

export const ModelResidencySchema = Schema.Union(
  Schema.TaggedStruct("Unloaded", {}),
  /** Was loaded and is no longer, for `reason`. `Unloaded` is a model with no instance at all. */
  Schema.TaggedStruct("Stopped", { reason: ModelReleaseReasonSchema }),
  Schema.TaggedStruct("Requested", {}),
  Schema.TaggedStruct("Loading", {
    stage: ModelLoadStageSchema,
    /** Completed fraction by measured work: tuning (when the load tunes) fills the first half. */
    fraction: Schema.Number.pipe(Schema.finite(), Schema.between(0, 1)),
    plannedAllocation: Schema.optionalWith(ModelLoadPlanSchema, { as: "Option", exact: true }),
  }),
  Schema.TaggedStruct("Ready", {
    allocation: ModelInstanceAllocationSchema,
    /** The primary device the worker opened (rank 0 for multi-GPU). */
    device: ModelLoadDeviceSchema,
    devices: Schema.optional(Schema.Array(ModelLoadDeviceSchema)),
    mesh: Schema.optional(ModelMeshPlacementSchema),
  }),
  Schema.TaggedStruct("Stopping", {
    reason: ModelReleaseReasonSchema,
    allocation: ModelStoppingAllocationSchema,
  }),
  Schema.TaggedStruct("Failed", { failure: ModelInstanceFailureSchema }),
)
export type ModelResidency = typeof ModelResidencySchema.Type

export const ModelTransferProgressSchema = Schema.Struct({
  stage: Schema.Literal("queued", "resolving", "checking_space", "downloading", "verifying", "publishing"),
  completedBytes: NonNegativeSafeInteger,
  totalBytes: NonNegativeSafeInteger,
  bytesPerSecond: Schema.optionalWith(NonNegativeSafeInteger, { as: "Option", exact: true }),
}).pipe(Schema.filter((progress) => progress.completedBytes <= progress.totalBytes,
  { message: () => "model transfer progress cannot exceed its declared total" }))
export type ModelTransferProgress = typeof ModelTransferProgressSchema.Type

/** Kernel compilation and tuning after a download; `preparing` counts units (0 of 0). */
export const ModelOptimizationProgressSchema = Schema.Struct({
  stage: Schema.Literal("preparing", "compiling", "tuning"),
  completed: NonNegativeSafeInteger,
  total: NonNegativeSafeInteger,
  device: Schema.optionalWith(ModelLoadDeviceSchema, { as: "Option", exact: true }),
}).pipe(Schema.filter((progress) => progress.completed <= progress.total,
  { message: () => "model optimization progress cannot exceed its declared total" }))
export type ModelOptimizationProgress = typeof ModelOptimizationProgressSchema.Type

export const ModelAcquisitionFailureSchema = Schema.Union(
  Schema.TaggedStruct("Interrupted", {}),
  Schema.TaggedStruct("InsufficientDiskSpace", {
    requiredBytes: NonNegativeSafeInteger,
    availableBytes: NonNegativeSafeInteger,
  }),
  Schema.TaggedStruct("SourceUnavailable", {}),
  Schema.TaggedStruct("HuggingFaceAccessRequired", { access: HuggingFaceAccessSchema }),
  Schema.TaggedStruct("SourceAccessRefused", { message: NonEmptyString }),
  Schema.TaggedStruct("NetworkUnavailable", {}),
  Schema.TaggedStruct("ProxyAuthenticationRequired", {}),
  Schema.TaggedStruct("LocalStorageFailure", {}),
  Schema.TaggedStruct("CorruptDownload", {}),
  Schema.TaggedStruct("Internal", { message: NonEmptyString }),
)
export type ModelAcquisitionFailure = typeof ModelAcquisitionFailureSchema.Type

const InstalledModelFields = {
  installation: ModelInstallationSchema,
  residencyState: ModelResidencySchema,
} as const

/** What an update brings: new model weights, new image input (a projector), or a new drafter. */
export const ModelUpdatePartSchema = Schema.Literal("Model", "ImageInput", "Drafter")
export type ModelUpdatePart = typeof ModelUpdatePartSchema.Type

export const ExternalModelAcquisitionStateSchema = Schema.TaggedStruct("External", {
  installation: ResolvedModelInstallationSchema,
  residencyState: ModelResidencySchema,
})
export const UnavailableModelAcquisitionStateSchema = Schema.TaggedStruct("Unavailable", {
  installation: ResolvedModelInstallationSchema,
  failure: ModelFailureSchema,
})

/**
 * The single per-model materialization lifecycle across all local models (managed, external, or
 * not yet downloaded from Explore).
 */
export const LocalModelAcquisitionStateSchema = Schema.Union(
  Schema.TaggedStruct("NotInstalled", {}),
  Schema.TaggedStruct("Installing", { progress: ModelTransferProgressSchema }),
  /** Acknowledged failure returns to NotInstalled. */
  Schema.TaggedStruct("InstallFailed", { failure: ModelAcquisitionFailureSchema }),
  Schema.TaggedStruct("Installed", InstalledModelFields),
  Schema.TaggedStruct("UpdateAvailable", { ...InstalledModelFields, parts: Schema.NonEmptyArray(ModelUpdatePartSchema) }),
  Schema.TaggedStruct("Updating", {
    ...InstalledModelFields,
    progress: ModelTransferProgressSchema,
  }),
  /** Acknowledged failure returns to UpdateAvailable. */
  Schema.TaggedStruct("UpdateFailed", {
    ...InstalledModelFields,
    failure: ModelAcquisitionFailureSchema,
  }),
  /** One-time kernel tuning after an install or update download; it ends Installed however it ends. */
  Schema.TaggedStruct("Optimizing", {
    ...InstalledModelFields,
    progress: ModelOptimizationProgressSchema,
  }),
  /** That tuning has not finished and waits for the device, which a loaded model holds; the model is installed and loads meanwhile. */
  Schema.TaggedStruct("OptimizationPending", InstalledModelFields),
  Schema.TaggedStruct("Removing", InstalledModelFields),
  Schema.TaggedStruct("RemoveFailed", {
    ...InstalledModelFields,
    failure: ModelFailureSchema,
  }),
  ExternalModelAcquisitionStateSchema,
  UnavailableModelAcquisitionStateSchema,
)
export type LocalModelAcquisitionState = typeof LocalModelAcquisitionStateSchema.Type

export type InstalledLocalModelAcquisitionState = Extract<
  LocalModelAcquisitionState,
  { readonly installation: unknown }
>

/** The installed-family payload when any version of the model is on disk (managed or external). */
export const installedAcquisition = (
  state: LocalModelAcquisitionState,
): InstalledLocalModelAcquisitionState | undefined => state._tag === "Installed"
  || state._tag === "UpdateAvailable"
  || state._tag === "Updating"
  || state._tag === "UpdateFailed"
  || state._tag === "Optimizing"
  || state._tag === "OptimizationPending"
  || state._tag === "Removing"
  || state._tag === "RemoveFailed"
  || state._tag === "External"
  || state._tag === "Unavailable"
  ? state
  : undefined

/** The transfer progress when a download is running for the model. */
export const acquisitionProgress = (
  state: LocalModelAcquisitionState,
): ModelTransferProgress | undefined => state._tag === "Installing" || state._tag === "Updating"
  ? state.progress
  : undefined

/** The unacknowledged transfer failure when the model's last download failed. */
export const acquisitionFailure = (
  state: LocalModelAcquisitionState,
): ModelAcquisitionFailure | undefined => state._tag === "InstallFailed" || state._tag === "UpdateFailed"
  ? state.failure
  : undefined

export const ProviderModelDisabledReasonSchema = Schema.Literal(
  "insufficient_resources",
  "provider_unavailable",
  "model_unavailable",
  "installation_unavailable",
  "unsupported_model",
  "invalid_configuration",
)
export type ProviderModelDisabledReason = typeof ProviderModelDisabledReasonSchema.Type

export const ProviderModelCatalogEntrySchema = Schema.Struct({
  providerId: ProviderIdSchema,
  providerModelId: ProviderModelIdSchema,
  modelFamilyId: Schema.optionalWith(ModelFamilyIdSchema, { as: "Option", exact: true }),
  displayName: Schema.String,
  variantLabel: Schema.optionalWith(ModelVariantLabelSchema, { as: "Option", exact: true }),
  supportedSlots: Schema.Array(SlotIdSchema),
  contextWindow: PositiveSafeInteger,
  maxOutputTokens: PositiveSafeInteger,
  memory: Schema.optionalWith(Schema.Array(MemoryAssessmentSchema), { as: "Option", exact: true }),
  capabilities: ModelCapabilitiesSchema,
  availability: Schema.Union(
    Schema.TaggedStruct("Available", {}),
    Schema.TaggedStruct("Disabled", { reason: ProviderModelDisabledReasonSchema }),
  ),
  pricing: Schema.optionalWith(Schema.Struct({
    input: FiniteNonNegative,
    output: FiniteNonNegative,
    cachedInput: Schema.optionalWith(FiniteNonNegative, { as: "Option", exact: true }),
  }), { as: "Option", exact: true }),
}).pipe(Schema.filter((model) => new Set(model.supportedSlots).size === model.supportedSlots.length,
  { message: () => "supported model slots must be unique" }))
export type ProviderModelCatalogEntry = typeof ProviderModelCatalogEntrySchema.Type

export const SpeculativeMethodSchema = Schema.Union(
  Schema.TaggedStruct("Mtp", {}),
  Schema.TaggedStruct("DFlash", {}),
  Schema.TaggedStruct("DFlash2", {}),
  Schema.TaggedStruct("DSpark", {}),
  Schema.TaggedStruct("LiLiCorr", {}),
)
export type SpeculativeMethod = typeof SpeculativeMethodSchema.Type

export const LabIdSchema = NonEmptyString.pipe(Schema.brand("LabId"))
export type LabId = typeof LabIdSchema.Type

/** An ISO 3166-1 alpha-2 country code. */
export const CountryCodeSchema = Schema.String.pipe(
  Schema.pattern(/^[A-Z]{2}$/, { message: () => "country must be an ISO 3166-1 alpha-2 code" }),
  Schema.brand("CountryCode"),
)
export type CountryCode = typeof CountryCodeSchema.Type

/** The lab that develops a model, from the release catalog's lab table. */
export const LocalModelDeveloperSchema = Schema.Struct({
  lab: LabIdSchema,
  name: NonEmptyString,
  country: CountryCodeSchema,
})
export type LocalModelDeveloper = typeof LocalModelDeveloperSchema.Type

/** A quant's file quant name in its repository (for example `UD-Q4_K_XL`), which states its bit width. */
export const QuantNameSchema = NonEmptyString.pipe(Schema.brand("QuantName"))
export type QuantName = typeof QuantNameSchema.Type

/** The quant a recommended Explore model points to on Hugging Face. */
export const ExploreQuantSchema = Schema.Struct({
  repository: HuggingFaceRepositoryIdSchema,
  revision: NonEmptyString,
  path: HuggingFaceArtifactSelectorSchema,
  name: QuantNameSchema,
  downloadBytes: NonNegativeSafeInteger,
})
export type ExploreQuant = typeof ExploreQuantSchema.Type

/** A vision projector bundled alongside an Explore model. */
export const ExploreProjectorSchema = Schema.Struct({
  path: NonEmptyString,
  sizeBytes: NonNegativeSafeInteger,
})
export type ExploreProjector = typeof ExploreProjectorSchema.Type

/** A recommended model's separately packaged curated drafter, with its direct HF reference. */
export const ExploreDrafterSchema = Schema.Struct({
  method: SpeculativeMethodSchema,
  repository: HuggingFaceRepositoryIdSchema,
  commit: NonEmptyString,
  path: HuggingFaceArtifactSelectorSchema,
  sizeBytes: NonNegativeSafeInteger,
})
export type ExploreDrafter = typeof ExploreDrafterSchema.Type

/**
 * Curated Explore metadata overlay for a recommended model. `groupId` groups quant variants of the
 * same model into one recommendation ladder.
 */
export const ExploreModelDataSchema = Schema.Struct({
  groupId: ExploreGroupIdSchema,
  description: Schema.String,
  releaseDate: ModelReleaseDateSchema,
  parameterization: ModelParameterizationSchema,
  developer: LocalModelDeveloperSchema,
  quant: ExploreQuantSchema,
  projector: Schema.optionalWith(ExploreProjectorSchema, { as: "Option", exact: true }),
  drafter: Schema.optionalWith(ExploreDrafterSchema, { as: "Option", exact: true }),
  quantizationAware: Schema.Boolean,
  intelligence: IntelligenceScoreSchema,
})
export type ExploreModelData = typeof ExploreModelDataSchema.Type

/** What a fitting model's required memory holds: its weights, the conversation at the served context, and the rest. */
export const MemoryBreakdownSchema = Schema.Struct({
  weightsBytes: NonNegativeSafeInteger,
  contextBytes: NonNegativeSafeInteger,
  overheadBytes: NonNegativeSafeInteger,
})
export type MemoryBreakdown = typeof MemoryBreakdownSchema.Type

export const LocalModelMemorySchema = Schema.Struct({
  domains: Schema.Array(MemoryAssessmentSchema),
  totalRequiredBytes: NonNegativeSafeInteger,
  requiredSystemMemoryBytes: NonNegativeSafeInteger,
  breakdown: MemoryBreakdownSchema,
}).pipe(Schema.filter((memory) => {
  const uniqueDomains = new Set(memory.domains.map(({ memoryDomainId }) => memoryDomainId)).size
    === memory.domains.length
  const totalRequiredBytes = memory.domains.reduce((total, domain) => total + domain.requiredBytes, 0)
  const requiredSystemMemoryBytes = memory.domains
    .filter(({ memoryDomainId }) => memoryDomainId === "system")
    .reduce((total, domain) => total + domain.requiredBytes, 0)
  const { weightsBytes, contextBytes, overheadBytes } = memory.breakdown
  return uniqueDomains
    && memory.totalRequiredBytes === totalRequiredBytes
    && memory.requiredSystemMemoryBytes === requiredSystemMemoryBytes
    && weightsBytes + contextBytes + overheadBytes === totalRequiredBytes
}, { message: () => "local model memory totals, domains and breakdown must agree with their evidence" }))
export type LocalModelMemory = typeof LocalModelMemorySchema.Type

/**
 * Where a fitting model's weights are held as it runs, as its files store them, so the four sum to its weights:
 * `deviceBytes` in the serving device's memory (GPU memory, or unified memory on Apple silicon), `hostBytes` in host RAM
 * beside a discrete device, `diskBytes` the routed experts neither holds, streamed from the model file as steps miss
 * them, and `lookupDiskBytes` the rows of tables read by row (an embedding) that host RAM has no room to cache beside
 * the model, which each token looks up a few rows of on disk.
 */
export const LocalModelPlacementSchema = Schema.Struct({
  deviceBytes: NonNegativeSafeInteger,
  hostBytes: NonNegativeSafeInteger,
  diskBytes: NonNegativeSafeInteger,
  lookupDiskBytes: NonNegativeSafeInteger,
  mesh: Schema.optional(ModelMeshPlacementSchema),
})
export type LocalModelPlacement = typeof LocalModelPlacementSchema.Type

/**
 * Where a streamed fit keeps the experts its bank lacks: read from the model file (unified
 * memory), or in a host-RAM tier as host memory lets it grow, the rest read from the file (a
 * discrete device). `cacheBytes` is what that tier holds past its floor: cache the load grows into
 * free host RAM, which no memory domain's required bytes count.
 */
export const ColdExpertsSchema = Schema.Union(
  Schema.TaggedStruct("Disk", {}),
  Schema.TaggedStruct("HostRam", { cacheBytes: NonNegativeSafeInteger }),
)
export type ColdExperts = typeof ColdExpertsSchema.Type

/**
 * A streamed fit's expert bank: of each routed layer's `experts`, at least `floorSlots` in memory,
 * growing to `slots` where this machine's memory allows, fewer than every expert (bounds the
 * service's contract owns); and where the experts it lacks are kept.
 */
export const StreamedBankSchema = Schema.Struct({
  experts: PositiveSafeInteger,
  slots: NonNegativeSafeInteger,
  floorSlots: NonNegativeSafeInteger,
  coldExperts: ColdExpertsSchema,
})
export type StreamedBank = typeof StreamedBankSchema.Type

/**
 * How a fitting model holds its weights, and its decode speed held that way: every weight
 * resident, or its routed experts streamed through an expert bank; `performance` is its speed at
 * the bank's slots, `floorPerformance` at its floor.
 */
export const LocalModelFitResidencySchema = Schema.Union(
  Schema.TaggedStruct("Resident", { performance: LocalModelPerformanceSchema }),
  Schema.TaggedStruct("Streamed", {
    bank: StreamedBankSchema,
    performance: LocalModelPerformanceSchema,
    floorPerformance: LocalModelPerformanceSchema,
  }),
)
export type LocalModelFitResidency = typeof LocalModelFitResidencySchema.Type

/**
 * A fitting model served at `served`, the largest context tier within its own `profile` that fits
 * this computer, where it is placed by tier, how it holds its weights, and its decode speed held
 * that way up to it.
 */
export const LocalModelFitsAssessmentSchema = Schema.TaggedStruct("Fits", {
  assessmentId: ModelAssessmentIdSchema,
  environmentId: AssessmentEnvironmentIdSchema,
  profile: ServingProfileSchema,
  served: ServingProfileSchema,
  memory: LocalModelMemorySchema,
  placement: LocalModelPlacementSchema,
  residency: LocalModelFitResidencySchema,
})
export type LocalModelFitsAssessment = typeof LocalModelFitsAssessmentSchema.Type

/** The highest context rung below 32K at which an otherwise DoesNotFit model still fits. */
export const TightFitContextSchema = Schema.Struct({
  tokens: PositiveSafeInteger,
  estimatedTokensPerSecond: Schema.optionalWith(Schema.Number.pipe(Schema.finite(), Schema.positive()), {
    as: "Option",
    exact: true,
  }),
})
export type TightFitContext = typeof TightFitContextSchema.Type

/** A model that fits at no context tier: `deficitBytes` is its shortfall at the smallest, `shortfall`. */
export const LocalModelDoesNotFitAssessmentSchema = Schema.TaggedStruct("DoesNotFit", {
  assessmentId: ModelAssessmentIdSchema,
  environmentId: AssessmentEnvironmentIdSchema,
  profile: ServingProfileSchema,
  shortfall: ServingProfileSchema,
  memoryDomains: Schema.Array(MemoryAssessmentSchema),
  totalRequiredBytes: NonNegativeSafeInteger,
  deficitBytes: NonNegativeSafeInteger,
  limitingResource: NonEmptyString,
  tightFitContext: Schema.optionalWith(TightFitContextSchema, { as: "Option", exact: true }),
  fitsWithoutVision: Schema.optionalWith(Schema.Boolean, { default: () => false }),
}).pipe(Schema.filter((assessment) => assessment.totalRequiredBytes === assessment.memoryDomains
  .reduce((total, domain) => total + domain.requiredBytes, 0),
{ message: () => "non-fitting assessment memory total must match its domain evidence" }))
export type LocalModelDoesNotFitAssessment = typeof LocalModelDoesNotFitAssessmentSchema.Type

export const WeightTypeCountSchema = Schema.Struct({
  ggmlType: NonEmptyString,
  tensorCount: PositiveSafeInteger,
})
export type WeightTypeCount = typeof WeightTypeCountSchema.Type

/** A reason case this protocol does not know yet; `kind` is the engine's tag. */
const UnknownUnsupportedReasonSchema = Schema.TaggedStruct("Unknown", { kind: NonEmptyString, detail: Schema.String })

const KnownUnsupportedReasonSchema = Schema.Union(
  Schema.TaggedStruct("Architecture", { architecture: NonEmptyString }),
  Schema.TaggedStruct("WeightTypes", { types: Schema.NonEmptyArray(WeightTypeCountSchema) }),
  Schema.TaggedStruct("RopeScaling", { kind: NonEmptyString }),
  Schema.TaggedStruct("UnrecognizedTensor", { name: NonEmptyString }),
  Schema.TaggedStruct("UnrecognizedMetadata", { key: NonEmptyString }),
  Schema.TaggedStruct("MissingMetadata", { key: NonEmptyString }),
  Schema.TaggedStruct("Tokenizer", {
    model: NonEmptyString,
    pre: Schema.optionalWith(NonEmptyString, { as: "Option", exact: true }),
  }),
  Schema.TaggedStruct("ChatTemplate", {}),
  Schema.TaggedStruct("TiedOutputHead", {}),
  Schema.TaggedStruct("DraftArchitecture", { architecture: NonEmptyString }),
  Schema.TaggedStruct("TargetMismatch", { detail: Schema.String }),
  Schema.TaggedStruct("KernelDomain", {
    backend: NonEmptyString,
    entry: NonEmptyString,
    statics: Schema.Array(Schema.Tuple(NonEmptyString, NonNegativeSafeInteger)),
  }),
  Schema.TaggedStruct("Backend", { backend: NonEmptyString }),
  Schema.TaggedStruct("Unreadable", {}),
  Schema.TaggedStruct("UnsupportedFormat", {}),
  UnknownUnsupportedReasonSchema,
)

const knownUnsupportedReasonTags: ReadonlySet<string> = new Set<UnsupportedReason["_tag"]>([
  "Architecture", "WeightTypes", "RopeScaling", "UnrecognizedTensor", "UnrecognizedMetadata", "MissingMetadata", "Tokenizer",
  "ChatTemplate", "TiedOutputHead", "DraftArchitecture", "TargetMismatch", "KernelDomain", "Backend", "Unreadable", "UnsupportedFormat",
  "Unknown",
])

const UnrecognizedUnsupportedReasonSchema = Schema.transform(
  Schema.Struct({
    _tag: NonEmptyString.pipe(Schema.filter((tag) => !knownUnsupportedReasonTags.has(tag))),
    detail: Schema.optional(Schema.String),
  }),
  Schema.typeSchema(UnknownUnsupportedReasonSchema),
  {
    strict: true,
    decode: ({ _tag, detail }) => ({ _tag: "Unknown" as const, kind: _tag, detail: detail ?? "" }),
    encode: ({ kind, detail }) => ({ _tag: kind, detail }),
  },
)

/**
 * Why the engine cannot run a model, one entry per distinct cause. A case added by a newer engine
 * decodes as `Unknown` so it still renders.
 */
export const UnsupportedReasonSchema = Schema.Union(
  KnownUnsupportedReasonSchema,
  UnrecognizedUnsupportedReasonSchema,
)
export type UnsupportedReason = typeof UnsupportedReasonSchema.Type

/**
 * The engine cannot execute a custom model or candidate; catalog models are never unsupported. An
 * unreadable file has no serving profile.
 */
export const LocalModelUnsupportedAssessmentSchema = Schema.TaggedStruct("Unsupported", {
  environmentId: AssessmentEnvironmentIdSchema,
  profile: Schema.optionalWith(ServingProfileSchema, { as: "Option", exact: true }),
  reasons: Schema.NonEmptyArray(UnsupportedReasonSchema),
  detail: Schema.String,
})
export type LocalModelUnsupportedAssessment = typeof LocalModelUnsupportedAssessmentSchema.Type

export const LocalModelAssessmentSchema = Schema.Union(
  LocalModelFitsAssessmentSchema,
  LocalModelDoesNotFitAssessmentSchema,
  LocalModelUnsupportedAssessmentSchema,
)
export type LocalModelAssessment = typeof LocalModelAssessmentSchema.Type

export const LocalModelPresentationSchema = Schema.Struct({
  displayName: NonEmptyString,
  variantLabel: ModelVariantLabelSchema,
  description: Schema.optionalWith(Schema.String, { default: () => "" }),
  sourceLabel: Schema.optionalWith(NonEmptyString, { as: "Option", exact: true }),
  variantOf: Schema.optionalWith(HuggingFaceFormModelIdSchema, { as: "Option", exact: true }),
  developer: Schema.optionalWith(LocalModelDeveloperSchema, { as: "Option", exact: true }),
  license: Schema.optionalWith(NonEmptyString, { as: "Option", exact: true }),
  sourceUrls: Schema.Array(HttpsUrlSchema),
}).pipe(Schema.filter((presentation) => new Set(presentation.sourceUrls).size === presentation.sourceUrls.length,
  { message: () => "local model source URLs must be unique" }))
export type LocalModelPresentation = typeof LocalModelPresentationSchema.Type

const LocalModelAssessingServingStateSchema = Schema.TaggedStruct("Assessing", {
  profile: ServingProfileSchema,
})
const LocalModelFailedServingStateSchema = Schema.TaggedStruct("Failed", {
  profile: Schema.optionalWith(ServingProfileSchema, {
    as: "Option",
    exact: true,
  }),
  failure: ModelFailureSchema,
})
const LocalModelAssessedServingStateSchema = Schema.TaggedStruct("Assessed", {
  metadata: ModelMetadataSchema,
  capabilities: ModelCapabilitiesSchema,
  speculativeMethod: Schema.optionalWith(SpeculativeMethodSchema, { as: "Option", exact: true }),
  assessment: LocalModelAssessmentSchema,
})

export const LocalModelServingStateSchema = Schema.Union(
  LocalModelAssessingServingStateSchema,
  LocalModelFailedServingStateSchema,
  LocalModelAssessedServingStateSchema,
)
export type LocalModelServingState = typeof LocalModelServingStateSchema.Type

// =============================================================================
// Local models: origin, drafters, and candidates
// =============================================================================

export const FoundModelSourceSchema = Schema.Union(
  Schema.TaggedStruct("HuggingFaceCache", {}),
  Schema.TaggedStruct("LmStudio", {}),
  Schema.TaggedStruct("LlamaCpp", {}),
  Schema.TaggedStruct("Ollama", {}),
  Schema.TaggedStruct("Folder", { path: NonEmptyString }),
)
export type FoundModelSource = typeof FoundModelSourceSchema.Type

/** Where a local model's files came from, and therefore who owns them. */
export const LocalModelOriginSchema = Schema.Union(
  Schema.TaggedStruct("Added", { repository: HuggingFaceRepositoryIdSchema, commit: NonEmptyString }),
  Schema.TaggedStruct("Found", { source: FoundModelSourceSchema }),
)
export type LocalModelOrigin = typeof LocalModelOriginSchema.Type

export const ModelLocationKindSchema = Schema.Literal("HuggingFaceCache", "LmStudio", "LlamaCpp", "Ollama", "Folder")
export type ModelLocationKind = typeof ModelLocationKindSchema.Type

export const AutomaticModelLocationKindSchema = Schema.Literal("HuggingFaceCache", "LmStudio", "LlamaCpp", "Ollama")
export type AutomaticModelLocationKind = typeof AutomaticModelLocationKindSchema.Type

/** Whether a location's directory exists and Magnitude has permission to read it. */
export const ModelLocationStateSchema = Schema.Literal("Found", "NotFound", "Unreadable")
export type ModelLocationState = typeof ModelLocationStateSchema.Type

/** One directory of a model location, and whether it exists and Magnitude can read it. */
export const ModelLocationPathSchema = Schema.Struct({
  path: NonEmptyString,
  state: ModelLocationStateSchema,
})
export type ModelLocationPath = typeof ModelLocationPathSchema.Type

/** A location's state across its directories: found if any is found, else unreadable if any is unreadable. */
export const modelLocationState = (paths: readonly ModelLocationPath[]): ModelLocationState =>
  paths.some(({ state }) => state === "Found") ? "Found"
    : paths.some(({ state }) => state === "Unreadable") ? "Unreadable"
    : "NotFound"

/**
 * Where Magnitude scans for GGUFs: an automatic location with every directory Magnitude resolved
 * for it on this host, most authoritative first, or a user folder, which is one directory.
 */
export const ModelLocationSchema = Schema.Struct({
  kind: ModelLocationKindSchema,
  paths: Schema.NonEmptyArray(ModelLocationPathSchema),
  enabled: Schema.Boolean,
  automatic: Schema.Boolean,
  state: ModelLocationStateSchema,
}).pipe(
  Schema.filter((location) => location.automatic === (location.kind !== "Folder"),
    { message: () => "only user folders are not automatic locations" }),
  Schema.filter((location) => location.automatic || location.paths.length === 1,
    { message: () => "a user folder is one directory" }),
  Schema.filter((location) => location.state === modelLocationState(location.paths),
    { message: () => "a location's state summarizes its directories' states" }),
)
export type ModelLocation = typeof ModelLocationSchema.Type

/** The engine's answer for a drafter paired with a target. */
export const DrafterVerdictSchema = Schema.Union(
  Schema.TaggedStruct("None", {}),
  Schema.TaggedStruct("Bound", { method: SpeculativeMethodSchema, memoryBytes: NonNegativeSafeInteger }),
  Schema.TaggedStruct("Rejected", {
    reasons: Schema.NonEmptyArray(UnsupportedReasonSchema),
    detail: Schema.String,
  }),
)
export type DrafterVerdict = typeof DrafterVerdictSchema.Type

/** Which drafter: MTP heads inside the target, a GGUF on Hugging Face, or a local GGUF path. */
export const DrafterReferenceSchema = Schema.Union(
  Schema.TaggedStruct("Embedded", {}),
  Schema.TaggedStruct("HuggingFace", {
    repository: HuggingFaceRepositoryIdSchema,
    commit: NonEmptyString,
    path: HuggingFaceArtifactSelectorSchema,
  }),
  Schema.TaggedStruct("Local", { path: NonEmptyString }),
)
export type DrafterReference = typeof DrafterReferenceSchema.Type

/**
 * Where a drafter candidate comes from, in automatic-choice order: a separate drafter in the model's
 * own repository or folder, a curated drafter, MTP heads built into the model, then a drafter the
 * user entered, which is never chosen automatically.
 */
export const DrafterCandidateCategorySchema = Schema.Literal(
  "NextToModel",
  "CuratedDrafter",
  "BuiltIn",
  "Other",
)
export type DrafterCandidateCategory = typeof DrafterCandidateCategorySchema.Type

export const DrafterLineageSchema = Schema.Literal("Exact", "Lineage", "Fingerprint", "None")
export type DrafterLineage = typeof DrafterLineageSchema.Type

export const DrafterWithheldReasonSchema = Schema.Literal("DoesNotFit")
export type DrafterWithheldReason = typeof DrafterWithheldReasonSchema.Type

export const DrafterCandidateSchema = Schema.Struct({
  category: DrafterCandidateCategorySchema,
  reference: DrafterReferenceSchema,
  name: NonEmptyString,
  label: NonEmptyString,
  sizeBytes: NonNegativeSafeInteger,
  lineage: DrafterLineageSchema,
  verdict: DrafterVerdictSchema,
  automatic: Schema.Boolean,
  onThisComputer: Schema.Boolean,
  method: Schema.optionalWith(SpeculativeMethodSchema, { as: "Option", exact: true }),
  withheldReason: Schema.optional(DrafterWithheldReasonSchema),
})
export type DrafterCandidate = typeof DrafterCandidateSchema.Type

/**
 * What a sync started: the first download of a model not installed (or the resumption of one that
 * failed or was interrupted), an update of an installed model or its drafter to a newer revision,
 * a missing drafter of an installed model, or nothing because the model is current.
 */
export const LocalModelSyncOutcomeSchema = Schema.Literal("Installing", "Updating", "DownloadingDrafter", "AlreadyCurrent")
export type LocalModelSyncOutcome = typeof LocalModelSyncOutcomeSchema.Type

/** A requested drafter: the preselected one, none, or a specific reference. */
export const DrafterChoiceSchema = Schema.Union(
  Schema.TaggedStruct("Auto", {}),
  Schema.TaggedStruct("None", {}),
  Schema.TaggedStruct("Reference", { reference: DrafterReferenceSchema }),
)
export type DrafterChoice = typeof DrafterChoiceSchema.Type

/** A requested context window: automatic (largest fitting rung >= 32K) or a pinned rung in tokens. */
export const ContextChoiceSchema = Schema.Union(
  Schema.TaggedStruct("Auto", {}),
  Schema.TaggedStruct("Fixed", { tokens: PositiveSafeInteger }),
)
export type ContextChoice = typeof ContextChoiceSchema.Type

/** Whether a model's vision projector is served: automatic (use paired projector) or disabled. */
export const VisionChoiceSchema = Schema.Union(
  Schema.TaggedStruct("Auto", {}),
  Schema.TaggedStruct("Disabled", {}),
)
export type VisionChoice = typeof VisionChoiceSchema.Type

const finiteRange = (min: number, max: number) =>
  Schema.Number.pipe(Schema.finite(), Schema.between(min, max))
const finitePositiveUpTo = (max: number) =>
  Schema.Number.pipe(Schema.finite(), Schema.greaterThan(0), Schema.lessThanOrEqualTo(max))

/**
 * Shared per-model sampling defaults applied by local inference APIs (Chat, `/v1/chat/completions`,
 * `/anthropic/v1/messages`, `/v1/responses`) whenever a request omits a field.
 */
export const SamplingDefaultsSchema = Schema.Struct({
  temperature: Schema.optionalWith(finiteRange(0, 2), { as: "Option", exact: true }),
  topP: Schema.optionalWith(finitePositiveUpTo(1), { as: "Option", exact: true }),
  topK: Schema.optionalWith(Schema.Number.pipe(Schema.int(), Schema.between(0, 1 << 24)), { as: "Option", exact: true }),
  minP: Schema.optionalWith(finiteRange(0, 1), { as: "Option", exact: true }),
  repetitionPenalty: Schema.optionalWith(finitePositiveUpTo(100), { as: "Option", exact: true }),
  presencePenalty: Schema.optionalWith(finiteRange(-2, 2), { as: "Option", exact: true }),
  frequencyPenalty: Schema.optionalWith(finiteRange(-2, 2), { as: "Option", exact: true }),
})
export type SamplingDefaults = typeof SamplingDefaultsSchema.Type
export type SamplingDefaultKey = keyof SamplingDefaults

export const SAMPLING_DEFAULT_KEYS: ReadonlyArray<SamplingDefaultKey> = [
  "temperature",
  "topP",
  "topK",
  "minP",
  "repetitionPenalty",
  "presencePenalty",
  "frequencyPenalty",
]

export const EMPTY_SAMPLING_DEFAULTS: SamplingDefaults = {
  temperature: Option.none(),
  topP: Option.none(),
  topK: Option.none(),
  minP: Option.none(),
  repetitionPenalty: Option.none(),
  presencePenalty: Option.none(),
  frequencyPenalty: Option.none(),
}

/** Engine standard defaults when neither the request nor the model specifies a value. */
export const ENGINE_SAMPLING_DEFAULTS: Readonly<Record<SamplingDefaultKey, number>> = {
  temperature: 1,
  topP: 0.95,
  topK: 20,
  minP: 0,
  repetitionPenalty: 1,
  presencePenalty: 0,
  frequencyPenalty: 0,
}

export const isEmptySamplingDefaults = (sampling: SamplingDefaults): boolean =>
  SAMPLING_DEFAULT_KEYS.every((key) => Option.isNone(sampling[key]))

export const ImageTokensSchema = Schema.Int.pipe(Schema.between(1, 4_294_967_295))

/** How choosing a context rung changes the model's automatic drafter eligibility. */
export const ContextDrafterEffectSchema = Schema.Union(
  Schema.TaggedStruct("Unlocks", { method: SpeculativeMethodSchema }),
  Schema.TaggedStruct("Withholds", { method: SpeculativeMethodSchema }),
)
export type ContextDrafterEffect = typeof ContextDrafterEffectSchema.Type

/** Engine assessment preview of one selectable context rung on this machine. */
export const ContextRungPreviewSchema = Schema.Struct({
  tokens: PositiveSafeInteger,
  isNative: Schema.Boolean,
  fits: Schema.Boolean,
  shortfallBytes: Schema.optionalWith(NonNegativeSafeInteger, { as: "Option", exact: true }),
  memoryBytes: NonNegativeSafeInteger,
  placement: Schema.optionalWith(LocalModelPlacementSchema, { as: "Option", exact: true }),
  residency: Schema.optionalWith(LocalModelFitResidencySchema, { as: "Option", exact: true }),
  drafterEffect: Schema.optionalWith(ContextDrafterEffectSchema, { as: "Option", exact: true }),
})
export type ContextRungPreview = typeof ContextRungPreviewSchema.Type

/** All assessed context rungs for a model or candidate on this machine. */
export const ContextCandidatesResponseSchema = Schema.Struct({
  nativeLimit: PositiveSafeInteger,
  autoRung: Schema.optionalWith(PositiveSafeInteger, { as: "Option", exact: true }),
  autoShortfallBytes: Schema.optionalWith(NonNegativeSafeInteger, { as: "Option", exact: true }),
  rungs: Schema.Array(ContextRungPreviewSchema),
})
export type ContextCandidatesResponse = typeof ContextCandidatesResponseSchema.Type

/** Whether an attached drafter's files are here; a drafter-only download reports its own progress. */
export const AttachedDrafterAvailabilitySchema = Schema.Union(
  Schema.TaggedStruct("Present", {}),
  Schema.TaggedStruct("Downloading", { progress: ModelTransferProgressSchema }),
  Schema.TaggedStruct("DownloadFailed", { failure: ModelAcquisitionFailureSchema }),
)
export type AttachedDrafterAvailability = typeof AttachedDrafterAvailabilitySchema.Type

/** The drafter attached to a custom model; `updateAvailable` means a newer catalog drafter revision exists. */
export const AttachedDrafterSchema = Schema.Struct({
  reference: DrafterReferenceSchema,
  name: NonEmptyString,
  label: NonEmptyString,
  sizeBytes: NonNegativeSafeInteger,
  verdict: DrafterVerdictSchema,
  availability: AttachedDrafterAvailabilitySchema,
  updateAvailable: Schema.Boolean,
})
export type AttachedDrafter = typeof AttachedDrafterSchema.Type

/** Which part of a model a targeted download fetches. */
export const LocalModelPartSchema = Schema.Literal("Projector", "Drafter", "Update")
export type LocalModelPart = typeof LocalModelPartSchema.Type

/**
 * The single unified local model entity across Explore recommendations, added Hugging Face models,
 * and discovered external models (HF cache, Ollama, LM Studio, llama.cpp, folders).
 *
 * - `explore`: present when the model is a curated Explore recommendation (read-only overlay).
 * - `origin`: `Some(Added | Found)` when present or declared locally; `None` when not yet installed.
 * - `legacyAliases`: historical `<base>:<variant>` IDs that resolve to this model at ingress.
 * - `drafterWithheld`: true when the model's automatic drafter was omitted on this machine.
 * - `drafterWithheldReason`: explicit reason why the automatic drafter was omitted.
 * - `missingProjectorBytes`: present when an external VLM copy lacks its curated vision projector.
 */
export const LocalModelSchema = Schema.Struct({
  modelId: ModelIdSchema,
  legacyAliases: Schema.optionalWith(Schema.Array(Schema.String), { default: () => [] }),
  origin: Schema.optionalWith(LocalModelOriginSchema, { as: "Option", exact: true }),
  explore: Schema.optionalWith(ExploreModelDataSchema, { as: "Option", exact: true }),
  presentation: LocalModelPresentationSchema,
  drafter: Schema.optionalWith(AttachedDrafterSchema, { as: "Option", exact: true }),
  drafterPending: Schema.Boolean,
  drafterWithheld: Schema.Boolean,
  drafterWithheldReason: Schema.optional(DrafterWithheldReasonSchema),
  drafterChoice: DrafterChoiceSchema,
  contextChoice: Schema.optionalWith(ContextChoiceSchema, { default: () => ({ _tag: "Auto" as const }) }),
  visionChoice: Schema.optionalWith(VisionChoiceSchema, { default: () => ({ _tag: "Auto" as const }) }),
  projectorBytes: Schema.optionalWith(NonNegativeSafeInteger, { as: "Option", exact: true }),
  projectorRejected: Schema.optionalWith(Schema.Boolean, { default: () => false }),
  recommendedDrafter: Schema.optionalWith(DrafterCandidateSchema, { as: "Option", exact: true }),
  missingProjectorBytes: Schema.optionalWith(NonNegativeSafeInteger, { as: "Option", exact: true }),
  acquisitionState: LocalModelAcquisitionStateSchema,
  servingState: LocalModelServingStateSchema,
  storageBytes: NonNegativeSafeInteger,
}).pipe(Schema.filter((model) => {
  if (model.drafterWithheldReason !== undefined && !model.drafterWithheld) {
    return "drafterWithheldReason requires drafterWithheld to be true"
  }
  if (!model.drafterWithheld) return true
  if (Option.isSome(model.drafter)) {
    return "a model with a withheld drafter cannot also have an attached drafter"
  }
  if (model.servingState._tag === "Assessed" && Option.isSome(model.servingState.speculativeMethod)) {
    return "a model with a withheld drafter cannot report a speculative method"
  }
  return true
}))
export type LocalModel = typeof LocalModelSchema.Type

/**
 * A complete GGUF in a model location the engine cannot run; never callable, never a row. `modelId` is
 * its ID when it has one (a readable file the engine refuses), so a command naming it is refused with
 * these reasons.
 */
export const UnsupportedLocalModelSchema = Schema.Struct({
  modelId: Schema.optionalWith(ModelIdSchema, { as: "Option", exact: true }),
  displayName: NonEmptyString,
  origin: LocalModelOriginSchema,
  path: NonEmptyString,
  reasons: Schema.NonEmptyArray(UnsupportedReasonSchema),
  detail: Schema.String,
})
export type UnsupportedLocalModel = typeof UnsupportedLocalModelSchema.Type

export const LocalModelPreparationSchema = Schema.Struct({
  discovery: Schema.Struct({
    complete: Schema.Boolean,
    modelsFound: NonNegativeSafeInteger,
  }),
  assessment: Schema.Struct({
    complete: Schema.Boolean,
    settledModels: NonNegativeSafeInteger,
    totalModels: NonNegativeSafeInteger,
  }).pipe(Schema.filter(({ settledModels, totalModels }) => settledModels <= totalModels, {
    message: () => "settled model assessments cannot exceed total model assessments",
  })),
  measurement: MachineMeasurementSchema,
}).pipe(Schema.filter(({ assessment }) => !assessment.complete
  || assessment.settledModels === assessment.totalModels, {
  message: () => "complete model assessment progress must have every target settled",
}))
export type LocalModelPreparation = typeof LocalModelPreparationSchema.Type

/**
 * `hidden` lists models on this computer the user hid from model selection (downloaded or found).
 * Their files stay untouched; they are never in `models` and never offered in selection pickers.
 */
export const LocalModelsStateSchema = Schema.Struct({
  preparation: LocalModelPreparationSchema,
  models: Schema.Array(LocalModelSchema),
  unsupported: Schema.Array(UnsupportedLocalModelSchema),
  hidden: Schema.Array(LocalModelSchema),
}).pipe(Schema.filter(({ models, hidden }) => {
  const identities = [...models, ...hidden].map(({ modelId }) => modelId)
  return new Set(identities).size === identities.length
}, { message: () => "local models must have unique canonical model IDs" }))
export type LocalModelsState = typeof LocalModelsStateSchema.Type

/** How a repository derives from its base model; `Unknown` when only its GGUF names the base. */
export const HuggingFaceBaseRelationSchema = Schema.Literal("Quantized", "Finetune", "Merge", "Adapter", "Unknown")
export type HuggingFaceBaseRelation = typeof HuggingFaceBaseRelationSchema.Type

export const HuggingFaceModelBaseSchema = Schema.Struct({
  repository: HuggingFaceRepositoryIdSchema,
  relation: HuggingFaceBaseRelationSchema,
})
export type HuggingFaceModelBase = typeof HuggingFaceModelBaseSchema.Type

/** A repository's recommended version, chosen and assessed exactly as its inspection chooses and assesses it. */
export const HuggingFaceRecommendedVersionSchema = Schema.Struct({
  label: NonEmptyString,
  modelId: ModelIdSchema,
  sizeBytes: NonNegativeSafeInteger,
  downloadBytes: NonNegativeSafeInteger,
  assessment: LocalModelAssessmentSchema,
})
export type HuggingFaceRecommendedVersion = typeof HuggingFaceRecommendedVersionSchema.Type

/**
 * One repository as Hugging Face lists it, before any of its files is read: `architecture` is the Hub's, and
 * `developer` is told by its name. What it holds on this machine is its check (`HuggingFaceRepositoryCheckSchema`).
 */
export const HuggingFaceSearchResultSchema = Schema.Struct({
  repository: HuggingFaceRepositoryIdSchema,
  commit: NonEmptyString,
  displayName: NonEmptyString,
  uploader: NonEmptyString,
  developer: Schema.optionalWith(LocalModelDeveloperSchema, { as: "Option", exact: true }),
  downloads: NonNegativeSafeInteger,
  architecture: Schema.optionalWith(NonEmptyString, { as: "Option", exact: true }),
  gated: Schema.Boolean,
  private: Schema.Boolean,
  versionCount: Schema.optionalWith(PositiveSafeInteger, { as: "Option", exact: true }),
  base: Schema.optionalWith(HuggingFaceModelBaseSchema, { as: "Option", exact: true }),
})
export type HuggingFaceSearchResult = typeof HuggingFaceSearchResultSchema.Type

/** The longest search query Hugging Face accepts, in UTF-8 bytes. */
export const HUGGING_FACE_SEARCH_QUERY_MAXIMUM_BYTES = 200

/** A Hugging Face search query: within the length Hugging Face accepts. */
export const HuggingFaceSearchQuerySchema = Schema.String.pipe(Schema.filter(
  (query) => new TextEncoder().encode(query).length <= HUGGING_FACE_SEARCH_QUERY_MAXIMUM_BYTES,
  { message: () => `A Hugging Face search query is at most ${HUGGING_FACE_SEARCH_QUERY_MAXIMUM_BYTES} bytes` },
))

/**
 * What a listed repository holds on this machine. `NotAModel` is a repository of drafters or projectors alone. For a
 * `Model`: `unsupported` when Magnitude can't run it; `architecture` from its model file's header; `variantOf` the
 * catalog model whose shape it has; `developer` and `base` as its model file tells them; `recommended` the version its
 * inspection would recommend, absent when its versions couldn't be assessed in time.
 */
export const HuggingFaceRepositoryCheckSchema = Schema.Union(
  Schema.TaggedStruct("NotAModel", {}),
  Schema.TaggedStruct("Model", {
    architecture: Schema.optionalWith(NonEmptyString, { as: "Option", exact: true }),
    variantOf: Schema.optionalWith(HuggingFaceFormModelIdSchema, { as: "Option", exact: true }),
    developer: Schema.optionalWith(LocalModelDeveloperSchema, { as: "Option", exact: true }),
    base: Schema.optionalWith(HuggingFaceModelBaseSchema, { as: "Option", exact: true }),
    unsupported: Schema.optionalWith(Schema.NonEmptyArray(UnsupportedReasonSchema), { as: "Option", exact: true }),
    recommended: Schema.optionalWith(HuggingFaceRecommendedVersionSchema, { as: "Option", exact: true }),
  }),
)
export type HuggingFaceRepositoryCheck = typeof HuggingFaceRepositoryCheckSchema.Type

/** One page of Hugging Face's repositories, most downloaded first; `nextCursor` requests the next page. */
export const HuggingFaceSearchResponseSchema = Schema.Struct({
  results: Schema.Array(HuggingFaceSearchResultSchema),
  nextCursor: Schema.optionalWith(Schema.String.pipe(Schema.minLength(1)), { as: "Option", exact: true }),
})
export type HuggingFaceSearchResponse = typeof HuggingFaceSearchResponseSchema.Type

export const CandidateSourceSchema = Schema.Union(
  Schema.TaggedStruct("HuggingFace", { repository: HuggingFaceRepositoryIdSchema, commit: NonEmptyString }),
  Schema.TaggedStruct("Local", { path: NonEmptyString }),
)
export type CandidateSource = typeof CandidateSourceSchema.Type

export const CandidateFileSchema = Schema.Struct({
  path: NonEmptyString,
  sizeBytes: NonNegativeSafeInteger,
})
export type CandidateFile = typeof CandidateFileSchema.Type

export const CandidateVersionSchema = Schema.Struct({
  label: NonEmptyString,
  modelId: ModelIdSchema,
  files: Schema.NonEmptyArray(NonEmptyString),
  sizeBytes: NonNegativeSafeInteger,
  downloadBytes: NonNegativeSafeInteger,
  assessment: Schema.optionalWith(LocalModelAssessmentSchema, { as: "Option", exact: true }),
  recommended: Schema.Boolean,
  onThisComputer: Schema.optionalWith(ModelIdSchema, { as: "Option", exact: true }),
  drafter: Schema.optionalWith(DrafterCandidateSchema, { as: "Option", exact: true }),
})
export type CandidateVersion = typeof CandidateVersionSchema.Type

const AddOutcomeSchema = Schema.Literal("Started", "AlreadyOnThisComputer")

/** What adding a Hugging Face version did. */
export const AddedModelSchema = Schema.Struct({
  modelId: HuggingFaceFormModelIdSchema,
  version: NonEmptyString,
  drafter: Schema.optionalWith(DrafterCandidateSchema, { as: "Option", exact: true }),
  outcome: AddOutcomeSchema,
  drafterDownloadStarted: Schema.Boolean,
})
export type AddedModel = typeof AddedModelSchema.Type

/** The repository step: every version with the engine's verdict, before anything downloads. */
export const CandidateInspectionSchema = Schema.Struct({
  source: CandidateSourceSchema,
  displayName: NonEmptyString,
  license: Schema.optionalWith(NonEmptyString, { as: "Option", exact: true }),
  variantOf: Schema.optionalWith(HuggingFaceFormModelIdSchema, { as: "Option", exact: true }),
  developer: Schema.optionalWith(LocalModelDeveloperSchema, { as: "Option", exact: true }),
  versions: Schema.Array(CandidateVersionSchema),
  selectedVersion: Schema.optionalWith(NonEmptyString, { as: "Option", exact: true }),
  projector: Schema.optionalWith(CandidateFileSchema, { as: "Option", exact: true }),
  unsupportedArchitecture: Schema.optionalWith(Schema.NonEmptyArray(UnsupportedReasonSchema), {
    as: "Option",
    exact: true,
  }),
}).pipe(Schema.filter((inspection) => Option.match(inspection.selectedVersion, {
  onNone: () => true,
  onSome: (label) => inspection.versions.some((version) => version.label === label),
}) && inspection.versions.filter(({ recommended }) => recommended).length <= 1, {
  message: () => "a candidate's selected version must be listed and at most one version is recommended",
}))
export type CandidateInspection = typeof CandidateInspectionSchema.Type

/** What an inspection is doing and how much of it is done; a drafter total counts the drafter checks known so far. */
export const CandidateInspectionPhaseSchema = Schema.Union(
  Schema.TaggedStruct("ReadingHeaders", { completed: NonNegativeSafeInteger, total: NonNegativeSafeInteger }),
  Schema.TaggedStruct("CheckingVersions", { completed: NonNegativeSafeInteger, total: NonNegativeSafeInteger }),
  Schema.TaggedStruct("CheckingDrafters", { version: NonEmptyString, completed: NonNegativeSafeInteger, total: NonNegativeSafeInteger }),
)
export type CandidateInspectionPhase = typeof CandidateInspectionPhaseSchema.Type

/** A version as an inspection in progress knows it: label, size, and its plain verdict once checked. */
export const CandidateVersionProgressSchema = Schema.Struct({
  label: NonEmptyString,
  sizeBytes: NonNegativeSafeInteger,
  assessment: Schema.optionalWith(LocalModelAssessmentSchema, { as: "Option", exact: true }),
})
export type CandidateVersionProgress = typeof CandidateVersionProgressSchema.Type

export const CandidateInspectionProgressSchema = Schema.Struct({
  phase: CandidateInspectionPhaseSchema,
  versions: Schema.Array(CandidateVersionProgressSchema),
})
export type CandidateInspectionProgress = typeof CandidateInspectionProgressSchema.Type

/** An inspection as it goes: its progress, in order, then the inspection itself. */
export const CandidateInspectionUpdateSchema = Schema.Union(
  Schema.TaggedStruct("Inspecting", { progress: CandidateInspectionProgressSchema }),
  Schema.TaggedStruct("Inspected", { inspection: CandidateInspectionSchema }),
)
export type CandidateInspectionUpdate = typeof CandidateInspectionUpdateSchema.Type

/** A drafter bundled with a candidate target so context-rung previews account for its memory. */
export const CandidateDrafterSchema = Schema.Struct({
  reference: DrafterReferenceSchema,
  method: SpeculativeMethodSchema,
})
export type CandidateDrafter = typeof CandidateDrafterSchema.Type

/** What a drafter list is for: an existing model, or a candidate's chosen files. */
export const DrafterTargetSchema = Schema.Union(
  Schema.TaggedStruct("Model", {
    modelId: ModelIdSchema,
    vision: Schema.optional(VisionChoiceSchema),
  }),
  Schema.TaggedStruct("Candidate", {
    source: CandidateSourceSchema,
    files: Schema.NonEmptyArray(NonEmptyString),
    projector: Schema.optional(CandidateFileSchema),
    drafter: Schema.optional(CandidateDrafterSchema),
    context: Schema.optional(ContextChoiceSchema),
  }),
)
export type DrafterTarget = typeof DrafterTargetSchema.Type

/** What a context-rung list is for: an existing model, or a candidate's chosen files. */
export const ContextTargetSchema = DrafterTargetSchema
export type ContextTarget = DrafterTarget

export const LocalProviderOfferingSchema = Schema.Struct({
  providerModelId: ModelIdSchema,
  profile: ServingProfileSchema,
  capabilities: ModelCapabilitiesSchema,
})
export type LocalProviderOffering = typeof LocalProviderOfferingSchema.Type

export const ProviderAuthenticationSchema = Schema.Literal("Authenticated", "NotConfigured", "NotRequired")
export const ProviderKindSchema = Schema.Literal("Hosted", "Local", "Custom")
export type ProviderKind = typeof ProviderKindSchema.Type
export const ProviderAvailabilitySchema = Schema.Union(
  Schema.TaggedStruct("Available", {}),
  Schema.TaggedStruct("Loading", {
    message: Schema.optionalWith(Schema.String, { as: "Option", exact: true }),
  }),
  Schema.TaggedStruct("NotFound", {
    message: Schema.optionalWith(Schema.String, { as: "Option", exact: true }),
    hint: Schema.optionalWith(Schema.String, { as: "Option", exact: true }),
  }),
  Schema.TaggedStruct("Failed", { message: Schema.String }),
)
export const ProviderCatalogEntrySchema = Schema.Struct({
  providerId: ProviderIdSchema,
  displayName: Schema.String,
  kind: ProviderKindSchema,
  authentication: ProviderAuthenticationSchema,
  availability: ProviderAvailabilitySchema,
})
export type ProviderCatalogEntry = typeof ProviderCatalogEntrySchema.Type

export const ProviderModelIdentitySchema = Schema.Struct({
  providerId: ProviderIdSchema,
  providerModelId: ProviderModelIdSchema,
})
export type ProviderModelIdentity = typeof ProviderModelIdentitySchema.Type

export const ProviderCatalogFailureSchema = Schema.Union(
  Schema.TaggedStruct("ProviderFailure", {
    providerId: ProviderIdSchema,
    message: Schema.String,
  }),
  Schema.TaggedStruct("CatalogFailure", {
    message: Schema.String,
  }),
)
export type ProviderCatalogFailure = typeof ProviderCatalogFailureSchema.Type

const ProviderCatalogSnapshotFields = {
  providers: Schema.Array(ProviderCatalogEntrySchema),
  models: Schema.Array(ProviderModelCatalogEntrySchema),
} as const

export class ProviderModelCatalogLoading extends Schema.TaggedClass<ProviderModelCatalogLoading>()("Loading", {}) {}
export class ProviderModelCatalogReady extends Schema.TaggedClass<ProviderModelCatalogReady>()("Ready", ProviderCatalogSnapshotFields) {}
export class ProviderModelCatalogRefreshing extends Schema.TaggedClass<ProviderModelCatalogRefreshing>()("Refreshing", {
  ...ProviderCatalogSnapshotFields,
  failures: Schema.Array(ProviderCatalogFailureSchema),
}) {}
export class ProviderModelCatalogDegraded extends Schema.TaggedClass<ProviderModelCatalogDegraded>()("Degraded", {
  ...ProviderCatalogSnapshotFields,
  failures: Schema.Array(ProviderCatalogFailureSchema),
}) {}
export class ProviderModelCatalogUnavailable extends Schema.TaggedClass<ProviderModelCatalogUnavailable>()("Unavailable", {
  providers: Schema.Array(ProviderCatalogEntrySchema),
  failures: Schema.Array(ProviderCatalogFailureSchema),
}) {}

export const ProviderModelCatalogLifecycle = defineFSM(
  {
    Loading: ProviderModelCatalogLoading,
    Ready: ProviderModelCatalogReady,
    Refreshing: ProviderModelCatalogRefreshing,
    Degraded: ProviderModelCatalogDegraded,
    Unavailable: ProviderModelCatalogUnavailable,
  },
  {
    Loading: ["Ready", "Degraded", "Unavailable"],
    Ready: ["Refreshing"],
    Refreshing: ["Ready", "Degraded", "Unavailable"],
    Degraded: ["Refreshing"],
    Unavailable: ["Refreshing"],
  } as const,
)

export const ProviderModelCatalogStateSchema = Schema.Union(
  ProviderModelCatalogLoading,
  ProviderModelCatalogReady,
  ProviderModelCatalogRefreshing,
  ProviderModelCatalogDegraded,
  ProviderModelCatalogUnavailable,
).pipe(Schema.filter((state) => {
  if (state._tag === "Loading") return true
  const providerIds = state.providers.map(({ providerId }) => providerId)
  const uniqueProviderIds = new Set(providerIds)
  if (uniqueProviderIds.size !== providerIds.length) return false
  if (state._tag === "Unavailable") return true
  const modelIdsByProvider = new Map<typeof ProviderIdSchema.Type, Set<typeof ProviderModelIdSchema.Type>>()
  for (const { providerId, providerModelId } of state.models) {
    const modelIds = modelIdsByProvider.get(providerId) ?? new Set<typeof ProviderModelIdSchema.Type>()
    if (modelIds.has(providerModelId)) return false
    modelIds.add(providerModelId)
    modelIdsByProvider.set(providerId, modelIds)
  }
  return state.models.every(({ providerId }) => uniqueProviderIds.has(providerId))
}, { message: () => "catalog identities must be unique and every model provider must resolve" }))
export type ProviderModelCatalogState = typeof ProviderModelCatalogStateSchema.Type

export const ModelCatalogEntrySchema = Schema.Union(
  Schema.TaggedStruct("Remote", {
    offering: ProviderModelCatalogEntrySchema,
  }),
  Schema.TaggedStruct("Local", {
    product: LocalModelSchema,
    offering: Schema.optionalWith(ProviderModelCatalogEntrySchema, {
      as: "Option",
      exact: true,
    }),
  }),
)
export type ModelCatalogEntry = typeof ModelCatalogEntrySchema.Type

const ModelCatalogSnapshotFields = {
  providers: Schema.Array(ProviderCatalogEntrySchema),
  models: Schema.Array(ModelCatalogEntrySchema),
  failures: Schema.Array(ProviderCatalogFailureSchema),
  localModelPreparation: LocalModelPreparationSchema,
  unsupportedLocalModels: Schema.Array(UnsupportedLocalModelSchema),
  hiddenLocalModels: Schema.Array(LocalModelSchema),
} as const

export const ModelCatalogStateSchema = Schema.Union(
  Schema.TaggedStruct("Initializing", {}),
  Schema.TaggedStruct("Ready", ModelCatalogSnapshotFields),
  Schema.TaggedStruct("Refreshing", ModelCatalogSnapshotFields),
  Schema.TaggedStruct("Degraded", ModelCatalogSnapshotFields),
).pipe(Schema.filter((state) => state._tag === "Initializing" || (() => {
  const identities = state.models.map((entry) => entry._tag === "Remote"
    ? `${entry.offering.providerId}:${entry.offering.providerModelId}`
    : `local:${entry.product.modelId}`)
  return new Set(identities).size === identities.length
})(), { message: () => "model catalog entries must have unique provider-qualified identities" }))
export type ModelCatalogState = typeof ModelCatalogStateSchema.Type

export const SlotSelectionSchema = Schema.Struct({
  providerId: ProviderIdSchema,
  providerModelId: ProviderModelIdSchema,
  reasoningEffort: ReasoningEffortSchema,
})
export type SlotSelection = typeof SlotSelectionSchema.Type

/** Durable Magnitude model intent. Runtime availability and residency are ICN projections. */
export const ModelSlotSelectionsStateSchema = Schema.Struct({
  slots: Schema.Struct({
    primary: Schema.optionalWith(SlotSelectionSchema, { as: "Option", exact: true }),
    secondary: Schema.optionalWith(SlotSelectionSchema, { as: "Option", exact: true }),
  }),
  recentModels: Schema.Struct({
    primary: Schema.Array(ProviderModelIdentitySchema),
    secondary: Schema.Array(ProviderModelIdentitySchema),
  }),
  favoriteModels: Schema.Array(ProviderModelIdentitySchema),
})
export type ModelSlotSelectionsState = typeof ModelSlotSelectionsStateSchema.Type

export class ModelSlotUnassigned extends Schema.TaggedClass<ModelSlotUnassigned>()("Unassigned", {
  slotId: SlotIdSchema,
}) {}

export class ModelSlotResolving extends Schema.TaggedClass<ModelSlotResolving>()("Resolving", {
  slotId: SlotIdSchema,
  selection: SlotSelectionSchema,
}) {}

export const ModelSlotDescriptorSchema = Schema.Struct({
  providerId: ProviderIdSchema,
  providerModelId: ProviderModelIdSchema,
  displayName: NonEmptyString,
  variantLabel: Schema.optionalWith(ModelVariantLabelSchema, { as: "Option", exact: true }),
})
export type ModelSlotDescriptor = typeof ModelSlotDescriptorSchema.Type

export const ModelSlotAvailabilitySchema = Schema.Union(
  Schema.TaggedStruct("Pending", {}),
  Schema.TaggedStruct("Available", {}),
  Schema.TaggedStruct("Unavailable", { failure: ModelFailureSchema }),
)
export type ModelSlotAvailability = typeof ModelSlotAvailabilitySchema.Type

export const ModelSlotActionSchema = Schema.Literal("Load", "Stop", "RetryLoad")
export type ModelSlotAction = typeof ModelSlotActionSchema.Type

export const modelSlotActions = (
  availability: ModelSlotAvailability,
  residency: ModelResidency,
): readonly ModelSlotAction[] => {
  switch (residency._tag) {
    case "Requested":
    case "Loading":
    case "Ready":
      return ["Stop"]
    case "Stopping":
      return []
    case "Failed":
      return residency.failure.retryable ? ["RetryLoad"] : []
    case "Unloaded":
    case "Stopped":
      return availability._tag === "Available" ? ["Load"] : []
  }
}

export class ModelSlotConfiguredRemote extends Schema.TaggedClass<ModelSlotConfiguredRemote>()("ConfiguredRemote", {
  slotId: SlotIdSchema,
  selection: SlotSelectionSchema,
  descriptor: ModelSlotDescriptorSchema,
  availability: ModelSlotAvailabilitySchema,
  actions: Schema.Array(ModelSlotActionSchema),
}) {}

export class ModelSlotConfiguredLocal extends Schema.TaggedClass<ModelSlotConfiguredLocal>()("ConfiguredLocal", {
  slotId: SlotIdSchema,
  selection: SlotSelectionSchema,
  descriptor: ModelSlotDescriptorSchema,
  availability: ModelSlotAvailabilitySchema,
  residency: ModelResidencySchema,
  actions: Schema.Array(ModelSlotActionSchema),
}) {}

export const ModelSlotLifecycle = defineFSM(
  {
    Unassigned: ModelSlotUnassigned,
    Resolving: ModelSlotResolving,
    ConfiguredRemote: ModelSlotConfiguredRemote,
    ConfiguredLocal: ModelSlotConfiguredLocal,
  },
  {
    Unassigned: ["Resolving", "ConfiguredRemote", "ConfiguredLocal"],
    Resolving: ["Unassigned", "ConfiguredRemote", "ConfiguredLocal"],
    ConfiguredRemote: ["Unassigned", "Resolving", "ConfiguredLocal"],
    ConfiguredLocal: ["Unassigned", "Resolving", "ConfiguredRemote"],
  } as const,
)

export const ModelSlotSchema = Schema.Union(
  ModelSlotUnassigned,
  ModelSlotResolving,
  ModelSlotConfiguredRemote,
  ModelSlotConfiguredLocal,
).pipe(Schema.filter((slot) => {
  if (slot._tag === "Unassigned" || slot._tag === "Resolving") return true
  if (slot.selection.providerId !== slot.descriptor.providerId
    || slot.selection.providerModelId !== slot.descriptor.providerModelId) return false
  if (slot._tag === "ConfiguredRemote") {
    return slot.selection.providerId !== "local" && slot.actions.length === 0
  }
  if (slot.selection.providerId !== "local") return false
  const expectedActions = modelSlotActions(slot.availability, slot.residency)
  return expectedActions.length === slot.actions.length
    && expectedActions.every((action, index) => action === slot.actions[index])
}, { message: () => "slot identity, provider kind, and actions must agree with canonical slot state" }))
export type ModelSlot = typeof ModelSlotSchema.Type

export const ModelSlotsStateSchema = Schema.Struct({
  slots: Schema.Struct({
    primary: ModelSlotSchema,
    secondary: ModelSlotSchema,
  }),
  recentModels: Schema.Struct({
    primary: Schema.Array(ProviderModelIdentitySchema),
    secondary: Schema.Array(ProviderModelIdentitySchema),
  }),
  favoriteModels: Schema.Array(ProviderModelIdentitySchema),
}).pipe(
  Schema.filter((state) => state.slots.primary.slotId === PRIMARY_SLOT_ID
    && state.slots.secondary.slotId === SECONDARY_SLOT_ID,
  { message: () => "each model slot state must carry its containing slot identity" }),
)
export type ModelSlotsState = typeof ModelSlotsStateSchema.Type

export const LocalInferenceAcceleratorSchema = Schema.Struct({
  acceleratorId: LocalInferenceAcceleratorIdSchema,
  name: Schema.String,
  executors: Schema.Array(Schema.Struct({
    deviceId: LocalInferenceDeviceIdSchema,
    backend: LocalInferenceBackendSchema,
    memoryDomainIds: Schema.Array(LocalInferenceMemoryDomainIdSchema),
  })),
})
export const LocalInferenceStoreMemoryLimitSchema = Schema.Struct({
  maxBytes: Schema.optional(NonNegativeSafeInteger),
  reserveBytes: Schema.optional(NonNegativeSafeInteger),
})
export type LocalInferenceStoreMemoryLimit = typeof LocalInferenceStoreMemoryLimitSchema.Type

export const LocalInferenceMemoryDomainSchema = Schema.Struct({
  memoryDomainId: LocalInferenceMemoryDomainIdSchema,
  kind: Schema.Literal("System", "PhysicalDevice", "UnifiedMemory"),
  totalBytes: NonNegativeSafeInteger,
  availableBytes: Schema.optionalWith(NonNegativeSafeInteger, { as: "Option", exact: true }),
  /** Effective allocation ceiling for Magnitude in this domain (after OS/driver and user limits). */
  allocationCapacityBytes: Schema.optional(NonNegativeSafeInteger),
  /** True when the OS, cgroup, or container bounds this store below its physical capacity. */
  osLimited: Schema.optional(Schema.Boolean),
  /** User-configured limit active on this domain, when set. */
  configuredLimit: Schema.optional(LocalInferenceStoreMemoryLimitSchema),
  /** Physical GPU identity owning this store, for discrete `PhysicalDevice` domains. */
  physicalDeviceId: Schema.optional(LocalInferenceAcceleratorIdSchema),
})
/** The volume holding the model store: the bytes downloads may still write there, above its reserve. */
export const LocalInferenceModelStorageSchema = Schema.Struct({
  freeBytes: NonNegativeSafeInteger,
})
export type LocalInferenceModelStorage = typeof LocalInferenceModelStorageSchema.Type

/** The machine's enclosure, which supplements, but never determines, inference capabilities. */
export const MachineFormFactor = Schema.Literal("Portable", "Desktop", "AllInOne", "MiniPc", "Server", "Unknown")
export type MachineFormFactor = typeof MachineFormFactor.Type
const FirmwareLabel = Schema.Trimmed.pipe(Schema.minLength(1), Schema.maxLength(255))
export const MachineIdentity = Schema.Struct({
  manufacturer: FirmwareLabel,
  model: FirmwareLabel,
  family: Schema.optionalWith(FirmwareLabel, { as: "Option", exact: true }),
  version: Schema.optionalWith(FirmwareLabel, { as: "Option", exact: true }),
  formFactor: MachineFormFactor,
})
/** The machine as its firmware names it: its maker and model where the firmware names both, and its enclosure. */
export const MachineIdentityObservation = Schema.Union(
  Schema.TaggedStruct("Identified", MachineIdentity.fields),
  Schema.TaggedStruct("Unavailable", { formFactor: MachineFormFactor }),
)
export type MachineIdentityObservation = typeof MachineIdentityObservation.Type

export const LocalInferenceHardwareSchema = Schema.Struct({
  platform: Schema.Literal("MacOS", "Linux", "Windows"),
  architecture: Schema.Literal("Arm64", "X64"),
  productName: Schema.optionalWith(Schema.String, { as: "Option", exact: true }),
  identity: MachineIdentityObservation,
  processor: Schema.optionalWith(Schema.String, { as: "Option", exact: true }),
  /** The chip's cores of every kind, as its processor topology reports them, which identify its variant: a VM's virtual cores. Never what inference runs on (`cpuPoolCores`). */
  chipCores: PositiveSafeInteger,
  /** The host's logical CPUs (hardware threads): a VM's vCPUs. */
  logicalCpus: PositiveSafeInteger,
  /** The cores the engine's CPU pool runs on: the performance cores the service may run on, under its CPU quota. */
  cpuPoolCores: PositiveSafeInteger,
  totalSystemMemoryBytes: NonNegativeSafeInteger,
  /** Stable GPU-addressable memory aperture of the active integrated GPU, when available. */
  unifiedGpuCapacityBytes: Schema.optional(NonNegativeSafeInteger),
  accelerators: Schema.Array(LocalInferenceAcceleratorSchema),
  /** The primary active device: the one a resident model runs on, and otherwise the service's serving device. */
  activeDeviceId: LocalInferenceDeviceIdSchema,
  /** All active serving devices in rank order (plural when pooling multiple GPUs). */
  activeDeviceIds: Schema.optional(Schema.Array(LocalInferenceDeviceIdSchema)),
  /** Whether the service automatically pools compatible GPUs or uses a custom subset. */
  deviceSelectionMode: Schema.optional(Schema.Literal("automatic", "custom")),
  /** Strongest GPU-to-GPU interconnect across active GPUs when multiple GPUs are selected. */
  interconnect: Schema.optional(GpuInterconnectSchema),
  memoryDomains: Schema.Array(LocalInferenceMemoryDomainSchema),
  modelStorage: Schema.optionalWith(LocalInferenceModelStorageSchema, { as: "Option", exact: true }),
  gpuUnusedReason: Schema.optional(NonEmptyString),
}).pipe(Schema.filter((hardware) => {
  const memoryDomainIds = hardware.memoryDomains.map(({ memoryDomainId }) => memoryDomainId)
  const acceleratorIds = hardware.accelerators.map(({ acceleratorId }) => acceleratorId)
  const domains = new Set(memoryDomainIds)
  return domains.size === memoryDomainIds.length
    && new Set(acceleratorIds).size === acceleratorIds.length
    && hardware.accelerators.every(({ executors }) => executors.every(({ memoryDomainIds }) =>
      memoryDomainIds.every(id => domains.has(id))))
}, { message: () => "hardware identities must be unique and accelerator memory-domain references must resolve" }))
export type LocalInferenceHardware = typeof LocalInferenceHardwareSchema.Type

// =============================================================================
// Recommendations
// =============================================================================

export const LocalModelFamilyStatusSchema = Schema.Literal("Supported", "ComingSoon")
export type LocalModelFamilyStatus = typeof LocalModelFamilyStatusSchema.Type

/** A family of models Magnitude runs, by the GGUF architectures its models declare; their fine-tunes run too. */
export const LocalModelFamilySchema = Schema.Struct({
  name: NonEmptyString,
  developer: LocalModelDeveloperSchema,
  architectures: Schema.NonEmptyArray(NonEmptyString),
  status: LocalModelFamilyStatusSchema,
})
export type LocalModelFamily = typeof LocalModelFamilySchema.Type

/** The decode speed a chosen rung should reach: a long agent conversation stays responsive. */
export const TARGET_TOKENS_PER_SECOND = 10

/**
 * A tested model recommended for this machine. `rungs` is its ladder of quants, smallest to largest; `chosen` is
 * the rung chosen for this machine, none when no rung fits or its family is coming soon. `meetsTarget`: the chosen
 * rung reaches the target decode speed.
 */
export const RecommendedModelSchema = Schema.Struct({
  base: ExploreGroupIdSchema,
  name: NonEmptyString,
  developer: LocalModelDeveloperSchema,
  intelligence: Schema.optionalWith(IntelligenceScoreSchema, { as: "Option", exact: true }),
  chosen: Schema.optionalWith(HuggingFaceFormModelIdSchema, { as: "Option", exact: true }),
  rungs: Schema.NonEmptyArray(HuggingFaceFormModelIdSchema),
  meetsTarget: Schema.Boolean,
}).pipe(Schema.filter((model) => Option.match(model.chosen, {
  onNone: () => !model.meetsTarget,
  onSome: (chosen) => model.rungs.includes(chosen),
}), { message: () => "a recommendation's chosen rung is one of its rungs, and only a chosen rung meets a speed" }))
export type RecommendedModel = typeof RecommendedModelSchema.Type

/** A rung that would lead the recommendations if the disk had room for it, and the bytes it lacks. */
export const RoomShortfallSchema = Schema.Struct({
  base: ExploreGroupIdSchema,
  name: NonEmptyString,
  rung: HuggingFaceFormModelIdSchema,
  missingBytes: Schema.Positive,
})
export type RoomShortfall = typeof RoomShortfallSchema.Type

/**
 * The tested models in recommendation order, and the families Magnitude runs. The full order and every chosen rung are
 * final once `complete` (`measured` of `rungs`); the top 3 Picks (and `roomShortfall`) are provably final earlier once
 * `picksComplete` (every tie group from highest intelligence downward through at least 3 `meetsTarget` ladders has all
 * rungs measured, or `complete` is true). Catalog entries no recommendation lists never hold it back. A rung is chosen
 * only with room to download it; `roomShortfall` names the first model that reaches the onboarding floor that would
 * lead instead, given more free disk.
 */
export const RecommendationsSchema = Schema.Struct({
  complete: Schema.Boolean,
  picksComplete: Schema.Boolean,
  measured: Schema.NonNegativeInt,
  rungs: Schema.NonNegativeInt,
  models: Schema.Array(RecommendedModelSchema),
  roomShortfall: Schema.optionalWith(RoomShortfallSchema, { as: "Option", exact: true }),
  families: Schema.Array(LocalModelFamilySchema),
})
export type Recommendations = typeof RecommendationsSchema.Type

import { Option } from "effect"
import {
  AssessmentEnvironmentIdSchema,
  CountryCodeSchema,
  ExploreGroupIdSchema,
  HuggingFaceFormModelIdSchema,
  HuggingFaceRepositoryIdSchema,
  HuggingFaceArtifactSelectorSchema,
  HttpsUrlSchema,
  LabIdSchema,
  LocalFormModelIdSchema,
  LocalInferenceAcceleratorIdSchema,
  LocalInferenceDeviceIdSchema,
  LocalInferenceMemoryDomainIdSchema,
  ModelAssessmentIdSchema,
  ModelVariantLabelSchema,
  QuantNameSchema,
  type CandidateInspection,
  type CandidateVersion,
  type DrafterCandidate,
  type HuggingFaceFormModelId,
  type HuggingFaceRepositoryCheck,
  type HuggingFaceSearchResponse,
  localModelIntelligence,
  localModelPerformanceContexts,
  type LocalInferenceHardware,
  type LocalModel,
  type LocalModelAcquisitionState,
  type LocalModelAssessment,
  type ModelCatalogState,
  type LocalModelPreparation,
  type ModelLocation,
  type ModelReleaseDate,
  type UnsupportedLocalModel,
} from "@magnitudedev/sdk"
import type { RecommendedCatalogModel } from "../inference-runtime"
import type { CheckedSearchResult, SearchView } from "../hugging-face-runtime"

const GIB = 1024 ** 3
const GB = 1_000_000_000
const TEST_CATALOG_MODEL_ID = HuggingFaceFormModelIdSchema.make("hf:unsloth/Qwen-Test-GGUF/Qwen-Test-UD-Q4_K_XL.gguf")
const TEST_MEMORY_DOMAIN_ID = LocalInferenceMemoryDomainIdSchema.make("memory")
const ENVIRONMENT_ID = AssessmentEnvironmentIdSchema.make("environment_test")
export const TEST_REPOSITORY = HuggingFaceRepositoryIdSchema.make("HauhauCS/Qwen-Test-Uncensored-GGUF")
export const TEST_COMMIT = "4f1c2e9d0b7a6c5e4f3a2b1c0d9e8f7a6b5c4d3e"
export const FOUND_MODEL_ID = HuggingFaceFormModelIdSchema.make("hf:bartowski/Qwen-Test-GGUF/Qwen-Test-Q4_K_M.gguf")
export const ADDED_MODEL_ID = HuggingFaceFormModelIdSchema.make(`hf:${TEST_REPOSITORY}/Qwen-Test-Q4_K_P.gguf`)
/** A model found in a folder the user added, which has no Hugging Face identity. */
export const FOLDER_MODEL_ID = LocalFormModelIdSchema.make("local:qwen-test-q4_k_m:aaaaaaaaaaaa")
export const CATALOG_DRAFTER_ID = TEST_CATALOG_MODEL_ID
const CATALOG_DRAFTER_REPOSITORY = HuggingFaceRepositoryIdSchema.make("magnitudedev/Qwen3.5-9B-DFlash-GGUF")
const CATALOG_DRAFTER_PATH = HuggingFaceArtifactSelectorSchema.make("Qwen3.5-9B-DFlash.gguf")
export const CATALOG_DRAFTER_REFERENCE = {
  _tag: "HuggingFace" as const,
  repository: CATALOG_DRAFTER_REPOSITORY,
  commit: TEST_COMMIT,
  path: CATALOG_DRAFTER_PATH,
}

export const makeHardware = (
  overrides: Partial<LocalInferenceHardware> = {},
): LocalInferenceHardware => ({
  platform: "Linux",
  architecture: "X64",
  productName: Option.none(),
  identity: { _tag: "Unavailable", formFactor: "Unknown" },
  processor: Option.some("Test CPU"),
  chipCores: 8,
  logicalCpus: 16,
  cpuPoolCores: 8,
  totalSystemMemoryBytes: 64 * GIB,
  accelerators: [{
    acceleratorId: LocalInferenceAcceleratorIdSchema.make("gpu"),
    name: "Test GPU",
    executors: [{ deviceId: LocalInferenceDeviceIdSchema.make("cuda:test"), backend: "cuda", memoryDomainIds: [TEST_MEMORY_DOMAIN_ID] }],
  }],
  activeDeviceId: LocalInferenceDeviceIdSchema.make("cuda:test"),
  memoryDomains: [{
    memoryDomainId: TEST_MEMORY_DOMAIN_ID,
    kind: "PhysicalDevice",
    totalBytes: 24 * GIB,
    availableBytes: Option.some(6 * GIB),
  }],
  modelStorage: Option.some({ freeBytes: 500 * GB }),
  ...overrides,
})

const capabilities = {
  vision: false,
  tools: true,
  structuredOutput: true,
  reasoning: { supported: false as const, efforts: [], defaultEffort: Option.none() },
}

const CONTEXT_LENGTH = 32_768

const performance = (contextLength: number) => ({
  _tag: "Estimated" as const,
  samples: localModelPerformanceContexts(contextLength).map((contextTokens) => ({
    contextTokens,
    estimatedTokensPerSecond: contextTokens === contextLength ? 24 : 28,
  })),
})

const metadata = {
  format: "gguf",
  quantization: "Q4_K_M",
  quantizationName: "4-bit",
  architecture: "test",
  storageBytes: 16 * GIB,
  maximumContextLength: Option.some(CONTEXT_LENGTH),
}

export const fitsAssessment = (): Extract<LocalModelAssessment, { readonly _tag: "Fits" }> => ({
  _tag: "Fits",
  profile: { contextLength: CONTEXT_LENGTH },
  served: { contextLength: CONTEXT_LENGTH },
  assessmentId: ModelAssessmentIdSchema.make("assessment_test"),
  environmentId: ENVIRONMENT_ID,
  memory: { domains: [], totalRequiredBytes: 0, requiredSystemMemoryBytes: 0, breakdown: { weightsBytes: 0, contextBytes: 0, overheadBytes: 0 } },
  placement: { deviceBytes: 18 * GIB, hostBytes: 2 * GIB, diskBytes: 0, lookupDiskBytes: 0 },
  residency: { _tag: "Resident", performance: performance(CONTEXT_LENGTH) },
})

export const doesNotFitAssessment = (): LocalModelAssessment => ({
  _tag: "DoesNotFit",
  profile: { contextLength: CONTEXT_LENGTH },
  shortfall: { contextLength: 32_768 },
  assessmentId: ModelAssessmentIdSchema.make("assessment_large"),
  environmentId: ENVIRONMENT_ID,
  memoryDomains: [],
  totalRequiredBytes: 0,
  deficitBytes: 8 * GIB,
  limitingResource: "memory",
  tightFitContext: Option.none(),
  fitsWithoutVision: false,
})

export const unsupportedAssessment = (ggmlType: string): LocalModelAssessment => ({
  _tag: "Unsupported",
  profile: Option.some({ contextLength: CONTEXT_LENGTH }),
  environmentId: ENVIRONMENT_ID,
  reasons: [{ _tag: "WeightTypes", types: [{ ggmlType, tensorCount: 2 }] }],
  detail: `source_element has no ${ggmlType} case`,
})

export const unreadableAssessment = (): LocalModelAssessment => ({
  _tag: "Unsupported",
  profile: Option.none(),
  environmentId: ENVIRONMENT_ID,
  reasons: [{ _tag: "Unreadable" }],
  detail: "file is shorter than its header declares",
})

const catalogPresentation = {
  displayName: "Qwen Test",
  variantLabel: ModelVariantLabelSchema.make("Q4"),
  description: "Test model",
  sourceLabel: Option.none(),
  variantOf: Option.none(),
  developer: Option.none(),
  license: Option.some("Apache-2.0"),
  sourceUrls: [HttpsUrlSchema.make("https://huggingface.co/test/model")],
}

const makeCatalogOnlyModel = (
  overrides: Partial<LocalModel> = {},
  modelId = TEST_CATALOG_MODEL_ID,
): LocalModel => ({
  modelId,
  legacyAliases: [],
  origin: Option.none(),
  presentation: catalogPresentation,
  storageBytes: metadata.storageBytes,
  explore: Option.some({
    groupId: ExploreGroupIdSchema.make("qwen-test"),
    description: "Test model",
    releaseDate: "2026-01-01" as ModelReleaseDate,
    parameterization: { architecture: "dense", totalParameters: 8_000_000_000 },
    developer: { lab: LabIdSchema.make("alibaba"), name: "Alibaba", country: CountryCodeSchema.make("CN") },
    intelligence: 75,
    quant: {
      repository: HuggingFaceRepositoryIdSchema.make("unsloth/Qwen3.5-9B-MTP-GGUF"),
      revision: "main",
      path: HuggingFaceArtifactSelectorSchema.make("Qwen-Test-UD-Q4_K_XL.gguf"),
      name: QuantNameSchema.make("UD-Q4_K_XL"),
      downloadBytes: metadata.storageBytes,
    },
    projector: Option.none(),
    drafter: Option.some({
      method: { _tag: "DFlash" },
      repository: CATALOG_DRAFTER_REPOSITORY,
      commit: TEST_COMMIT,
      path: CATALOG_DRAFTER_PATH,
      sizeBytes: 1_000_000_000,
    }),
    quantizationAware: false,
  }),
  drafter: Option.none(),
  drafterPending: false,
  drafterWithheld: false,
  drafterChoice: { _tag: "Auto" },
  contextChoice: { _tag: "Auto" },
  visionChoice: { _tag: "Auto" },
  recommendedDrafter: Option.none(),
  projectorBytes: Option.none(),
  projectorRejected: false,
  missingProjectorBytes: Option.none(),
  acquisitionState: { _tag: "NotInstalled" },
  servingState: {
    _tag: "Assessed",
    metadata,
    capabilities,
    speculativeMethod: Option.some({ _tag: "DFlash" }),
    assessment: fitsAssessment(),
  },
  ...overrides,
})

export const makeCatalogModel = (overrides: Partial<LocalModel> = {}): LocalModel =>
  makeCatalogOnlyModel(overrides)

const installation = (primaryPath: string, ownership: "Magnitude" | "External" = "Magnitude") => ({
  _tag: "Resolved" as const,
  installedBytes: metadata.storageBytes,
  primaryPath,
  ownership,
})

export const makeInstalledCatalogModel = (
  overrides: Partial<LocalModel> = {},
): LocalModel => makeCatalogOnlyModel({
  origin: Option.some({
    _tag: "Added",
    repository: HuggingFaceRepositoryIdSchema.make("unsloth/Qwen3.5-9B-MTP-GGUF"),
    commit: "main",
  }),
  acquisitionState: {
    _tag: "Installed",
    installation: installation("/models/catalog-model.gguf"),
    residencyState: { _tag: "Unloaded" },
  },
  ...overrides,
})

export const makeAcquiringModel = (
  acquisitionState: LocalModelAcquisitionState,
  overrides: Partial<LocalModel> = {},
): LocalModel => makeCatalogOnlyModel({ acquisitionState, ...overrides })

export const makeDrafterCandidate = (overrides: Partial<DrafterCandidate> = {}): DrafterCandidate => ({
  category: "CuratedDrafter",
  reference: CATALOG_DRAFTER_REFERENCE,
  name: "Magnitude DFlash for Qwen Test",
  label: "Trained for Qwen Test",
  sizeBytes: 900_000_000,
  lineage: "Lineage",
  verdict: { _tag: "Bound", method: { _tag: "DFlash" }, memoryBytes: GIB },
  onThisComputer: false,
  method: Option.some({ _tag: "DFlash" }),
  automatic: (overrides.category ?? "CuratedDrafter") !== "Other" && (overrides.verdict?._tag ?? "Bound") === "Bound",
  ...overrides,
})

export const makeDrafterCandidates = (): readonly DrafterCandidate[] => [
  makeDrafterCandidate({
    category: "NextToModel",
    reference: {
      _tag: "HuggingFace",
      repository: TEST_REPOSITORY,
      commit: TEST_COMMIT,
      path: HuggingFaceArtifactSelectorSchema.make("drafters/dflash.gguf"),
    },
    name: `${TEST_REPOSITORY}/dflash.gguf`,
    label: "In this repository",
    sizeBytes: 1_200_000_000,
    lineage: "Lineage",
    verdict: {
      _tag: "Rejected",
      reasons: [{ _tag: "TargetMismatch", detail: "hidden size 2048 does not match 4096" }],
      detail: "drafter hidden size mismatch",
    },
    method: Option.none(),
  }),
  makeDrafterCandidate(),
  makeDrafterCandidate({
    category: "BuiltIn",
    reference: { _tag: "Embedded" },
    name: "MTP heads",
    label: "Built into this model",
    sizeBytes: 0,
    lineage: "Exact",
    verdict: { _tag: "Bound", method: { _tag: "Mtp" }, memoryBytes: GIB / 2 },
    method: Option.some({ _tag: "Mtp" }),
  }),
]

const customPresentation = (sourceLabel: string) => ({
  displayName: "Qwen Test Uncensored",
  variantLabel: ModelVariantLabelSchema.make("Q4_K_M"),
  description: "",
  sourceLabel: Option.some(sourceLabel),
  variantOf: Option.some(TEST_CATALOG_MODEL_ID),
  developer: Option.none(),
  license: Option.some("apache-2.0"),
  sourceUrls: [],
})

const customServing = (assessment: LocalModelAssessment = fitsAssessment()): LocalModel["servingState"] => ({
  _tag: "Assessed",
  metadata,
  capabilities,
  speculativeMethod: Option.none(),
  assessment,
})

export const makeFoundModel = (overrides: Partial<LocalModel> = {}): LocalModel => ({
  modelId: FOUND_MODEL_ID,
  legacyAliases: [],
  origin: Option.some({ _tag: "Found", source: { _tag: "HuggingFaceCache" } }),
  explore: Option.none(),
  presentation: customPresentation("Hugging Face cache"),
  drafter: Option.none(),
  drafterPending: false,
  drafterWithheld: false,
  drafterChoice: { _tag: "Auto" },
  contextChoice: { _tag: "Auto" },
  visionChoice: { _tag: "Auto" },
  recommendedDrafter: Option.some(makeDrafterCandidate()),
  projectorBytes: Option.none(),
  projectorRejected: false,
  missingProjectorBytes: Option.none(),
  acquisitionState: {
    _tag: "External",
    installation: installation("/cache/Qwen-Test-Q4_K_M.gguf", "External"),
    residencyState: { _tag: "Unloaded" },
  },
  servingState: customServing(),
  storageBytes: metadata.storageBytes,
  ...overrides,
})

export const makeAddedModel = (overrides: Partial<LocalModel> = {}): LocalModel => makeFoundModel({
  modelId: ADDED_MODEL_ID,
  origin: Option.some({ _tag: "Added", repository: TEST_REPOSITORY, commit: TEST_COMMIT }),
  presentation: { ...customPresentation("Hugging Face"), variantLabel: ModelVariantLabelSchema.make("Q4_K_P") },
  drafter: Option.some({
    reference: CATALOG_DRAFTER_REFERENCE,
    name: "Magnitude DFlash for Qwen Test",
    label: "Trained for Qwen Test",
    sizeBytes: 900_000_000,
    verdict: { _tag: "Bound", method: { _tag: "DFlash" }, memoryBytes: GIB },
    availability: { _tag: "Present" },
    updateAvailable: false,
  }),
  recommendedDrafter: Option.none(),
  acquisitionState: {
    _tag: "Installed",
    installation: installation("/magnitude/models/Qwen-Test-Q4_K_P.gguf"),
    residencyState: { _tag: "Unloaded" },
  },
  ...overrides,
})

export const makeFolderModel = (overrides: Partial<LocalModel> = {}): LocalModel => makeFoundModel({
  modelId: FOLDER_MODEL_ID,
  origin: Option.some({ _tag: "Found", source: { _tag: "Folder", path: "/Users/test/models" } }),
  presentation: { ...customPresentation("models"), variantOf: Option.none() },
  recommendedDrafter: Option.none(),
  acquisitionState: {
    _tag: "Unavailable",
    installation: installation("/Users/test/models/qwen-test.gguf", "External"),
    failure: { code: "missing", message: "The file was moved or deleted", retryable: false },
  },
  ...overrides,
})

export const makeUnsupportedLocalModel = (overrides: Partial<UnsupportedLocalModel> = {}): UnsupportedLocalModel => ({
  modelId: Option.none(),
  displayName: "DeepSeek V4 Flash",
  origin: { _tag: "Found", source: { _tag: "Ollama" } },
  path: "/Users/test/.ollama/models/blobs/sha256-abc",
  reasons: [{ _tag: "Architecture", architecture: "deepseek4" }],
  detail: "unknown general.architecture deepseek4",
  ...overrides,
})

type CatalogSnapshotState = Exclude<ModelCatalogState, { readonly _tag: "Initializing" }>

export const makePreparation = (settledModels = 1, totalModels = 1): LocalModelPreparation => ({
  discovery: { complete: true, modelsFound: totalModels },
  assessment: { complete: settledModels === totalModels, settledModels, totalModels },
  measurement: { _tag: "Measured" },
})

export const catalogState = (
  models: readonly LocalModel[] = [],
  unsupported: readonly UnsupportedLocalModel[] = [],
  hidden: readonly LocalModel[] = [],
): CatalogSnapshotState => ({
  _tag: "Ready",
  providers: [],
  models: models.map((product) => ({ _tag: "Local", product, offering: Option.none() })),
  failures: [],
  localModelPreparation: makePreparation(models.length, models.length),
  unsupportedLocalModels: unsupported,
  hiddenLocalModels: hidden,
})

export const makeSearchResponse = (overrides: Partial<SearchView["response"]> = {}): SearchView["response"] => ({
  nextCursor: Option.none(),
  results: [
    {
      repository: TEST_REPOSITORY,
      commit: "c".repeat(40),
      displayName: "Qwen Test Uncensored",
      uploader: "HauhauCS",
      variantOf: Option.some(TEST_CATALOG_MODEL_ID),
      developer: Option.none(),
      downloads: 48_213,
      architecture: Option.some("qwen35moe"),
      unsupported: Option.none(),
      gated: false,
      private: false,
      versionCount: Option.none(),
      base: Option.some({ repository: HuggingFaceRepositoryIdSchema.make("Qwen/Qwen-Test"), relation: "Finetune" }),
      recommended: Option.some({
        label: "Q4_K_P",
        modelId: ADDED_MODEL_ID,
        sizeBytes: 23_400_000_000,
        downloadBytes: 23_400_000_000,
        assessment: fitsAssessment(),
      }),
    },
    {
      repository: HuggingFaceRepositoryIdSchema.make("huihui-ai/Qwen-Test-abliterated-GGUF"),
      commit: "d".repeat(40),
      displayName: "Qwen Test abliterated",
      uploader: "huihui-ai",
      variantOf: Option.none(),
      developer: Option.none(),
      downloads: 912,
      architecture: Option.some("qwen35moe"),
      unsupported: Option.none(),
      gated: false,
      private: false,
      versionCount: Option.none(),
      base: Option.none(),
      recommended: Option.none(),
    },
  ],
  ...overrides,
})

export const makeUnsupportedSearchResult = (): CheckedSearchResult => ({
  repository: HuggingFaceRepositoryIdSchema.make("unsloth/DeepSeek-V4-Flash-GGUF"),
  commit: "e".repeat(40),
  displayName: "DeepSeek V4 Flash",
  uploader: "unsloth",
  variantOf: Option.none(),
  developer: Option.none(),
  downloads: 2_400_000,
  architecture: Option.some("deepseek4"),
  unsupported: Option.some([{ _tag: "Architecture", architecture: "deepseek4" }]),
  gated: false,
  private: false,
  versionCount: Option.none(),
  base: Option.none(),
  recommended: Option.none(),
})

/** `response` as the service lists it, before any check. */
export const listedSearch = (response: SearchView["response"]): HuggingFaceSearchResponse => ({
  nextCursor: response.nextCursor,
  results: response.results.map(({ variantOf: _variantOf, unsupported: _unsupported, recommended: _recommended, ...listed }) => listed),
})

/** Each of `response`'s results' check, as the service finds it. */
export const searchChecks = (response: SearchView["response"]) => ({ repository }: { readonly repository: string }): HuggingFaceRepositoryCheck => {
  const result = response.results.find((candidate) => candidate.repository === repository)
  if (result === undefined) return { _tag: "NotAModel" }
  return {
    _tag: "Model",
    architecture: result.architecture,
    variantOf: result.variantOf,
    developer: result.developer,
    base: Option.none(),
    unsupported: result.unsupported,
    recommended: result.recommended,
  }
}

const version = (
  label: string,
  sizeGb: number,
  assessment: LocalModelAssessment,
  overrides: Partial<CandidateVersion> = {},
): CandidateVersion => ({
  label,
  modelId: HuggingFaceFormModelIdSchema.make(`hf:${TEST_REPOSITORY}/Qwen-Test-${label}.gguf`),
  files: [`Qwen-Test-${label}.gguf`],
  sizeBytes: Math.round(sizeGb * GB),
  downloadBytes: Math.round(sizeGb * GB),
  assessment: Option.some(assessment),
  recommended: false,
  onThisComputer: Option.none(),
  drafter: Option.none(),
  ...overrides,
})

export const makeInspection = (overrides: Partial<CandidateInspection> = {}): CandidateInspection => ({
  source: { _tag: "HuggingFace", repository: TEST_REPOSITORY, commit: TEST_COMMIT },
  displayName: "Qwen Test Uncensored",
  license: Option.some("apache-2.0"),
  variantOf: Option.some(TEST_CATALOG_MODEL_ID),
  developer: Option.none(),
  versions: [
    version("Q8_K_P", 43.6, doesNotFitAssessment()),
    version("Q6_K_P", 30.6, fitsAssessment(), { onThisComputer: Option.some(FOUND_MODEL_ID) }),
    version("Q4_K_P", 23.4, fitsAssessment(), { recommended: true }),
    version("Q2_K_P", 15.0, unsupportedAssessment("Q2_K")),
  ],
  selectedVersion: Option.none(),
  projector: Option.none(),
  unsupportedArchitecture: Option.none(),
  ...overrides,
})

export const makeLocations = (): readonly ModelLocation[] => [
  { kind: "HuggingFaceCache", paths: [
    { path: "/Volumes/hf/hub", state: "Found" },
    { path: "/Users/test/.cache/huggingface/hub", state: "Found" },
  ], enabled: true, automatic: true, state: "Found" },
  { kind: "LmStudio", paths: [
    { path: "/Users/test/.lmstudio/models", state: "NotFound" },
    { path: "/Users/test/.cache/lm-studio/models", state: "NotFound" },
  ], enabled: true, automatic: true, state: "NotFound" },
  { kind: "Ollama", paths: [{ path: "/Users/test/.ollama/models", state: "Found" }], enabled: false, automatic: true, state: "Found" },
  { kind: "Folder", paths: [{ path: "/Volumes/External/models", state: "Found" }], enabled: true, automatic: false, state: "Found" },
]

/** An Explore model recommended at its own quant, the only rung of its ladder, reaching the target speed. */
export const recommendedModel = (model: LocalModel): RecommendedCatalogModel => {
  const explore = Option.getOrThrow(model.explore)
  const modelId = model.modelId as HuggingFaceFormModelId
  return {
    recommendation: {
      base: explore.groupId,
      name: model.presentation.displayName,
      developer: explore.developer,
      intelligence: localModelIntelligence(model),
      chosen: Option.some(modelId),
      rungs: [modelId],
      meetsTarget: true,
    },
    chosen: model,
    rungs: [model],
  }
}

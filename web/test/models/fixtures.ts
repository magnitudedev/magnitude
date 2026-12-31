import { Option } from "effect"
import {
  AssessmentEnvironmentIdSchema, ExploreGroupIdSchema, HuggingFaceArtifactSelectorSchema, LocalFormModelIdSchema,
  CountryCodeSchema, HuggingFaceFormModelIdSchema, HuggingFaceRepositoryIdSchema, LabIdSchema, ModelAssessmentIdSchema, ModelReleaseDateSchema, ModelVariantLabelSchema, QuantNameSchema,
  type CandidateInspection, type CandidateVersion, type LocalModel, type LocalModelOrigin,
  type AttachedDrafter, type AttachedDrafterAvailability, type DrafterCandidate, type LocalModelAssessment, type UnsupportedLocalModel, type UnsupportedReason,
} from "@magnitudedev/sdk"

const GB = 1_000_000_000
export const catalogId = HuggingFaceFormModelIdSchema.make("hf:unsloth/Qwen3.6-35B-A3B-MTP-GGUF/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf")
export const repository = HuggingFaceRepositoryIdSchema.make("HauhauCS/Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive")
const drafterReference = {
  _tag: "HuggingFace" as const,
  repository: HuggingFaceRepositoryIdSchema.make("magnitudedev/Qwen3.6-35B-A3B-DFlash-GGUF"),
  commit: "4f1c2e9abcdef",
  path: HuggingFaceArtifactSelectorSchema.make("Qwen3.6-35B-A3B-DFlash.gguf"),
}
const environmentId = AssessmentEnvironmentIdSchema.make("environment")
const assessmentId = ModelAssessmentIdSchema.make("assessment")

const capabilities = { vision: false, tools: true, structuredOutput: true, reasoning: { supported: false, efforts: [], defaultEffort: Option.none() } }
const metadata = { format: "gguf" as const, quantization: "Q4_K", quantizationName: "Q4_K_P", architecture: "qwen35moe", maximumContextLength: Option.some(32_768), storageBytes: 23 * GB }

export const fits: Extract<LocalModelAssessment, { readonly _tag: "Fits" }> = {
  _tag: "Fits", assessmentId, environmentId, profile: { contextLength: 32_768 }, served: { contextLength: 32_768 },
  memory: { domains: [], totalRequiredBytes: 24 * GB, requiredSystemMemoryBytes: 0, breakdown: { weightsBytes: 18 * GB, contextBytes: 4 * GB, overheadBytes: 2 * GB } },
  placement: { deviceBytes: 24 * GB, hostBytes: 0, diskBytes: 0, lookupDiskBytes: 0 },
  residency: {
    _tag: "Resident",
    performance: { _tag: "Estimated", samples: [{ contextTokens: 32_768, estimatedTokensPerSecond: 80 }] },
  },
}
export const doesNotFit: Extract<LocalModelAssessment, { readonly _tag: "DoesNotFit" }> = {
  _tag: "DoesNotFit", assessmentId, environmentId, profile: { contextLength: 32_768 }, shortfall: { contextLength: 32_768 }, memoryDomains: [], totalRequiredBytes: 0, deficitBytes: 4 * GB, limitingResource: "system", tightFitContext: Option.none(), fitsWithoutVision: false,
}
export const unsupported = (...reasons: [UnsupportedReason, ...UnsupportedReason[]]): LocalModelAssessment => ({
  _tag: "Unsupported", environmentId, profile: Option.some({ contextLength: 32_768 }), reasons, detail: "engine detail",
})

export const unreadable: LocalModelAssessment = {
  _tag: "Unsupported", environmentId, profile: Option.none(), reasons: [{ _tag: "Unreadable" }], detail: "file is shorter than its header declares",
}

export const catalogModel = (): LocalModel => ({
  modelId: catalogId,
  legacyAliases: [],
  origin: Option.some({ _tag: "Added", repository: HuggingFaceRepositoryIdSchema.make("unsloth/Qwen3.6-35B-A3B-MTP-GGUF"), commit: "main" }),
  storageBytes: 24 * GB,
  presentation: { displayName: "Qwen3.6 35B-A3B", variantLabel: ModelVariantLabelSchema.make("Q4"), description: "", sourceLabel: Option.none(), variantOf: Option.none(), developer: Option.none(), license: Option.some("apache-2.0"), sourceUrls: [] },
  explore: Option.some({
    groupId: ExploreGroupIdSchema.make("qwen3.6-35b-a3b"),
    description: "",
    releaseDate: ModelReleaseDateSchema.make("2026-01-01"),
    parameterization: { architecture: "dense", totalParameters: 1 },
    intelligence: 1,
    developer: { lab: LabIdSchema.make("alibaba"), name: "Alibaba", country: CountryCodeSchema.make("CN") },
    quant: {
      repository: HuggingFaceRepositoryIdSchema.make("unsloth/Qwen3.6-35B-A3B-MTP-GGUF"),
      revision: "main",
      path: HuggingFaceArtifactSelectorSchema.make("Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf"),
      name: QuantNameSchema.make("UD-Q4_K_XL"),
      downloadBytes: 24 * GB,
    },
    projector: Option.none(),
    drafter: Option.none(),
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
  acquisitionState: { _tag: "Installed", installation: { _tag: "Resolved", installedBytes: 24 * GB, primaryPath: "/models/qwen.gguf", ownership: "Magnitude" }, residencyState: { _tag: "Unloaded" } },
  servingState: { _tag: "Assessed", capabilities, speculativeMethod: Option.none(), metadata, assessment: fits },
})

export const drafterCandidate = (overrides: Partial<DrafterCandidate> = {}): DrafterCandidate => ({
  category: "CuratedDrafter",
  reference: drafterReference,
  name: "Magnitude DFlash for Qwen3.6 35B-A3B",
  label: "Trained for Qwen3.6 35B-A3B",
  sizeBytes: 0.9 * GB,
  lineage: "Lineage",
  verdict: { _tag: "Bound", method: { _tag: "DFlash" }, memoryBytes: GB },
  onThisComputer: false,
  method: Option.some({ _tag: "DFlash" }),
  automatic: (overrides.category ?? "CuratedDrafter") !== "Other" && (overrides.verdict?._tag ?? "Bound") === "Bound",
  ...overrides,
})

export const attachedDrafter = (availability: AttachedDrafterAvailability = { _tag: "Present" }, overrides: Partial<AttachedDrafter> = {}): AttachedDrafter => ({
  reference: drafterReference,
  name: "Magnitude DFlash for Qwen3.6 35B-A3B",
  label: "Trained for Qwen3.6 35B-A3B",
  sizeBytes: 0.9 * GB,
  verdict: { _tag: "Bound", method: { _tag: "DFlash" }, memoryBytes: GB },
  availability,
  updateAvailable: false,
  ...overrides,
})

const sourceLabel = (origin: LocalModelOrigin) => origin._tag === "Added" ? "Hugging Face" : origin.source._tag === "Ollama" ? "Ollama" : origin.source._tag === "LmStudio" ? "LM Studio" : origin.source._tag === "Folder" ? "models" : "Hugging Face cache"

export const customModel = (origin: LocalModelOrigin, overrides: Partial<LocalModel> = {}): LocalModel => ({
  modelId: origin._tag === "Added" || origin._tag === "Found" && origin.source._tag === "HuggingFaceCache"
    ? HuggingFaceFormModelIdSchema.make(`hf:${repository}/Qwen-Q4_K_P.gguf`)
    : LocalFormModelIdSchema.make("local:qwen3.6-35b-a3b-uncensored-q4_k_p:aaaaaaaaaaaa"),
  legacyAliases: [],
  origin: Option.some(origin),
  explore: Option.none(),
  presentation: { displayName: "Qwen3.6 35B A3B Uncensored", variantLabel: ModelVariantLabelSchema.make("Q4_K_P"), description: "", sourceLabel: Option.some(sourceLabel(origin)), variantOf: Option.some(catalogId), developer: Option.none(), license: Option.none(), sourceUrls: [] },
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
  acquisitionState: origin._tag === "Added"
    ? { _tag: "Installed", installation: { _tag: "Resolved", installedBytes: 23 * GB, primaryPath: "/models/qwen.gguf", ownership: "Magnitude" }, residencyState: { _tag: "Unloaded" } }
    : { _tag: "External", installation: { _tag: "Resolved", installedBytes: 23 * GB, primaryPath: "/Users/me/.ollama/models/blobs/sha256-1", ownership: "External" }, residencyState: { _tag: "Unloaded" } },
  servingState: { _tag: "Assessed", capabilities, speculativeMethod: Option.none(), metadata, assessment: fits },
  storageBytes: 23 * GB,
  ...overrides,
})

export const added: LocalModelOrigin = { _tag: "Added", repository, commit: "4f1c2e9abcdef" }
/** A model found in a folder the user added to Magnitude. */
export const inFolder: LocalModelOrigin = { _tag: "Found", source: { _tag: "Folder", path: "/Users/me/models" } }
export const foundIn = (source: Extract<LocalModelOrigin, { _tag: "Found" }>["source"]): LocalModelOrigin => ({ _tag: "Found", source })

export const version = (label: string, overrides: Partial<CandidateVersion> = {}): CandidateVersion => ({
  label,
  modelId: HuggingFaceFormModelIdSchema.make(`hf:${repository}/${label}.gguf`),
  files: [`${label}.gguf`],
  sizeBytes: 23.4 * GB,
  downloadBytes: overrides.sizeBytes ?? 23.4 * GB,
  assessment: Option.some(fits),
  recommended: false,
  onThisComputer: Option.none(),
  drafter: Option.none(),
  ...overrides,
})

export const inspection = (overrides: Partial<CandidateInspection> = {}): CandidateInspection => ({
  source: { _tag: "HuggingFace", repository, commit: "4f1c2e9abcdef" },
  displayName: "Qwen3.6 35B A3B Uncensored HauhauCS Aggressive",
  developer: Option.none(),
  license: Option.some("apache-2.0"),
  variantOf: Option.some(catalogId),
  versions: [
    version("Q8_K_P", { sizeBytes: 43.6 * GB, assessment: Option.some(doesNotFit) }),
    version("Q4_K_P", { recommended: true }),
    version("Q2_K_P", { sizeBytes: 15 * GB, assessment: Option.some(unsupported({ _tag: "WeightTypes", types: [{ ggmlType: "Q2_K", tensorCount: 2 }] })) }),
  ],
  selectedVersion: Option.none(),
  projector: Option.none(),
  unsupportedArchitecture: Option.none(),
  ...overrides,
})

export const unsupportedLocal = (displayName: string, origin: LocalModelOrigin, reason: UnsupportedReason): UnsupportedLocalModel => ({
  modelId: Option.none(), displayName, origin, path: `/models/${displayName}.gguf`, reasons: [reason], detail: "engine detail",
})

export const selector = HuggingFaceArtifactSelectorSchema.make("Q4_K_P.gguf")

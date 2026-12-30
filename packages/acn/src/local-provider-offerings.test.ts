import { Option, Schema } from "effect"
import { describe, expect, it } from "vitest"
import {
  AssessmentEnvironmentIdSchema,
  CountryCodeSchema,
  ExploreGroupIdSchema,
  HuggingFaceArtifactSelectorSchema,
  HuggingFaceRepositoryIdSchema,
  LabIdSchema,
  LocalInferenceMemoryDomainIdSchema,
  LocalModelSchema,
  ModelAssessmentIdSchema,
  ModelIdSchema,
  ModelReleaseDateSchema,
  ModelVariantLabelSchema,
  QuantNameSchema,
  type LocalModel,
  type LocalModelsState,
  type ServingProfile,
} from "@magnitudedev/acn-protocol"
import { localProviderOfferingsReady, projectLocalProviderOfferings } from "./local-provider-offerings"

const capabilities = {
  vision: false,
  tools: true,
  structuredOutput: true,
  reasoning: { supported: false, efforts: [], defaultEffort: Option.none() },
} as const

const assessed = (modelId: string, source: "Explore" | "Discovered"): LocalModel => {
  const providerModelId = ModelIdSchema.make(modelId)
  const installation = {
    _tag: "Resolved",
    installedBytes: 1_000,
    primaryPath: "/models/model.gguf",
    ownership: source === "Explore" ? "Magnitude" : "External",
  } as const
  const servingState = {
    _tag: "Assessed",
    metadata: {
      format: "gguf",
      architecture: "test",
      quantization: "Q4",
      quantizationName: "4-bit",
      storageBytes: 1_000,
      maximumContextLength: Option.some(32_768),
    },
    capabilities,
    speculativeMethod: Option.none(),
    assessment: {
      _tag: "Fits",
      assessmentId: ModelAssessmentIdSchema.make(`assessment-${source}`),
      environmentId: AssessmentEnvironmentIdSchema.make("environment"),
      profile: { contextLength: 32_768 },
      served: { contextLength: 32_768 },
      memory: {
        domains: [],
        totalRequiredBytes: 0,
        requiredSystemMemoryBytes: 0,
        breakdown: { weightsBytes: 0, contextBytes: 0, overheadBytes: 0 },
      },
      placement: { deviceBytes: 0, hostBytes: 0, diskBytes: 0, lookupDiskBytes: 0 },
      residency: {
        _tag: "Resident",
        performance: {
          _tag: "Estimated",
          samples: [{ contextTokens: 32_768, estimatedTokensPerSecond: 25 }],
        },
      },
    },
  } as const
  const repo = HuggingFaceRepositoryIdSchema.make("publisher/model-GGUF")
  return Schema.validateSync(LocalModelSchema)({
    modelId: providerModelId,
    legacyAliases: [],
    origin: Option.some(source === "Explore"
      ? { _tag: "Added", repository: repo, commit: "rev1" }
      : { _tag: "Found", source: { _tag: "HuggingFaceCache" } }),
    explore: source === "Explore"
      ? Option.some({
          groupId: ExploreGroupIdSchema.make("model"),
          description: "",
          releaseDate: ModelReleaseDateSchema.make("2026-08-29"),
          parameterization: { architecture: "dense", totalParameters: 1 },
          developer: { lab: LabIdSchema.make("alibaba"), name: "Alibaba", country: CountryCodeSchema.make("CN") },
          quant: {
            repository: repo,
            revision: "rev1",
            path: HuggingFaceArtifactSelectorSchema.make("model-Q4_K_M.gguf"),
            name: QuantNameSchema.make("Q4_K_M"),
            downloadBytes: 1_000,
          },
          projector: Option.none(),
          drafter: Option.none(),
          quantizationAware: false,
          intelligence: 1,
        })
      : Option.none(),
    presentation: {
      displayName: "Model",
      variantLabel: ModelVariantLabelSchema.make("Q4"),
      description: "",
      sourceLabel: source === "Discovered" ? Option.some("Hugging Face cache") : Option.none(),
      variantOf: Option.none(),
      developer: Option.none(),
      license: Option.none(),
      sourceUrls: [],
    },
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
    acquisitionState: source === "Explore"
      ? { _tag: "Installed", installation, residencyState: { _tag: "Unloaded" } }
      : { _tag: "External", installation, residencyState: { _tag: "Unloaded" } },
    servingState,
    storageBytes: 1_000,
  })
}

const exploreAssessed = (modelId: string): LocalModel => assessed(modelId, "Explore")

describe("local provider offerings", () => {
  it("preserves canonical Explore and discovered model IDs unchanged", () => {
    const explore = assessed("hf:unsloth/Qwen3.5-4B-MTP-GGUF/Qwen3.5-4B-UD-Q4_K_XL.gguf", "Explore")
    const discovered = assessed("hf:owner/repository/model-q5.gguf", "Discovered")
    const projection = projectLocalProviderOfferings([explore, discovered])

    expect(projection.offerings.map(({ providerModelId }) => providerModelId)).toEqual([
      explore.modelId,
      discovered.modelId,
    ])
    expect(projection.offerings.every(({ profile }) => profile.contextLength === 32_768)).toBe(true)
    expect(projection.offerings.every(({ capabilities }) => capabilities.tools)).toBe(true)
  })

  it("does not fabricate offerings or provider metadata before assessment", () => {
    const model = exploreAssessed("hf:unsloth/Qwen3.5-4B-MTP-GGUF/Qwen3.5-4B-UD-Q4_K_XL.gguf")
    const projection = projectLocalProviderOfferings([{
      ...model,
      servingState: { _tag: "Assessing", profile: { contextLength: 32_768 } },
    }])
    expect(projection).toEqual({ offerings: [], entries: [] })
  })

  it("lists an unsupported model with a profile but not an unreadable one, which has none", () => {
    const model = assessed("hf:owner/repository/model-q5.gguf", "Discovered")
    if (model.servingState._tag !== "Assessed") throw new Error("expected an assessed model")
    const serving = model.servingState
    const unsupported = (profile: Option.Option<ServingProfile>): LocalModel => ({
      ...model,
      servingState: {
        ...serving,
        assessment: {
          _tag: "Unsupported",
          environmentId: AssessmentEnvironmentIdSchema.make("environment"),
          profile,
          reasons: [{ _tag: "Unreadable" }],
          detail: "file is shorter than its header declares",
        },
      },
    })
    expect(projectLocalProviderOfferings([unsupported(Option.none())])).toEqual({ offerings: [], entries: [] })
    const listed = projectLocalProviderOfferings([unsupported(Option.some({ contextLength: 8_192 }))])
    expect(listed.offerings).toEqual([])
    expect(listed.entries.map(({ contextWindow }) => contextWindow)).toEqual([8_192])
  })

  it("preserves resource and compatibility reasons in provider catalog entries", () => {
    const model = exploreAssessed("hf:unsloth/Qwen3.5-4B-MTP-GGUF/Qwen3.5-4B-UD-Q4_K_XL.gguf")
    if (model.servingState._tag !== "Assessed") throw new Error("expected assessed model")
    const serving = model.servingState
    const doesNotFit: LocalModel = {
      ...model,
      servingState: {
        _tag: "Assessed",
        metadata: serving.metadata,
        capabilities: serving.capabilities,
        speculativeMethod: serving.speculativeMethod,
        assessment: {
          _tag: "DoesNotFit",
          assessmentId: ModelAssessmentIdSchema.make("does-not-fit"),
          environmentId: AssessmentEnvironmentIdSchema.make("environment"),
          profile: { contextLength: 32_768 },
          shortfall: { contextLength: 32_768 },
          memoryDomains: [{
            memoryDomainId: LocalInferenceMemoryDomainIdSchema.make("system"),
            capacityBytes: 0,
            requiredBytes: 1,
            remainingBytes: -1,
          }],
          totalRequiredBytes: 1,
          deficitBytes: 1,
          limitingResource: "system",
          tightFitContext: Option.none(),
          fitsWithoutVision: false,
        },
      },
    }
    expect(projectLocalProviderOfferings([doesNotFit]).entries[0]?.availability).toEqual({
      _tag: "Disabled",
      reason: "insufficient_resources",
    })
  })

  it("does not make temporary startup or assessment emptiness authoritative", () => {
    const model = exploreAssessed("hf:unsloth/Qwen3.5-4B-MTP-GGUF/Qwen3.5-4B-UD-Q4_K_XL.gguf")
    const state = (overrides: Partial<LocalModelsState> = {}): LocalModelsState => ({
      preparation: {
        discovery: { complete: true, modelsFound: 1 },
        assessment: { complete: true, settledModels: 1, totalModels: 1 },
        measurement: { _tag: "Measured" },
      },
      models: [model],
      unsupported: [],
      hidden: [],
      ...overrides,
    })
    expect(localProviderOfferingsReady(state())).toBe(true)
    expect(localProviderOfferingsReady(state({
      models: [{ ...model, servingState: { _tag: "Assessing", profile: { contextLength: 32_768 } } }],
      preparation: {
        discovery: { complete: true, modelsFound: 1 },
        assessment: { complete: false, settledModels: 0, totalModels: 1 },
        measurement: { _tag: "Measured" },
      },
    }))).toBe(false)
    expect(localProviderOfferingsReady(state({
      preparation: {
        discovery: { complete: true, modelsFound: 1 },
        assessment: { complete: false, settledModels: 0, totalModels: 1 },
        measurement: { _tag: "Measured" },
      },
    }))).toBe(false)
  })
})

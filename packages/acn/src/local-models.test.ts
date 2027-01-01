import { Option } from "effect"
import { describe, expect, it } from "vitest"
import { ReasoningEffortSchema } from "@magnitudedev/acn-protocol"
import {
  AssessmentEnvironmentIdSchema,
  HuggingFaceRepositoryIdSchema,
  LocalInferenceMemoryDomainIdSchema,
  ModelAssessmentIdSchema,
  ModelIdSchema,
  type LocalModelOrigin,
  type MemoryDomainFold,
} from "@magnitudedev/acn-protocol"
import type {
  ModelAssessment,
  ModelAssessmentsSnapshot,
  ModelDownloadEncoded,
} from "@magnitudedev/icn-protocol/schemas"
import {
  coordinatedAssessment,
  projectAssessment,
  projectLocalAcquisition,
  projectLocalModelPreparation,
  projectPresentLocalModel,
} from "./local-models"
import type { LocalModelSourcesState } from "./local-model-sources"
import { addedId, customSource, nativeCustomModel, readyModel, targetDownload } from "./custom-models.test-support"

const testModelId = ModelIdSchema.make("hf:owner/test-model-GGUF/test-model-Q4_K_M.gguf")
const llamaModelId = ModelIdSchema.make("hf:meta/Llama-3.2-1B-Instruct-GGUF/Llama-3.2-1B-Instruct-Q4_K_M.gguf")

const addedOrigin: LocalModelOrigin = {
  _tag: "Added",
  repository: HuggingFaceRepositoryIdSchema.make("owner/model-GGUF"),
  commit: "c0ffee",
}

const fitsAssessment = {
  _tag: "Fits" as const,
  assessmentId: ModelAssessmentIdSchema.make("assessment"),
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
    _tag: "Resident" as const,
    performance: { _tag: "Pending" as const, measurement: { _tag: "Measuring" as const, progress: Option.none() } },
  },
}

describe("local model serving projection", () => {
  it("uses capabilities from the unified assessment result", () => {
    const entry = customSource(nativeCustomModel({
      modelId: testModelId,
      origin: { _tag: "Found", source: { _tag: "HuggingFaceCache" } },
      state: {
        _tag: "Ready",
        installation: { _tag: "Resolved", installedBytes: 1, ownership: "External", primaryPath: "/models/test.gguf" },
        model: readyModel,
      },
    }))
    const projected = projectPresentLocalModel({
      entry,
      explore: Option.none(),
      allExplore: [],
      assessment: {
        _tag: "Assessed",
        assessment: fitsAssessment,
        capabilities: {
          vision: false,
          tools: true,
          structuredOutput: true,
          reasoning: {
            supported: true,
            efforts: [ReasoningEffortSchema.make("high")],
            defaultEffort: Option.some(ReasoningEffortSchema.make("high")),
          },
        },
        drafter: undefined,
        drafterWithheld: false,
      },
      instances: [],
      related: [],
      drafterChoice: { _tag: "Auto" },
    })

    expect(Option.isSome(projected)).toBe(true)
    const state = Option.getOrThrow(projected).servingState
    expect(state._tag).toBe("Assessed")
    if (state._tag !== "Assessed") return
    expect(state.capabilities.reasoning.defaultEffort).toEqual(Option.some("high"))
    expect(state.assessment._tag).toBe("Fits")
  })

  it("projects a non-reasoning model that accepts only an explicit none", () => {
    const snapshot = {
      revision: 1,
      environmentId: "environment",
      measurement: { _tag: "Measured" },
      models: {
        _tag: "Available",
        sourceRevision: 1,
        entries: [{
          subject: { modelId: llamaModelId },
          state: {
            _tag: "Assessed",
            capabilities: {
              vision: false,
              tools: true,
              structuredOutput: true,
              reasoning: { supported: false, efforts: ["none"], defaultEffort: Option.some("none") },
            },
            templateFingerprint: "template",
            fingerprint: Option.none(),
            drafterWithheld: Option.none(),
            profiles: [{
              _tag: "Fits",
              assessmentId: "assessment",
              profile: { contextLength: 4096 },
              served: { contextLength: 4096 },
              memory: [],
              memoryBreakdown: { weightsBytes: 0, contextBytes: 0, overheadBytes: 0 },
              placement: { deviceBytes: 0, hostBytes: 0, diskBytes: 0, lookupDiskBytes: 0 },
              residency: {
                _tag: "Resident",
                performance: { _tag: "Estimated", samples: [{ contextTokens: 4096, estimatedTokensPerSecond: 2 }] },
              },
              drafter: { _tag: "None" },
            }],
          },
        }],
      },
    } as unknown as ModelAssessmentsSnapshot

    const assessment = coordinatedAssessment(snapshot, llamaModelId)
    expect(assessment?._tag).toBe("Assessed")
    if (assessment?._tag !== "Assessed") return

    const entry = customSource(nativeCustomModel({ modelId: llamaModelId }))
    const projected = projectPresentLocalModel({
      entry,
      explore: Option.none(),
      allExplore: [],
      assessment,
      instances: [],
      related: [],
      drafterChoice: { _tag: "Auto" },
    })
    const state = Option.getOrThrow(projected).servingState
    expect(state._tag).toBe("Assessed")
    if (state._tag !== "Assessed") return
    expect(state.capabilities.reasoning).toEqual({
      supported: false, efforts: ["none"], defaultEffort: Option.some("none"),
    })
  })

  it("preserves ICN's native unavailability failure", () => {
    const nativeFailure = {
      code: "invalid_artifact",
      message: "The selected GGUF artifact is invalid",
      retryable: false,
    }
    const entry = customSource(nativeCustomModel({
      modelId: testModelId,
      state: {
        _tag: "Unavailable",
        installation: { _tag: "Resolved", installedBytes: 1, ownership: "External", primaryPath: "/models/test.gguf" },
        failure: nativeFailure,
      },
    }))
    const projected = projectPresentLocalModel({
      entry,
      explore: Option.none(),
      allExplore: [],
      assessment: undefined,
      instances: [],
      related: [],
      drafterChoice: { _tag: "Auto" },
    })
    expect(Option.getOrThrow(projected).servingState).toEqual({
      _tag: "Failed",
      profile: Option.some({ contextLength: 32_768 }),
      failure: nativeFailure,
    })
  })

  it("clamps capabilities.vision to false when visionChoice is Disabled even if assessment still reports vision: true", () => {
    const entry = customSource(nativeCustomModel({
      modelId: testModelId,
      origin: { _tag: "Found", source: { _tag: "HuggingFaceCache" } },
      state: {
        _tag: "Ready",
        installation: { _tag: "Resolved", installedBytes: 1, ownership: "External", primaryPath: "/models/test.gguf" },
        model: readyModel,
      },
    }))
    const projected = projectPresentLocalModel({
      entry,
      explore: Option.none(),
      allExplore: [],
      assessment: {
        _tag: "Assessed",
        assessment: fitsAssessment,
        capabilities: {
          vision: true,
          tools: true,
          structuredOutput: true,
          reasoning: {
            supported: false,
            efforts: [],
            defaultEffort: Option.none(),
          },
        },
        drafter: undefined,
        drafterWithheld: false,
      },
      instances: [],
      related: [],
      drafterChoice: { _tag: "Auto" },
      visionChoice: { _tag: "Disabled" },
    })

    const model = Option.getOrThrow(projected)
    expect(model.visionChoice).toEqual({ _tag: "Disabled" })
    expect(model.servingState._tag).toBe("Assessed")
    if (model.servingState._tag !== "Assessed") return
    expect(model.servingState.capabilities.vision).toBe(false)
    expect(model.servingState.capabilities.tools).toBe(true)
  })
})

describe("automatic assessment projection", () => {
  it("keeps a pending slice assessing", () => {
    const pending = {
      revision: 1,
      environmentId: "environment",
      measurement: { _tag: "Measured" },
      models: { _tag: "Pending", sourceRevision: 1 },
    } as unknown as ModelAssessmentsSnapshot
    expect(coordinatedAssessment(pending, testModelId)).toBeUndefined()
  })

  it("drops exact targets", () => {
    const targetFailure = {
      revision: 3,
      environmentId: "environment",
      measurement: { _tag: "Measured" },
      models: {
        _tag: "Available",
        sourceRevision: 1,
        entries: [{
          subject: { modelId: testModelId },
          state: { _tag: "Dropped" },
        }],
      },
    } as unknown as ModelAssessmentsSnapshot
    expect(coordinatedAssessment(targetFailure, testModelId)).toEqual({ _tag: "Dropped" })
  })

  it("drops only the target whose capabilities violate the product contract", () => {
    const badId = ModelIdSchema.make("hf:owner/bad-model-GGUF/bad-model-Q4_K_M.gguf")
    const entry = (id: typeof testModelId, reasoning: unknown) => ({
      subject: { modelId: id },
      state: {
        _tag: "Assessed",
        capabilities: { vision: false, tools: true, structuredOutput: true, reasoning },
        templateFingerprint: "template",
        fingerprint: Option.none(),
        drafterWithheld: Option.none(),
        profiles: [{
          _tag: "Fits",
          assessmentId: "assessment",
          profile: { contextLength: 4096 },
          served: { contextLength: 4096 },
          memory: [],
          memoryBreakdown: { weightsBytes: 0, contextBytes: 0, overheadBytes: 0 },
          placement: { deviceBytes: 0, hostBytes: 0, diskBytes: 0, lookupDiskBytes: 0 },
          residency: {
            _tag: "Resident",
            performance: { _tag: "Estimated", samples: [{ contextTokens: 4096, estimatedTokensPerSecond: 2 }] },
          },
          drafter: { _tag: "None" },
        }],
      },
    })
    const snapshot = {
      revision: 1,
      environmentId: "environment",
      measurement: { _tag: "Measured" },
      models: {
        _tag: "Available",
        sourceRevision: 1,
        entries: [
          entry(testModelId, { supported: true, efforts: ["none", "high"], defaultEffort: Option.some("high") }),
          entry(badId, { supported: true, efforts: [], defaultEffort: Option.none() }),
        ],
      },
    } as unknown as ModelAssessmentsSnapshot

    expect(coordinatedAssessment(snapshot, testModelId)?._tag).toBe("Assessed")
    expect(coordinatedAssessment(snapshot, badId)).toEqual({ _tag: "Dropped" })
  })

  it("decodes pending assessments during Measuring with and without progress", () => {
    for (const progress of [
      Option.none(),
      Option.some({ completed: 15, total: 113, phase: "MemoryAndStorage" as const }),
    ]) {
      const measuring = projectAssessment(
        {
          revision: 2,
          environmentId: "env",
          models: { _tag: "Pending", sourceRevision: 1 },
          measurement: { _tag: "Measuring", progress },
        } as unknown as ModelAssessmentsSnapshot,
        {
          _tag: "Fits",
          assessmentId: "assessment-2",
          profile: { contextLength: 32_768 },
          served: { contextLength: 32_768 },
          memory: [{ memoryDomainId: "system", capacityBytes: 64, requiredBytes: 32, remainingBytes: 32 }],
          memoryBreakdown: { weightsBytes: 24, contextBytes: 4, overheadBytes: 4 },
          placement: { deviceBytes: 24, hostBytes: 0, diskBytes: 0, lookupDiskBytes: 0 },
          residency: { _tag: "Resident", performance: { _tag: "Pending" } },
          projector: { _tag: "None" },
          drafter: { _tag: "None" },
        } as unknown as ModelAssessment,
      )
      expect(measuring._tag === "Fits" && measuring.residency.performance).toEqual({
        _tag: "Pending",
        measurement: { _tag: "Measuring", progress },
      })
    }
  })

  it("carries the machine's measurement progress into a pending speed", () => {
    const snapshot = {
      revision: 4,
      environmentId: "environment",
      measurement: { _tag: "Failed", retryAt: 1_000 },
      models: {
        _tag: "Available",
        sourceRevision: 1,
        entries: [{
          subject: { modelId: testModelId },
          state: {
            _tag: "Assessed",
            capabilities: {
              vision: false,
              tools: true,
              structuredOutput: true,
              reasoning: { supported: true, efforts: ["none", "high"], defaultEffort: Option.some("high") },
            },
            drafterWithheld: Option.none(),
            profiles: [{
              _tag: "Fits",
              profile: { contextLength: 32_768 },
              served: { contextLength: 32_768 },
              assessmentId: "assessment",
              memory: [],
              memoryBreakdown: { weightsBytes: 0, contextBytes: 0, overheadBytes: 0 },
              placement: { deviceBytes: 0, hostBytes: 0, diskBytes: 0, lookupDiskBytes: 0 },
              residency: {
                _tag: "Streamed",
                bank: { experts: 100, slots: 60, floorSlots: 10, coldExperts: { _tag: "Disk" } },
                performance: { _tag: "Pending" },
                floorPerformance: { _tag: "Pending" },
              },
              drafter: { _tag: "None" },
            }],
          },
        }],
      },
    } as unknown as ModelAssessmentsSnapshot
    const coordinated = coordinatedAssessment(snapshot, testModelId)
    const fits = coordinated?._tag === "Assessed" && coordinated.assessment._tag === "Fits"
      ? coordinated.assessment
      : undefined
    expect(fits?.residency).toEqual({
      _tag: "Streamed",
      bank: { experts: 100, slots: 60, floorSlots: 10, coldExperts: { _tag: "Disk" } },
      performance: { _tag: "Pending", measurement: { _tag: "Failed", retryAt: 1_000 } },
      floorPerformance: { _tag: "Pending", measurement: { _tag: "Failed", retryAt: 1_000 } },
    })
  })
})

describe("local model preparation projection", () => {
  const sources = (
    reconciliationComplete: boolean,
    exploreModels: number,
    discoveredModels: number,
  ): LocalModelSourcesState => ({
    localModelsRevision: 1,
    reconciliationComplete,
    exploreModels: Array.from({ length: exploreModels }) as unknown as LocalModelSourcesState["exploreModels"],
    families: [],
    legacyAliases: new Map(),
    legacyDrafterAliases: new Map(),
    localModels: Array.from({ length: discoveredModels }) as unknown as LocalModelSourcesState["localModels"],
    hiddenModels: [],
    unsupported: [],
  })
  const entries = (settled: number, total: number, prefix: string) => Array.from({ length: total }, (_, index) => ({
    subject: {
      modelId: ModelIdSchema.make(`hf:owner/${prefix}/variant-${index}.gguf`),
    },
    state: index < settled
      ? { _tag: "Dropped" as const }
      : { _tag: "Assessing" as const },
  }))

  it("projects live counts and allows the assessment total to grow", () => {
    const discovering = projectLocalModelPreparation(
      sources(false, 4, 1),
      {
        revision: 1,
        environmentId: "environment",
        measurement: { _tag: "Measured" },
        models: {
          _tag: "Available",
          sourceRevision: 1,
          entries: entries(2, 4, "discovering"),
        },
      } as unknown as ModelAssessmentsSnapshot,
    )
    const discovered = projectLocalModelPreparation(
      sources(true, 4, 3),
      {
        revision: 2,
        environmentId: "environment",
        measurement: { _tag: "Measured" },
        models: {
          _tag: "Available",
          sourceRevision: 1,
          entries: entries(5, 7, "discovered"),
        },
      } as unknown as ModelAssessmentsSnapshot,
    )

    expect(discovering).toEqual({
      discovery: { complete: false, modelsFound: 1 },
      assessment: { complete: false, settledModels: 2, totalModels: 4 },
      measurement: { _tag: "Measured" },
    })
    expect(discovered).toEqual({
      discovery: { complete: true, modelsFound: 3 },
      assessment: { complete: false, settledModels: 5, totalModels: 7 },
      measurement: { _tag: "Measured" },
    })
  })

  it("is complete once every entry in the unified models domain settles", () => {
    expect(projectLocalModelPreparation(
      sources(true, 2, 1),
      {
        revision: 1,
        environmentId: "environment",
        measurement: { _tag: "Measured" },
        models: {
          _tag: "Available",
          sourceRevision: 1,
          entries: entries(3, 3, "complete"),
        },
      } as unknown as ModelAssessmentsSnapshot,
    )).toEqual({
      discovery: { complete: true, modelsFound: 1 },
      assessment: { complete: true, settledModels: 3, totalModels: 3 },
      measurement: { _tag: "Measured" },
    })
  })

  it("stays complete across a source revision the assessments have not caught up to", () => {
    expect(projectLocalModelPreparation(
      { ...sources(true, 2, 1), localModelsRevision: 2 },
      {
        revision: 2,
        environmentId: "environment",
        measurement: { _tag: "Measured" },
        models: {
          _tag: "Available",
          sourceRevision: 1,
          entries: entries(3, 3, "stale"),
        },
      } as unknown as ModelAssessmentsSnapshot,
    )).toEqual({
      discovery: { complete: true, modelsFound: 1 },
      assessment: { complete: true, settledModels: 3, totalModels: 3 },
      measurement: { _tag: "Measured" },
    })
  })

  it("projects standing hardware benchmark progress into preparation.measurement", () => {
    const progress = { completed: 42, total: 113, phase: "PromptProcessing" as const }
    expect(projectLocalModelPreparation(
      sources(true, 4, 0),
      {
        revision: 3,
        environmentId: "environment",
        measurement: { _tag: "Measuring", progress: Option.some(progress) },
        models: {
          _tag: "Available",
          sourceRevision: 1,
          entries: entries(4, 4, "measuring"),
        },
      } as unknown as ModelAssessmentsSnapshot,
    )).toEqual({
      discovery: { complete: true, modelsFound: 0 },
      assessment: { complete: true, settledModels: 4, totalModels: 4 },
      measurement: { _tag: "Measuring", progress: Option.some(progress) },
    })
  })
})

describe("local acquisition projection", () => {
  const installation = {
    _tag: "Resolved" as const,
    installedBytes: 1,
    primaryPath: "/model.gguf",
    ownership: "Magnitude" as const,
  }
  const installedSource = (overrides: Readonly<Record<string, unknown>> = {}) =>
    customSource(nativeCustomModel({
      modelId: addedId,
      origin: { _tag: "Added", repository: "owner/model-GGUF", commit: "c0ffee" },
      sizeBytes: 7,
      state: { _tag: "Ready", installation, model: readyModel },
      ...overrides,
    })).source

  const relatedTarget = (state: ModelDownloadEncoded["state"]) => [
    { kind: "Target" as const, download: targetDownload("dl-1", state) },
  ]

  it("projects an update when a newer commit is recorded", () => {
    expect(projectLocalAcquisition(
      addedOrigin,
      installedSource({ updateCommit: "newcommit" }),
      [],
      { _tag: "Unloaded" },
    )).toEqual(Option.some({
      _tag: "UpdateAvailable",
      installation,
      residencyState: { _tag: "Unloaded" },
      parts: ["Model"],
    }))
  })

  it("projects post-download optimization as an installed model with its tuning progress", () => {
    const related = relatedTarget({
      _tag: "Optimizing",
      progress: { stage: "tuning", completed: 3, total: 12, device: { id: "metal:0", backend: "metal" } },
    })
    expect(projectLocalAcquisition(
      addedOrigin,
      installedSource(),
      related,
      { _tag: "Unloaded" },
    )).toEqual(Option.some({
      _tag: "Optimizing",
      installation,
      residencyState: { _tag: "Unloaded" },
      progress: { stage: "tuning", completed: 3, total: 12, device: Option.some({ deviceId: "metal:0", backend: "metal" }) },
    }))
  })

  it("projects an optimization waiting for the device as pending, neither tuning nor done", () => {
    const related = relatedTarget({
      _tag: "Optimizing",
      progress: { stage: "waiting", completed: 0, total: 0, device: { id: "metal:0", backend: "metal" } },
    })
    expect(projectLocalAcquisition(
      addedOrigin,
      installedSource(),
      related,
      { _tag: "Ready" } as never,
    )).toEqual(Option.some({
      _tag: "OptimizationPending",
      installation,
      residencyState: { _tag: "Ready" },
    }))
  })

  it("keeps an optimizing download finishing until the local store observes its installation", () => {
    const related = relatedTarget({
      _tag: "Optimizing",
      progress: { stage: "preparing", completed: 0, total: 0 },
    })
    expect(projectLocalAcquisition(
      addedOrigin,
      installedSource({ state: { _tag: "NotInstalled" } }),
      related,
      { _tag: "Unloaded" },
    )).toEqual(Option.some({
      _tag: "Installing",
      progress: { stage: "publishing", completedBytes: 7, totalBytes: 7, bytesPerSecond: Option.none() },
    }))
  })

  it("folds integrated GPU carve-out domains onto system in projected assessments so requiredSystemMemoryBytes agrees (#612)", () => {
    const carveoutStoreId = "device-memory:uuid:00000000c60000000000000000000000"
    const fold: MemoryDomainFold = {
      canonicalDomainId: (storeId) =>
        LocalInferenceMemoryDomainIdSchema.make(storeId === carveoutStoreId ? "system" : storeId),
      key: `system:${carveoutStoreId}`,
    }
    const snapshot = {
      environmentId: "env-780m",
      measurement: { _tag: "Measured" },
      models: { _tag: "Pending" },
    } as unknown as ModelAssessmentsSnapshot
    const assessment = {
      _tag: "Fits",
      assessmentId: "fit-780m",
      profile: { contextLength: 32_768 },
      served: { contextLength: 32_768 },
      memory: [{
        memoryDomainId: carveoutStoreId,
        capacityBytes: 28_000,
        requiredBytes: 20_000,
        remainingBytes: 8_000,
      }],
      memoryBreakdown: { weightsBytes: 16_000, contextBytes: 3_000, overheadBytes: 1_000 },
      placement: {
        deviceBytes: 16_000,
        hostBytes: 0,
        diskBytes: 0,
        lookupDiskBytes: 0,
        mesh: Option.none(),
      },
      residency: {
        _tag: "Resident",
        performance: { _tag: "Pending" },
      },
      drafter: { _tag: "None" },
    } as unknown as ModelAssessment

    const projected = projectAssessment(snapshot, assessment, fold)
    expect(projected._tag).toBe("Fits")
    if (projected._tag !== "Fits") throw new Error("expected Fits")
    expect(projected.memory.domains).toEqual([{
      memoryDomainId: "system",
      capacityBytes: 28_000,
      requiredBytes: 20_000,
      remainingBytes: 8_000,
    }])
    expect(projected.memory.requiredSystemMemoryBytes).toBe(20_000)
  })
})

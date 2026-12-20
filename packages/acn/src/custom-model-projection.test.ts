import { Option, Schema } from "effect"
import { describe, expect, it } from "vitest"
import { DrafterReferenceSchema, type LocalInferenceHardware } from "@magnitudedev/acn-protocol"
import { UnsupportedReason, type ModelAssessmentsSnapshot } from "@magnitudedev/icn-protocol/schemas"
import { projectLocalModels, projectPresentLocalModel } from "./local-models"
import { projectRecommendations } from "./recommendations"
import { currentDownload, modelDownloadsFor } from "./custom-model-downloads"
import type { ExploreModelSource, LocalModelSourcesState } from "./local-model-sources"
import {
  addedId,
  customModelsConfig,
  customSource,
  drafterDownload,
  drafterReference,
  foundId,
  localId,
  nativeCustomModel,
  nativeDownload,
  targetDownload,
} from "./custom-models.test-support"

const capabilities = {
  vision: false,
  tools: true,
  structuredOutput: true,
  reasoning: { supported: false, efforts: [], defaultEffort: Option.none() },
}

const assessed = (assessment: Record<string, unknown>) => ({
  _tag: "Assessed" as const,
  assessment: assessment as never,
  capabilities: capabilities as never,
  drafter: undefined,
  drafterWithheld: false,
})

const fits = assessed({
  _tag: "Fits",
  assessmentId: "assessment",
  environmentId: "environment",
  profile: { contextLength: 32_768 },
  served: { contextLength: 32_768 },
  memory: { domains: [], totalRequiredBytes: 0, requiredSystemMemoryBytes: 0, breakdown: { weightsBytes: 0, contextBytes: 0, overheadBytes: 0 } },
  placement: { deviceBytes: 0, hostBytes: 0, diskBytes: 0, lookupDiskBytes: 0 },
  residency: {
    _tag: "Resident",
    performance: { _tag: "Estimated", samples: [{ contextTokens: 32_768, estimatedTokensPerSecond: 30 }] },
  },
})

const unsupported = assessed({
  _tag: "Unsupported",
  environmentId: "environment",
  profile: Option.some({ contextLength: 32_768 }),
  reasons: [{ _tag: "Architecture", architecture: "deepseek4" }],
  detail: "",
})

const inputs = (
  entry = customSource(nativeCustomModel()),
  overrides: Partial<Parameters<typeof projectPresentLocalModel>[0]> = {},
) => ({
  entry,
  explore: Option.none<ExploreModelSource>(),
  allExplore: [] as readonly ExploreModelSource[],
  assessment: fits,
  instances: [],
  related: [],
  drafterChoice: { _tag: "Auto" } as const,
  ...overrides,
})

const attachedDrafter = {
  method: { _tag: "DFlash" },
  reference: drafterReference,
  state: { _tag: "Ready" },
  updateAvailable: false,
}

const curatedExploreDrafterRef = Schema.decodeUnknownSync(DrafterReferenceSchema)({
  _tag: "HuggingFace",
  repository: "magnitudedev/Qwen3.6-35B-A3B-DFlash-GGUF",
  commit: "dflashrev",
  path: "Qwen3.6-35B-A3B-DFlash.gguf",
})

describe("custom model rows", () => {
  it("projects a found model as external, assessed, and unranked with its source tag", () => {
    const row = Option.getOrThrow(projectPresentLocalModel(inputs()))
    expect(row.origin).toEqual(Option.some({ _tag: "Found", source: { _tag: "HuggingFaceCache" } }))
    expect(row.presentation.sourceLabel).toEqual(Option.some("Hugging Face cache"))
    expect(row.presentation.variantLabel).toBe("Q4_K_M")
    expect(row.presentation.sourceUrls).toEqual(["https://huggingface.co/other/found-GGUF"])
    expect(row.acquisitionState._tag).toBe("External")
    expect(row.servingState._tag).toBe("Assessed")
  })

  it("shows the license ICN read for a custom model, and none when it read nothing", () => {
    const licensed = Option.getOrThrow(projectPresentLocalModel(inputs(customSource(nativeCustomModel({ license: "apache-2.0" })))))
    expect(licensed.presentation.license).toEqual(Option.some("apache-2.0"))
    expect(Option.getOrThrow(projectPresentLocalModel(inputs())).presentation.license).toEqual(Option.none())
    expect(Option.getOrThrow(projectPresentLocalModel(inputs(customSource(nativeCustomModel({ license: "  " }))))).presentation.license)
      .toEqual(Option.none())
  })

  it("keeps an automatic drafter ICN hasn't worked out yet apart from no drafter", () => {
    const pending = Option.getOrThrow(projectPresentLocalModel(inputs(customSource(nativeCustomModel({ drafterPending: true })))))
    expect(pending.drafter).toEqual(Option.none())
    expect(pending.drafterPending).toBe(true)
    expect(Option.getOrThrow(projectPresentLocalModel(inputs())).drafterPending).toBe(false)
  })

  it("names a model by ICN's display name and the quantization its file names", () => {
    const row = Option.getOrThrow(projectPresentLocalModel(inputs(customSource(nativeCustomModel({
      displayName: "MiniCPM5 1B",
      variantLabel: "Q3_K_M",
    })))))
    expect(row.presentation.displayName).toBe("MiniCPM5 1B")
    expect(row.presentation.variantLabel).toBe("Q3_K_M")
  })

  it("lists unsupported external models apart and keeps an unsupported added model removable", () => {
    expect(projectPresentLocalModel(inputs(undefined, { assessment: unsupported }))).toEqual(Option.none())
    const added = customSource(nativeCustomModel({
      modelId: addedId,
      origin: { _tag: "Added", repository: "owner/model-GGUF", commit: "c0ffee" },
    }))
    const row = Option.getOrThrow(projectPresentLocalModel(inputs(added, { assessment: unsupported })))
    expect(row.servingState._tag === "Assessed" && row.servingState.assessment._tag).toBe("Unsupported")
  })

  it("projects an added model's download as installation progress, then its failure", () => {
    const added = customSource(nativeCustomModel({
      modelId: addedId,
      origin: { _tag: "Added", repository: "owner/model-GGUF", commit: "c0ffee" },
      state: { _tag: "NotInstalled" },
    }))
    const downloading = modelDownloadsFor(addedId, [targetDownload("d1", {
      _tag: "Downloading", completedBytes: 5, totalBytes: 10, stage: "downloading", bytesPerSecond: 2,
    })])
    expect(Option.getOrThrow(projectPresentLocalModel(inputs(added, { related: downloading }))).acquisitionState).toEqual({
      _tag: "Installing",
      progress: { stage: "downloading", completedBytes: 5, totalBytes: 10, bytesPerSecond: Option.some(2) },
    })
    expect(Option.getOrThrow(projectPresentLocalModel(inputs(added, { related: downloading }))).servingState._tag).toBe("Assessing")
    const failed = modelDownloadsFor(addedId, [targetDownload("d1", {
      _tag: "Failed", acknowledged: false, completedBytes: 5, totalBytes: 10, failure: { _tag: "NetworkUnavailable" },
    })])
    expect(Option.getOrThrow(projectPresentLocalModel(inputs(added, { related: failed }))).acquisitionState).toEqual({
      _tag: "InstallFailed", failure: { _tag: "NetworkUnavailable" },
    })
    expect(Option.getOrThrow(projectPresentLocalModel(inputs(added, { related: [] }))).acquisitionState).toEqual({ _tag: "NotInstalled" })
  })

  it("omits an external model whose files are gone and fails an unreadable one", () => {
    expect(projectPresentLocalModel(inputs(customSource(nativeCustomModel({ state: { _tag: "NotInstalled" } }))))).toEqual(Option.none())
    const unreadable = Option.getOrThrow(projectPresentLocalModel(inputs(customSource(nativeCustomModel({
      state: {
        _tag: "Unavailable",
        failure: { code: "unreadable", message: "Unreadable", retryable: false },
        installation: { _tag: "Resolved", installedBytes: 1, ownership: "External", primaryPath: "/m.gguf" },
      },
    })))))
    expect(unreadable.acquisitionState._tag).toBe("Unavailable")
    expect(unreadable.servingState._tag).toBe("Failed")
  })

  it("reports a drafter-only download, its failure, and a curated drafter update", () => {
    const entry = customSource(nativeCustomModel({ drafter: { ...attachedDrafter, state: { _tag: "NotInstalled" } } }))
    const downloading = modelDownloadsFor(foundId, [drafterDownload("dd", {
      _tag: "Pending", completedBytes: 0, totalBytes: 900,
    })])
    expect(Option.getOrThrow(projectPresentLocalModel(inputs(entry, { related: downloading }))).drafter).toMatchObject(Option.some({
      availability: { _tag: "Downloading", progress: { stage: "queued", totalBytes: 900 } },
      updateAvailable: false,
    }))
    const failed = modelDownloadsFor(foundId, [drafterDownload("dd", {
      _tag: "Failed", acknowledged: false, completedBytes: 0, totalBytes: 900, failure: { _tag: "CorruptDownload" },
    })])
    expect(Option.getOrThrow(projectPresentLocalModel(inputs(entry, { related: failed }))).drafter).toMatchObject(Option.some({
      availability: { _tag: "DownloadFailed", failure: { _tag: "CorruptDownload" } },
    }))
    const present = Option.getOrThrow(projectPresentLocalModel(inputs(customSource(nativeCustomModel({ drafter: attachedDrafter })))))
    expect(Option.map(present.drafter, ({ availability }) => availability._tag)).toEqual(Option.some("Present"))

    // ICN reports the update on the attached drafter: a curated drafter serving its earlier revision
    // while Explore has a newer one. ACN shows it for every model using the drafter.
    const curatedDrafter = (updateAvailable: boolean) => customSource(nativeCustomModel({
      drafter: {
        method: { _tag: "DFlash" },
        reference: curatedExploreDrafterRef,
        state: { _tag: "Ready" },
        updateAvailable,
      },
    }))
    const allExplore = [{
      id: "hf:unsloth/Qwen3.6-35B-A3B-MTP-GGUF/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf",
      source: {
        displayName: "Qwen3.6 35B-A3B",
        drafter: Option.some({
          method: { _tag: "DFlash" },
          reference: curatedExploreDrafterRef,
          repository: "magnitudedev/Qwen3.6-35B-A3B-DFlash-GGUF",
          sizeBytes: 1,
        }),
      },
    }] as unknown as readonly ExploreModelSource[]
    expect(Option.map(Option.getOrThrow(projectPresentLocalModel(inputs(curatedDrafter(true), { allExplore }))).drafter,
      ({ updateAvailable, name, label, availability }) => ({ updateAvailable, name, label, availability: availability._tag })))
      .toEqual(Option.some({
        updateAvailable: true,
        name: "Magnitude DFlash for Qwen3.6 35B-A3B",
        label: "Trained for Qwen3.6 35B-A3B",
        availability: "Present",
      }))
    expect(Option.map(Option.getOrThrow(projectPresentLocalModel(inputs(curatedDrafter(false), { allExplore }))).drafter,
      ({ updateAvailable }) => updateAvailable)).toEqual(Option.some(false))
  })
})

describe("attached drafters", () => {
  const recommendedDrafter = {
    category: "CuratedDrafter",
    reference: drafterReference,
    name: "Magnitude DFlash for Qwen3.5 4B",
    label: "Trained for Qwen3.5 4B",
    sizeBytes: 1_530_000_000,
    lineage: "Fingerprint",
    verdict: { _tag: "Bound", method: { _tag: "DFlash" }, memoryBytes: 1_530_000_000 },
    automatic: true,
    onThisComputer: false,
    method: { _tag: "DFlash" },
  }
  const builtInHeadsVerdict = { _tag: "Bound" as const, method: { _tag: "Mtp" as const }, memoryBytes: 619_000_000 }
  const withHeads = { ...fits, drafter: builtInHeadsVerdict }
  const recommendedButMissing = customSource(nativeCustomModel({
    drafter: { ...attachedDrafter, state: { _tag: "NotInstalled" } },
    recommendedDrafter,
  }))

  it("offers a found model's automatic drafter that was never downloaded instead of reporting a failure", () => {
    const row = Option.getOrThrow(projectPresentLocalModel(inputs(recommendedButMissing, { assessment: withHeads })))
    expect(row.drafter).toEqual(Option.none())
    expect(Option.map(row.recommendedDrafter, ({ verdict, sizeBytes }) => ({ verdict, sizeBytes }))).toEqual(Option.some({
      verdict: { _tag: "Bound", method: { _tag: "DFlash" }, memoryBytes: 1_530_000_000 },
      sizeBytes: 1_530_000_000,
    }))
  })

  it("keeps a chosen drafter that is missing as an interrupted download with its own verdict", () => {
    const row = Option.getOrThrow(projectPresentLocalModel(inputs(recommendedButMissing, {
      assessment: withHeads,
      drafterChoice: { _tag: "Reference", reference: drafterReference },
    })))
    expect(row.drafter).toMatchObject(Option.some({
      availability: { _tag: "DownloadFailed", failure: { _tag: "Interrupted" } },
      verdict: { _tag: "Bound", method: { _tag: "DFlash" }, memoryBytes: 1_530_000_000 },
      sizeBytes: 1_530_000_000,
    }))
  })

  it("attaches a folder model's automatic drafter beside it once ICN finds it there", () => {
    const beside = { _tag: "Local", path: "/home/me/fx/g4imp/mtp-gemma-4-E2B-it-Q4_0.gguf" }
    const mtp = { _tag: "Bound", method: { _tag: "Mtp" }, memoryBytes: 200_000_000 }
    const imported = customSource(nativeCustomModel({
      modelId: localId,
      origin: { _tag: "Found", source: { _tag: "Folder", path: "/home/me/fx/g4imp" } },
      files: [{ path: "/home/me/fx/g4imp/gemma-4-E2B-it-Q4_0.gguf", sizeBytes: 1_000 }],
      drafter: { method: { _tag: "Mtp" }, reference: beside, state: { _tag: "Ready" }, updateAvailable: false },
      recommendedDrafter: {
        category: "NextToModel",
        reference: beside,
        name: "mtp-gemma-4-E2B-it-Q4_0.gguf",
        label: "In this folder",
        sizeBytes: 200_000_000,
        lineage: "Lineage",
        verdict: mtp,
        automatic: true,
        onThisComputer: true,
        method: { _tag: "Mtp" },
      },
    }))
    const row = Option.getOrThrow(projectPresentLocalModel(inputs(imported)))
    expect(row.drafter).toMatchObject(Option.some({
      name: "mtp-gemma-4-E2B-it-Q4_0.gguf",
      availability: { _tag: "Present" },
      verdict: mtp,
    }))
  })

  it("never gives a present drafter the verdict of a different method", () => {
    const present = customSource(nativeCustomModel({ drafter: attachedDrafter, recommendedDrafter }))
    expect(Option.map(Option.getOrThrow(projectPresentLocalModel(inputs(present, { assessment: withHeads }))).drafter, ({ verdict }) => verdict))
      .toEqual(Option.some({ _tag: "Bound", method: { _tag: "DFlash" }, memoryBytes: 1_530_000_000 }))
    const assessedDFlash = { _tag: "Bound" as const, method: { _tag: "DFlash" as const }, memoryBytes: 1_600_000_000 }
    expect(Option.map(Option.getOrThrow(projectPresentLocalModel(inputs(present, { assessment: { ...fits, drafter: assessedDFlash } }))).drafter,
      ({ verdict }) => verdict)).toEqual(Option.some(assessedDFlash))
  })
})

describe("custom model downloads", () => {
  it("relates each download to the model it was started for: an added target, or a drafter alone", () => {
    const target = targetDownload("t", { _tag: "Completed" })
    const drafter = drafterDownload("d", { _tag: "Completed" })
    const addedDrafter = drafterDownload("ad", { _tag: "Completed" }, addedId)
    const downloads = [target, drafter, addedDrafter]
    expect(modelDownloadsFor(addedId, downloads).map(({ kind, download }) => [kind, download.id]))
      .toEqual([["Target", "t"], ["Drafter", "ad"]])
    expect(modelDownloadsFor(foundId, downloads).map(({ kind }) => kind)).toEqual(["Drafter"])
    expect(modelDownloadsFor(localId, downloads)).toEqual([])
  })

  it("lets a newer attempt supersede an older failure", () => {
    const failed = targetDownload("old", {
      _tag: "Failed", acknowledged: false, completedBytes: 5, totalBytes: 10, failure: { _tag: "NetworkUnavailable" },
    })
    const added = customSource(nativeCustomModel({
      modelId: addedId,
      origin: { _tag: "Added", repository: "owner/model-GGUF", commit: "c0ffee" },
    }))
    const retried = modelDownloadsFor(addedId, [failed, targetDownload("new", { _tag: "Completed" })])
    expect(currentDownload(retried, "Target")).toEqual(Option.none())
    expect(Option.getOrThrow(projectPresentLocalModel(inputs(added, { related: retried }))).acquisitionState._tag).toBe("Installed")
    expect(currentDownload(modelDownloadsFor(addedId, [failed]), "Target").pipe(Option.map(({ id }) => id)))
      .toEqual(Option.some("old"))
  })

  it("follows a curated drafter's download, whose package names no attached repository file", () => {
    const curatedDrafter = nativeDownload("curated", foundId, {
      repository: "magnitudedev/curated-drafters", revision: "r1", path: "drafter.gguf",
    }, { _tag: "Downloading", completedBytes: 3, totalBytes: 9, stage: "downloading" })
    expect(modelDownloadsFor(foundId, [curatedDrafter]).map(({ kind }) => kind)).toEqual(["Drafter"])
  })
})

describe("local models state", () => {
  const sources = (
    models: LocalModelSourcesState["localModels"],
    hiddenModels: LocalModelSourcesState["hiddenModels"] = [],
  ): LocalModelSourcesState => ({
    localModelsRevision: 2,
    reconciliationComplete: true,
    exploreModels: [],
    families: [],
    legacyAliases: new Map(),
    legacyDrafterAliases: new Map(),
    localModels: models,
    hiddenModels,
    unsupported: [{
      displayName: "",
      origin: { _tag: "Found", source: { _tag: "Ollama" } },
      path: "/ollama/blobs/sha256-1",
      reasons: [],
      detail: "unknown architecture",
    } as never],
  })

  const assessments = (
    modelIds: readonly string[],
    drafterWithheld = false,
    drafter: Record<string, unknown> = { _tag: "None" },
  ) => ({
    revision: 1,
    environmentId: "environment",
    measurement: { _tag: "Measured" },
    models: {
      _tag: "Available",
      sourceRevision: 2,
      entries: modelIds.map((modelId) => ({
        subject: { modelId },
        state: {
          _tag: "Assessed",
          capabilities,
          fingerprint: Option.none(),
          templateFingerprint: "t",
          drafterWithheld: drafterWithheld ? Option.some(true) : Option.none(),
          profiles: [{
            _tag: "Fits",
            assessmentId: `a-${modelId}`,
            drafter,
            memory: [],
            memoryBreakdown: { weightsBytes: 0, contextBytes: 0, overheadBytes: 0 },
            placement: { deviceBytes: 0, hostBytes: 0, diskBytes: 0, lookupDiskBytes: 0 },
            residency: {
              _tag: "Resident",
              performance: { _tag: "Estimated", samples: [{ contextTokens: 32_768, estimatedTokensPerSecond: 30 }] },
            },
            profile: { contextLength: 32_768 },
            served: { contextLength: 32_768 },
          }],
        },
      })),
    },
  }) as unknown as ModelAssessmentsSnapshot

  const exploreEntry = (
    id: string,
    groupId: string,
    overrides: Readonly<Record<string, unknown>> = {},
  ): ExploreModelSource => ({
    id,
    source: {
      groupId,
      legacyAliases: Option.none(),
      description: "",
      desired: {
        metadata: {
          format: "gguf",
          architecture: "qwen35moe",
          quantization: "q4_k_m",
          quantizationName: "Q4_K_M",
          storageBytes: 1,
          maximumContextLength: Option.some(32_768),
        },
        profile: { contextLength: 32_768 },
        speculativeMethod: Option.none(),
      },
      displayName: "Explore Model",
      quant: {
        repository: "owner/explore-GGUF",
        revision: "rev1",
        path: "model-Q4_K_M.gguf",
        name: "Q4_K_M",
        downloadBytes: 1,
        projector: Option.none(),
      },
      drafter: Option.none(),
      license: "apache-2.0",
      parameterization: { architecture: "dense", totalParameters: 1 },
      developer: { lab: "alibaba", name: "Alibaba", country: "CN" },
      quantizationAware: false,
      releaseDate: "2026-08-29",
      sourceUrls: [],
      intelligence: 1,
      variantLabel: "Q4",
      ...overrides,
    },
  }) as unknown as ExploreModelSource

  it("lists hidden models apart, never as callable rows, and keeps unsupported reasons renderable", () => {
    const state = projectLocalModels({
      source: sources([customSource(nativeCustomModel({ drafter: attachedDrafter }))], [customSource(nativeCustomModel({
        modelId: "hf:other/hidden-GGUF/hidden.gguf",
        files: [{ path: "/models/hidden.gguf", sizeBytes: 1 }],
      }))]),
      assessment: assessments([foundId]),
      runtime: [],
      config: customModelsConfig({ hidden: ["hf:other/hidden-GGUF/hidden.gguf"] }),
      downloads: [],
    })
    expect(state.models.map(({ modelId }) => modelId)).toEqual([foundId])
    expect(state.hidden.map(({ modelId }) => modelId)).toEqual(["hf:other/hidden-GGUF/hidden.gguf"])
    expect(state.unsupported).toEqual([{
      modelId: Option.none(),
      displayName: "sha256-1",
      origin: { _tag: "Found", source: { _tag: "Ollama" } },
      path: "/ollama/blobs/sha256-1",
      reasons: [{ _tag: "Unknown", kind: "Unknown", detail: "unknown architecture" }],
      detail: "unknown architecture",
    }])
    expect(state.preparation).toEqual({
      discovery: { complete: true, modelsFound: 1 },
      assessment: { complete: true, settledModels: 1, totalModels: 1 },
      measurement: { _tag: "Measured" },
    })
  })

  it("reports missing projector bytes on an external Explore copy without reporting an update", () => {
    const modelId = "hf:unsloth/gemma-4-E4B-it-qat-GGUF/gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf"
    const explore = exploreEntry(modelId, "gemma-4-e4b-it-qat", {
      displayName: "Gemma 4 E4B",
      variantLabel: "Q4 QAT",
      quant: {
        repository: "unsloth/gemma-4-E4B-it-qat-GGUF",
        revision: "rev1",
        path: "gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf",
        name: "UD-Q4_K_XL",
        downloadBytes: 1,
        projector: Option.some({ path: "mmproj.gguf", sizeBytes: 987_000_000 }),
      },
    })
    const step = (hasProjector: boolean) => projectLocalModels({
      source: {
        ...sources([customSource(nativeCustomModel({
          modelId,
          ...(hasProjector ? { projector: { path: "/files/mmproj.gguf", sizeBytes: 987_000_000 } } : {}),
        }))]),
        exploreModels: [explore],
      },
      assessment: assessments([modelId]),
      runtime: [],
      config: customModelsConfig(),
      downloads: [],
    }).models[0]

    const lacking = step(false)
    const complete = step(true)
    expect(lacking?.acquisitionState._tag).toBe("External")
    expect(lacking?.missingProjectorBytes).toEqual(Option.some(987_000_000))
    expect(complete?.acquisitionState._tag).toBe("External")
    expect(complete?.missingProjectorBytes).toEqual(Option.none())
  })

  it("derives speculativeMethod from assessment.drafter and excludes withheld drafter bytes on uninstalled Explore models", () => {
    const modelId = "hf:unsloth/Qwen3.5-4B-MTP-GGUF/Qwen3.5-4B-UD-Q8_K_XL.gguf"
    const targetAndProjectorBytes = 4_200_000_000
    const drafterBytes = 790_000_000
    const totalBytes = targetAndProjectorBytes + drafterBytes
    const explore = exploreEntry(modelId, "qwen3.5-4b", {
      displayName: "Qwen3.5 4B",
      variantLabel: "Q8",
      quant: {
        repository: "unsloth/Qwen3.5-4B-MTP-GGUF",
        revision: "rev1",
        path: "Qwen3.5-4B-UD-Q8_K_XL.gguf",
        name: "UD-Q8_K_XL",
        downloadBytes: targetAndProjectorBytes,
        projector: Option.some({ path: "mmproj.gguf", sizeBytes: 600_000_000 }),
      },
      drafter: Option.some({
        method: { _tag: "DFlash2" },
        reference: {
          _tag: "HuggingFace",
          repository: "magnitudedev/Qwen3.5-4B-DFlash2-GGUF",
          commit: "dflash2rev",
          path: "Qwen3.5-4B-DFlash2.gguf",
        },
        repository: "magnitudedev/Qwen3.5-4B-DFlash2-GGUF",
        sizeBytes: drafterBytes,
      }),
      desired: {
        metadata: {
          format: "gguf",
          architecture: "qwen35moe",
          quantization: "q8_0",
          quantizationName: "Q8_0",
          storageBytes: totalBytes,
          maximumContextLength: Option.some(131_072),
        },
        profile: { contextLength: 131_072 },
        speculativeMethod: Option.some({ _tag: "DFlash2" }),
      },
    })

    const withheld = projectLocalModels({
      source: { ...sources([]), exploreModels: [explore] },
      assessment: assessments([modelId], true, { _tag: "None" }),
      runtime: [],
      config: customModelsConfig(),
      downloads: [],
    }).models[0]
    expect(withheld?.drafterWithheld).toBe(true)
    expect(withheld?.storageBytes).toBe(targetAndProjectorBytes)
    expect(withheld?.acquisitionState._tag).toBe("NotInstalled")
    expect(withheld?.servingState._tag).toBe("Assessed")
    if (withheld?.servingState._tag === "Assessed") {
      expect(withheld.servingState.speculativeMethod).toEqual(Option.none())
      expect(withheld.servingState.metadata.storageBytes).toBe(targetAndProjectorBytes)
    }

    // Even if a stale assessment still carried a Bound verdict alongside drafterWithheld, the projection clears speculativeMethod.
    const staleWithheld = projectLocalModels({
      source: { ...sources([]), exploreModels: [explore] },
      assessment: assessments([modelId], true, { _tag: "Bound", method: { _tag: "DFlash2" }, memoryBytes: drafterBytes }),
      runtime: [],
      config: customModelsConfig(),
      downloads: [],
    }).models[0]
    expect(staleWithheld?.drafterWithheld).toBe(true)
    expect(staleWithheld?.servingState._tag === "Assessed" && staleWithheld.servingState.speculativeMethod).toEqual(Option.none())

    const bound = projectLocalModels({
      source: { ...sources([]), exploreModels: [explore] },
      assessment: assessments([modelId], false, { _tag: "Bound", method: { _tag: "DFlash2" }, memoryBytes: drafterBytes }),
      runtime: [],
      config: customModelsConfig(),
      downloads: [],
    }).models[0]
    expect(bound?.drafterWithheld).toBe(false)
    expect(bound?.storageBytes).toBe(totalBytes)
    expect(bound?.servingState._tag === "Assessed" && bound.servingState.speculativeMethod).toEqual(Option.some({ _tag: "DFlash2" }))
  })

  it("clears drafterWithheld and preserves bound MTP speculativeMethod when an attached drafter is active", () => {
    const modelId = "hf:unsloth/Qwen3.5-4B-MTP-GGUF/Qwen3.5-4B-UD-Q4_K_XL.gguf"
    const source = customSource(nativeCustomModel({
      modelId,
      drafter: {
        reference: { _tag: "Embedded" },
        method: { _tag: "Mtp" },
        state: { _tag: "Ready" },
        updateAvailable: false,
      },
      drafterWithheld: true,
    }))
    const projected = projectLocalModels({
      source: sources([source]),
      assessment: assessments([modelId], true, { _tag: "Bound", method: { _tag: "Mtp" }, memoryBytes: 256_000_000 }),
      runtime: [],
      config: customModelsConfig(),
      downloads: [],
    }).models[0]
    expect(Option.isSome(projected?.drafter ?? Option.none())).toBe(true)
    expect(projected?.drafterWithheld).toBe(false)
    expect(projected?.servingState._tag === "Assessed" && projected.servingState.speculativeMethod).toEqual(Option.some({ _tag: "Mtp" }))
  })

  it("lists Explore models with their legacy aliases and moves hidden copies out of models", () => {
    const external = "hf:unsloth/Qwen3.6-35B-A3B-MTP-GGUF/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf"
    const owned = "hf:unsloth/Qwen3.6-27B-GGUF/Qwen3.6-27B-UD-Q4_K_XL.gguf"
    const externalAlias = "qwen3.6-35b-a3b:gguf:q4"
    const ownedAlias = "qwen3.6-27b:gguf:q4"
    const exploreExternal = exploreEntry(external, "qwen3.6-35b-a3b", { legacyAliases: Option.some([externalAlias]) })
    const exploreOwned = exploreEntry(owned, "qwen3.6-27b", { legacyAliases: Option.some([ownedAlias]) })

    const visible = projectLocalModels({
      source: {
        ...sources([
          customSource(nativeCustomModel({ modelId: external })),
          customSource(nativeCustomModel({
            modelId: owned,
            origin: { _tag: "Added", repository: "unsloth/Qwen3.6-27B-GGUF", commit: "rev1" },
          })),
        ]),
        exploreModels: [exploreExternal, exploreOwned],
      },
      assessment: assessments([external, owned]),
      runtime: [],
      config: customModelsConfig(),
      downloads: [],
    })
    expect(visible.models.map(({ modelId }) => modelId)).toEqual([external, owned])
    expect(visible.models[0]?.legacyAliases).toEqual([externalAlias])
    expect(visible.models[1]?.legacyAliases).toEqual([ownedAlias])
    expect(visible.hidden).toEqual([])

    const hidden = projectLocalModels({
      source: {
        ...sources([], [customSource(nativeCustomModel({ modelId: external, files: [{ path: "/files/model.gguf", sizeBytes: 1 }] }))]),
        exploreModels: [exploreExternal],
      },
      assessment: assessments([]),
      runtime: [],
      config: customModelsConfig({ hidden: [external] }),
      downloads: [],
    })
    expect(hidden.models).toEqual([])
    expect(hidden.hidden.map(({ modelId }) => modelId)).toEqual([external])
  })

  it("moves a found model the engine cannot run into the unsupported list with its reasons", () => {
    const unsupportedId = "hf:other/unsupported-GGUF/unsupported.gguf"
    const snapshot = assessments([foundId, unsupportedId]) as unknown as {
      models: { entries: Array<{ subject: { modelId: string }; state: { profiles: unknown[] } }> }
    }
    snapshot.models.entries[1]!.state.profiles = [{
      _tag: "Unsupported",
      profile: Option.some({ contextLength: 32_768 }),
      reasons: [{ _tag: "Architecture", architecture: "deepseek4" }],
      detail: "unknown architecture deepseek4",
    }]
    const state = projectLocalModels({
      source: { ...sources([customSource(nativeCustomModel()), customSource(nativeCustomModel({
        modelId: unsupportedId,
        displayName: "Unsupported Model",
        files: [{ path: "/models/unsupported.gguf", sizeBytes: 1 }],
      }))]), unsupported: [] },
      assessment: snapshot as unknown as ModelAssessmentsSnapshot,
      runtime: [],
      config: customModelsConfig(),
      downloads: [],
    })
    expect(state.models.map(({ modelId }) => modelId)).toEqual([foundId])
    expect(state.unsupported).toEqual([{
      modelId: Option.some(unsupportedId),
      displayName: "Unsupported Model",
      origin: { _tag: "Found", source: { _tag: "HuggingFaceCache" } },
      path: "/models/unsupported.gguf",
      reasons: [{ _tag: "Architecture", architecture: "deepseek4" }],
      detail: "unknown architecture deepseek4",
    }])
  })

  it("renders decoded engine reasons with optional fields and kernel statics", () => {
    const unsupportedId = "hf:unsloth/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q4_K_M.gguf"
    const snapshot = assessments([unsupportedId]) as unknown as {
      models: { entries: Array<{ state: { profiles: unknown[] } }> }
    }
    snapshot.models.entries[0]!.state.profiles = [{
      _tag: "Unsupported",
      profile: Option.some({ contextLength: 40_960 }),
      reasons: [
        { _tag: "Architecture", architecture: "qwen3" },
        { _tag: "Tokenizer", model: "gpt2", pre: Option.some("qwen2") },
        { _tag: "Tokenizer", model: "llama", pre: Option.none() },
        { _tag: "KernelDomain", backend: "metal", entry: "attention", statics: [{ name: "head_dim", value: 96 }] },
      ],
      detail: "no registered model family recognizes architecture qwen3",
    }]
    const state = projectLocalModels({
      source: { ...sources([customSource(nativeCustomModel({
        modelId: unsupportedId,
        displayName: "Qwen3-0.6B-Q4_K_M",
        files: [{ path: "/models/Qwen3-0.6B-Q4_K_M.gguf", sizeBytes: 1 }],
      }))]), unsupported: [] },
      assessment: snapshot as unknown as ModelAssessmentsSnapshot,
      runtime: [],
      config: customModelsConfig(),
      downloads: [],
    })
    expect(state.models).toEqual([])
    expect(state.unsupported.map(({ reasons }) => reasons)).toEqual([[
      { _tag: "Architecture", architecture: "qwen3" },
      { _tag: "Tokenizer", model: "gpt2", pre: Option.some("qwen2") },
      { _tag: "Tokenizer", model: "llama", pre: Option.none() },
      { _tag: "KernelDomain", backend: "metal", entry: "attention", statics: [["head_dim", 96]] },
    ]])
  })

  it("renders a reason a newer engine raised as Unknown with its detail", () => {
    const unsupportedId = "hf:unsloth/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q4_K_M.gguf"
    const decodeReasons = Schema.decodeUnknownSync(Schema.parseJson(Schema.Array(UnsupportedReason)))
    const snapshot = assessments([unsupportedId]) as unknown as {
      models: { entries: Array<{ state: { profiles: unknown[] } }> }
    }
    snapshot.models.entries[0]!.state.profiles = [{
      _tag: "Unsupported",
      profile: Option.some({ contextLength: 40_960 }),
      reasons: decodeReasons(JSON.stringify([
        { _tag: "SlidingWindowPattern", detail: "interleaved sliding window", pattern: [1, 0, 1] },
        { _tag: "RopeScaling", kind: "longrope" },
      ])),
      detail: "interleaved sliding window",
    }]
    const state = projectLocalModels({
      source: { ...sources([customSource(nativeCustomModel({
        modelId: unsupportedId,
        displayName: "Qwen3-0.6B-Q4_K_M",
        files: [{ path: "/models/Qwen3-0.6B-Q4_K_M.gguf", sizeBytes: 1 }],
      }))]), unsupported: [] },
      assessment: snapshot as unknown as ModelAssessmentsSnapshot,
      runtime: [],
      config: customModelsConfig(),
      downloads: [],
    })
    expect(state.unsupported.map(({ reasons }) => reasons)).toEqual([[
      { _tag: "Unknown", kind: "SlidingWindowPattern", detail: "interleaved sliding window" },
      { _tag: "RopeScaling", kind: "longrope" },
    ]])
  })

  it("keeps an added NotInstalled Explore model Assessed and recommendations complete while installing, failed, or not installed", () => {
    const modelId = "hf:owner/explore-GGUF/model-Q4_K_M.gguf"
    const explore = exploreEntry(modelId, "explore-model", {
      desired: {
        metadata: {
          format: "gguf",
          architecture: "qwen35moe",
          quantization: "q4_k_m",
          quantizationName: "Q4_K_M",
          storageBytes: 2_000,
          maximumContextLength: Option.some(32_768),
        },
        profile: { contextLength: 32_768 },
        speculativeMethod: Option.none(),
      },
      quant: {
        repository: "owner/explore-GGUF",
        revision: "rev1",
        path: "model-Q4_K_M.gguf",
        name: "Q4_K_M",
        downloadBytes: 1_500,
        projector: Option.none(),
      },
    })
    const addedNotInstalled = customSource(nativeCustomModel({
      modelId,
      origin: { _tag: "Added", repository: "owner/explore-GGUF", commit: "rev1" },
      sizeBytes: 0,
      state: { _tag: "NotInstalled" },
    }))
    const hardware = {
      modelStorage: Option.some({ freeBytes: 100_000 }),
    } as unknown as LocalInferenceHardware

    const projectWith = (downloads: Parameters<typeof projectLocalModels>[0]["downloads"], drafterWithheld = false) => {
      const state = projectLocalModels({
        source: { ...sources([addedNotInstalled]), exploreModels: [explore] },
        assessment: assessments([modelId], drafterWithheld),
        runtime: [],
        config: customModelsConfig(),
        downloads,
      })
      const recommendations = projectRecommendations({
        models: state.models,
        explore: [explore],
        families: [],
        hardware,
        developerCountry: Option.none(),
      })
      return { row: state.models[0]!, recommendations }
    }

    const installing = projectWith([nativeDownload("d1", modelId, {
      repository: "owner/explore-GGUF",
      revision: "rev1",
      path: "model-Q4_K_M.gguf",
    }, { _tag: "Downloading", completedBytes: 500, totalBytes: 1_500, stage: "downloading", bytesPerSecond: 100 })])
    expect(installing.row.acquisitionState._tag).toBe("Installing")
    expect(installing.row.servingState._tag).toBe("Assessed")
    expect(installing.recommendations.complete).toBe(true)

    const failed = projectWith([nativeDownload("d1", modelId, {
      repository: "owner/explore-GGUF",
      revision: "rev1",
      path: "model-Q4_K_M.gguf",
    }, { _tag: "Failed", acknowledged: false, completedBytes: 500, totalBytes: 1_500, failure: { _tag: "NetworkUnavailable" } })])
    expect(failed.row.acquisitionState._tag).toBe("InstallFailed")
    expect(failed.row.servingState._tag).toBe("Assessed")
    expect(failed.recommendations.complete).toBe(true)

    const idle = projectWith([], true)
    expect(idle.row.acquisitionState._tag).toBe("NotInstalled")
    expect(idle.row.servingState._tag).toBe("Assessed")
    if (idle.row.servingState._tag === "Assessed") {
      expect(idle.row.servingState.metadata.storageBytes).toBe(1_500)
    }
    expect(idle.recommendations.complete).toBe(true)
  })
})

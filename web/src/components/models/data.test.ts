import { describe, expect, it } from "vitest"
import { Option } from "effect"
import { AssessmentEnvironmentIdSchema, HuggingFaceFormModelIdSchema, LocalModelMutationFailed, ModelAssessmentIdSchema, type LocalModel, type RecommendedModel } from "@magnitudedev/sdk"
import { makeSetupModel } from "@magnitudedev/client-common/fixtures/model"
import { offeredFromRecommendation, ownedModel, quantView, transferLabel } from "./data"

const GB = 1e9
const rung = (id: string, storageBytes: number, installed = false): LocalModel =>
  ({ ...makeSetupModel(installed), modelId: HuggingFaceFormModelIdSchema.make(id), storageBytes })
const Q4 = "hf:unsloth/Qwen3.8-Flash-Next-GGUF/Qwen3.8-Flash-Next-UD-Q4_K_XL.gguf"
const Q6 = "hf:unsloth/Qwen3.8-Flash-Next-GGUF/Qwen3.8-Flash-Next-UD-Q6_K_XL.gguf"
const ladder = [rung(Q4, 115 * GB), rung(Q6, 173 * GB)]
const recommendation = {
  base: "flash", name: "Qwen3.8 Flash Next", developer: { lab: "alibaba", name: "Alibaba", country: "CN" },
  chosen: Option.some(Q4), rungs: ladder.map(model => model.modelId),
} as unknown as RecommendedModel
const offered = (freeDiskBytes: number | null, models = ladder) =>
  offeredFromRecommendation(recommendation, new Map(models.map(model => [model.modelId, model])), "Device", freeDiskBytes)!

describe("a recommended model's sizes", () => {
  it("mark a size without room on disk, as the service counts it, so it can't be picked (6-bit 173 GB with 153 GB free)", () => {
    const quants = offered(153 * GB).quants
    expect(quants.map(quant => [quant.key, quant.missingDiskBytes])).toEqual([[Q4, 0], [Q6, 20 * GB]])
  })

  it("mark nothing when free disk is unknown, or for a size already downloaded", () => {
    expect(offered(null).quants.every(quant => quant.missingDiskBytes === 0)).toBe(true)
    const here = [ladder[0]!, rung(Q6, 173 * GB, true)]
    expect(offered(153 * GB, here).quants.every(quant => quant.missingDiskBytes === 0)).toBe(true)
  })
})

describe("a model whose download failed", () => {
  it("says why on its row, not only on hover", () => {
    const failed = { ...ladder[1]!, acquisitionState: { _tag: "InstallFailed", failure: { _tag: "InsufficientDiskSpace", requiredBytes: 172_859_493_888, availableBytes: 152_652_071_760 } } } as unknown as LocalModel
    expect(ownedModel(failed, "Device").downloadFailure).toBe("Not enough disk space. Free at least 20.2 GB and try again.")
    expect(ownedModel(ladder[0]!, "Device").downloadFailure).toBeNull()
  })
})

describe("a model's quant name", () => {
  it("is its quant's full name, the name Chat gives it too, not the shorthand of its variant label", () => {
    const model = {
      ...ladder[0]!,
      presentation: { ...ladder[0]!.presentation, variantLabel: "Q4 QAT" },
      explore: Option.map(ladder[0]!.explore, (explore) => ({
        ...explore,
        quant: { ...explore.quant, name: "QAD-Q4_0", repository: "LiquidAI/LFM3-1.7B-GGUF" },
      })),
    } as unknown as LocalModel
    expect(ownedModel(model, "Device").quant.name).toBe("QAD-Q4_0")
  })
})

describe("a transfer's label", () => {
  const progress = (stage: "queued" | "resolving" | "downloading", completedBytes: number, totalBytes: number) =>
    ({ stage, completedBytes, totalBytes, bytesPerSecond: Option.none() })

  it("says no 0% before bytes are downloading against a known total, as while queued to resume after a restart", () => {
    expect(transferLabel(progress("queued", 0, 0))).toEqual({ text: "Queued…", fraction: null })
    expect(transferLabel(progress("resolving", 0, 3_470_000_000))).toEqual({ text: "Preparing…", fraction: null })
    expect(transferLabel(progress("downloading", 0, 0))).toEqual({ text: "Downloading…", fraction: null })
  })

  it("gives the real percentage once downloading, the bytes already here included", () => {
    expect(transferLabel(progress("downloading", 1_353_300_000, 3_470_000_000))).toEqual({ text: "Downloading 39%", fraction: 0.39 })
    expect(transferLabel(progress("downloading", 996, 1_000))).toEqual({ text: "Downloading 99%", fraction: 0.996 })
    expect(transferLabel(progress("downloading", 1_000, 1_000))).toEqual({ text: "Downloading 100%", fraction: 1 })

  })
})

describe("an owned catalog model's load failures", () => {
  it("hides a stale load command failure once residency becomes active", () => {
    const installed = makeSetupModel(true)
    const loading: LocalModel = {
      ...installed,
      acquisitionState: { ...installed.acquisitionState, residencyState: { _tag: "Requested" } },
    } as LocalModel
    const staleFailure = {
      pending: false,
      pendingOperations: [],
      failures: [{
        operation: "load" as const,
        rejection: Option.some(new LocalModelMutationFailed({ code: "memory_shortage", message: "tight", retryable: true })),
      }],
    }
    expect(ownedModel(installed, "Device", staleFailure).failure?.summary).toContain("Not enough memory right now.")
    expect(ownedModel(loading, "Device", staleFailure).failure).toBeNull()
  })
})

describe("quantView assessmentStatus", () => {
  const quantInput = {
    key: Q4,
    name: "UD-Q4_K_XL",
    repository: "unsloth/DeepSeek-V4.1-Flash-GGUF",
    sizeBytes: 32 * GB,
    downloadBytes: 32 * GB,
  }

  it("preserves Unassessed, Unsupported, DoesNotFit, and Fits explicitly", () => {
    const unassessed = quantView(quantInput, null, "Device")
    expect(unassessed.assessmentStatus).toBe("Unassessed")
    expect(unassessed.fits).toBe(false)

    const environmentId = AssessmentEnvironmentIdSchema.make("env")
    const unsupported = quantView(quantInput, {
      _tag: "Unsupported",
      environmentId,
      profile: Option.none(),
      reasons: [{ _tag: "Architecture", architecture: "deepseek4" }],
      detail: "",
    }, "Device")
    expect(unsupported.assessmentStatus).toBe("Unsupported")
    expect(unsupported.fits).toBe(false)

    const doesNotFit = quantView(quantInput, {
      _tag: "DoesNotFit",
      assessmentId: ModelAssessmentIdSchema.make("assessment"),
      environmentId,
      profile: { contextLength: 32_768 },
      shortfall: { contextLength: 32_768 },
      memoryDomains: [],
      totalRequiredBytes: 0,
      limitingResource: "device",
      deficitBytes: 8 * GB,
      tightFitContext: Option.none(),
      fitsWithoutVision: false,
    }, "Device")
    expect(doesNotFit.assessmentStatus).toBe("DoesNotFit")
    expect(doesNotFit.fits).toBe(false)

    const fitsModel = makeSetupModel(false)
    const fitsAssessment = fitsModel.servingState._tag === "Assessed" ? fitsModel.servingState.assessment : null
    const fits = quantView(quantInput, fitsAssessment, "Device")
    expect(fits.assessmentStatus).toBe("Fits")
    expect(fits.fits).toBe(true)
  })
})

describe("ownedModel drafter honesty (O9-S4)", () => {
  it("surfaces drafterWithheldNote when a model's automatic drafter is withheld", () => {
    const base = makeSetupModel(true)
    const withheld: LocalModel = { ...base, drafter: Option.none(), drafterWithheld: true, drafterWithheldReason: "DoesNotFit" }
    const view = ownedModel(withheld, "Device")
    expect(view.drafter).toBeNull()
    expect(view.drafterWithheldNote).toBe("Off - this model fits this computer only without it")
  })

  it("reports drafterPending instead of silent None while drafter resolution is pending", () => {
    const base = makeSetupModel(true)
    const pending: LocalModel = { ...base, drafter: Option.none(), drafterPending: true }
    const view = ownedModel(pending, "Device")
    expect(view.drafter).toBeNull()
    expect(view.drafterPending).toBe(true)
  })

  it("never reports explore.drafter as attached when model.drafter is None", () => {
    const base = makeSetupModel(true)
    const withExploreDrafter: LocalModel = {
      ...base,
      drafter: Option.none(),
      explore: Option.map(base.explore, (explore) => ({
        ...explore,
        drafter: Option.some({
          method: { _tag: "DFlash2" as const },
          repository: "magnitudedev/Setup-DFlash2-GGUF" as never,
          commit: "abc",
          path: "dflash2.gguf" as never,
          sizeBytes: 900_000_000,
        }),
      })),
    }
    const view = ownedModel(withExploreDrafter, "Device")
    expect(view.drafter).toEqual({ method: "DFlash 2", sizeBytes: 900_000_000, attached: false })
  })
})

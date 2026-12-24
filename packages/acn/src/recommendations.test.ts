import { Option, Schema } from "effect"
import { describe, expect, it } from "vitest"
import {
  CountryCodeSchema,
  RecommendationsSchema,
  type LocalInferenceHardware,
  type LocalModel,
  type LocalModelFamily,
} from "@magnitudedev/acn-protocol"
import type { ExploreModelSource } from "./local-model-sources"
import { projectRecommendations, recommendationViews, sameRecommendationViews } from "./recommendations"

const GB = 1_000_000_000

interface RungFixture {
  readonly id: string
  readonly storageBytes: number
  readonly tokensPerSecond?: number
  readonly fits?: boolean
  readonly streamed?: boolean
  readonly assessing?: boolean
  readonly installed?: boolean
  readonly tools?: boolean
  readonly speedUnavailable?: boolean
  readonly country?: string
  readonly intelligence?: number
  readonly quantName?: string
  readonly quantRepository?: string
}

const defaultQuant = (id: string): { readonly name: string; readonly repository: string } => {
  const variant = id.split(":")[2] ?? ""
  if (variant.includes("nvfp4")) return { name: "NVFP4", repository: "magnitudedev/model" }
  if (variant.includes("mxfp4")) return { name: "MXFP4_MOE", repository: "magnitudedev/model" }
  if (variant.includes("iq2")) return { name: "IQ2_XXS", repository: "unsloth/model" }
  if (variant.includes("q2")) return { name: "UD-Q2_K_XL", repository: "unsloth/model" }
  if (variant.includes("iq3")) return { name: "UD-IQ3_XXS", repository: "unsloth/model" }
  if (variant.includes("q3")) return { name: "UD-Q3_K_XL", repository: "unsloth/model" }
  if (variant.includes("q4")) return { name: "UD-Q4_K_XL", repository: "unsloth/model" }
  if (variant.includes("q6")) return { name: "UD-Q6_K_XL", repository: "unsloth/model" }
  if (variant.includes("q8")) return { name: "UD-Q8_K_XL", repository: "unsloth/model" }
  return { name: "UD-Q4_K_XL", repository: "unsloth/model" }
}

interface FixtureModel {
  readonly model: LocalModel
  readonly quant: { readonly name: string; readonly repository: string }
}

const hf = (id: string): string => {
  const [base, , variant] = id.split(":")
  return `hf:unsloth/${base}-GGUF/${base}-${variant}.gguf`
}

const rung = (fixture: RungFixture): FixtureModel => {
  const fits = fixture.fits ?? true
  const fallbackQuant = defaultQuant(fixture.id)
  const quant = {
    name: fixture.quantName ?? fallbackQuant.name,
    repository: fixture.quantRepository ?? fallbackQuant.repository,
  }
  const baseId = fixture.id.split(":")[0]!
  const model = {
    modelId: hf(fixture.id),
    legacyAliases: [],
    origin: Option.none(),
    storageBytes: fixture.storageBytes,
    presentation: { displayName: baseId, variantLabel: "Q4", description: "", sourceLabel: Option.none(), variantOf: Option.none(), developer: Option.none(), license: Option.none(), sourceUrls: [] },
    explore: Option.some({
      groupId: baseId,
      developer: { lab: "lab", name: "Lab", country: fixture.country ?? "US" },
      intelligence: fixture.intelligence ?? 50,
      quant: { ...quant, revision: "rev", path: "model.gguf", downloadBytes: fixture.storageBytes },
      projector: Option.none(),
      drafter: Option.some({ method: { _tag: "Mtp" }, repository: "publisher/drafter", commit: "rev", path: "drafter.gguf", sizeBytes: 1 * GB }),
    }),
    acquisitionState: fixture.installed ? { _tag: "Installed" } : { _tag: "NotInstalled" },
    drafterWithheld: false,
    servingState: fixture.assessing
      ? { _tag: "Assessing", profile: { contextLength: 131_072 } }
      : fits
      ? {
          _tag: "Assessed",
          capabilities: { vision: false, tools: fixture.tools ?? true, structuredOutput: true, reasoning: { supported: false, efforts: [], defaultEffort: Option.none() } },
          assessment: {
            _tag: "Fits",
            served: { contextLength: 131_072 },
            residency: {
              _tag: fixture.streamed ? "Streamed" : "Resident",
              performance: fixture.speedUnavailable
                ? { _tag: "Unavailable", failure: { code: "performance_unavailable", message: "cannot be measured", retryable: false } }
                : fixture.tokensPerSecond === undefined
                ? { _tag: "Pending", measurement: { _tag: "Measuring", progress: Option.none() } }
                : {
                    _tag: "Estimated",
                    samples: [
                      { contextTokens: 25_000, estimatedTokensPerSecond: fixture.tokensPerSecond * 2 },
                      { contextTokens: 50_000, estimatedTokensPerSecond: fixture.tokensPerSecond },
                    ],
                  },
            },
          },
        }
      : { _tag: "Assessed", capabilities: { vision: false, tools: fixture.tools ?? true, structuredOutput: true, reasoning: { supported: false, efforts: [], defaultEffort: Option.none() } }, assessment: { _tag: "DoesNotFit" } },
  } as unknown as LocalModel
  return { model, quant }
}

const source = (id: string, architecture: string, quant: { readonly name: string; readonly repository: string }): ExploreModelSource =>
  ({ id, source: { desired: { metadata: { architecture } }, quant } }) as unknown as ExploreModelSource

const families: readonly LocalModelFamily[] = [
  { name: "Qwen", developer: { lab: "alibaba", name: "Alibaba", country: "CN" }, architectures: ["qwen35"], status: "Supported" },
  { name: "DeepSeek", developer: { lab: "deepseek", name: "DeepSeek", country: "CN" }, architectures: ["deepseek41"], status: "ComingSoon" },
] as unknown as readonly LocalModelFamily[]

const hardware = (freeBytes?: number): LocalInferenceHardware =>
  ({ modelStorage: Option.fromNullable(freeBytes === undefined ? undefined : { freeBytes }) }) as unknown as LocalInferenceHardware

const project = (entries: readonly FixtureModel[], options: { freeBytes?: number; country?: string } = {}) => {
  const recommendations = projectRecommendations({
    models: entries.map(({ model }) => model),
    explore: entries.map(({ model, quant }) => source(model.modelId, Option.exists(model.explore, (e) => e.groupId.startsWith("deepseek")) ? "deepseek41" : "qwen35", quant)),
    families,
    hardware: hardware(options.freeBytes),
    developerCountry: Option.map(Option.fromNullable(options.country), CountryCodeSchema.make),
  })
  expect(() => Schema.encodeSync(RecommendationsSchema)(recommendations)).not.toThrow()
  return recommendations
}

describe("recommendations", () => {
  it("is complete only once every rung of a listed model is measured, speed included", () => {
    const measured = rung({ id: "a:gguf:q4", storageBytes: 1 * GB, tokensPerSecond: 30 })
    expect(project([measured]).complete).toBe(true)
    expect(project([measured, rung({ id: "a:gguf:q8", storageBytes: 2 * GB, assessing: true })])).toMatchObject({ complete: false, measured: 1, rungs: 2 })
    expect(project([measured, rung({ id: "a:gguf:q8", storageBytes: 2 * GB })]).complete).toBe(false)
    expect(project([measured, rung({ id: "a:gguf:q8", storageBytes: 2 * GB, fits: false })]).complete).toBe(true)
  })

  it("prefers GSQ-RCO 2-bit (ISTA-DASLab or AtomicChat) over larger quants even when NVFP4/MXFP4 and Q6 reach 10 tok/s, listing rungs smallest first", () => {
    const { models: [model] } = project([
      rung({ id: "flash:gguf:q6", storageBytes: 170 * GB, tokensPerSecond: 20, quantName: "UD-Q6_K_XL", quantRepository: "unsloth/Flash-GGUF" }),
      rung({ id: "flash:gguf:nvfp4", storageBytes: 129 * GB, tokensPerSecond: 30, quantName: "NVFP4", quantRepository: "magnitudedev/Flash-NVFP4-GGUF" }),
      rung({ id: "flash:gguf:iq3", storageBytes: 85 * GB, tokensPerSecond: 35, quantName: "IQ3_S", quantRepository: "ISTA-DASLab/Flash-GSQ-RCO-GGUF" }),
      rung({ id: "flash:gguf:q2", storageBytes: 67 * GB, tokensPerSecond: 45, quantName: "Q2_0", quantRepository: "ISTA-DASLab/Flash-GSQ-RCO-GGUF" }),
    ])
    expect(model?.rungs).toEqual(["flash:gguf:q2", "flash:gguf:iq3", "flash:gguf:nvfp4", "flash:gguf:q6"].map(hf))
    expect(model?.chosen).toEqual(Option.some(hf("flash:gguf:q2")))
    expect(model?.meetsTarget).toBe(true)

    const { models: [atomic] } = project([
      rung({ id: "ds:gguf:mxfp4", storageBytes: 433 * GB, tokensPerSecond: 20, quantName: "AD-MXFP4", quantRepository: "AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF" }),
      rung({ id: "ds:gguf:q3", storageBytes: 375 * GB, tokensPerSecond: 25, quantName: "AD-Q3_K", quantRepository: "AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF" }),
      rung({ id: "ds:gguf:iq2-xxs", storageBytes: 249 * GB, tokensPerSecond: 35, quantName: "IQ2_XXS", quantRepository: "AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF" }),
    ])
    expect(atomic?.rungs).toEqual(["ds:gguf:iq2-xxs", "ds:gguf:q3", "ds:gguf:mxfp4"].map(hf))
    expect(atomic?.chosen).toEqual(Option.some(hf("ds:gguf:iq2-xxs")))
    expect(atomic?.meetsTarget).toBe(true)
  })

  it("prefers native 4-bit (NVFP4/MXFP4) when there is no ISTA 2-bit, falling back to 2-bit when NVFP4 does not fit or is too slow", () => {
    const glm = (nvfp4: Partial<RungFixture>) => [
      rung({ id: "glm:gguf:iq2", storageBytes: 103 * GB, tokensPerSecond: 25, quantName: "UD-IQ2_XXS", quantRepository: "unsloth/GLM-GGUF" }),
      rung({ id: "glm:gguf:iq3", storageBytes: 122 * GB, tokensPerSecond: 20, quantName: "UD-IQ3_XXS", quantRepository: "unsloth/GLM-GGUF" }),
      rung({ id: "glm:gguf:nvfp4", storageBytes: 187 * GB, tokensPerSecond: 18, quantName: "NVFP4", quantRepository: "magnitudedev/GLM-GGUF", ...nvfp4 }),
    ]
    expect(project(glm({})).models[0]?.chosen).toEqual(Option.some(hf("glm:gguf:nvfp4")))
    expect(project(glm({ fits: false })).models[0]?.chosen).toEqual(Option.some(hf("glm:gguf:iq2")))
    expect(project(glm({ streamed: true, tokensPerSecond: 2 })).models[0]?.chosen).toEqual(Option.some(hf("glm:gguf:iq2")))
  })

  it("picks 2-bit on Unsloth-only Q2–Q6 ladders and smallest (Q4) on Q4–Q8 ladders", () => {
    const { models: [moe] } = project([
      rung({ id: "moe:gguf:q2", storageBytes: 14 * GB, tokensPerSecond: 40 }),
      rung({ id: "moe:gguf:q4", storageBytes: 24 * GB, tokensPerSecond: 30 }),
      rung({ id: "moe:gguf:q6", storageBytes: 34 * GB, tokensPerSecond: 20 }),
    ])
    expect(moe?.chosen).toEqual(Option.some(hf("moe:gguf:q2")))

    const { models: [dense] } = project([
      rung({ id: "dense:gguf:q4", storageBytes: 4 * GB, tokensPerSecond: 60 }),
      rung({ id: "dense:gguf:q6", storageBytes: 5 * GB, tokensPerSecond: 45 }),
      rung({ id: "dense:gguf:q8", storageBytes: 7 * GB, tokensPerSecond: 35 }),
    ])
    expect(dense?.chosen).toEqual(Option.some(hf("dense:gguf:q4")))
  })

  it("recognizes EQ2 (and TQ2) as 2-bit when ranking recommendation rungs", () => {
    // Tier 2 (EQ2) beats smaller tier 3 (EQ1) and larger tier 3 (EQ4) when all meet target speed.
    const { models: [elastic] } = project([
      rung({ id: "elastic:gguf:eq1", storageBytes: 8 * GB, tokensPerSecond: 60, quantName: "EQ1-RHT256", quantRepository: "magnitudedev/Elastic-GGUF" }),
      rung({ id: "elastic:gguf:eq2", storageBytes: 14 * GB, tokensPerSecond: 45, quantName: "EQ2-RHT256", quantRepository: "magnitudedev/Elastic-GGUF" }),
      rung({ id: "elastic:gguf:eq4", storageBytes: 24 * GB, tokensPerSecond: 30, quantName: "EQ4-RHT256", quantRepository: "magnitudedev/Elastic-GGUF" }),
    ])
    expect(elastic?.chosen).toEqual(Option.some(hf("elastic:gguf:eq2")))

    // Tier 0 (GSQ-RCO 2-bit) beats tier 1 (NVFP4).
    const { models: [gsqElastic] } = project([
      rung({ id: "gsq:gguf:nvfp4", storageBytes: 40 * GB, tokensPerSecond: 30, quantName: "NVFP4", quantRepository: "magnitudedev/Model-GGUF" }),
      rung({ id: "gsq:gguf:eq2", storageBytes: 20 * GB, tokensPerSecond: 40, quantName: "RHT256-EQ2", quantRepository: "ISTA-DASLab/Model-GSQ-RCO-GGUF" }),
    ])
    expect(gsqElastic?.chosen).toEqual(Option.some(hf("gsq:gguf:eq2")))

    // Tier 2 (TQ2_0) beats smaller tier 3 (TQ1_0).
    const { models: [ternary] } = project([
      rung({ id: "tq:gguf:tq1", storageBytes: 10 * GB, tokensPerSecond: 50, quantName: "TQ1_0", quantRepository: "unsloth/Model-GGUF" }),
      rung({ id: "tq:gguf:tq2", storageBytes: 14 * GB, tokensPerSecond: 40, quantName: "TQ2_0", quantRepository: "unsloth/Model-GGUF" }),
      rung({ id: "tq:gguf:q4", storageBytes: 24 * GB, tokensPerSecond: 30, quantName: "Q4_K_M", quantRepository: "unsloth/Model-GGUF" }),
    ])
    expect(ternary?.chosen).toEqual(Option.some(hf("tq:gguf:tq2")))
  })

  it("skips a rung without room on disk unless it is already downloaded", () => {
    const ladder = (installed: boolean) => [
      rung({ id: "big:gguf:iq2", storageBytes: 10 * GB, tokensPerSecond: 40 }),
      rung({ id: "big:gguf:nvfp4", storageBytes: 20 * GB, tokensPerSecond: 25, installed }),
    ]
    expect(project(ladder(false), { freeBytes: 15 * GB }).models[0]?.chosen).toEqual(Option.some(hf("big:gguf:iq2")))
    expect(project(ladder(true), { freeBytes: 15 * GB }).models[0]?.chosen).toEqual(Option.some(hf("big:gguf:nvfp4")))
  })

  it("chooses no rung without room on disk, even when none reaches 10 tok/s, and none still being measured", () => {
    const slow = [
      rung({ id: "big:gguf:q2", storageBytes: 100 * GB, tokensPerSecond: 6 }),
      rung({ id: "big:gguf:nvfp4", storageBytes: 173 * GB, tokensPerSecond: 6 }),
    ]
    expect(project(slow, { freeBytes: 16 * GB }).models[0]?.chosen).toEqual(Option.none())
    const unmeasured = [rung({ id: "big:gguf:q2", storageBytes: 100 * GB }), rung({ id: "small:gguf:q4", storageBytes: 1 * GB })]
    expect(project(unmeasured, { freeBytes: 16 * GB }).models.map(({ base, chosen }) => [base, Option.getOrNull(chosen)]))
      .toEqual([["big", null], ["small", null]])
  })

  it("offers the best measured rung while another stays measuring, and never the one still measuring", () => {
    const stuck = [
      rung({ id: "qwen:gguf:iq2", storageBytes: 5 * GB, tokensPerSecond: 30 }),
      rung({ id: "qwen:gguf:nvfp4", storageBytes: 10 * GB }),
    ]
    const recommendations = project(stuck, { freeBytes: 100 * GB })
    expect(recommendations.complete).toBe(false)
    expect(recommendations.models[0]?.chosen).toEqual(Option.some(hf("qwen:gguf:iq2")))
    expect(project([rung({ id: "lfm:gguf:q4", storageBytes: 1 * GB })]).models[0]?.chosen).toEqual(Option.none())
  })

  it("offers the preferred resident rung where no speed can be measured, such as on a CPU, without claiming a speed", () => {
    const cpu = [
      rung({ id: "lfm:gguf:q4", storageBytes: 1 * GB, speedUnavailable: true }),
      rung({ id: "lfm:gguf:q8", storageBytes: 2 * GB, speedUnavailable: true }),
    ]
    const [model] = project(cpu).models
    expect(model?.chosen).toEqual(Option.some(hf("lfm:gguf:q4")))
    expect(model?.meetsTarget).toBe(false)
  })

  it("names the model that would lead with more free disk, and how much more it needs", () => {
    const models = [
      rung({ id: "big:gguf:iq2", storageBytes: 100 * GB, tokensPerSecond: 30, intelligence: 90 }),
      rung({ id: "big:gguf:nvfp4", storageBytes: 173 * GB, tokensPerSecond: 25, intelligence: 90 }),
      rung({ id: "small:gguf:q4", storageBytes: 2 * GB, tokensPerSecond: 60, intelligence: 40 }),
    ]
    const short = project(models, { freeBytes: 16 * GB })
    expect(short.models[0]?.base).toBe("small")
    expect(short.roomShortfall).toEqual(Option.some({ base: "big", name: "big", rung: hf("big:gguf:nvfp4"), missingBytes: 157 * GB }))
    expect(project(models, { freeBytes: 200 * GB }).roomShortfall).toEqual(Option.none())
    expect(project(models).roomShortfall).toEqual(Option.none())
    const larger = project([rung({ id: "big:gguf:iq2", storageBytes: 10 * GB, tokensPerSecond: 40 }), ...models.slice(1, 2)], { freeBytes: 16 * GB })
    expect(larger.roomShortfall).toEqual(Option.none())
  })

  it("prefers resident rungs over slower streamed rungs when none reaches 10 tok/s, and smallest when all are streamed", () => {
    const { models: [residentVsStreamed] } = project([
      rung({ id: "slow:gguf:iq2", storageBytes: 103 * GB, tokensPerSecond: 7 }),
      rung({ id: "slow:gguf:nvfp4", storageBytes: 187 * GB, tokensPerSecond: 2, streamed: true }),
    ])
    expect(residentVsStreamed?.chosen).toEqual(Option.some(hf("slow:gguf:iq2")))
    expect(residentVsStreamed?.meetsTarget).toBe(false)

    const { models: [allStreamed] } = project([
      rung({ id: "stream:gguf:iq2", storageBytes: 103 * GB, tokensPerSecond: 5, streamed: true }),
      rung({ id: "stream:gguf:nvfp4", storageBytes: 187 * GB, tokensPerSecond: 2, streamed: true }),
    ])
    expect(allStreamed?.chosen).toEqual(Option.some(hf("stream:gguf:iq2")))
    expect(allStreamed?.meetsTarget).toBe(false)
  })

  it("orders target-speed models by intelligence, then usable ones, then slow ones, then those that do not fit", () => {
    const { models } = project([
      rung({ id: "fast-dim:gguf:q4", storageBytes: 1 * GB, tokensPerSecond: 50, intelligence: 20 }),
      rung({ id: "slow-smart:gguf:q4", storageBytes: 1 * GB, tokensPerSecond: 0.5, intelligence: 90 }),
      rung({ id: "usable:gguf:q4", storageBytes: 1 * GB, tokensPerSecond: 6, intelligence: 40 }),
      rung({ id: "fast-smart:gguf:q4", storageBytes: 1 * GB, tokensPerSecond: 14, intelligence: 60 }),
      rung({ id: "huge:gguf:q4", storageBytes: 1 * GB, fits: false, intelligence: 95 }),
    ])
    expect(models.map(({ base }) => base)).toEqual(["fast-smart", "fast-dim", "usable", "slow-smart", "huge"])
    expect(models.map(({ chosen }) => Option.isSome(chosen))).toEqual([true, true, true, true, false])
  })

  it("ranks usable models ahead of sub-1 tok/s models when none reaches the target speed", () => {
    const { models } = project([
      rung({ id: "crawling-27b:gguf:q4", storageBytes: 1 * GB, tokensPerSecond: 0.3, intelligence: 85 }),
      rung({ id: "usable-slow:gguf:q4", storageBytes: 1 * GB, tokensPerSecond: 3, intelligence: 55 }),
      rung({ id: "usable-target:gguf:q4", storageBytes: 1 * GB, tokensPerSecond: 12, intelligence: 40 }),
      rung({ id: "unmeasured:gguf:q4", storageBytes: 1 * GB, speedUnavailable: true, intelligence: 70 }),
      rung({ id: "too-big:gguf:q4", storageBytes: 1 * GB, fits: false, intelligence: 95 }),
    ])
    expect(models.map(({ base }) => base)).toEqual([
      "usable-target",
      "usable-slow",
      "crawling-27b",
      "unmeasured",
      "too-big",
    ])
  })

  it("lists models of a family that is coming soon with no chosen rung", () => {
    const { models } = project([
      rung({ id: "qwen:gguf:q4", storageBytes: 1 * GB, tokensPerSecond: 50 }),
      rung({ id: "deepseek:gguf:mxfp4", storageBytes: 1 * GB, tokensPerSecond: 50 }),
    ])
    expect(models.map(({ base, chosen }) => [base, Option.getOrNull(chosen)])).toEqual([
      ["qwen", hf("qwen:gguf:q4")],
      ["deepseek", null],
    ])
  })

  it("recommends only models whose developer is from the requested country", () => {
    const { models, families: listed } = project([
      rung({ id: "us:gguf:q4", storageBytes: 1 * GB, tokensPerSecond: 50, country: "US" }),
      rung({ id: "cn:gguf:q4", storageBytes: 1 * GB, tokensPerSecond: 50, country: "CN", intelligence: 90 }),
    ], { country: "US" })
    expect(models.map(({ base }) => base)).toEqual(["us"])
    expect(listed).toEqual(families)
  })

  it("never recommends a model that cannot use tools", () => {
    const { models } = project([
      rung({ id: "agentic:gguf:q4", storageBytes: 1 * GB, tokensPerSecond: 50 }),
      rung({ id: "chatonly:gguf:q4", storageBytes: 1 * GB, tokensPerSecond: 50, intelligence: 90, tools: false }),
    ])
    expect(models.map(({ base }) => base)).toEqual(["agentic"])
  })

  it("marks picksComplete once the contiguous top-ECI settled prefix has 3 meetsTarget ladders while lower-ECI ladders are still measuring", () => {
    const models = [
      // Top ECI (90): doesn't fit, settled
      rung({ id: "giant:gguf:q4", storageBytes: 100 * GB, fits: false, intelligence: 90 }),
      // ECI 80, 70, 60: all settled and meet target (3 picks!)
      rung({ id: "pick1:gguf:q4", storageBytes: 8 * GB, tokensPerSecond: 30, intelligence: 80 }),
      rung({ id: "pick2:gguf:q4", storageBytes: 6 * GB, tokensPerSecond: 40, intelligence: 70 }),
      rung({ id: "pick3:gguf:q4", storageBytes: 4 * GB, tokensPerSecond: 50, intelligence: 60 }),
      // Lower ECI (40, 30): still measuring / assessing
      rung({ id: "tail1:gguf:q4", storageBytes: 4 * GB, assessing: true, intelligence: 40 }),
      rung({ id: "tail2:gguf:q4", storageBytes: 2 * GB, intelligence: 30 }),
    ]
    const result = project(models)
    expect(result.complete).toBe(false)
    expect(result.picksComplete).toBe(true)
    expect(result.measured).toBe(4)
    expect(result.rungs).toBe(6)
    expect(result.models.slice(0, 3).map(({ base }) => base)).toEqual(["pick1", "pick2", "pick3"])
  })

  it("withholds picksComplete if any higher-ECI ladder or equal-ECI tie-group peer is still unsettled", () => {
    // Case 1: higher-ECI ladder (90) still measuring blocks picksComplete even with 3 lower-ECI picks settled.
    const blockedByHigher = project([
      rung({ id: "higher:gguf:q4", storageBytes: 10 * GB, intelligence: 90 }),
      rung({ id: "p1:gguf:q4", storageBytes: 8 * GB, tokensPerSecond: 30, intelligence: 80 }),
      rung({ id: "p2:gguf:q4", storageBytes: 6 * GB, tokensPerSecond: 30, intelligence: 70 }),
      rung({ id: "p3:gguf:q4", storageBytes: 4 * GB, tokensPerSecond: 30, intelligence: 60 }),
    ])
    expect(blockedByHigher.complete).toBe(false)
    expect(blockedByHigher.picksComplete).toBe(false)

    // Case 2: tie group at intelligence 60 has two ladders; one is settled (making 3 meetsTarget),
    // but its tied peer is still assessing -> must wait until the entire tie group settles.
    const blockedByTie = project([
      rung({ id: "p1:gguf:q4", storageBytes: 8 * GB, tokensPerSecond: 30, intelligence: 80 }),
      rung({ id: "p2:gguf:q4", storageBytes: 6 * GB, tokensPerSecond: 30, intelligence: 70 }),
      rung({ id: "tieA:gguf:q4", storageBytes: 4 * GB, tokensPerSecond: 30, intelligence: 60 }),
      rung({ id: "tieB:gguf:q4", storageBytes: 4 * GB, assessing: true, intelligence: 60 }),
      rung({ id: "tail:gguf:q4", storageBytes: 2 * GB, assessing: true, intelligence: 20 }),
    ])
    expect(blockedByTie.complete).toBe(false)
    expect(blockedByTie.picksComplete).toBe(false)

    // Once tieB settles (even as slow / not meeting target), tie group 60 is settled -> picksComplete unlocks!
    const tieSettled = project([
      rung({ id: "p1:gguf:q4", storageBytes: 8 * GB, tokensPerSecond: 30, intelligence: 80 }),
      rung({ id: "p2:gguf:q4", storageBytes: 6 * GB, tokensPerSecond: 30, intelligence: 70 }),
      rung({ id: "tieA:gguf:q4", storageBytes: 4 * GB, tokensPerSecond: 30, intelligence: 60 }),
      rung({ id: "tieB:gguf:q4", storageBytes: 4 * GB, tokensPerSecond: 5, intelligence: 60 }),
      rung({ id: "tail:gguf:q4", storageBytes: 2 * GB, assessing: true, intelligence: 20 }),
    ])
    expect(tieSettled.complete).toBe(false)
    expect(tieSettled.picksComplete).toBe(true)
  })

  it("computes picksComplete independently per developerCountry, keeps roomShortfall final, and falls back to complete on CPU-only machines (< 3 meetsTarget)", () => {
    const mixed = [
      rung({ id: "cn1:gguf:q4", storageBytes: 8 * GB, tokensPerSecond: 30, intelligence: 80, country: "CN" }),
      rung({ id: "cn2:gguf:q4", storageBytes: 8 * GB, tokensPerSecond: 30, intelligence: 75, country: "CN" }),
      rung({ id: "cn3:gguf:q4", storageBytes: 8 * GB, tokensPerSecond: 30, intelligence: 70, country: "CN" }),
      rung({ id: "us1:gguf:q4", storageBytes: 8 * GB, tokensPerSecond: 30, intelligence: 50, country: "US" }),
      rung({ id: "us2:gguf:q4", storageBytes: 8 * GB, assessing: true, intelligence: 40, country: "US" }),
    ]
    // Global view has 3 settled CN picks -> picksComplete = true while us2 is still assessing.
    expect(project(mixed)).toMatchObject({ complete: false, picksComplete: true })
    // US-only view has only 1 settled US pick and us2 still assessing -> picksComplete = false.
    expect(project(mixed, { country: "US" })).toMatchObject({ complete: false, picksComplete: false })

    // roomShortfall leader is already inside the settled prefix when picksComplete triggers.
    const withShortfall = project([
      rung({ id: "big:gguf:q4", storageBytes: 100 * GB, tokensPerSecond: 30, intelligence: 90 }),
      rung({ id: "p1:gguf:q4", storageBytes: 4 * GB, tokensPerSecond: 30, intelligence: 80 }),
      rung({ id: "p2:gguf:q4", storageBytes: 4 * GB, tokensPerSecond: 30, intelligence: 70 }),
      rung({ id: "p3:gguf:q4", storageBytes: 4 * GB, tokensPerSecond: 30, intelligence: 60 }),
      rung({ id: "tail:gguf:q4", storageBytes: 2 * GB, assessing: true, intelligence: 20 }),
    ], { freeBytes: 16 * GB })
    expect(withShortfall.complete).toBe(false)
    expect(withShortfall.picksComplete).toBe(true)
    expect(withShortfall.roomShortfall).toEqual(Option.some({
      base: "big",
      name: "big",
      rung: hf("big:gguf:q4"),
      missingBytes: 84 * GB,
    }))

    // CPU-only machine with < 3 meetsTarget models waits until complete.
    const cpuPartial = project([
      rung({ id: "m1:gguf:q4", storageBytes: 4 * GB, tokensPerSecond: 4, intelligence: 80 }),
      rung({ id: "m2:gguf:q4", storageBytes: 4 * GB, tokensPerSecond: 5, intelligence: 70 }),
      rung({ id: "m3:gguf:q4", storageBytes: 4 * GB, tokensPerSecond: 6, intelligence: 60 }),
      rung({ id: "m4:gguf:q4", storageBytes: 2 * GB, assessing: true, intelligence: 40 }),
    ])
    expect(cpuPartial.complete).toBe(false)
    expect(cpuPartial.picksComplete).toBe(false)
    const cpuDone = project([
      rung({ id: "m1:gguf:q4", storageBytes: 4 * GB, tokensPerSecond: 4, intelligence: 80 }),
      rung({ id: "m2:gguf:q4", storageBytes: 4 * GB, tokensPerSecond: 5, intelligence: 70 }),
      rung({ id: "m3:gguf:q4", storageBytes: 4 * GB, tokensPerSecond: 6, intelligence: 60 }),
      rung({ id: "m4:gguf:q4", storageBytes: 2 * GB, tokensPerSecond: 8, intelligence: 40 }),
    ])
    expect(cpuDone.complete).toBe(true)
    expect(cpuDone.picksComplete).toBe(true)
  })
})

describe("republishing recommendations", () => {
  const ladder = [
    rung({ id: "big:gguf:iq2", storageBytes: 10 * GB, tokensPerSecond: 40 }),
    rung({ id: "big:gguf:nvfp4", storageBytes: 20 * GB, tokensPerSecond: 25, country: "US" }),
  ]
  const views = (freeBytes: number) => recommendationViews({
    models: ladder.map(({ model }) => model),
    explore: ladder.map(({ model, quant }) => source(model.modelId, "qwen35", quant)),
    families,
    hardware: hardware(freeBytes),
  })

  it("doesn't happen when free disk moves by a few KiB without changing any offer", () => {
    expect(sameRecommendationViews(views(109_362_847_744), views(109_362_839_552))).toBe(true)
  })

  it("happens when free disk changes which size has room to download", () => {
    expect(sameRecommendationViews(views(25 * GB), views(15 * GB))).toBe(false)
  })
})

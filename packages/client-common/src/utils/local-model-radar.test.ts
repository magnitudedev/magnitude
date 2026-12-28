import { Option } from "effect"
import { describe, expect, it } from "vitest"
import { ModelVariantLabelSchema, type LocalModel, type SpeculativeMethod } from "@magnitudedev/sdk"
import { makeFoundModel, makeSetupModel, streamedFitResidency } from "../application/fixtures/model"
import { localModelRadarAxes, localModelSpeedTooltip, normalizeLocalModelRadarSpeed } from "./local-model-radar"

const axis = (model: Parameters<typeof localModelRadarAxes>[0], label: string) =>
  Option.getOrThrow(localModelRadarAxes(model)).find((candidate) => candidate.label === label)!

const withQuantization = (quantization: string, quantizationName: string, variantLabel = quantizationName): LocalModel => {
  const model = makeFoundModel()
  if (model.servingState._tag !== "Assessed") throw new Error("fixture is assessed")
  return makeFoundModel({
    presentation: { ...model.presentation, variantLabel: ModelVariantLabelSchema.make(variantLabel) },
    servingState: { ...model.servingState, metadata: { ...model.servingState.metadata, quantization, quantizationName } },
  })
}

const speculating = (speculativeMethod: Option.Option<SpeculativeMethod>): LocalModel => {
  const model = makeFoundModel()
  if (model.servingState._tag !== "Assessed") throw new Error("fixture is assessed")
  return makeFoundModel({ servingState: { ...model.servingState, speculativeMethod } })
}

describe("local model radar", () => {
  it("says which context depths the speed range is estimated at", () => {
    expect(localModelSpeedTooltip).toContain("25K–75K tokens of context")
  })

  it("never rates a custom model's intelligence", () => {
    const intelligence = axis(makeFoundModel(), "INTELLIGENCE")
    expect(intelligence.value).toEqual(Option.none())
    expect(intelligence.detail).toBe("Not rated")
  })

  it("rates a custom model's fidelity from its weight type", () => {
    expect(axis(makeFoundModel(), "FIDELITY")).toEqual({ label: "FIDELITY", value: Option.some(0.4), detail: "Medium (Q4)" })
    expect(axis(withQuantization("Q8_0", "Q8_0"), "FIDELITY")).toEqual({ label: "FIDELITY", value: Option.some(0.8), detail: "Very high (Q8)" })
    expect(axis(withQuantization("Q5_K", "Q5_K_M"), "FIDELITY").detail).toBe("High (Q5)")
    expect(axis(withQuantization("Q4_K", "4-bit", "Q4_K_M"), "FIDELITY").detail).toBe("Medium (Q4)")
    expect(axis(withQuantization("EQ2", "2-bit", "EQ2"), "FIDELITY")).toEqual({ label: "FIDELITY", value: Option.some(0.2), detail: "Reduced (EQ2)" })
    expect(axis(withQuantization("EQ4", "4-bit", "UD-EQ4"), "FIDELITY")).toEqual({ label: "FIDELITY", value: Option.some(0.4), detail: "Medium (EQ4)" })
    expect(axis(withQuantization("EQ6", "6-bit", "EQ6_RHT256"), "FIDELITY")).toEqual({ label: "FIDELITY", value: Option.some(0.6), detail: "High (EQ6)" })
    expect(axis(withQuantization("EQ8", "8-bit", "EQ8"), "FIDELITY")).toEqual({ label: "FIDELITY", value: Option.some(0.8), detail: "Very high (EQ8)" })
    expect(axis(withQuantization("RHT256-EQ4", "RHT256-EQ4", "RHT256-EQ4"), "FIDELITY")).toEqual({ label: "FIDELITY", value: Option.some(0.4), detail: "Medium (EQ4)" })
    expect(axis(withQuantization("TQ2_0", "2-bit", "UD-TQ2_0"), "FIDELITY")).toEqual({ label: "FIDELITY", value: Option.some(0.2), detail: "Reduced (TQ2)" })
    expect(axis(withQuantization("unknown", "4-bit", "custom"), "FIDELITY")).toEqual({ label: "FIDELITY", value: Option.some(0.4), detail: "Medium (custom)" })
    expect(axis(withQuantization("RHT256", "custom"), "FIDELITY")).toEqual({ label: "FIDELITY", value: Option.none(), detail: "Not rated (custom)" })
    expect(axis(withQuantization("unknown", "custom"), "FIDELITY")).toEqual({ label: "FIDELITY", value: Option.none(), detail: "Not rated (custom)" })
  })

  it("estimates a custom model's speed, fit, and speculation like a catalog model's", () => {
    const custom = makeFoundModel()
    expect(axis(custom, "SPEED").value).toEqual(Option.some(normalizeLocalModelRadarSpeed(40)))
    expect(axis(custom, "FIT").detail).toMatch(/^Spacious/)
    expect(axis(custom, "SPECULATION").detail).toBe("None")
    expect(axis(speculating(Option.some({ _tag: "DFlash" })), "SPECULATION").value).toEqual(Option.some(0.4))
  })

  it("rates a streamed fit's speed at its allowed share", () => {
    const serving = makeFoundModel().servingState
    if (serving._tag !== "Assessed" || serving.assessment._tag !== "Fits") throw new Error("fixture fits")
    const fits = serving.assessment
    const streamed = makeFoundModel({
      servingState: { ...serving, assessment: { ...fits, residency: streamedFitResidency() } },
    })
    expect(axis(streamed, "SPEED")).toMatchObject({ value: Option.some(normalizeLocalModelRadarSpeed(20.4)), detail: "~20 tok/s" })
  })

  it("spaces speculative methods evenly from none to the strongest", () => {
    const ladder = [Option.none(), ...(["Mtp", "DFlash", "DSpark", "DFlash2", "LiLiCorr"] as const)
      .map((_tag) => Option.some({ _tag }))]
      .map((method) => axis(speculating(method), "SPECULATION").value)
    expect(ladder).toEqual([0, 0.2, 0.4, 0.6, 0.8, 1].map(Option.some))
  })

  it("scores a withheld Explore model as no speculation even when its catalog overlay lists a DFlash2 drafter", () => {
    const base = makeSetupModel(false)
    if (base.servingState._tag !== "Assessed" || Option.isNone(base.explore)) throw new Error("fixture is assessed explore")
    const exploreWithDFlash2 = Option.some({
      ...base.explore.value,
      drafter: Option.some({
        method: { _tag: "DFlash2" as const },
        repository: base.explore.value.quant.repository,
        commit: "dflash2rev",
        path: base.explore.value.quant.path,
        sizeBytes: 790_000_000,
      }),
    })
    const withheld: LocalModel = {
      ...base,
      explore: exploreWithDFlash2,
      drafterWithheld: true,
      servingState: { ...base.servingState, speculativeMethod: Option.none() },
    }
    const active: LocalModel = {
      ...base,
      explore: exploreWithDFlash2,
      drafterWithheld: false,
      servingState: { ...base.servingState, speculativeMethod: Option.some({ _tag: "DFlash2" }) },
    }
    expect(axis(withheld, "SPECULATION")).toEqual({ label: "SPECULATION", value: Option.some(0), detail: "None" })
    expect(axis(active, "SPECULATION")).toEqual({ label: "SPECULATION", value: Option.some(0.8), detail: "DFlash2" })
  })

  it("keeps a catalog model's intelligence and rates its fidelity from its quant's bit width", () => {
    expect(axis(makeSetupModel(true), "INTELLIGENCE").detail).toBe("1%")
    expect(axis(makeSetupModel(true), "FIDELITY").detail).toBe("Medium (Q4)")
  })

  it("never leaks internal measurement error text when speed is unavailable", () => {
    const serving = makeFoundModel().servingState
    if (serving._tag !== "Assessed" || serving.assessment._tag !== "Fits") throw new Error("fixture fits")
    const unavailable = makeFoundModel({
      servingState: {
        ...serving,
        assessment: {
          ...serving.assessment,
          residency: {
            ...serving.assessment.residency,
            performance: {
              _tag: "Unavailable",
              failure: {
                code: "performance_unavailable",
                message: "convert ceiling: [(1, 0.5), (64, 0.4)] did not rise",
                retryable: false,
              },
            },
          },
        },
      },
    })
    expect(axis(unavailable, "SPEED")).toEqual({
      label: "SPEED",
      value: Option.none(),
      detail: "Speed unavailable",
    })
  })
})

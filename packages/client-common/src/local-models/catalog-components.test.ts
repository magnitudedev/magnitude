import { describe, expect, it } from "vitest"
import { makeSetupModel } from "../application/fixtures/model"
import { Option } from "effect"
import {
  drafterWithheldNote,
  exploreDrafterState,
  missingModelPartOffers,
  modelPartDownloadLabel,
  modelPartName,
} from "./catalog-components"

const projector = { part: "Projector", downloadBytes: 1_034_945_421 } as const

describe("missing model part offers", () => {
  it("offers the projector a found exact target lacks as image input, downloaded alone", () => {
    const model = { ...makeSetupModel(true), missingProjectorBytes: Option.some(projector.downloadBytes) }
    const offers = missingModelPartOffers(model)
    expect(offers).toEqual([projector])
    expect(offers.map((offer) => `${modelPartName(offer.part)} · ${modelPartDownloadLabel(offer)}`))
      .toEqual(["Image input · Download (1.03 GB)"])
  })

  it("offers nothing while a download of the model runs or before it is installed", () => {
    const installed = makeSetupModel(true)
    const updating = {
      ...installed,
      missingProjectorBytes: Option.some(projector.downloadBytes),
      acquisitionState: {
        _tag: "Updating" as const,
        installation: installed.acquisitionState._tag === "Installed" ? installed.acquisitionState.installation : undefined as never,
        residencyState: { _tag: "Unloaded" as const },
        progress: { stage: "downloading" as const, completedBytes: 1, totalBytes: 2, bytesPerSecond: Option.none() },
      },
    }
    expect(missingModelPartOffers(updating)).toEqual([])
    expect(missingModelPartOffers({ ...makeSetupModel(false), missingProjectorBytes: Option.some(projector.downloadBytes) })).toEqual([])
  })

  it("names a drafter whose bytes are already here without a size", () => {
    expect(modelPartName("Drafter")).toBe("Drafter")
    expect(modelPartDownloadLabel({ part: "Drafter", downloadBytes: 0 })).toBe("Download")
  })

  it("says why a model runs without its drafter: it fits only without it, or doesn't fit at all", () => {
    const model = makeSetupModel(true)
    const serving = model.servingState
    if (serving._tag !== "Assessed" || serving.assessment._tag !== "Fits") throw new Error("fixture fits")
    const { profile, assessmentId, environmentId } = serving.assessment
    const doesNotFit = {
      ...model,
      drafterWithheld: true,
      servingState: {
        _tag: "Assessed" as const,
        capabilities: serving.capabilities,
        speculativeMethod: serving.speculativeMethod,
        metadata: serving.metadata,
        assessment: {
          _tag: "DoesNotFit" as const,
          profile,
          shortfall: { contextLength: 32_768 },
          assessmentId,
          environmentId,
          memoryDomains: [],
          totalRequiredBytes: 2,
          deficitBytes: 1,
          limitingResource: "System memory",
          tightFitContext: Option.none(),
          fitsWithoutVision: false,
        },
      },
    }
    expect(drafterWithheldNote({ ...model, drafterWithheld: true }))
      .toEqual(Option.some("Off - this model fits this computer only without it"))
    expect(drafterWithheldNote({ ...model, drafterWithheld: true, drafterWithheldReason: "DoesNotFit" }))
      .toEqual(Option.some("Off - this model fits this computer only without it"))
    expect(drafterWithheldNote(doesNotFit)).toEqual(Option.some("Off - this model doesn't fit this computer"))
    expect(drafterWithheldNote({ ...model, drafterWithheld: true, servingState: { _tag: "Assessing", profile: { contextLength: 32_768 } } }))
      .toEqual(Option.some("Off - this model doesn't fit this computer with it"))
    expect(drafterWithheldNote(model)).toEqual(Option.none())
  })

  it("names the Drafter row's state for every model", () => {
    const model = makeSetupModel(true)
    const serving = model.servingState
    if (serving._tag !== "Assessed") throw new Error("fixture is assessed")
    expect(exploreDrafterState(model)).toEqual({ _tag: "None" })
    expect(exploreDrafterState({ ...model, servingState: { ...serving, speculativeMethod: Option.some({ _tag: "Mtp" }) } }))
      .toEqual({ _tag: "Attached", name: "Magnitude MTP for Setup Model" })
    expect(exploreDrafterState({ ...model, drafterWithheld: true }))
      .toEqual({ _tag: "Withheld", note: "Off - this model fits this computer only without it" })
    expect(exploreDrafterState({
      ...model,
      drafter: Option.some({
        reference: { _tag: "Embedded" },
        name: "MTP heads",
        label: "Built into this model",
        sizeBytes: 0,
        verdict: { _tag: "Bound", method: { _tag: "Mtp" }, memoryBytes: 0 },
        availability: { _tag: "Present" },
        updateAvailable: false,
      }),
    })).toEqual({ _tag: "Attached", name: "MTP heads" })
    expect(exploreDrafterState({ ...model, servingState: { _tag: "Assessing", profile: { contextLength: 32_768 } } })).toEqual({ _tag: "Unknown" })
  })
})

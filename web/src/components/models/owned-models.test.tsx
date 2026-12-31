import { renderToStaticMarkup } from "react-dom/server"
import { Option } from "effect"
import { describe, expect, it } from "vitest"
import { LocalModelMutationFailed, type LocalModel } from "@magnitudedev/sdk"
import { localModelCommandStatus, type LocalModelCommandStatus } from "@magnitudedev/client-common"
import { makeSetupModel, streamedReadyResidency } from "@magnitudedev/client-common/fixtures/model"
import { modelLabs } from "../model-logo"
import { ownedModel } from "./data"
import { modelRowAction, OwnedModels } from "./models-screen"
import { ExploreKickoutCard, matchingModels, YourModels } from "./your-models"

/** Whether any button or link sits inside a button or an element acting as one. */
const nestsControls = (html: string) => /role="button"/.test(html) || /<button\b(?:(?!<\/button>).)*<(?:button|a)\b/s.test(html)

const baseModel = makeSetupModel(true)
const model = ownedModel(baseModel, "Device")
const EMPTY = <p>No models are downloaded yet.</p>
const list = <YourModels models={[model]} action={() => null} onExploreQuants={() => {}} onRemove={() => {}} onDrafter={() => {}} />
const noopActions = { loadPending: false, onLoad: () => {}, onStop: () => {}, onCancel: () => {}, onRetryInstall: () => {} }

describe("the user's models", () => {
  it("shows the empty state, then Hidden, while every model is hidden, with no search or filters and no 'No models match.'", () => {
    const html = renderToStaticMarkup(<OwnedModels list={null} empty={EMPTY} hidden={[model]} unrunnable={[]} onUnhide={() => {}} />)
    expect(html).toContain("No models are downloaded yet.")
    expect(html).toContain("Hidden (1)")
    expect(html).not.toContain("No models match.")
    expect(html).not.toContain("Find in your models")
  })

  it("shows the list in the empty state's place once a model is visible, with Hidden still below", () => {
    const html = renderToStaticMarkup(<OwnedModels list={list} empty={EMPTY} hidden={[model]} unrunnable={[]} onUnhide={() => {}} />)
    expect(html).not.toContain("No models are downloaded yet.")
    expect(html).toContain("1 downloaded model")
    expect(html).toContain("Find in your models")
    expect(html).toContain("Hidden (1)")
    expect(html).not.toContain("No models match.")
  })

  it("expands hidden downloaded models via the Hidden disclosure with Hidden badge, quant, Show, and Delete actions", () => {
    const html = renderToStaticMarkup(
      <OwnedModels
        list={list}
        empty={EMPTY}
        hidden={[model]}
        unrunnable={[]}
        onUnhide={() => {}}
        onDeleteHidden={() => {}}
        hiddenDefaultOpen
      />,
    )
    expect(html).toContain('aria-label="Filter"')
    expect(html).not.toContain("Show hidden")
    expect(html).toContain("Hidden (1)")
    expect(html).toContain(">Hidden<")
    expect(html).toContain("4-bit")
    expect(html).toContain(">Show</button>")
    expect(html).toContain(`aria-label="Delete ${model.name}"`)
  })

  it.each([
    ["visible", "remove", "Couldn’t remove the model"],
    ["visible", "hide", "Couldn’t hide this model"],
    ["hidden", "remove", "Couldn’t remove the model"],
    ["hidden", "unhide", "Couldn’t show this model again"],
  ] as const)("shows the failure on the %s row when %s is rejected", (section, operation, message) => {
    const rejection = operation === "remove" ? Option.some(new LocalModelMutationFailed({
      code: "local_model_remove_failed", message: "PRIVATE", retryable: true,
    })) : Option.none()
    const failed = ownedModel(baseModel, "Device", {
      pending: false, pendingOperations: [], failures: [{ operation, rejection }],
    }, section)
    const html = renderToStaticMarkup(section === "hidden"
      ? <OwnedModels list={null} empty={EMPTY} hidden={[failed]} unrunnable={[]} onUnhide={() => {}} onDeleteHidden={() => {}} hiddenDefaultOpen />
      : <YourModels models={[failed]} action={() => null} onExploreQuants={() => {}} onRemove={() => {}} onDrafter={() => {}} />)
    expect(html).toContain(failed.name)
    expect(html).toContain('role="alert"')
    expect(html).toContain(message)
    expect(html).not.toContain("PRIVATE")
  })

  it.each([
    ["visible", "hide", "Couldn’t hide this model"],
    ["hidden", "unhide", "Couldn’t show this model again"],
  ] as const)("keeps both errors when a %s model's visibility change fails after delete", (section, operation, message) => {
    const modelId = baseModel.modelId
    const removal = {
      modelId, operation: "remove" as const, pending: false,
      failure: Option.some({ operation: "remove" as const, rejection: Option.none() }),
    }
    const failed = { modelId, operation, pending: false, failure: Option.some({ operation, rejection: Option.none() }) }
    const retry = { modelId, operation, pending: true, failure: Option.none() }
    const render = (history: readonly (typeof failed | typeof retry)[], rowSection: "visible" | "hidden" = section) => {
      const status = localModelCommandStatus(modelId, [[removal], history], Option.some(baseModel))
      const row = ownedModel(baseModel, "Device", status, rowSection)
      return renderToStaticMarkup(rowSection === "hidden"
        ? <OwnedModels list={null} empty={EMPTY} hidden={[row]} unrunnable={[]} onUnhide={() => {}} onDeleteHidden={() => {}} hiddenDefaultOpen />
        : <YourModels models={[row]} action={() => null} onExploreQuants={() => {}} onRemove={() => {}} onDrafter={() => {}} />)
    }
    const removeMessage = "Couldn’t remove the model"
    const beforeVisibilityChange = render([])
    expect(beforeVisibilityChange).toContain(removeMessage)
    expect(beforeVisibilityChange).not.toContain(message)

    const both = render([failed])
    expect(both).toContain(removeMessage)
    expect(both).toContain(message)

    const pending = render([failed, retry])
    expect(pending).toContain(removeMessage)
    expect(pending).not.toContain(message)

    const settled = render([failed, retry, { ...retry, pending: false }], section === "hidden" ? "visible" : "hidden")
    expect(settled).toContain(removeMessage)
    expect(settled).not.toContain(message)
  })

  it("reads a removal failure from the catalog and clears the notice while retrying", () => {
    const installed = baseModel.acquisitionState
    if (installed._tag !== "Installed") throw new Error("Expected an installed model")
    const failed: LocalModel = { ...baseModel, acquisitionState: {
      ...installed, _tag: "RemoveFailed", failure: {
        code: "model_removal_retained_shared", message: "PRIVATE", retryable: false,
      },
    } }
    expect(ownedModel(failed, "Device").managementNotices.map(notice => notice.title)).toEqual(["These model files are shared"])

    const retrying = ownedModel(failed, "Device", { pending: true, pendingOperations: ["remove"], failures: [] }, "hidden")
    const html = renderToStaticMarkup(<OwnedModels list={null} empty={EMPTY} hidden={[retrying]} unrunnable={[]}
      onUnhide={() => {}} onDeleteHidden={() => {}} hiddenDefaultOpen />)
    expect(html).toContain(retrying.name)
    expect(html.match(/ disabled=""/g)).toHaveLength(2)
    expect(html).not.toContain('role="alert"')
  })

  it("opens a model from its own button, with Load and More beside it rather than inside it", () => {
    const withActions = <YourModels models={[model]} action={() => <button type="button">Load</button>} onExploreQuants={() => {}} onRemove={() => {}} onDrafter={() => {}} onOpenFolders={() => {}} />
    const html = renderToStaticMarkup(withActions)
    expect(html).toContain('aria-expanded="false"')
    expect(html).toContain("Model folders")
    expect(nestsControls(html)).toBe(false)
  })

  it("renders the Explore kick-out card with finetune copy", () => {
    const html = renderToStaticMarkup(<ExploreKickoutCard onExplore={() => {}} />)
    expect(html).toContain("Explore more models on Hugging Face")
    expect(html).toContain("finetune")
    expect(html).not.toContain("fine-tune")
    expect(html).toContain("Explore")
  })

  it("matches none of the visible models when the filters or search exclude them all, which is when 'No models match.' shows", () => {
    const otherLab = modelLabs.find(lab => lab.name !== model.lab?.name)!
    expect(matchingModels([model], { lab: otherLab, usOnly: false }, "")).toEqual([])
    expect(matchingModels([model], { lab: null, usOnly: false }, "no such model")).toEqual([])
    expect(matchingModels([model], { lab: null, usOnly: false }, "")).toEqual([model])
  })

  it("renders a sort selector and sorts local models by speed, size, or name with pending and non-fitting models at the bottom", () => {
    const slow = { ...model, modelId: "slow", name: "Qwen4 27B", quant: { ...model.quant, sizeBytes: 16e9, fits: true, measuring: false, speed: 21 } }
    const fast = { ...model, modelId: "fast", name: "LFM3 1.7B", quant: { ...model.quant, sizeBytes: 1.9e9, fits: true, measuring: false, speed: 47 } }
    const tie = { ...model, modelId: "tie", name: "Gemma 4 12B", quant: { ...model.quant, sizeBytes: 7.8e9, fits: true, measuring: false, speed: 47 } }
    const measuring = { ...model, modelId: "measuring", name: "Alpha Pending", quant: { ...model.quant, sizeBytes: 4e9, fits: true, measuring: true, speed: null } }
    const tooBig = { ...model, modelId: "too-big", name: "DeepSeek 70B", quant: { ...model.quant, sizeBytes: 42e9, fits: false, measuring: false, speed: null } }
    const all = [slow, tooBig, measuring, fast, tie]

    expect(matchingModels(all, { lab: null, usOnly: false }, "", "speed").map(item => item.modelId)).toEqual([
      "fast", "tie", "slow", "measuring", "too-big",
    ])
    expect(matchingModels(all, { lab: null, usOnly: false }, "", "size").map(item => item.modelId)).toEqual([
      "fast", "measuring", "tie", "slow", "too-big",
    ])
    expect(matchingModels(all, { lab: null, usOnly: false }, "", "name").map(item => item.modelId)).toEqual([
      "measuring", "too-big", "tie", "fast", "slow",
    ])
    expect(matchingModels(all, { lab: null, usOnly: false, fitsOnly: true }, "", "speed").map(item => item.modelId)).toEqual([
      "fast", "tie", "slow", "measuring",
    ])

    const html = renderToStaticMarkup(<YourModels models={all} action={() => null} onExploreQuants={() => {}} onRemove={() => {}} onDrafter={() => {}} />)
    expect(html).toContain('data-testid="local-models-sort"')
    expect(html).toContain('aria-label="Sort your models: Default"')
    expect(nestsControls(html)).toBe(false)
  })

  it("hides Load behind a single Measuring status while standing measurements are still pending", () => {
    const base = makeSetupModel(true)
    const pending: LocalModel = {
      ...base,
      servingState: base.servingState._tag === "Assessed" && base.servingState.assessment._tag === "Fits"
        ? {
            ...base.servingState,
            assessment: {
              ...base.servingState.assessment,
              residency: {
                _tag: "Resident" as const,
                performance: { _tag: "Pending" as const, measurement: { _tag: "Measuring" as const, progress: Option.none() } },
              },
            },
          }
        : base.servingState,
    }
    const pendingView = ownedModel(pending, "Device")
    expect(pendingView.quant.fits).toBe(true)
    expect(pendingView.quant.measuring).toBe(true)
    const rowHtml = renderToStaticMarkup(<YourModels
      models={[pendingView]}
      action={view => modelRowAction(view, pending, noopActions)}
      onExploreQuants={() => {}} onRemove={() => {}} onDrafter={() => {}}
    />)
    expect(rowHtml).not.toContain(">Load<")
    expect(rowHtml.match(/Measuring…/g)).toHaveLength(1)
  })

  it("shows Load once standing measurements settle, and keeps Stop when already running", () => {
    const settled = makeSetupModel(true)
    const settledView = ownedModel(settled, "Device")
    const settledHtml = renderToStaticMarkup(<>{modelRowAction(settledView, settled, noopActions)}</>)
    expect(settledHtml).toContain("Load")
    expect(settledHtml).not.toContain("Measuring…")

    const running: LocalModel = {
      ...settled,
      acquisitionState: settled.acquisitionState._tag === "Installed"
        ? { ...settled.acquisitionState, residencyState: streamedReadyResidency(["metal:0"]) }
        : settled.acquisitionState,
    }
    const runningHtml = renderToStaticMarkup(<>{modelRowAction(ownedModel(running, "Device"), running, noopActions)}</>)
    expect(runningHtml).toContain("Running")
    expect(runningHtml).toContain("Stop")
  })

  it("offers the download of an added model whose files aren't here instead of measuring it forever", () => {
    const undownloaded: LocalModel = {
      ...makeSetupModel(true),
      origin: Option.some({ _tag: "Added", repository: "owner/custom-GGUF", commit: "c0ffee" }),
      explore: Option.none(),
      acquisitionState: { _tag: "NotInstalled" },
      servingState: { _tag: "Assessing", profile: { contextLength: 32_768 } },
    } as unknown as LocalModel
    const view = ownedModel(undownloaded, "Device")
    expect(view.quant.measuring).toBe(false)
    const html = renderToStaticMarkup(<>{modelRowAction(view, undownloaded, noopActions)}</>)
    expect(html).toContain("Not downloaded")
    expect(html).toContain(">Download</button>")
    expect(html).not.toContain("Measuring…")
  })

  it("surfaces a rejected Load click on the row when residency stays unloaded", () => {
    const failedLoad: LocalModelCommandStatus = {
      pending: false,
      pendingOperations: [],
      failures: [{
        operation: "load",
        rejection: Option.some(new LocalModelMutationFailed({
          code: "memory_shortage",
          message: "PRIVATE requires 18710917797 bytes and 17334222848 bytes are available",
          retryable: true,
        })),
      }],
    }
    const failed = ownedModel(baseModel, "Device", failedLoad)
    expect(failed.failure?.detail).toContain("PRIVATE")
    const html = renderToStaticMarkup(
      <YourModels
        models={[failed]}
        action={view => modelRowAction(view, baseModel, noopActions)}
        onExploreQuants={() => {}}
        onRemove={() => {}}
        onDrafter={() => {}}
      />,
    )
    expect(html).toContain('role="alert"')
    expect(html).toContain("Not enough memory right now.")
    expect(html).toContain("Quit apps you aren’t using, or choose a smaller model.")
    expect(html).toContain("Couldn’t load")
    expect(html).toContain(">Load</button>")
    expect(html).not.toContain("PRIVATE")
    expect(nestsControls(html)).toBe(false)
  })

  it("surfaces a non-retryable or transport Load rejection and shows Loading while a load command is pending", () => {
    const transportFailed: LocalModelCommandStatus = {
      pending: false,
      pendingOperations: [],
      failures: [{ operation: "load", rejection: Option.none() }],
    }
    const failed = ownedModel(baseModel, "Device", transportFailed)
    const failedHtml = renderToStaticMarkup(
      <YourModels
        models={[failed]}
        action={view => modelRowAction(view, baseModel, noopActions)}
        onExploreQuants={() => {}}
        onRemove={() => {}}
        onDrafter={() => {}}
      />,
    )
    expect(failedHtml).toContain('role="alert"')
    expect(failedHtml).toContain("This model couldn’t load.")
    expect(failedHtml).toContain(">Load</button>")

    const pendingHtml = renderToStaticMarkup(
      <YourModels
        models={[model]}
        action={view => modelRowAction(view, baseModel, { ...noopActions, loadPending: true })}
        onExploreQuants={() => {}}
        onRemove={() => {}}
        onDrafter={() => {}}
      />,
    )
    expect(pendingHtml).toContain("Loading…")
    expect(pendingHtml).not.toContain(">Load</button>")
  })

  it("shows Not supported with the engine reason instead of Doesn’t fit for unsupported downloaded models", () => {
    const assessed = baseModel.servingState._tag === "Assessed" ? baseModel.servingState : (() => { throw new Error("expected assessed") })()
    const unsupported: LocalModel = {
      modelId: "hf:magnitudedev/d1-2B-GGUF/d1-2B-Q4_K_M.gguf" as never,
      legacyAliases: [],
      origin: Option.some({ _tag: "Added", repository: "magnitudedev/d1-2B-GGUF" as never, commit: "1a75d474b9b3b91f150e391a42ef96cf134401e9" }),
      explore: Option.none(),
      presentation: {
        displayName: "d1 2B",
        variantLabel: "Q4_K_M" as never,
        description: "",
        sourceLabel: Option.some("Added"),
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
      acquisitionState: baseModel.acquisitionState as never,
      servingState: {
        ...assessed,
        assessment: {
          _tag: "Unsupported",
          environmentId: assessed.assessment.environmentId,
          profile: Option.none(),
          reasons: [{ _tag: "UnrecognizedMetadata", key: "lfm3.attention.causal" }],
          detail: 'unknown metadata ["lfm3.attention.causal"]',
        },
      },
      storageBytes: 1_480_000_000,
    }
    const view = ownedModel(unsupported, "Unified")
    expect(view.unsupported).toBe("Has parts Magnitude doesn't recognize (lfm3.attention.causal)")
    const html = renderToStaticMarkup(
      <YourModels
        models={[view, model]}
        action={item => modelRowAction(item, item.modelId === view.modelId ? unsupported : baseModel, noopActions)}
        onExploreQuants={() => {}}
        onRemove={() => {}}
        onDrafter={() => {}}
      />,
    )
    expect(html).toContain("2 downloaded models")
    expect(html).toContain("Not supported")
    expect(html).toContain("Has parts Magnitude doesn&#x27;t recognize (lfm3.attention.causal)")
    expect(html).not.toContain("Doesn’t fit")
  })

  it("shows Not supported before Files unavailable when an unsupported model is also Unavailable", () => {
    const assessed = baseModel.servingState._tag === "Assessed" ? baseModel.servingState : (() => { throw new Error("expected assessed") })()
    const unsupportedUnavailable: LocalModel = {
      modelId: "hf:org/repo/model.gguf" as never,
      legacyAliases: [],
      origin: Option.some({ _tag: "Added", repository: "org/repo" as never, commit: "1a75d474b9b3b91f150e391a42ef96cf134401e9" }),
      explore: Option.none(),
      presentation: {
        displayName: "Unsupported Model",
        variantLabel: "unknown-variant" as never,
        description: "",
        sourceLabel: Option.some("Added"),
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
      acquisitionState: {
        _tag: "Unavailable",
        failure: { _tag: "MissingFiles", message: "GGUF missing" },
      } as never,
      servingState: {
        ...assessed,
        assessment: {
          _tag: "Unsupported",
          environmentId: assessed.assessment.environmentId,
          profile: Option.none(),
          reasons: [{ _tag: "Architecture", architecture: "mamba2" }],
          detail: "unsupported architecture mamba2",
        },
      },
      storageBytes: 1_480_000_000,
    }
    const view = ownedModel(unsupportedUnavailable, "Unified")
    expect(view.quant.bits).toBe(0)
    const html = renderToStaticMarkup(
      <YourModels
        models={[view]}
        action={item => modelRowAction(item, unsupportedUnavailable, noopActions)}
        onExploreQuants={() => {}}
        onRemove={() => {}}
        onDrafter={() => {}}
      />,
    )
    expect(html).toContain("Not supported")
    expect(html).toContain("mamba2 architecture")
    expect(html).not.toContain("Files unavailable")
    expect(html).not.toContain("0-bit")
  })

  it("shows drafter withheld note and pending state in Details instead of silent None", () => {
    const withheldModel: LocalModel = { ...baseModel, drafter: Option.none(), drafterWithheld: true, drafterWithheldReason: "DoesNotFit" }
    const withheldView = ownedModel(withheldModel, "Device")
    const withheldHtml = renderToStaticMarkup(
      <YourModels
        models={[withheldView]}
        defaultOpen={withheldView.modelId}
        action={() => null}
        onExploreQuants={() => {}}
        onRemove={() => {}}
        onDrafter={() => {}}
      />,
    )
    expect(withheldHtml).toContain("Off - this model fits this computer only without it")
    expect(withheldHtml).not.toContain(">None<")

    const pendingModel: LocalModel = { ...baseModel, drafter: Option.none(), drafterPending: true }
    const pendingView = ownedModel(pendingModel, "Device")
    const pendingHtml = renderToStaticMarkup(
      <YourModels
        models={[pendingView]}
        defaultOpen={pendingView.modelId}
        action={() => null}
        onExploreQuants={() => {}}
        onRemove={() => {}}
        onDrafter={() => {}}
      />,
    )
    expect(pendingHtml).toContain("Finding drafter…")
    expect(pendingHtml).not.toContain(">None<")
  })

  it("surfaces inline recovery in modelRowAction when DoesNotFit has tightFitContext or a pinned drafter", () => {
    const assessed = baseModel.servingState._tag === "Assessed"
      ? baseModel.servingState
      : (() => { throw new Error("expected assessed fixture") })()
    const fitsAssessment = assessed.assessment._tag === "Fits"
      ? assessed.assessment
      : (() => { throw new Error("expected Fits fixture") })()
    const tightFitModel: LocalModel = {
      ...baseModel,
      servingState: {
        ...assessed,
        assessment: {
          _tag: "DoesNotFit",
          assessmentId: fitsAssessment.assessmentId,
          environmentId: fitsAssessment.environmentId,
          profile: { contextLength: 32_768 },
          shortfall: { contextLength: 32_768 },
          memoryDomains: [],
          totalRequiredBytes: 0,
          limitingResource: "device",
          deficitBytes: 2 * 1024 ** 3,
          tightFitContext: Option.some({ tokens: 16_384, estimatedTokensPerSecond: Option.some(35) }),
          fitsWithoutVision: false,
        },
      },
    }
    const tightView = ownedModel(tightFitModel, "Device")
    const tightHtml = renderToStaticMarkup(
      <>{modelRowAction(tightView, tightFitModel, { ...noopActions, onQuickContext: () => {} })}</>,
    )
    expect(tightHtml).toContain("Fits at 16K")
    expect(tightHtml).toContain("Use 16K")
    expect(tightHtml).not.toContain("Doesn’t fit")

    const boundDrafter = Option.some({
      reference: { _tag: "Embedded" as const },
      name: "MTP",
      label: "Built into this model",
      sizeBytes: 0,
      verdict: { _tag: "Bound" as const, method: { _tag: "Mtp" as const }, memoryBytes: 2 * 1024 ** 3 },
      availability: { _tag: "Present" as const },
      updateAvailable: false,
    })

    // Tight-fit recovery option takes precedence even when a drafter is pinned.
    const pinnedTightFitModel: LocalModel = {
      ...tightFitModel,
      drafter: boundDrafter,
      drafterChoice: { _tag: "Reference", reference: { _tag: "Embedded" } },
    }
    const pinnedTightView = ownedModel(pinnedTightFitModel, "Device")
    const pinnedTightRowHtml = renderToStaticMarkup(
      <>{modelRowAction(pinnedTightView, pinnedTightFitModel, { ...noopActions, onQuickContext: () => {}, onDisableDrafter: () => {} })}</>,
    )
    expect(pinnedTightRowHtml).toContain("Fits at 16K")
    expect(pinnedTightRowHtml).toContain("Use 16K")
    expect(pinnedTightRowHtml).not.toContain("Doesn’t fit with drafter")

    // Pinned bound drafter whose memory accounts for the shortfall offers "Turn off drafter".
    const pinnedDrafterModel: LocalModel = {
      ...tightFitModel,
      drafter: boundDrafter,
      drafterChoice: { _tag: "Reference", reference: { _tag: "Embedded" } },
      servingState: {
        ...assessed,
        assessment: {
          _tag: "DoesNotFit",
          assessmentId: fitsAssessment.assessmentId,
          environmentId: fitsAssessment.environmentId,
          profile: { contextLength: 32_768 },
          shortfall: { contextLength: 32_768 },
          memoryDomains: [],
          totalRequiredBytes: 0,
          limitingResource: "device",
          deficitBytes: 1024 ** 3,
          tightFitContext: Option.none(),
          fitsWithoutVision: false,
        },
      },
    }
    const pinnedView = ownedModel(pinnedDrafterModel, "Device")
    const pinnedRowHtml = renderToStaticMarkup(
      <>{modelRowAction(pinnedView, pinnedDrafterModel, { ...noopActions, onDisableDrafter: () => {} })}</>,
    )
    expect(pinnedRowHtml).toContain("Turn off drafter")
    const pinnedDetailsHtml = renderToStaticMarkup(
      <YourModels
        models={[pinnedView]}
        defaultOpen={pinnedView.modelId}
        action={item => modelRowAction(item, pinnedDrafterModel, { ...noopActions, onDisableDrafter: () => {} })}
        onExploreQuants={() => {}}
        onRemove={() => {}}
        onDrafter={() => {}}
        onDisableDrafter={() => {}}
      />,
    )
    expect(pinnedDetailsHtml).toContain("Turn off drafter")
    expect(nestsControls(pinnedDetailsHtml)).toBe(false)

    // Model too big even without the pinned drafter (deficit 8 GiB > drafter 2 GiB) must NOT blame the drafter.
    const tooBigEvenWithoutDrafter: LocalModel = {
      ...pinnedDrafterModel,
      servingState: {
        ...assessed,
        assessment: {
          _tag: "DoesNotFit",
          assessmentId: fitsAssessment.assessmentId,
          environmentId: fitsAssessment.environmentId,
          profile: { contextLength: 32_768 },
          shortfall: { contextLength: 32_768 },
          memoryDomains: [],
          totalRequiredBytes: 0,
          limitingResource: "device",
          deficitBytes: 8 * 1024 ** 3,
          tightFitContext: Option.none(),
          fitsWithoutVision: false,
        },
      },
    }
    const tooBigView = ownedModel(tooBigEvenWithoutDrafter, "Device")
    const tooBigRowHtml = renderToStaticMarkup(
      <>{modelRowAction(tooBigView, tooBigEvenWithoutDrafter, { ...noopActions, onDisableDrafter: () => {} })}</>,
    )
    expect(tooBigRowHtml).not.toContain("Turn off drafter")
    expect(tooBigRowHtml).not.toContain("Doesn’t fit with drafter")
    const tooBigDetailsHtml = renderToStaticMarkup(
      <YourModels
        models={[tooBigView]}
        defaultOpen={tooBigView.modelId}
        action={item => modelRowAction(item, tooBigEvenWithoutDrafter, { ...noopActions, onDisableDrafter: () => {} })}
        onExploreQuants={() => {}}
        onRemove={() => {}}
        onDrafter={() => {}}
        onDisableDrafter={() => {}}
      />,
    )
    expect(tooBigDetailsHtml).toContain("Doesn’t fit on this computer")
    expect(tooBigDetailsHtml).not.toContain("Doesn’t fit with this drafter")
  })

  it("renders Vision toggle states in Details and Turn off vision recovery on DoesNotFit", () => {
    const assessed = baseModel.servingState._tag === "Assessed"
      ? baseModel.servingState
      : (() => { throw new Error("expected assessed") })()
    const fitsAssessment = assessed.assessment._tag === "Fits"
      ? assessed.assessment
      : (() => { throw new Error("expected fits") })()

    // 1. Text-only model: no Vision row.
    const textOnlyView = ownedModel(baseModel, "Device")
    expect(textOnlyView.vision).toBeNull()
    const textHtml = renderToStaticMarkup(
      <YourModels
        models={[textOnlyView]}
        defaultOpen={textOnlyView.modelId}
        action={item => modelRowAction(item, baseModel, noopActions)}
        onExploreQuants={() => {}}
        onRemove={() => {}}
        onDrafter={() => {}}
        onVision={() => {}}
      />,
    )
    expect(textHtml).not.toContain(">Vision<")

    // 2. VLM with Vision On: shows On · size and Change… button (parallel to Context & Drafter).
    const vlmOn: LocalModel = {
      ...baseModel,
      projectorBytes: Option.some(900 * 1024 ** 2),
      visionChoice: { _tag: "Auto" },
    }
    const vlmOnView = ownedModel(vlmOn, "Device")
    expect(vlmOnView.vision).toEqual({ state: "on", sizeBytes: 900 * 1024 ** 2 })
    const vlmOnHtml = renderToStaticMarkup(
      <YourModels
        models={[vlmOnView]}
        defaultOpen={vlmOnView.modelId}
        action={item => modelRowAction(item, vlmOn, noopActions)}
        onExploreQuants={() => {}}
        onRemove={() => {}}
        onDrafter={() => {}}
        onVision={() => {}}
      />,
    )
    expect(vlmOnHtml).toContain("Vision")
    expect(vlmOnHtml).toContain("Change…")
    expect(nestsControls(vlmOnHtml)).toBe(false)

    // 3. VLM with Vision Off: shows Off and Change… button.
    const vlmOff: LocalModel = {
      ...vlmOn,
      visionChoice: { _tag: "Disabled" },
    }
    const vlmOffView = ownedModel(vlmOff, "Device")
    expect(vlmOffView.vision).toEqual({ state: "off", onDisk: true, sizeBytes: 900 * 1024 ** 2 })
    const vlmOffHtml = renderToStaticMarkup(
      <YourModels
        models={[vlmOffView]}
        defaultOpen={vlmOffView.modelId}
        action={item => modelRowAction(item, vlmOff, noopActions)}
        onExploreQuants={() => {}}
        onRemove={() => {}}
        onDrafter={() => {}}
        onVision={() => {}}
      />,
    )
    expect(vlmOffHtml).toContain("Vision")
    expect(vlmOffHtml).toContain("Off")
    expect(vlmOffHtml).toContain("Change…")
    expect(nestsControls(vlmOffHtml)).toBe(false)

    // 4. VLM DoesNotFit with fitsWithoutVision=true: offers Turn off vision in row & Details.
    const vlmDoesNotFit: LocalModel = {
      ...vlmOn,
      servingState: {
        ...assessed,
        assessment: {
          _tag: "DoesNotFit",
          assessmentId: fitsAssessment.assessmentId,
          environmentId: fitsAssessment.environmentId,
          profile: { contextLength: 32_768 },
          shortfall: { contextLength: 32_768 },
          memoryDomains: [],
          totalRequiredBytes: 0,
          limitingResource: "device",
          deficitBytes: 512 * 1024 ** 2,
          tightFitContext: Option.none(),
          fitsWithoutVision: true,
        },
      },
    }
    const dnfView = ownedModel(vlmDoesNotFit, "Device")
    expect(dnfView.visionBlocksFit).toBe(true)
    const dnfRowHtml = renderToStaticMarkup(
      <>{modelRowAction(dnfView, vlmDoesNotFit, { ...noopActions, onDisableVision: () => {} })}</>,
    )
    expect(dnfRowHtml).toContain("Doesn’t fit with vision")
    expect(dnfRowHtml).toContain("Turn off vision")
    const dnfDetailsHtml = renderToStaticMarkup(
      <YourModels
        models={[dnfView]}
        defaultOpen={dnfView.modelId}
        action={item => modelRowAction(item, vlmDoesNotFit, { ...noopActions, onDisableVision: () => {} })}
        onExploreQuants={() => {}}
        onRemove={() => {}}
        onDrafter={() => {}}
        onVision={() => {}}
      />,
    )
    expect(dnfDetailsHtml).toContain("Doesn’t fit with vision")
    expect(dnfDetailsHtml).toContain("Turn off vision")
    expect(nestsControls(dnfDetailsHtml)).toBe(false)
  })
})

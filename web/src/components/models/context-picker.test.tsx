import { renderToStaticMarkup } from "react-dom/server"
import { describe, expect, it } from "vitest"
import { TooltipProvider } from "../ui/tooltip"
import { ContextPicker, type ContextRungsView } from "./context-picker"
import { ContextText } from "./parts"
import { YourModels, type OwnedModel } from "./your-models"
import type { QuantView } from "./view"

const GIB = 1024 ** 3

const moeView: ContextRungsView = {
  nativeLimit: 262_144,
  autoRung: 131_072,
  rungs: [
    { tokens: 262_144, isNative: true, fits: false, shortfallBytes: 4 * GIB, memoryBytes: 36 * GIB, residency: "Streamed", speed: null, placement: [] },
    { tokens: 131_072, fits: true, memoryBytes: 28 * GIB, residency: "Streamed", residentFraction: 0.72, speed: 34, placement: [] },
    { tokens: 65_536, fits: true, memoryBytes: 24 * GIB, residency: "Streamed", residentFraction: 0.88, speed: 46, placement: [] },
    { tokens: 32_768, fits: true, memoryBytes: 20 * GIB, residency: "Resident", speed: 62, placement: [], drafterEffect: { kind: "unlocks", method: "DFlash" } },
    { tokens: 24_576, fits: true, memoryBytes: 19 * GIB, residency: "Resident", speed: 64, placement: [] },
  ],
}

const makeQuant = (overrides: Partial<QuantView> = {}): QuantView => ({
  key: "hf:owner/model/model-Q4.gguf",
  bits: 4,
  publisher: "unsloth",
  name: "Q4_K_M",
  repository: "owner/model",
  sizeBytes: 12 * GIB,
  downloadBytes: 12 * GIB,
  drafterBytes: 0,
  drafterTarget: null,
  assessmentStatus: overrides.fits === false ? "DoesNotFit" : "Fits",
  fits: true,
  measuring: false,
  speed: 62,
  phrase: null,
  placement: [],
  servedContext: 32_768,
  customContext: null,
  tightFitContext: null,
  quality: null,
  missingDiskBytes: 0,
  ...overrides,
})

describe("context window UI", () => {
  it("renders a uniform radio list of fitting rungs and names unfitting rungs in a footer line", () => {
    const html = renderToStaticMarkup(
      <ContextPicker view={moeView} selection={{ _tag: "Fixed", tokens: 32_768 }} onSelect={() => {}} />,
    )
    expect(html).toContain("Automatic")
    expect(html).toContain("Recommended")
    expect(html).toContain("128K")
    expect(html).toContain("Auto pick")
    expect(html).toContain("Fits in memory")
    expect(html).toContain("DFlash drafter fits")
    expect(html).toContain("256K need more memory on this computer.")
    expect(html).not.toContain("Below 32K")
    expect(html).not.toContain("Show all")
  })

  it("marks custom and hardware-limited contexts cleanly in ContextText without em dashes or semicolons", () => {
    const customHtml = renderToStaticMarkup(
      <TooltipProvider>
        <ContextText quant={makeQuant({ servedContext: 32_768, customContext: 32_768 })} limit={262_144} modelName="Qwen3.6 35B" />
      </TooltipProvider>,
    )
    expect(customHtml).toContain("32K context")
    expect(customHtml).not.toContain("—")
    expect(customHtml).not.toContain(";")

    const limitedHtml = renderToStaticMarkup(
      <TooltipProvider>
        <ContextText quant={makeQuant({ servedContext: 131_072, customContext: null })} limit={262_144} modelName="Qwen3.6 35B" />
      </TooltipProvider>,
    )
    expect(limitedHtml).toContain("128K context")
    expect(limitedHtml).toContain('data-context-tip="hardware-limited"')
    expect(limitedHtml).toContain("text-orange-600")
  })

  it("shows the warm bordered inline tight-fit Context row inside Details with one-click rescue and Change", () => {
    const tightModel = {
      modelId: "hf:owner/model/model-Q8.gguf",
      name: "Qwen3.6 35B",
      searchText: "qwen3.6 35b q8_0",
      lab: undefined,
      country: null,
      fineTuneOf: null,
      source: "Hugging Face",
      location: "/models",
      managed: true,
      hasUpdate: false,
      contextLimit: 262_144,
      quant: makeQuant({
        key: "hf:owner/model/model-Q8.gguf",
        name: "Q8_0",
        bits: 8,
        fits: false,
        servedContext: null,
        tightFitContext: { tokens: 24_576, speed: 38 },
      }),
      drafter: null,
      drafterChoosable: false,
      unsupported: null,
      assessmentFailure: null,
      failure: null,
      developer: null,
      license: null,
      missingProjectorBytes: 0,
      otherQuants: null,
    } as unknown as OwnedModel
    const html = renderToStaticMarkup(
      <TooltipProvider>
        <YourModels
          models={[tightModel]}
          defaultOpen={tightModel.modelId}
          action={() => null}
          onExploreQuants={() => {}}
          onRemove={() => {}}
          onDrafter={() => {}}
          onContext={() => {}}
          onQuickContext={() => {}}
        />
      </TooltipProvider>,
    )
    expect(html).toContain("border-orange-200")
    expect(html).toContain("Needs 24K or less to fit")
    expect(html).toContain("Use 24K")
    expect(html).toContain("Change…")
    expect(html).not.toContain("38 tok/s")
  })
})

import { renderToStaticMarkup } from "react-dom/server"
import { describe, expect, it } from "vitest"
import {
  DEFAULT_EXPLORE_SELECTION,
  ExploreView,
  familySearchQuery,
  runnableSummary,
  selectExploreRows,
  type ExploreHuggingFaceAccess,
  type ExploreRow,
  type PopularHuggingFaceState,
  type RunnableFamily,
} from "./explore-view"
import type { OfferedModel } from "./expanding-model"
import type { QuantView } from "./view"

const render = (
  query: string,
  results: Parameters<typeof ExploreView>[0]["results"],
  families: readonly RunnableFamily[] = [],
  huggingFace?: ExploreHuggingFaceAccess,
  owned: ReadonlySet<string> = new Set(),
) => renderToStaticMarkup(
  <ExploreView query={query} setQuery={() => {}} results={results} families={families} owned={owned}
    download={() => null} useOpened={model => model} huggingFace={huggingFace} />,
)

const makePick = (key: string, name: string, note?: string, overrides?: Partial<QuantView>) => {
  const q4: QuantView = {
    key: `${key}:gguf:q4`,
    bits: 4,
    publisher: "unsloth",
    name: "UD-Q4_K_XL",
    repository: `unsloth/${name.replace(/\s+/g, "-")}-GGUF`,
    sizeBytes: 16e9,
    downloadBytes: 16e9,
    drafterBytes: 1e9,
    drafterTarget: null,
    fits: true,
    measuring: false,
    speed: 48,
    phrase: "Fits in memory",
    placement: [{ kind: "Unified", bytes: 16e9 }],
    servedContext: 131_072,
    quality: null,
    missingDiskBytes: 0,
    ...overrides,
  }
  const q6: QuantView = { ...q4, key: `${key}:gguf:q6`, bits: 6, name: "UD-Q6_K_XL", sizeBytes: 22e9, downloadBytes: 22e9 }
  const model: OfferedModel = {
    key,
    catalog: true,
    name,
    lab: undefined,
    country: "US",
    fineTuneOf: null,
    drafter: { method: "DFlash 2", sizeBytes: 1e9 },
    contextLimit: 131_072,
    quants: [q4, q6],
    recommended: q4.key,
    checking: false,
  }
  return { model, note }
}

/** Whether any button or link sits inside a button or an element acting as one. */
const nestsControls = (html: string) => /role="button"/.test(html) || /<button\b(?:(?!<\/button>).)*<(?:button|a)\b/s.test(html)

describe("Explore models", () => {
  it("falls back to the Hugging Face idle card when there are no picks or popular feed", () => {
    const html = render("", { _tag: "Idle" })
    expect(html).toContain("Search Hugging Face for any model, quant, or finetune — or paste a link")
    expect(html).toContain("Results from Hugging Face show here")
    expect(html).toMatch(/<img[^>]*aria-hidden="true"/)
    expect(html).not.toContain("Recommended for your machine")
  })

  it("renders ranked 1·2·3 Magnitude Picks cards with prominent quant, speed + drafter band, aligned mini placement bar + memory caption, and downloaded corner badge", () => {
    const pick1 = makePick("deepseek-v4", "DeepSeek V4.1 Flash", "Smartest that runs well here", {
      bits: 2,
      name: "IQ2_XXS",
      speed: 24,
      sizeBytes: 170e9,
      phrase: "Streams from SSD",
      placement: [{ kind: "Unified", bytes: 58e9 }, { kind: "Disk", bytes: 110e9 }, { kind: "Lookup", bytes: 2e9 }],
    })
    const pick2 = makePick("qwen4-35b", "Qwen4 35B-A3B", undefined, { speed: 74, sizeBytes: 23.4e9 })
    const pick3 = makePick("gemma-4-12b", "Gemma 4 12B", undefined, { speed: 86, sizeBytes: 8.38e9 })
    const popular: PopularHuggingFaceState = {
      _tag: "Ready",
      rows: [],
      checking: false,
      more: null,
    }
    const families: readonly RunnableFamily[] = [
      { lab: undefined, models: "Qwen 3.5–4", comingSoon: false },
      { lab: undefined, models: "Gemma 4", comingSoon: false },
    ]
    const html = render("", { _tag: "Idle", picks: [pick1, pick2, pick3], popular }, families, undefined, new Set([pick1.model.recommended!]))
    expect(html).toContain("Magnitude Picks")
    expect(html).not.toContain("speeds are estimates")
    expect(html).not.toContain("Smartest that runs well here")
    expect(html).toContain("DeepSeek V4.1 Flash")
    expect(html).toContain("2-bit")
    expect(html).toContain("IQ2_XXS")
    expect(html).toContain('aria-label="Downloaded"')
    expect(html).toContain("Est. 24 tok/s")
    expect(html).toContain("DFlash 2")
    expect(html).toContain("170 GB")
    expect(html).toContain("Streams from SSD")
    expect(html).toContain('data-placement-segment="Unified"')
    expect(html).toContain('data-placement-segment="Disk"')
    expect(html).toContain('data-placement-segment="Lookup"')
    expect(html).toContain("Supported families")
    expect(html).toContain("Popular on Hugging Face")
    expect(html).toContain("Popular")
    expect(html).toContain("Uncensored")
    expect(html).toContain("Finetunes")
    expect(html).not.toContain("Fine-tune")
    expect(nestsControls(html)).toBe(false)
  })

  it("derives clean Hugging Face search queries from catalog family names", () => {
    expect(familySearchQuery("Qwen 3.5–4")).toBe("Qwen")
    expect(familySearchQuery("Gemma 4")).toBe("Gemma 4")
    expect(familySearchQuery("LFM 2.5 and 3")).toBe("LFM")
    expect(familySearchQuery("Nemotron 3 and 3.5")).toBe("Nemotron")
    expect(familySearchQuery("DeepSeek V4.1")).toBe("DeepSeek V4.1")
    expect(familySearchQuery("GLM-5.3 Flash")).toBe("GLM-5.3 Flash")
    expect(runnableSummary([{ lab: undefined, models: "Gemma 4", comingSoon: false }])).toContain("finetunes")
    expect(runnableSummary([{ lab: undefined, models: "Gemma 4", comingSoon: false }])).not.toContain("fine-tune")
  })

  it("pins matching Magnitude Picks above Searching Hugging Face", () => {
    const pick = makePick("qwen3.8-27b", "Qwen3.8 27B")
    const html = render("qwen", { _tag: "Searching", picks: [pick] })
    expect(html).toContain("Qwen3.8 27B")
    expect(html).toContain("Magnitude Pick")
    expect(html).toContain("Searching Hugging Face…")
    expect(html.indexOf("Qwen3.8 27B")).toBeLessThan(html.indexOf("Searching Hugging Face…"))
  })

  it("pins matching Magnitude Picks first above Hugging Face results and lists unsupported results cleanly", () => {
    const pick = makePick("gemma-4-12b", "Gemma 4 12B")
    const hfModel: OfferedModel = {
      ...pick.model,
      key: "mlabonne/gemma-4-12b-abliterated-GGUF",
      catalog: false,
      name: "Gemma 4 12B Abliterated",
      fineTuneOf: "Gemma 4 12B",
      downloads: 42_000,
      uploader: "mlabonne",
      quantCount: 12,
    }
    const html = render("Gemma 4", {
      _tag: "Results",
      picks: [pick],
      rows: [{ _tag: "Offered", model: hfModel, prefetched: false }],
      unsupported: [
        { repository: "bartowski/gemma-3-27b-it-GGUF", name: "Gemma 3 27B", reason: "gemma3 architecture isn't supported yet" },
        { repository: "bartowski/gemma-2-9b-it-GGUF", name: "Gemma 2 9B", reason: "gemma2 architecture isn't supported yet" },
      ],
      more: null,
    })
    expect(html).toContain("Magnitude Pick")
    expect(html).toContain("Gemma 4 12B Abliterated")
    expect(html).toContain("Finetune of Gemma 4 12B")
    expect(html).not.toContain("Fine-tune")
    expect(html).toContain("Est. 48 tok/s")
    expect(html).toContain("2 results don’t run in Magnitude yet")
    expect(html.indexOf("Magnitude Pick")).toBeLessThan(html.indexOf("Gemma 4 12B Abliterated"))
  })

  it("says no other models on Hugging Face matched when a Magnitude Pick matched but HF returned nothing", () => {
    const pick = makePick("gemma-4-12b", "Gemma 4 12B")
    const html = render("gemma 4 12b", { _tag: "Results", picks: [pick], rows: [], more: null })
    expect(html).toContain("Gemma 4 12B")
    expect(html).toContain("No other models on Hugging Face match “gemma 4 12b”.")
  })

  it("shows Checking models while the first batch of checks is settling", () => {
    const html = render("qwen", { _tag: "Results", rows: [], more: { _tag: "Checking" } })
    expect(html).toContain("Checking models…")
    expect(html).not.toContain("No models on Hugging Face")
  })

  it("offers a manual Check more results button when the first pages had no runnable models", () => {
    const html = render("phi", { _tag: "Results", rows: [], more: { _tag: "Manual", onMore: () => {} } })
    expect(html).toContain("No models in the most downloaded Hugging Face results")
    expect(html).toContain("Check more results")
  })

  it("offers Sign in and an accept-terms link on gated rows when signed out of Hugging Face", () => {
    const html = render(
      "gemma",
      {
        _tag: "Results",
        rows: [{ _tag: "Unchecked", key: "google/gemma-4-31B-it", name: "Gemma 4 31B It", lab: undefined, gated: true, retrying: false, retry: () => {} }],
        more: null,
      },
      [],
      { state: "SignedOut", starting: false, onSignIn: () => {} },
    )
    expect(html).toContain("Sign in")
    expect(html).toContain("https://huggingface.co/google/gemma-4-31B-it")
    expect(html).not.toContain("Try again")
  })

  it("offers Accept terms and Check again on gated rows when already signed in to Hugging Face", () => {
    const html = render(
      "gemma",
      {
        _tag: "Results",
        rows: [{ _tag: "Unchecked", key: "google/gemma-4-31B-it", name: "Gemma 4 31B It", lab: undefined, gated: true, retrying: false, retry: () => {} }],
        more: null,
      },
      [],
      { state: "SignedIn", starting: false, onSignIn: () => {} },
    )
    expect(html).toContain("Accept terms")
    expect(html).toContain("Check again")
    expect(html).toContain("https://huggingface.co/google/gemma-4-31B-it")
    expect(html).not.toContain("Try again")
  })

  it("filters and sorts Explore rows by estimated tok/s, fit, and size while keeping Unchecked rows at the end", () => {
    const slow = makePick("qwen4-35b", "Qwen4 35B", undefined, { speed: 23, sizeBytes: 24e9, fits: true }).model
    const fast = makePick("lfm3-1.7b", "LFM3 1.7B", undefined, { speed: 47, sizeBytes: 1.5e9, fits: true }).model
    const medium = makePick("gemma-4-12b", "Gemma 4 12B", undefined, { speed: 34, sizeBytes: 8e9, fits: true }).model
    const doesntFit = makePick("huge-400b", "Huge 400B", undefined, { speed: null, sizeBytes: 240e9, fits: false }).model
    const unchecked: ExploreRow = {
      _tag: "Unchecked",
      key: "org/gated-model",
      name: "Gated Model",
      lab: undefined,
      gated: true,
      retrying: false,
      retry: () => {},
    }
    const rows: readonly ExploreRow[] = [
      { _tag: "Offered", model: slow, prefetched: false },
      unchecked,
      { _tag: "Offered", model: doesntFit, prefetched: false },
      { _tag: "Offered", model: fast, prefetched: false },
      { _tag: "Offered", model: medium, prefetched: false },
    ]
    const keys = (items: readonly ExploreRow[]) => items.map(row => row._tag === "Offered" ? row.model.key : row.key)

    expect(keys(selectExploreRows(rows, DEFAULT_EXPLORE_SELECTION))).toEqual([
      "qwen4-35b", "org/gated-model", "huge-400b", "lfm3-1.7b", "gemma-4-12b",
    ])
    expect(keys(selectExploreRows(rows, { sort: "fastest", minSpeed: null, fitsOnly: false }))).toEqual([
      "lfm3-1.7b", "gemma-4-12b", "qwen4-35b", "huge-400b", "org/gated-model",
    ])
    expect(keys(selectExploreRows(rows, { sort: "smallest", minSpeed: null, fitsOnly: false }))).toEqual([
      "lfm3-1.7b", "gemma-4-12b", "qwen4-35b", "huge-400b", "org/gated-model",
    ])
    expect(keys(selectExploreRows(rows, { sort: "fastest", minSpeed: 40, fitsOnly: false }))).toEqual([
      "lfm3-1.7b",
    ])
    expect(keys(selectExploreRows(rows, { sort: "default", minSpeed: null, fitsOnly: true }))).toEqual([
      "qwen4-35b", "lfm3-1.7b", "gemma-4-12b",
    ])

    const html = render("qwen", {
      _tag: "Results",
      rows: [{ _tag: "Offered", model: slow, prefetched: false }, { _tag: "Offered", model: fast, prefetched: false }],
      more: null,
    })
    expect(html).toContain("Fastest")
    expect(html).toContain("40+ tok/s")
    expect(html).toContain("Fits here")
    expect(nestsControls(html)).toBe(false)
  })
})

import { translateUi } from "../../i18n/draft"
import { renderToStaticMarkup } from "react-dom/server"
import { act, create, type ReactTestRenderer } from "react-test-renderer"
import { describe, expect, it, vi } from "vitest"
import { Deferred, Effect, Option, Stream } from "effect"
import { Atom, Registry, RegistryContext, RegistryProvider, Result } from "@effect-atom/atom-react"
import { AgentClientProvider, createAgentClient, type AgentClient } from "@magnitudedev/client-common"
import { makeSetupModel, providerModelId } from "@magnitudedev/client-common/fixtures/model"
import { HuggingFaceAccessRequired, HuggingFaceRepositoryIdSchema, LocalModelMutationFailed, MagnitudeRpcs, namespaceClient, type HuggingFaceRepositoryCheck, type HuggingFaceSearchResponse, type HuggingFaceSearchResult, type LocalModel, type MagnitudeClient } from "@magnitudedev/sdk"
import { SessionProvider } from "../../session"
import { Button } from "../ui/button"
import { Explore, useDownload } from "./explore"
import type { RecommendationsView } from "./recommendations"
import {
  advanceFilterBackfill,
  ExploreView,
  exploreRowsView,
  familySearchQuery,
  FILTER_BACKFILL_TARGET,
  initialFilterBackfillState,
  matchingExplorePicks,
  MAX_FILTER_BACKFILL_PAGES,
  runnableSummary,
  shouldAutoBackfillFiltered,
  type ExploreHuggingFaceAccess,
  type ExploreMore,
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
  extra?: Partial<Pick<Parameters<typeof ExploreView>[0], "defaultSort" | "defaultFilter">>,
) => renderToStaticMarkup(
  <ExploreView query={query} setQuery={() => {}} results={results} families={families} owned={owned}
    download={() => null} useOpened={model => model} huggingFace={huggingFace} {...extra} />,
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
    assessmentStatus: overrides?.fits === false ? "DoesNotFit" : "Fits",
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
  it.each([true, false])("handles submission, rejection, retry and catalog handoff (catalog=%s)", async catalog => {
    const { model } = makePick("example", "Example")
    const repository = HuggingFaceRepositoryIdSchema.make("owner/Setup-Model-GGUF")
    const quant = { ...model.quants[0]!, key: providerModelId, repository }
    const other = { ...model.quants[1]!, repository }
    const initial = makeSetupModel(false)
    const installing: LocalModel = {
      ...initial,
      acquisitionState: {
        _tag: "Installing",
        progress: { stage: "downloading", completedBytes: 2, totalBytes: 5, bytesPerSecond: Option.none() },
      },
    }
    type Catalog = Effect.Effect.Success<ReturnType<MagnitudeClient["models"]["getCatalog"]>>
    const response = (product: LocalModel): Catalog => ({
      _tag: "Ready", providers: [], failures: [], unsupportedLocalModels: [], hiddenLocalModels: [],
      localModelPreparation: {
        discovery: { complete: true, modelsFound: 1 },
        assessment: { complete: true, settledModels: 1, totalModels: 1 },
        measurement: { _tag: "Measured" },
      },
      models: [{ _tag: "Local", product, offering: Option.none() }],
    })
    const first = Effect.runSync(Deferred.make<void>())
    const retry = Effect.runSync(Deferred.make<void>())
    const refresh = Effect.runSync(Deferred.make<Catalog>())
    const failure = new LocalModelMutationFailed({ code: "download_start_failed", message: "PRIVATE", retryable: true })
    const access = new HuggingFaceAccessRequired({ repository, access: "AcceptTerms", message: "PRIVATE" })
    const submit = vi.fn((_: unknown) => undefined)
    const request = <A, E,>(input: unknown, error: E, success: A) => Effect.suspend(() => {
      submit(input)
      return submit.mock.calls.length === 1
        ? Deferred.await(first).pipe(Effect.zipRight(Effect.fail(error)))
        : Deferred.await(retry).pipe(Effect.as(success))
    })
    const getCatalog = vi.fn(() => Deferred.await(refresh)).mockReturnValueOnce(Effect.succeed(response(initial)))
    const sdk = namespaceClient<typeof MagnitudeRpcs, never>(MagnitudeRpcs, (tag): never => {
      throw new Error(`Unexpected test RPC: ${tag}`)
    })
    const client = createAgentClient({
      ...sdk,
      connection: { ...sdk.connection, state: Effect.succeed({ _tag: "Idle" }), changes: Stream.empty, connect: Effect.void },
      changes: { ...sdk.changes, streamChanges: () => Stream.never },
      huggingFace: { ...sdk.huggingFace, getHuggingFaceAccount: () => Effect.succeed({ _tag: "SignedOut", reason: Option.none() }) },
      models: {
        ...sdk.models,
        getCatalog,
        syncLocalModel: input => request(input, failure, { outcome: "Installing" as const }),
        addHuggingFaceModel: input => request(input, access, {
          modelId: providerModelId,
          version: quant.name,
          drafter: Option.none(),
          outcome: "Started" as const,
          drafterDownloadStarted: false,
        }),
        listDrafterCandidates: () => Effect.succeed({ candidates: [], entered: Option.none() }),
      },
    })
    const expected = catalog ? { modelId: providerModelId, context: Option.none(), vision: Option.none() } : {
      repository, revision: Option.none(), version: Option.some(quant.name), drafter: { _tag: "Auto" },
      context: Option.none(), vision: Option.none(), force: false,
    }
    const session = { clientWindow: Option.none() } as Parameters<typeof SessionProvider>[0]["session"]
    const Footer = ({ inspected }: { inspected: boolean }) => {
      const download = useDownload({})
      return <>
        <div id="selected">{download({ ...model, catalog: catalog && !inspected }, inspected
          ? { ...quant, drafterTarget: { _tag: "Model", modelId: providerModelId } }
          : quant)}</div>
        <div id="other">{download({ ...model, catalog }, other)}</div>
      </>
    }
    const registry = Registry.make()
    const view = (inspected: boolean) => <RegistryContext.Provider value={registry}>
      <AgentClientProvider tag={client}><SessionProvider session={session}>
        <Footer inspected={inspected} />
      </SessionProvider></AgentClientProvider>
    </RegistryContext.Provider>
    const actEnvironment = globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT?: boolean }
    const previousActEnvironment = actEnvironment.IS_REACT_ACT_ENVIRONMENT
    actEnvironment.IS_REACT_ACT_ENVIRONMENT = true
    let renderer!: ReactTestRenderer
    const button = (id = "selected") => renderer.root.findByProps({ id }).findByType(Button).props
    const rendered = () => JSON.stringify(renderer.toJSON())
    try {
      await act(async () => { renderer = create(view(false)) })
      await vi.waitFor(() => expect(getCatalog).toHaveBeenCalledTimes(1))
      expect(button().disabled).toBe(false)
      await act(async () => button().onClick())
      await vi.waitFor(() => expect(submit).toHaveBeenCalledExactlyOnceWith(expected))
      expect(button().disabled).toBe(true)
      expect(rendered()).toContain("Starting…")
      expect(button("other").disabled).toBe(false)

      await act(async () => renderer.update(view(true)))
      expect(button().disabled).toBe(true)
      await act(async () => { await Effect.runPromise(Deferred.succeed(first, undefined)) })
      await vi.waitFor(() => expect(rendered()).toContain(catalog
        ? "The download couldn’t start"
        : "Accept this model’s terms on Hugging Face"))
      expect(renderer.root.findByProps({ role: "alert" })).toBeDefined()
      expect(rendered()).not.toContain("PRIVATE")
      if (!catalog) expect(rendered()).toContain(`https://huggingface.co/${repository}`)
      await act(async () => renderer.update(view(false)))
      expect(renderer.root.findByProps({ role: "alert" })).toBeDefined()
      expect(button().disabled).toBe(false)

      await act(async () => button().onClick())
      await vi.waitFor(() => expect(submit).toHaveBeenNthCalledWith(2, expected))
      expect(rendered()).not.toContain('"role":"alert"')
      expect(button().disabled).toBe(true)
      await act(async () => { await Effect.runPromise(Deferred.succeed(retry, undefined)) })
      await vi.waitFor(() => expect(getCatalog).toHaveBeenCalledTimes(2))
      expect(rendered()).toContain("Starting…")
      expect(button().disabled).toBe(true)

      await act(async () => { await Effect.runPromise(Deferred.succeed(refresh, response(installing))) })
      await vi.waitFor(() => expect(rendered()).toContain("Downloading 40%"))
      expect(rendered()).not.toContain("Starting…")
      expect(button().disabled).toBe(true)
    } finally {
      if (renderer) await act(async () => renderer.unmount())
      registry.dispose()
      actEnvironment.IS_REACT_ACT_ENVIRONMENT = previousActEnvironment
    }
  })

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

  it("sorts and filters Hugging Face Explore rows by speed, fit, and size with unchecked and pending rows handled gracefully", () => {
    const rowOf = (key: string, name: string, overrides: Partial<QuantView>): ExploreRow => ({
      _tag: "Offered",
      prefetched: false,
      model: { ...makePick(key, name, undefined, overrides).model, key, catalog: false },
    })
    const slow = rowOf("unsloth/qwen4-32b", "Qwen4 32B", { speed: 18, sizeBytes: 19.8e9 })
    const fast = rowOf("unsloth/qwen4-4b", "Qwen4 4B", { speed: 92, sizeBytes: 4.3e9 })
    const midA = rowOf("unsloth/qwen4-35b-a3b", "Qwen4 35B-A3B", { speed: 49, sizeBytes: 21.2e9 })
    const midB = rowOf("bartowski/qwen4-14b", "Qwen4 14B", { speed: 49, sizeBytes: 8.9e9 })
    const pending = rowOf("unsloth/qwen4-pending", "Qwen4 Pending", { fits: true, measuring: true, speed: null, sizeBytes: 6e9 })
    const tooBig = rowOf("unsloth/qwen4-72b", "Qwen4 72B", { fits: false, speed: null, sizeBytes: 44e9 })
    const unchecked: ExploreRow = {
      _tag: "Unchecked",
      key: "org/gated-qwen",
      name: "Gated Qwen",
      lab: undefined,
      gated: true,
      retrying: false,
      retry: () => {},
    }
    const rows = [slow, tooBig, unchecked, pending, midA, fast, midB]

    expect(exploreRowsView(rows, { fitsOnly: false, minSpeed: null }, "speed").map(row => row._tag === "Offered" ? row.model.key : row.key)).toEqual([
      "unsloth/qwen4-4b",
      "unsloth/qwen4-35b-a3b",
      "bartowski/qwen4-14b",
      "unsloth/qwen4-32b",
      "unsloth/qwen4-pending",
      "unsloth/qwen4-72b",
      "org/gated-qwen",
    ])
    expect(exploreRowsView(rows, { fitsOnly: true, minSpeed: 30 }, "speed").map(row => row._tag === "Offered" ? row.model.key : row.key)).toEqual([
      "unsloth/qwen4-4b",
      "unsloth/qwen4-35b-a3b",
      "bartowski/qwen4-14b",
    ])
    expect(exploreRowsView(rows, { fitsOnly: true, minSpeed: null }, "size").map(row => row._tag === "Offered" ? row.model.key : row.key)).toEqual([
      "unsloth/qwen4-4b",
      "unsloth/qwen4-pending",
      "bartowski/qwen4-14b",
      "unsloth/qwen4-32b",
      "unsloth/qwen4-35b-a3b",
    ])

    const slowPick = makePick("slow-pick", "Slow Pick", undefined, { speed: 18 })
    const fastPick = makePick("fast-pick", "Fast Pick", undefined, { speed: 62 })
    expect(matchingExplorePicks([slowPick, fastPick], { fitsOnly: false, minSpeed: 30 }).map(pick => pick.model.key)).toEqual(["fast-pick"])

    const backfillingHtml = render(
      "Qwen4",
      { _tag: "Results", rows: [slow, tooBig, fast], more: { _tag: "Auto", onMore: () => {} } },
      [],
      undefined,
      new Set(),
      { defaultSort: "speed", defaultFilter: { fitsOnly: true, minSpeed: 30 } },
    )
    expect(backfillingHtml).toContain('data-testid="explore-sort"')
    expect(backfillingHtml).toContain('data-testid="explore-filter"')
    expect(backfillingHtml).toContain("Showing 1 of 3 results · Fits on this machine · ≥ 30 tok/s · Fastest first")
    expect(backfillingHtml).toContain("Checking more models…")
    expect(backfillingHtml).toContain("Qwen4 4B")
    expect(backfillingHtml).not.toContain("Qwen4 32B")
    expect(backfillingHtml).not.toContain("Qwen4 72B")
    expect(nestsControls(backfillingHtml)).toBe(false)

    const enoughMatches = Array.from({ length: FILTER_BACKFILL_TARGET }, (_, index) =>
      rowOf(`unsloth/fast-${index}`, `Fast Model ${index}`, { speed: 50 + index, sizeBytes: 4e9 }),
    )
    const settledHtml = render(
      "Qwen4",
      { _tag: "Results", rows: [slow, ...enoughMatches], more: { _tag: "Auto", onMore: () => {} } },
      [],
      undefined,
      new Set(),
      { defaultSort: "speed", defaultFilter: { fitsOnly: true, minSpeed: 30 } },
    )
    expect(settledHtml).toContain("Check more results")
    expect(settledHtml).not.toContain("Checking more models…")

    const emptyHtml = render(
      "Qwen4",
      { _tag: "Results", rows: [slow, tooBig], more: null },
      [],
      undefined,
      new Set(),
      { defaultSort: "speed", defaultFilter: { fitsOnly: true, minSpeed: 60 } },
    )
    expect(emptyHtml).toContain("No loaded results match Fits on this machine · ≥ 60 tok/s")
    expect(emptyHtml).toContain("Reset filters")
  })

  it("auto-backfills filtered Explore results up to 6 matches, stops once 6 match, halts at 3 pages, and resets on query or filter change", () => {
    expect(FILTER_BACKFILL_TARGET).toBe(6)
    expect(MAX_FILTER_BACKFILL_PAGES).toBe(3)

    const autoMore: ExploreMore = { _tag: "Auto", onMore: () => {} }
    const manualMore: ExploreMore = { _tag: "Manual", onMore: () => {} }
    const checkingMore: ExploreMore = { _tag: "Checking" }

    // Does not trigger when filter is off, loading/checking, no more results, >= 6 visible, or cap reached
    expect(shouldAutoBackfillFiltered({ filterActive: false, visibleCount: 1, more: autoMore, backfillSteps: 0 })).toBe(false)
    expect(shouldAutoBackfillFiltered({ filterActive: true, visibleCount: 1, more: checkingMore, backfillSteps: 0 })).toBe(false)
    expect(shouldAutoBackfillFiltered({ filterActive: true, visibleCount: 1, more: null, backfillSteps: 0 })).toBe(false)
    expect(shouldAutoBackfillFiltered({ filterActive: true, visibleCount: 6, more: autoMore, backfillSteps: 0 })).toBe(false)
    expect(shouldAutoBackfillFiltered({ filterActive: true, visibleCount: 1, more: autoMore, backfillSteps: 3 })).toBe(false)
    expect(shouldAutoBackfillFiltered({ filterActive: true, visibleCount: 5, more: manualMore, backfillSteps: 2 })).toBe(true)

    // Case 1: stops immediately once >= 6 models match after 1 backfill step
    let state = initialFilterBackfillState("search:qwen|1:30")
    let step = advanceFilterBackfill(state, { scopeKey: "search:qwen|1:30", filterActive: true, visibleCount: 2, totalCount: 10, more: autoMore })
    expect(step.triggerMore).toBe(true)
    expect(step.state.steps).toBe(1)
    // Re-running before the batch enters Checking does not double-trigger
    const duplicate = advanceFilterBackfill(step.state, { scopeKey: "search:qwen|1:30", filterActive: true, visibleCount: 2, totalCount: 10, more: autoMore })
    expect(duplicate.triggerMore).toBe(false)
    expect(duplicate.state.steps).toBe(1)
    // Batch enters Checking, then settles with 6 matches -> stops immediately
    state = advanceFilterBackfill(step.state, { scopeKey: "search:qwen|1:30", filterActive: true, visibleCount: 2, totalCount: 10, more: checkingMore }).state
    const reachedTarget = advanceFilterBackfill(state, { scopeKey: "search:qwen|1:30", filterActive: true, visibleCount: 6, totalCount: 20, more: autoMore })
    expect(reachedTarget.triggerMore).toBe(false)
    expect(reachedTarget.state.steps).toBe(1)

    // Case 2: halts cleanly at MAX_FILTER_BACKFILL_PAGES = 3 when fewer than 6 match across pages
    let cappedState = initialFilterBackfillState("search:huge|1:60")
    let triggers = 0
    for (let page = 1; page <= 5; page += 1) {
      const settled = advanceFilterBackfill(cappedState, {
        scopeKey: "search:huge|1:60",
        filterActive: true,
        visibleCount: 1,
        totalCount: page * 10,
        more: autoMore,
      })
      if (settled.triggerMore) triggers += 1
      cappedState = advanceFilterBackfill(settled.state, {
        scopeKey: "search:huge|1:60",
        filterActive: true,
        visibleCount: 1,
        totalCount: page * 10,
        more: checkingMore,
      }).state
    }
    expect(triggers).toBe(3)
    expect(cappedState.steps).toBe(3)

    // Case 3: changing query or filter resets the backfill counter cleanly
    const afterFilterChange = advanceFilterBackfill(cappedState, {
      scopeKey: "search:huge|1:30",
      filterActive: true,
      visibleCount: 2,
      totalCount: 50,
      more: autoMore,
    })
    expect(afterFilterChange.triggerMore).toBe(true)
    expect(afterFilterChange.state.steps).toBe(1)
  })

  it("renders TooLarge browse models below fitting models under a quiet 'Needs more memory' divider and hides the divider when filtered", () => {
    const rowOf = (key: string, name: string, overrides: Partial<QuantView>): ExploreRow => ({
      _tag: "Offered",
      prefetched: false,
      model: { ...makePick(key, name, undefined, overrides).model, key, catalog: false },
    })
    const fitsRow = rowOf("unsloth/qwen4-4b", "Qwen4 4B", { fits: true, speed: 92, sizeBytes: 4.3e9 })
    const tooLargeRow = rowOf("unsloth/qwen4-72b", "Qwen4 72B", { fits: false, speed: null, sizeBytes: 44e9 })

    const defaultHtml = render("", {
      _tag: "Idle",
      popular: { _tag: "Ready", rows: [fitsRow], tooLargeRows: [tooLargeRow], checking: false, more: null },
    })
    expect(defaultHtml).toContain("Qwen4 4B")
    expect(defaultHtml).toContain("Needs more memory")
    expect(defaultHtml).toContain("Qwen4 72B")
    expect(defaultHtml.indexOf("Qwen4 4B")).toBeLessThan(defaultHtml.indexOf("Needs more memory"))
    expect(defaultHtml.indexOf("Needs more memory")).toBeLessThan(defaultHtml.indexOf("Qwen4 72B"))

    // Active performance filter hides the 'Needs more memory' section cleanly.
    const filteredHtml = render(
      "",
      {
        _tag: "Idle",
        popular: { _tag: "Ready", rows: [fitsRow], tooLargeRows: [tooLargeRow], checking: false, more: null },
      },
      [],
      undefined,
      new Set(),
      { defaultFilter: { fitsOnly: true, minSpeed: null } },
    )
    expect(filteredHtml).toContain("Qwen4 4B")
    expect(filteredHtml).not.toContain("Needs more memory")
    expect(filteredHtml).not.toContain("Qwen4 72B")
  })

  it("keeps Popular sort/filter controls mounted (disabled when loading/empty, enabled with rows) and renders loading/checking inline in the header without pushing the skeleton down", () => {
    const rowOf = (key: string, name: string): ExploreRow => ({
      _tag: "Offered",
      prefetched: false,
      model: { ...makePick(key, name).model, key, catalog: false },
    })

    // Loading state: sort & filter stay rendered (disabled) so tabs never shift horizontally,
    // and inline status sits inside the header row (no separate block above the skeleton).
    const loadingHtml = render("", { _tag: "Idle", popular: { _tag: "Loading" } })
    expect(loadingHtml).toMatch(/<button[^>]*disabled=""[^>]*data-testid="explore-sort"/)
    expect(loadingHtml).toMatch(/<button[^>]*disabled=""[^>]*data-testid="explore-filter"/)
    expect(loadingHtml).toContain("Popular on Hugging Face")
    expect(loadingHtml).toContain("Loading…")
    expect(loadingHtml).not.toContain("Loading Hugging Face models…")
    expect(loadingHtml.indexOf("Loading…")).toBeLessThan(loadingHtml.indexOf('role="tablist"'))

    // Initial checking state (0 rows yet, checking: true): controls disabled, inline "Checking…" in header.
    const checkingHtml = render("", {
      _tag: "Idle",
      popular: { _tag: "Ready", rows: [], checking: true, more: { _tag: "Checking" } },
    })
    expect(checkingHtml).toMatch(/<button[^>]*disabled=""[^>]*data-testid="explore-sort"/)
    expect(checkingHtml).toMatch(/<button[^>]*disabled=""[^>]*data-testid="explore-filter"/)
    expect(checkingHtml).toContain("Checking…")
    expect(checkingHtml).not.toContain("Checking Hugging Face models…")
    expect(checkingHtml.indexOf("Checking…")).toBeLessThan(checkingHtml.indexOf('role="tablist"'))

    // Empty settled state: controls stay mounted and disabled.
    const emptyHtml = render("", {
      _tag: "Idle",
      popular: { _tag: "Ready", rows: [], checking: false, more: null },
    })
    expect(emptyHtml).toMatch(/<button[^>]*disabled=""[^>]*data-testid="explore-sort"/)
    expect(emptyHtml).toMatch(/<button[^>]*disabled=""[^>]*data-testid="explore-filter"/)

    // Populated state: controls stay mounted and become enabled (no disabled attribute).
    const readyHtml = render("", {
      _tag: "Idle",
      popular: { _tag: "Ready", rows: [rowOf("unsloth/qwen4-4b", "Qwen4 4B")], checking: false, more: null },
    })
    expect(readyHtml).toContain('data-testid="explore-sort"')
    expect(readyHtml).toContain('data-testid="explore-filter"')
    expect(readyHtml).not.toMatch(/<button[^>]*disabled=""[^>]*data-testid="explore-sort"/)
    expect(readyHtml).not.toMatch(/<button[^>]*disabled=""[^>]*data-testid="explore-filter"/)
  })
})

describe("Explore cold-cache Picks priority gating", () => {
  const makeExploreHarness = () => {
    const searchCalls: Array<{ readonly query: string }> = []
    const checkCalls: Array<{ readonly repository: string; readonly background?: boolean }> = []
    const inspectCalls: Array<{ readonly reference: string }> = []

    const sampleResult = {
      repository: "unsloth/gemma-4-12B-GGUF",
      commit: "deadbeef",
      displayName: "Gemma 4 12B",
      architecture: Option.none(),
      developer: Option.none(),
      base: Option.none(),
      downloads: 50_000,
      uploader: "unsloth",
      versionCount: Option.some(12),
      gated: false,
      private: false,
    } as unknown as HuggingFaceSearchResult

    const runnableCheck = {
      _tag: "Model",
      unsupported: Option.none(),
      developer: Option.none(),
      base: Option.none(),
      recommended: Option.some({
        modelId: "hf:unsloth/gemma-4-12B-GGUF/gemma-4-12B-Q4_K_M.gguf",
        label: "Q4_K_M",
        sizeBytes: 8e9,
        downloadBytes: 8e9,
        assessment: {
          _tag: "Fits",
          profile: { contextLength: 32_768 },
          served: { contextLength: 32_768 },
          placement: { deviceBytes: 8e9, hostBytes: 0, diskBytes: 0, lookupDiskBytes: 0 },
          residency: {
            _tag: "Resident",
            performance: { _tag: "Estimated", samples: [{ contextTokens: 32_768, tokensPerSecond: 72 }] },
          },
        },
      }),
    } as unknown as HuggingFaceRepositoryCheck

    const accountAtom = Atom.make({ result: Result.success({ _tag: "SignedOut" }) })
    const noopMutation = Atom.make(Result.initial())
    const localModelsAtom = Atom.make({
      result: Result.success({
        models: [],
        hidden: [],
        unsupported: [],
        preparation: {
          discovery: { complete: true },
          measurement: { _tag: "Measured" },
          assessment: { complete: false },
        },
      }),
    })

    const client = {
      runtime: {
        fn: () => noopMutation,
        atom: () => Atom.make(Result.initial()),
      },
      HuggingFace: {
        GetHuggingFaceAccount: () => accountAtom,
        StartHuggingFaceSignIn: noopMutation,
        StartHuggingFaceDeviceSignIn: noopMutation,
      },
      Models: {
        GetLocalModels: () => localModelsAtom,
        AddHuggingFaceModel: noopMutation,
        InstallLocalModel: noopMutation,
        CancelLocalModelDownload: noopMutation,
        RemoveLocalModel: noopMutation,
        LoadLocalModel: noopMutation,
        StopLocalModel: noopMutation,
        HideLocalModel: noopMutation,
        UnhideLocalModel: noopMutation,
        SetLocalModelDrafter: noopMutation,
        SetLocalModelContext: noopMutation,
        SearchHuggingFaceModels: (input: { readonly query: string }) => {
          searchCalls.push({ query: input.query })
          return Atom.make({
            result: Result.success({
              results: [sampleResult],
              nextCursor: Option.none(),
            } as unknown as HuggingFaceSearchResponse),
          })
        },
        CheckHuggingFaceRepository: (input: { readonly repository: string; readonly background?: boolean }) => {
          checkCalls.push({ repository: input.repository, background: input.background })
          return Atom.make({ result: Result.success(runnableCheck) })
        },
        InspectModelCandidate: (input: { readonly reference: string }) => {
          inspectCalls.push({ reference: input.reference })
          return Atom.make({ result: Result.initial() })
        },
      },
    } as unknown as AgentClient

    const session = {
      clientWindow: Option.none(),
    } as unknown as Parameters<typeof SessionProvider>[0]["session"]

    const renderExplore = (query: string, recommendations: RecommendationsView) =>
      renderToStaticMarkup(
        <RegistryProvider>
          <AgentClientProvider tag={client}>
            <SessionProvider session={session}>
              <Explore
                query={query}
                first={null}
                setQuery={() => {}}
                memory="Device"
                recommendations={recommendations}
                owned={new Set()}
              />
            </SessionProvider>
          </AgentClientProvider>
        </RegistryProvider>,
      )

    return { renderExplore, searchCalls, checkCalls, inspectCalls }
  }

  const unsettledRecommendations: RecommendationsView = {
    ready: true,
    benchmark: {
      title: "Ranking models for your machine",
      subtitle: "3 of 24 models assessed",
      percent: 13,
      fraction: 3 / 24,
      failed: false,
    },
    offered: [],
    roomShortfall: null,
    families: [],
  }

  const settledRecommendations: RecommendationsView = {
    ready: true,
    benchmark: null,
    offered: [],
    roomShortfall: null,
    families: [],
  }

  it("does not issue ambient Popular search, quick check, or full-quant inspect RPCs while Magnitude Picks are still settling", () => {
    const { renderExplore, searchCalls, checkCalls, inspectCalls } = makeExploreHarness()
    const html = renderExplore("", unsettledRecommendations)

    expect(searchCalls).toEqual([])
    expect(checkCalls).toEqual([])
    expect(inspectCalls).toEqual([])
    expect(html).toContain("Ranking models for your machine")
    expect(html).toContain("3 of 24 models assessed")
    expect(html).toContain("13%")
    expect(html).toContain("Popular on Hugging Face")
    expect(html).toContain("Waiting for picks…")
    expect(html).toMatch(/<button[^>]*disabled=""[^>]*data-testid="explore-sort"/)
  })

  it("renders benchmark progress overlay over Picks and hides 0% while warming up", () => {
    const { renderExplore } = makeExploreHarness()
    const warming = renderExplore("", {
      ready: true,
      benchmark: {
        title: "Benchmarking your hardware",
        subtitle: "Testing baseline compute",
        percent: 0,
        fraction: 0,
        failed: false,
      },
      offered: [],
      roomShortfall: null,
      families: [],
    })
    expect(warming).toContain("Benchmarking your hardware")
    expect(warming).toContain("Testing baseline compute")
    expect(warming).not.toContain(">0%<")
    expect(warming).toContain("Waiting for hardware benchmark…")

    const measuring = renderExplore("", {
      ready: true,
      benchmark: {
        title: "Benchmarking your hardware",
        subtitle: "Testing token generation speed",
        percent: 42,
        fraction: 0.42,
        failed: false,
      },
      offered: [],
      roomShortfall: null,
      families: [],
    })
    expect(measuring).toContain("42%")
    expect(measuring).toContain("Testing token generation speed")
  })

  it("still runs explicit foreground Search immediately while Magnitude Picks are settling", () => {
    const { renderExplore, searchCalls, checkCalls } = makeExploreHarness()
    const html = renderExplore("gemma", unsettledRecommendations)

    expect(searchCalls).toEqual([{ query: "gemma" }])
    expect(checkCalls).toEqual([{ repository: "unsloth/gemma-4-12B-GGUF", background: undefined }])
    expect(html).toContain("Gemma 4 12B")
  })

  it("activates Popular cleanly once picksComplete settles", () => {
    const { renderExplore, searchCalls, checkCalls, inspectCalls } = makeExploreHarness()
    const html = renderExplore("", settledRecommendations)

    expect(searchCalls).toEqual([{ query: "" }])
    expect(checkCalls).toEqual([{ repository: "unsloth/gemma-4-12B-GGUF", background: undefined }])
    expect([...new Set(inspectCalls.map(call => call.reference))]).toEqual(["unsloth/gemma-4-12B-GGUF@deadbeef"])
    expect(html).toContain("Popular on Hugging Face")
    expect(html).toContain("Gemma 4 12B")
  })

  it("shows roomShortfall disk note below Idle Magnitude Picks once settled", () => {
    const { renderExplore } = makeExploreHarness()
    const html = renderExplore("", {
      ...settledRecommendations,
      roomShortfall: {
        base: "qwen4-35b-a3b" as never,
        name: "Qwen4 35B-A3B",
        rung: "qwen4-35b-a3b:gguf:eq1" as never,
        missingBytes: 3_600_000_000,
      },
    })

    expect(html).toContain("Qwen4 35B-A3B would be the top pick here")
    expect(html).toContain("more free disk space")
  })
})

it("localizes the supported model summary without changing the exact model family", () => {
  const families = [{ lab: undefined, models: "Qwen 3.5–4", comingSoon: false }, { lab: undefined, models: "Future", comingSoon: true }]
  const translated = runnableSummary(families, (key, params) => translateUi("ko", key, params))
  expect(translated).toContain("Qwen 3.5–4")
  expect(translated).toContain("미세 조정 모델")
  expect(translated).not.toContain("Future")
})

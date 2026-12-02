import { afterEach, expect, it, vi } from "vitest"
import { Effect, Layer, Option, Stream } from "effect"
import { BunFileSystem, BunPath } from "@effect/platform-bun"
import { GlobalStorage, makeGlobalStorage } from "@magnitudedev/storage"
import { ServingModelId, type ServingUsageRequest } from "@magnitudedev/acn-protocol"
import { LocalModels } from "./local-models"
import { ServingUsage, ServingUsageLive, ServingUsageRecord } from "./serving-usage"
import { mkdtempSync, rmSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
const roots: string[] = []
afterEach(() => { vi.useRealTimers(); roots.splice(0).forEach(root => rmSync(root, { recursive: true, force: true })) })
const root = () => { const value = mkdtempSync(join(tmpdir(), "magnitude-usage-test-")); roots.push(value); return value }
const layer = (root: string) => ServingUsageLive.pipe(Layer.provide(Layer.mergeAll(BunFileSystem.layer, BunPath.layer, Layer.succeed(GlobalStorage, makeGlobalStorage({ root })))))
const query: ServingUsageRequest = { period: "AllTime", timeZone: "America/Los_Angeles", model: Option.none() }
const record = (id: string, overrides: Partial<ServingUsageRecord> = {}): ServingUsageRecord => ({ id: ServingUsageRecord.fields.id.make(id), model: ServingModelId.make("model-a"), completedAt: Date.now(), input: 100, cached: 40, output: 20, generationMs: 1000, firstTokenMs: 200, complete: true, ...overrides })
it("persists once across restarts and filters models without adding cached input twice", async () => {
  const directory = root()
  await Effect.runPromise(Effect.gen(function* () {
    const store = yield* ServingUsage
    yield* store.record(record("one"))
    yield* store.record(record("one"))
    yield* store.record(record("two", { model: ServingModelId.make("model-b"), output: 80, generationMs: 2000, firstTokenMs: 400 }))
  }).pipe(Effect.provide(layer(directory))))
  const values = await Effect.runPromise(Effect.gen(function* () {
    const store = yield* ServingUsage
    return [yield* store.read(query), yield* store.read({ ...query, model: Option.some(ServingModelId.make("model-b")) })]
  }).pipe(Effect.provide(layer(directory))))
  expect(values[0]).toMatchObject({ _tag: "Available", requests: 2, inputTokens: 200, cachedInputTokens: 80, outputTokens: 100, totalTokens: 300, tokensPerSecond: 98 / 3, timeToFirstTokenMs: 300 })
  expect(values[1]).toMatchObject({ requests: 1, totalTokens: 180, tokensPerSecond: 39.5, models: [{ id: "model-a", requests: 1 }, { id: "model-b", requests: 1 }] })
})
it("uses the caller's local day across a DST boundary", async () => {
  vi.spyOn(Date, "now").mockReturnValue(Date.parse("2026-03-08T18:00:00Z"))
  const value = await Effect.runPromise(Effect.gen(function* () {
    const store = yield* ServingUsage
    yield* store.record(record("yesterday", { completedAt: Date.parse("2026-03-08T07:59:59Z") }))
    yield* store.record(record("today", { completedAt: Date.parse("2026-03-08T08:00:00Z") }))
    return yield* store.read({ ...query, period: "Today" })
  }).pipe(Effect.provide(layer(root()))))
  vi.restoreAllMocks()
  expect(value).toMatchObject({ requests: 1, totalTokens: 120 })
})
it("excludes absent timing samples and reports partial evidence", async () => {
  const value = await Effect.runPromise(Effect.gen(function* () {
    const store = yield* ServingUsage
    yield* store.record(record("known"))
    yield* store.record(record("partial", { input: 5, cached: null, output: null, generationMs: null, firstTokenMs: null, complete: false }))
    return yield* store.read(query)
  }).pipe(Effect.provide(layer(root()))))
  expect(value).toMatchObject({ requests: 2, incompleteRequests: 1, totalTokens: 125, cachedInputRequests: 1, speedSamples: 1, latencySamples: 1, tokensPerSecond: 19, timeToFirstTokenMs: 200 })
})
it("counts decode speed over the tokens after each response's first, as the engine does", async () => {
  const value = await Effect.runPromise(Effect.gen(function* () {
    const store = yield* ServingUsage
    yield* store.record(record("short", { output: 11, generationMs: 500 }))
    yield* store.record(record("long", { output: 21, generationMs: 1000 }))
    // One token decoded nothing, so the engine reports no generation time for it.
    yield* store.record(record("single", { output: 1, generationMs: null }))
    return yield* store.read(query)
  }).pipe(Effect.provide(layer(root()))))
  expect(value).toMatchObject({ requests: 3, speedSamples: 2, tokensPerSecond: 20 })
})
it("reports damaged storage as unavailable rather than empty history and does not fail serving writes", async () => {
  const directory = root(); writeFileSync(join(directory, "serving-usage.sqlite"), "corrupt")
  const value = await Effect.runPromise(Effect.gen(function* () {
    const store = yield* ServingUsage
    yield* store.record(record("failed"))
    return yield* store.read(query)
  }).pipe(Effect.provide(layer(directory))))
  expect(value._tag).toBe("Unavailable")
})
it("starts with real empty totals and unavailable timing averages", async () => {
  const value = await Effect.runPromise(Effect.flatMap(ServingUsage, store => store.read(query)).pipe(Effect.provide(layer(root()))))
  expect(value).toMatchObject({ requests: 0, totalTokens: 0, tokensPerSecond: null, timeToFirstTokenMs: null, models: [] })
})

it("buckets a full calendar independently of Today and counts cached input once", async () => {
  vi.spyOn(Date, "now").mockReturnValue(Date.parse("2026-03-09T18:00:00Z"))
  const values = await Effect.runPromise(Effect.gen(function* () {
    const store = yield* ServingUsage
    for (const [id, timestamp] of [["before", "2026-03-08T07:59:59Z"], ["start", "2026-03-08T08:00:00Z"], ["end", "2026-03-09T06:59:59Z"], ["next", "2026-03-09T07:00:00Z"]]) {
      yield* store.record(record(id!, { completedAt: Date.parse(timestamp!) }))
    }
    yield* store.record(record("other", { model: ServingModelId.make("model-b"), output: 80 }))
    yield* store.record(record("old", { completedAt: Date.parse("2020-01-01T00:00:00Z") }))
    return [yield* store.read({ ...query, period: "Today" }), yield* store.read({ ...query, model: Option.some(ServingModelId.make("model-a")) })]
  }).pipe(Effect.provide(layer(root()))))
  vi.restoreAllMocks()
  const [all, selected] = values
  if (all?._tag !== "Available" || selected?._tag !== "Available") throw new Error("Missing activity")
  expect(all.totalTokens).toBe(300)
  expect(all.dailyActivity.slice(-3)).toEqual([
    { date: "2026-03-07", totalTokens: 120 }, { date: "2026-03-08", totalTokens: 240 }, { date: "2026-03-09", totalTokens: 300 },
  ])
  expect(selected.dailyActivity.at(-1)?.totalTokens).toBe(120)
  expect(all.dailyActivity.length).toBe(366)
  expect(new Date(`${all.dailyActivity[0]!.date}T00:00:00Z`).getUTCDay()).toBe(0)
  expect(all.dailyActivity.reduce((sum, day) => sum + day.totalTokens, 0)).toBe(660)
})

it("handles fractional-offset midnight and the repeated hour at fall DST", async () => {
  vi.spyOn(Date, "now").mockReturnValue(Date.parse("2026-11-02T18:00:00Z"))
  const values = await Effect.runPromise(Effect.gen(function* () {
    const store = yield* ServingUsage
    for (const [id, timestamp] of [["first-hour", "2026-11-01T08:30:00Z"], ["second-hour", "2026-11-01T09:30:00Z"], ["before-midnight", "2026-11-01T18:14:59Z"], ["midnight", "2026-11-01T18:15:00Z"]]) {
      yield* store.record(record(id!, { completedAt: Date.parse(timestamp!) }))
    }
    return [yield* store.read(query), yield* store.read({ ...query, timeZone: "Asia/Kathmandu" })]
  }).pipe(Effect.provide(layer(root()))))
  vi.restoreAllMocks()
  expect(values[0]).toMatchObject({ dailyActivity: expect.arrayContaining([{ date: "2026-11-01", totalTokens: 480 }]) })
  expect(values[1]).toMatchObject({ dailyActivity: expect.arrayContaining([{ date: "2026-11-01", totalTokens: 360 }, { date: "2026-11-02", totalTokens: 120 }]) })
})

it("migrates historical legacy aliases and canonicalizes new records so usage models never duplicate", async () => {
  const directory = root()
  const canonicalLfm = ServingModelId.make("hf:LiquidAI/LFM3-1.7B-GGUF/LFM3-1.7B-QAD-Q4_0.gguf")
  const legacyLfm = ServingModelId.make("lfm3-1.7b:gguf:q4-qat")
  const canonicalRetired = ServingModelId.make("hf:unsloth/Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf")
  const legacyRetired = ServingModelId.make("qwen3.5-0.8b:gguf:q8")

  // Simulate pre-upgrade historical rows recorded under legacy IDs (before LocalModels knows aliases).
  await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
    const store = yield* ServingUsage
    yield* store.record(record("hist-lfm", { model: legacyLfm }))
    yield* store.record(record("hist-retired", { model: legacyRetired }))
  }).pipe(Effect.provide(layer(directory)))))

  const localState = {
    models: [
      { _tag: "Catalog", modelId: canonicalLfm, catalogData: { aliases: [legacyLfm] } },
      { _tag: "Custom", modelId: canonicalRetired, aliases: [legacyRetired] },
    ],
  }
  const localLayer = Layer.succeed(LocalModels, {
    state: Effect.succeed(localState),
    changes: Stream.empty,
    states: Stream.make(localState),
    refresh: Effect.void,
  } as never)
  const upgradedLayer = ServingUsageLive.pipe(
    Layer.provide(Layer.mergeAll(
      BunFileSystem.layer,
      BunPath.layer,
      Layer.succeed(GlobalStorage, makeGlobalStorage({ root: directory })),
      localLayer,
    )),
  )

  const [all, byCanonical, byLegacy] = await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
    yield* Effect.sleep("40 millis")
    const store = yield* ServingUsage
    yield* store.record(record("post-canonical", { model: canonicalLfm }))
    yield* store.record(record("post-legacy-api", { model: legacyLfm }))
    return [
      yield* store.read(query),
      yield* store.read({ ...query, model: Option.some(canonicalLfm) }),
      yield* store.read({ ...query, model: Option.some(legacyLfm) }),
    ]
  }).pipe(Effect.provide(upgradedLayer))))

  expect(all).toMatchObject({
    _tag: "Available",
    requests: 4,
    models: [
      { id: canonicalLfm, requests: 3 },
      { id: canonicalRetired, requests: 1 },
    ],
  })
  expect(byCanonical).toMatchObject({ _tag: "Available", requests: 3 })
  expect(byLegacy).toMatchObject({ _tag: "Available", requests: 3 })
})

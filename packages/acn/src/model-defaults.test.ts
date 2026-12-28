import { BunContext } from "@effect/platform-bun"
import { Chunk, Effect, Layer, Option, Stream } from "effect"
import { mkdtempSync, readFileSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { describe, expect, it } from "vitest"
import { ServingModelId, type ModelDefaults } from "@magnitudedev/acn-protocol"
import { LOOPBACK_ONLY } from "@magnitudedev/storage"
import { AcnChanges, AcnChangesLive } from "./changes"
import { LocalModels } from "./local-models"
import { AcnHost } from "./server-settings"
import { ModelDefaultsStore, ModelDefaultsStoreLive } from "./model-defaults"

const layerFor = (dataDir: string) => ModelDefaultsStoreLive.pipe(
  Layer.provideMerge(AcnChangesLive),
  Layer.provide(Layer.succeed(AcnHost, { dataDir, port: 10100, activeNetwork: LOOPBACK_ONLY, container: Option.none() })),
  Layer.provide(BunContext.layer),
)
const run = <A, E>(dataDir: string, effect: Effect.Effect<A, E, ModelDefaultsStore | AcnChanges>) =>
  Effect.runPromise(Effect.scoped(effect.pipe(Effect.provide(layerFor(dataDir)))))
const fresh = () => mkdtempSync(join(tmpdir(), "magnitude-chat-model-defaults-"))

const qwen = ServingModelId.make("qwen3.5-4b:gguf:q4")
const lfm = ServingModelId.make("lfm3-1.7b:gguf:q8")
const thinkingOff: ModelDefaults = {
  reasoningEffort: Option.some("none"),
  settings: {
    temperature: Option.some(0.7),
    maxOutputTokens: Option.none(),
    topP: Option.some(0.8),
    topK: Option.some(20),
    minP: Option.some(0),
    repetitionPenalty: Option.some(1),
    presencePenalty: Option.some(1.5),
    frequencyPenalty: Option.none(),
    seed: Option.none(),
    stop: ["</answer>"],
  },
}

describe("chat model defaults", () => {
  it("has none until one is saved", async () => {
    expect(await run(fresh(), Effect.flatMap(ModelDefaultsStore, (store) => store.list))).toEqual({})
  })

  it("keeps each model's defaults, including thinking off, for the next start", async () => {
    const dataDir = fresh()
    await run(dataDir, Effect.flatMap(ModelDefaultsStore, (store) => store.save(qwen, thinkingOff)))
    const saved = await run(dataDir, Effect.flatMap(ModelDefaultsStore, (store) => store.list))
    expect(saved).toEqual({ [qwen]: thinkingOff })
  })

  it("saving one model leaves the others", async () => {
    const saved = await run(fresh(), Effect.gen(function* () {
      const store = yield* ModelDefaultsStore
      yield* store.save(qwen, thinkingOff)
      yield* store.save(lfm, { ...thinkingOff, reasoningEffort: Option.some("high") })
      return yield* store.list
    }))
    expect(Object.keys(saved).sort()).toEqual([lfm, qwen].sort())
  })

  it("clearing removes only that model", async () => {
    const saved = await run(fresh(), Effect.gen(function* () {
      const store = yield* ModelDefaultsStore
      yield* store.save(qwen, thinkingOff)
      yield* store.save(lfm, thinkingOff)
      yield* store.clear(qwen)
      return yield* store.list
    }))
    expect(Object.keys(saved)).toEqual([lfm])
  })

  it("keeps the rest of config.json as it was", async () => {
    const dataDir = fresh()
    writeFileSync(join(dataDir, "config.json"), JSON.stringify({ appearance: "dark" }))
    await run(dataDir, Effect.flatMap(ModelDefaultsStore, (store) => store.save(qwen, thinkingOff)))
    expect(JSON.parse(readFileSync(join(dataDir, "config.json"), "utf8")).appearance).toBe("dark")
  })

  it("skips an entry it can't read and keeps the others", async () => {
    const dataDir = fresh()
    writeFileSync(join(dataDir, "config.json"), JSON.stringify({ chatModelDefaults: { [lfm]: { settings: { temperature: "hot" } } } }))
    const saved = await run(dataDir, Effect.gen(function* () {
      const store = yield* ModelDefaultsStore
      yield* store.save(qwen, thinkingOff)
      return yield* store.list
    }))
    expect(saved).toEqual({ [qwen]: thinkingOff })
    expect(JSON.parse(readFileSync(join(dataDir, "config.json"), "utf8")).chatModelDefaults[lfm]).toBeDefined()
  })

  it("tells other clients the defaults changed", async () => {
    const pokes = await run(fresh(), Effect.gen(function* () {
      const changes = yield* AcnChanges
      const store = yield* ModelDefaultsStore
      const received = yield* changes.stream.pipe(Stream.take(1), Stream.runCollect, Effect.fork)
      yield* Effect.sleep("10 millis")
      yield* store.save(qwen, thinkingOff)
      return Chunk.toReadonlyArray(yield* received.await.pipe(Effect.flatten))
    }))
    expect(pokes).toEqual([{ operation: "ListModelDefaults" }])
  })

  it("migrates legacy catalog and retired custom aliases in chatModelDefaults to canonical hf IDs without clobbering existing entries", async () => {
    const { canonicalizeModelDefaults } = await import("./model-defaults")
    const canonicalCurrent = "hf:unsloth/Qwen3.5-4B-MTP-GGUF/Qwen3.5-4B-UD-Q4_K_XL.gguf"
    const canonicalRetired = "hf:unsloth/Qwen3.5-9B-GGUF/Qwen3.5-9B-UD-Q4_K_XL.gguf"
    const canonicalKept = "hf:LiquidAI/LFM3-1.7B-GGUF/LFM3-1.7B-Q8_0.gguf"
    const models = [
      { modelId: canonicalCurrent, legacyAliases: ["qwen3.5-4b:gguf:q4"] },
      { modelId: canonicalKept, legacyAliases: ["lfm3-1.7b:gguf:q8"] },
      { modelId: canonicalRetired, legacyAliases: ["qwen3.5-9b:gguf:q4"] },
    ] as never
    const result = canonicalizeModelDefaults({
      "qwen3.5-4b:gguf:q4": { reasoningEffort: "none" },
      "qwen3.5-9b:gguf:q4": { reasoningEffort: "high" },
      "lfm3-1.7b:gguf:q8": { reasoningEffort: "none" },
      [canonicalKept]: { reasoningEffort: "high" },
    }, models)
    expect(result.changed).toBe(true)
    expect(result.entries).toEqual({
      [canonicalCurrent]: { reasoningEffort: "none" },
      [canonicalRetired]: { reasoningEffort: "high" },
      [canonicalKept]: { reasoningEffort: "high" },
    })
  })

  it("rewrites legacy aliases in config.json on disk when LocalModels emits states", async () => {
    const dataDir = fresh()
    const canonicalCurrent = "hf:unsloth/Qwen3.5-4B-MTP-GGUF/Qwen3.5-4B-UD-Q4_K_XL.gguf"
    const canonicalRetired = "hf:unsloth/Qwen3.5-9B-GGUF/Qwen3.5-9B-UD-Q4_K_XL.gguf"
    await run(dataDir, Effect.gen(function* () {
      const store = yield* ModelDefaultsStore
      yield* store.save(qwen, thinkingOff)
      yield* store.save(ServingModelId.make("qwen3.5-9b:gguf:q4"), { ...thinkingOff, reasoningEffort: Option.some("high") })
    }))
    const localState = {
      models: [
        { modelId: canonicalCurrent, legacyAliases: ["qwen3.5-4b:gguf:q4"] },
        { modelId: canonicalRetired, legacyAliases: ["qwen3.5-9b:gguf:q4"] },
      ],
    }
    const localLayer = Layer.succeed(LocalModels, {
      state: Effect.succeed(localState),
      changes: Stream.empty,
      states: Stream.make(localState),
      refresh: Effect.void,
    } as never)
    const migrated = await Effect.runPromise(Effect.scoped(
      Effect.gen(function* () {
        yield* Effect.sleep("40 millis")
        const store = yield* ModelDefaultsStore
        return yield* store.list
      }).pipe(Effect.provide(ModelDefaultsStoreLive.pipe(
        Layer.provideMerge(AcnChangesLive),
        Layer.provide(localLayer),
        Layer.provide(Layer.succeed(AcnHost, { dataDir, port: 10100, activeNetwork: LOOPBACK_ONLY, container: Option.none() })),
        Layer.provide(BunContext.layer),
      )))
    ))
    expect(Object.keys(migrated).sort()).toEqual([canonicalCurrent, canonicalRetired].sort())
    const onDisk = JSON.parse(readFileSync(join(dataDir, "config.json"), "utf8"))
    expect(Object.keys(onDisk.chatModelDefaults).sort()).toEqual([canonicalCurrent, canonicalRetired].sort())
    expect(Object.keys(onDisk.models.sampling).sort()).toEqual([canonicalCurrent, canonicalRetired].sort())
  })

  it("stores shared sampling in models.sampling and keeps only chat-only fields in chatModelDefaults", async () => {
    const dataDir = fresh()
    const canonical = ServingModelId.make("hf:unsloth/Qwen3.5-4B-GGUF/Qwen3.5-4B-Q4_K_M.gguf")
    await run(dataDir, Effect.flatMap(ModelDefaultsStore, (store) => store.save(canonical, thinkingOff)))
    const onDisk = JSON.parse(readFileSync(join(dataDir, "config.json"), "utf8"))
    expect(onDisk.models.sampling[canonical]).toEqual({
      temperature: 0.7,
      topP: 0.8,
      topK: 20,
      minP: 0,
      repetitionPenalty: 1,
      presencePenalty: 1.5,
    })
    expect(onDisk.chatModelDefaults[canonical]).toEqual({
      reasoningEffort: "none",
      settings: { stop: ["</answer>"] },
    })
  })

  it("migrates legacy sampling fields from chatModelDefaults into models.sampling on startup without clobbering existing sampling", async () => {
    const dataDir = fresh()
    const modelA = "hf:owner/repo-a/model-Q4_K_M.gguf"
    const modelB = "hf:owner/repo-b/model-Q4_K_M.gguf"
    writeFileSync(join(dataDir, "config.json"), JSON.stringify({
      models: {
        sampling: {
          [modelB]: { temperature: 0.2 },
        },
      },
      chatModelDefaults: {
        [modelA]: {
          settings: { temperature: 0.65, repetitionPenalty: 1.15, stop: [] },
        },
        [modelB]: {
          reasoningEffort: "high",
          settings: { temperature: 0.9, topK: 32, maxOutputTokens: 2048, stop: ["END"] },
        },
      },
    }))

    const listed = await run(dataDir, Effect.flatMap(ModelDefaultsStore, (store) => store.list))
    expect(listed[ServingModelId.make(modelA)]?.settings.temperature).toEqual(Option.some(0.65))
    expect(listed[ServingModelId.make(modelA)]?.settings.repetitionPenalty).toEqual(Option.some(1.15))
    // Existing models.sampling temperature (0.2) is NOT clobbered by chatModelDefaults (0.9), while missing topK IS migrated.
    expect(listed[ServingModelId.make(modelB)]?.settings.temperature).toEqual(Option.some(0.2))
    expect(listed[ServingModelId.make(modelB)]?.settings.topK).toEqual(Option.some(32))
    expect(listed[ServingModelId.make(modelB)]?.settings.maxOutputTokens).toEqual(Option.some(2048))
    expect(listed[ServingModelId.make(modelB)]?.reasoningEffort).toEqual(Option.some("high"))

    const onDisk = JSON.parse(readFileSync(join(dataDir, "config.json"), "utf8"))
    expect(onDisk.models.sampling[modelA]).toEqual({ temperature: 0.65, repetitionPenalty: 1.15 })
    expect(onDisk.models.sampling[modelB]).toEqual({ temperature: 0.2, topK: 32 })
    // modelA had only sampling fields, so its empty chatModelDefaults entry is removed cleanly.
    expect(onDisk.chatModelDefaults[modelA]).toBeUndefined()
    // modelB keeps only its chat-only fields in chatModelDefaults.
    expect(onDisk.chatModelDefaults[modelB]).toEqual({
      reasoningEffort: "high",
      settings: { maxOutputTokens: 2048, stop: ["END"] },
    })
  })
})

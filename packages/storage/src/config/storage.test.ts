import { BunFileSystem, BunPath } from "@effect/platform-bun"
import { Effect, Either, Layer, Option, Schema } from "effect"
import { MAX_CHAT_PROMPT_LENGTH, MagnitudeConfigSchema, normalizeChatPrompt } from "../types/config"
import { afterEach, beforeEach, describe, expect, it } from "vitest"
import { mkdtemp, readdir, readlink, rm, symlink } from "node:fs/promises"
import { dirname, join } from "node:path"
import { tmpdir } from "node:os"
import { makeGlobalStoragePaths } from "../paths"
import { GlobalStorage } from "../services"
import { makeConfigStorage } from "./storage"

describe("authored configuration boundary", () => {
  let root: string

  const dependencies = () => Layer.mergeAll(
    BunFileSystem.layer,
    BunPath.layer,
    Layer.succeed(GlobalStorage, GlobalStorage.of({
      root,
      paths: makeGlobalStoragePaths(root),
    })),
  )

  beforeEach(async () => {
    root = await mkdtemp(join(tmpdir(), "magnitude-config-"))
  })

  afterEach(async () => {
    await rm(root, { recursive: true, force: true })
  })

  it("decodes current authored configuration independently of unknown fields", async () => {
    const paths = makeGlobalStoragePaths(root)
    await Bun.write(paths.configFile, JSON.stringify({
      unknownDomain: { value: 42 },
      contextLimits: { softCapRatio: 0.8, softCapMaxTokens: null },
      appearance: "dark",
    }))

    const loaded = await Effect.runPromise(Effect.gen(function* () {
      const config = yield* makeConfigStorage()
      return yield* config.load()
    }).pipe(Effect.provide(dependencies())))

    expect(loaded.contextLimits).toEqual({ softCapRatio: 0.8, softCapMaxTokens: null })
    expect(loaded.appearance).toEqual(Option.some("dark"))
  })

  it("saves through a linked config file and keeps the link", async () => {
    const paths = makeGlobalStoragePaths(root)
    const dotfile = join(root, "dotfiles", "magnitude.json")
    await Bun.write(dotfile, JSON.stringify({ appearance: "dark" }))
    await symlink(dotfile, paths.configFile)

    await Effect.runPromise(Effect.gen(function* () {
      const config = yield* makeConfigStorage()
      yield* config.setContextLimitPolicy({ softCapRatio: 0.8, softCapMaxTokens: null })
    }).pipe(Effect.provide(dependencies())))

    expect(await readlink(paths.configFile)).toBe(dotfile)
    expect(await Bun.file(dotfile).json()).toMatchObject({ appearance: "dark", contextLimits: { softCapRatio: 0.8 } })
    expect(await readdir(dirname(dotfile))).toEqual(["magnitude.json"])
  })

  it("preserves unrelated unknown authored fields during a current-field update", async () => {
    const paths = makeGlobalStoragePaths(root)
    await Bun.write(paths.configFile, JSON.stringify({
      futureDomain: { value: 42 },
    }))

    await Effect.runPromise(Effect.gen(function* () {
      const config = yield* makeConfigStorage()
      yield* config.setContextLimitPolicy({ softCapRatio: 0.8, softCapMaxTokens: null })
    }).pipe(Effect.provide(dependencies())))

    const persisted = await Bun.file(paths.configFile).json()
    expect(persisted.futureDomain).toEqual({ value: 42 })
    expect(persisted.contextLimits).toEqual({ softCapRatio: 0.8, softCapMaxTokens: null })
  })

  it("keeps concurrent updates from separately created config storages", async () => {
    const paths = makeGlobalStoragePaths(root)

    await Effect.runPromise(Effect.gen(function* () {
      const settings = yield* makeConfigStorage()
      const models = yield* makeConfigStorage()
      yield* Effect.all([
        settings.update((current) => ({ ...current, onboarding: Option.some("Completed" as const) })),
        models.update((current) => ({ ...current, appearance: Option.some("dark" as const) })),
      ], { concurrency: "unbounded" })
    }).pipe(Effect.provide(dependencies())))

    const persisted = await Bun.file(paths.configFile).json()
    expect(persisted.onboarding).toBe("Completed")
    expect(persisted.appearance).toBe("dark")
  })

  it("decodes a valid semver pinnedVersion and recovers from malformed values", async () => {
    const paths = makeGlobalStoragePaths(root)
    await Bun.write(paths.configFile, JSON.stringify({ pinnedVersion: "0.3.16" }))
    const loaded = await Effect.runPromise(Effect.gen(function* () {
      const config = yield* makeConfigStorage()
      return yield* config.load()
    }).pipe(Effect.provide(dependencies())))
    expect(loaded.pinnedVersion).toEqual(Option.some("0.3.16"))

    expect(Either.isLeft(Schema.decodeUnknownEither(MagnitudeConfigSchema)({ pinnedVersion: "v0.3.16" }))).toBe(true)
    await Bun.write(paths.configFile, JSON.stringify({ pinnedVersion: "v0.3.16" }))
    const recovered = await Effect.runPromise(Effect.gen(function* () {
      const config = yield* makeConfigStorage()
      return yield* config.load()
    }).pipe(Effect.provide(dependencies())))
    expect(recovered.pinnedVersion).toEqual(Option.none())
  })

  it("decodes modelIdleTimeoutMinutes and recovers from values the engine cannot take", async () => {
    const paths = makeGlobalStoragePaths(root)
    const load = () => Effect.runPromise(Effect.gen(function* () {
      const config = yield* makeConfigStorage()
      return yield* config.load()
    }).pipe(Effect.provide(dependencies())))

    await Bun.write(paths.configFile, JSON.stringify({ modelIdleTimeoutMinutes: 15 }))
    expect((await load()).modelIdleTimeoutMinutes).toEqual(Option.some(15))

    await Bun.write(paths.configFile, JSON.stringify({ modelIdleTimeoutMinutes: null }))
    expect((await load()).modelIdleTimeoutMinutes).toEqual(Option.some(null))

    for (const invalid of [0, -1, 1.5, 65_536, "never"]) {
      await Bun.write(paths.configFile, JSON.stringify({ modelIdleTimeoutMinutes: invalid }))
      expect((await load()).modelIdleTimeoutMinutes).toEqual(Option.none())
    }
  })

  it("decodes inference.cpuExperts beside the engine port", async () => {
    const paths = makeGlobalStoragePaths(root)
    await Bun.write(paths.configFile, JSON.stringify({ inference: { enginePort: 10101, cpuExperts: false } }))
    const loaded = await Effect.runPromise(Effect.gen(function* () {
      const config = yield* makeConfigStorage()
      return yield* config.load()
    }).pipe(Effect.provide(dependencies())))
    expect(loaded.inference).toEqual(Option.some({ enginePort: 10101, cpuExperts: false }))
  })

  it("decodes maxToolCallsPerTurn and recovers from invalid values", async () => {
    const paths = makeGlobalStoragePaths(root)
    const load = () => Effect.runPromise(Effect.gen(function* () {
      const config = yield* makeConfigStorage()
      return yield* config.load()
    }).pipe(Effect.provide(dependencies())))

    await Bun.write(paths.configFile, JSON.stringify({ maxToolCallsPerTurn: 250 }))
    expect((await load()).maxToolCallsPerTurn).toEqual(Option.some(250))

    await Bun.write(paths.configFile, JSON.stringify({ maxToolCallsPerTurn: null }))
    expect((await load()).maxToolCallsPerTurn).toEqual(Option.some(null))

    for (const invalid of [0, -5, 1.5, 100_001, "unlimited"]) {
      await Bun.write(paths.configFile, JSON.stringify({ maxToolCallsPerTurn: invalid }))
      expect((await load()).maxToolCallsPerTurn).toEqual(Option.none())
    }
  })

  it("decodes chatInstructions and chatSystemPrompt, normalizes whitespace, and recovers from invalid values", async () => {
    const paths = makeGlobalStoragePaths(root)
    const load = () => Effect.runPromise(Effect.gen(function* () {
      const config = yield* makeConfigStorage()
      return yield* config.load()
    }).pipe(Effect.provide(dependencies())))

    expect(normalizeChatPrompt(undefined)).toEqual(Option.none())
    expect(normalizeChatPrompt(null)).toEqual(Option.none())
    expect(normalizeChatPrompt("")).toEqual(Option.none())
    expect(normalizeChatPrompt("   \n\t  ")).toEqual(Option.none())
    expect(normalizeChatPrompt("  Be concise. \n")).toEqual(Option.some("Be concise."))

    await Bun.write(paths.configFile, JSON.stringify({
      chatInstructions: "Always respond in haiku.",
      chatSystemPrompt: "You are a custom assistant.",
    }))
    const loaded = await load()
    expect(loaded.chatInstructions).toEqual(Option.some("Always respond in haiku."))
    expect(loaded.chatSystemPrompt).toEqual(Option.some("You are a custom assistant."))

    const atLimit = "x".repeat(MAX_CHAT_PROMPT_LENGTH)
    await Bun.write(paths.configFile, JSON.stringify({ chatInstructions: atLimit, chatSystemPrompt: atLimit }))
    const loadedAtLimit = await load()
    expect(loadedAtLimit.chatInstructions).toEqual(Option.some(atLimit))
    expect(loadedAtLimit.chatSystemPrompt).toEqual(Option.some(atLimit))

    for (const invalid of [123, null, {}, ["a"], "x".repeat(MAX_CHAT_PROMPT_LENGTH + 1)]) {
      await Bun.write(paths.configFile, JSON.stringify({ chatInstructions: invalid, chatSystemPrompt: invalid }))
      const recovered = await load()
      expect(recovered.chatInstructions).toEqual(Option.none())
      expect(recovered.chatSystemPrompt).toEqual(Option.none())
    }

    // Clearing omits the key completely from config.json while keeping sibling keys intact.
    await Bun.write(paths.configFile, JSON.stringify({
      chatInstructions: "Keep me briefly",
      chatSystemPrompt: "Custom base",
    }))
    await Effect.runPromise(Effect.gen(function* () {
      const config = yield* makeConfigStorage()
      yield* config.update((current) => ({ ...current, chatInstructions: Option.none() }))
    }).pipe(Effect.provide(dependencies())))
    const persisted = await Bun.file(paths.configFile).json()
    expect("chatInstructions" in persisted).toBe(false)
    expect(persisted.chatSystemPrompt).toBe("Custom base")
  })
})

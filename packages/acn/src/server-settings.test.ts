import { BunContext } from "@effect/platform-bun"
import { Chunk, Effect, Layer, Option, Stream } from "effect"
import { mkdirSync, mkdtempSync, readFileSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { describe, expect, it } from "vitest"
import { IcnClient, type IcnClientService } from "@magnitudedev/icn"
import { LOOPBACK_ONLY, resolveNetworkAccess } from "@magnitudedev/storage"
import { AcnChanges, AcnChangesLive } from "./changes"
import { LocalInferenceHardware, type LocalInferenceHardwareApi } from "./local-inference-hardware"
import {
  AcnHost,
  ServerSettings,
  ServerSettingsLive,
  networkAccessEquals,
  readAgentPromptSettings,
  servedAddresses,
} from "./server-settings"
import type { ContainerInstallation } from "./container"

const layerFor = (dataDir: string, activeNetwork = LOOPBACK_ONLY, container: Option.Option<ContainerInstallation> = Option.none()) => ServerSettingsLive.pipe(
  Layer.provideMerge(AcnChangesLive),
  Layer.provide(Layer.succeed(AcnHost, { dataDir, port: 10100, activeNetwork, container })),
  Layer.provide(BunContext.layer),
)
const run = <A, E>(dataDir: string, effect: Effect.Effect<A, E, ServerSettings | AcnChanges>, activeNetwork = LOOPBACK_ONLY, container: Option.Option<ContainerInstallation> = Option.none()) =>
  Effect.runPromise(Effect.scoped(effect.pipe(Effect.provide(layerFor(dataDir, activeNetwork, container)))))
const fresh = () => mkdtempSync(join(tmpdir(), "magnitude-server-settings-"))

describe("model storage", () => {
  it("reports the default folder until one is configured", async () => {
    const dataDir = fresh()
    const settings = await run(dataDir, Effect.flatMap(ServerSettings, service => service.modelStorage))
    expect(settings).toMatchObject({ path: join(dataDir, "models"), active: join(dataDir, "models"), source: "Default", warning: Option.none() })
  })

  it("rejects a relative folder", async () => {
    const result = await run(fresh(), Effect.flatMap(ServerSettings, service => service.setModelStorage(Option.some("models"))).pipe(Effect.either))
    expect(result._tag).toBe("Left")
  })

  it("rejects a folder the service cannot write to", async () => {
    const dataDir = fresh()
    const locked = join(dataDir, "locked")
    mkdirSync(locked, { mode: 0o500 })
    const result = await run(dataDir, Effect.flatMap(ServerSettings, service => service.setModelStorage(Option.some(join(locked, "models")))).pipe(Effect.either))
    expect(result._tag).toBe("Left")
    if (result._tag === "Left") expect(result.left.message).toContain("can't create or write files")
  })

  it("reports the folder in use when the saved one can't be written", async () => {
    const dataDir = fresh()
    const locked = join(dataDir, "locked")
    mkdirSync(locked, { mode: 0o500 })
    writeFileSync(join(dataDir, "config.json"), JSON.stringify({ modelsDirectory: locked }))
    const settings = await run(dataDir, Effect.flatMap(ServerSettings, service => service.modelStorage))
    expect(settings).toMatchObject({ path: join(dataDir, "models"), active: join(dataDir, "models"), source: "Default" })
    expect(Option.isSome(settings.warning)).toBe(true)
  })

  it("rejects a folder inside the Magnitude installation directory and warns if config.json already points inside it", async () => {
    const dataDir = fresh()
    const installDir = join(dataDir, "MagnitudeApp")
    const nested = join(installDir, "models")
    mkdirSync(installDir, { recursive: true })
    const layer = ServerSettingsLive.pipe(
      Layer.provideMerge(AcnChangesLive),
      Layer.provide(Layer.succeed(AcnHost, { dataDir, port: 10100, activeNetwork: LOOPBACK_ONLY, container: Option.none(), installationDir: Option.some(installDir) })),
      Layer.provide(BunContext.layer),
    )
    const [sameResult, nestedResult] = await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const service = yield* ServerSettings
      return [
        yield* service.setModelStorage(Option.some(installDir)).pipe(Effect.either),
        yield* service.setModelStorage(Option.some(nested)).pipe(Effect.either),
      ] as const
    }).pipe(Effect.provide(layer))))
    expect(sameResult._tag).toBe("Left")
    expect(nestedResult._tag).toBe("Left")
    if (sameResult._tag === "Left") expect(sameResult.left.message).toContain("installation folder")
    if (nestedResult._tag === "Left") expect(nestedResult.left.message).toContain("installation folder")

    mkdirSync(nested, { recursive: true })
    writeFileSync(join(dataDir, "config.json"), JSON.stringify({ modelsDirectory: nested }))
    const existing = await Effect.runPromise(Effect.scoped(Effect.flatMap(ServerSettings, s => s.modelStorage).pipe(Effect.provide(layer))))
    expect(existing.source).toBe("Configured")
    expect(existing.path).toBe(nested)
    expect(Option.getOrThrow(existing.warning)).toContain("blocks application updates")
  })

  it("saves a folder for the next start while the running engine keeps its folder", async () => {
    const dataDir = fresh()
    const next = join(dataDir, "elsewhere")
    const settings = await run(dataDir, Effect.gen(function* () {
      const service = yield* ServerSettings
      yield* service.setModelStorage(Option.some(next))
      return yield* service.modelStorage
    }))
    expect(settings).toMatchObject({ path: next, active: join(dataDir, "models"), source: "Configured" })
  })

  it("tells other clients the setting changed", async () => {
    const pokes = await run(fresh(), Effect.gen(function* () {
      const changes = yield* AcnChanges
      const service = yield* ServerSettings
      const received = yield* changes.stream.pipe(Stream.take(1), Stream.runCollect, Effect.fork)
      yield* Effect.sleep("10 millis")
      yield* service.setModelStorage(Option.none())
      return Chunk.toReadonlyArray(yield* received.await.pipe(Effect.flatten))
    }))
    expect(pokes).toEqual([{ operation: "GetModelStorage" }])
  })

  it("hot-swaps the running ICN model store live and updates active without restart", async () => {
    const dataDir = fresh()
    const next = join(dataDir, "elsewhere")
    const calls: string[] = []
    const stubIcn = {
      system: {
        setModelStore: ({ payload }: { payload: { root: string } }) => {
          calls.push(payload.root)
          return Effect.succeed({ root: payload.root })
        },
      },
    } as unknown as IcnClientService
    const layer = ServerSettingsLive.pipe(
      Layer.provideMerge(AcnChangesLive),
      Layer.provide(Layer.succeed(IcnClient, stubIcn)),
      Layer.provide(Layer.succeed(AcnHost, { dataDir, port: 10100, activeNetwork: LOOPBACK_ONLY, container: Option.none() })),
      Layer.provide(BunContext.layer),
    )
    const settings = await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const service = yield* ServerSettings
      yield* service.setModelStorage(Option.some(next))
      return yield* service.modelStorage
    }).pipe(Effect.provide(layer))))
    expect(calls).toHaveLength(1)
    expect(settings).toMatchObject({ path: next, active: next, source: "Configured" })
  })

  it("keeps config.json untouched when ICN refuses to swap because a model is busy", async () => {
    const dataDir = fresh()
    const next = join(dataDir, "elsewhere")
    const stubIcn = {
      system: {
        setModelStore: () => Effect.fail({
          _tag: "GeneratedClientRemoteError",
          body: { error: { message: "Stop the active model before changing the model storage folder." } },
        }),
      },
    } as unknown as IcnClientService
    const layer = ServerSettingsLive.pipe(
      Layer.provideMerge(AcnChangesLive),
      Layer.provide(Layer.succeed(IcnClient, stubIcn)),
      Layer.provide(Layer.succeed(AcnHost, { dataDir, port: 10100, activeNetwork: LOOPBACK_ONLY, container: Option.none() })),
      Layer.provide(BunContext.layer),
    )
    const [result, settings] = await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const service = yield* ServerSettings
      const res = yield* service.setModelStorage(Option.some(next)).pipe(Effect.either)
      const current = yield* service.modelStorage
      return [res, current] as const
    }).pipe(Effect.provide(layer))))
    expect(result._tag).toBe("Left")
    if (result._tag === "Left") expect(result.left.message).toContain("Stop the active model")
    expect(settings).toMatchObject({ path: join(dataDir, "models"), active: join(dataDir, "models"), source: "Default" })
  })
})

describe("network access", () => {
  it("generates a key when first enabled and reports that a restart is pending", async () => {
    const settings = await run(fresh(), Effect.gen(function* () {
      const service = yield* ServerSettings
      yield* service.setNetworkAccess({ enabled: Option.some(true), bind: Option.none(), requireApiKey: Option.none(), remoteApp: Option.none() })
      return yield* service.networkAccess
    }))
    expect(settings.enabled).toBe(true)
    expect(settings.remoteApp).toBe(false)
    expect(Option.getOrThrow(settings.apiKey)).toMatch(/^mag-/)
    expect(settings.pending).toBe(true)
    expect(settings.reachableAddresses).toEqual([])
  })

  it("reports pending when remoteApp is toggled and compares remoteApp in networkAccessEquals", async () => {
    const dataDir = fresh()
    writeFileSync(join(dataDir, "config.json"), JSON.stringify({ network: { enabled: true, apiKey: "mag-fixed", requireApiKey: false, allowedHosts: [] } }))
    const active = resolveNetworkAccess(Option.some({ enabled: true, apiKey: "mag-fixed", requireApiKey: false, allowedHosts: [] }))
    const afterToggle = await run(dataDir, Effect.gen(function* () {
      const service = yield* ServerSettings
      const before = yield* service.networkAccess
      yield* service.setNetworkAccess({ enabled: Option.none(), bind: Option.none(), requireApiKey: Option.none(), remoteApp: Option.some(true) })
      const after = yield* service.networkAccess
      return { before, after }
    }), active)
    expect(afterToggle.before).toMatchObject({ remoteApp: false, pending: false })
    expect(afterToggle.after).toMatchObject({ remoteApp: true, pending: true })
    expect(networkAccessEquals(active, { ...active, remoteApp: true })).toBe(false)
    expect(networkAccessEquals({ ...active, remoteApp: true }, { ...active, remoteApp: true })).toBe(true)

    const restarted = await run(dataDir, Effect.flatMap(ServerSettings, service => service.networkAccess), { ...active, remoteApp: true })
    expect(restarted).toMatchObject({ remoteApp: true, pending: false })
  })

  it("reports only the addresses the running service listens on, not the saved ones", async () => {
    const dataDir = fresh()
    writeFileSync(join(dataDir, "config.json"), JSON.stringify({ network: { enabled: true, bind: "10.0.0.9", apiKey: "mag-fixed", requireApiKey: true, allowedHosts: [] } }))
    const active = resolveNetworkAccess(Option.some({ enabled: true, bind: "192.168.1.67", apiKey: "mag-fixed", requireApiKey: true, allowedHosts: [] }))
    const settings = await run(dataDir, Effect.flatMap(ServerSettings, service => service.networkAccess), active)
    expect(settings).toMatchObject({ bind: Option.some("10.0.0.9"), pending: true, reachableAddresses: ["192.168.1.67"] })
  })

  it("surfaces a startup loopback fallback warning when the configured bind address was unavailable", async () => {
    const dataDir = fresh()
    writeFileSync(join(dataDir, "config.json"), JSON.stringify({ network: { enabled: true, bind: "192.0.2.1", apiKey: "mag-fixed", requireApiKey: true, allowedHosts: [] } }))
    const fallback = {
      enabled: false,
      bind: "127.0.0.1",
      apiKey: Option.some("mag-fixed"),
      requireApiKey: true,
      remoteApp: false,
      allowedHosts: [],
      tls: Option.none(),
      warning: Option.some('Configured network.bind "192.0.2.1" is not available on this computer. Listening on 127.0.0.1 only until you choose an available address and restart.'),
    }
    const settings = await run(dataDir, Effect.flatMap(ServerSettings, service => service.networkAccess), fallback)
    expect(settings.enabled).toBe(true)
    expect(settings.bind).toEqual(Option.some("192.0.2.1"))
    expect(settings.reachableAddresses).toEqual([])
    expect(settings.pending).toBe(true)
    expect(Option.getOrThrow(settings.warning)).toContain("192.0.2.1")
    expect(Option.getOrThrow(settings.warning)).toContain("127.0.0.1")
  })

  it("is not pending when the saved settings match what the service bound", async () => {
    const dataDir = fresh()
    writeFileSync(join(dataDir, "config.json"), JSON.stringify({ network: { enabled: true, apiKey: "mag-fixed", requireApiKey: true, allowedHosts: [] } }))
    const active = resolveNetworkAccess(Option.some({ enabled: true, apiKey: "mag-fixed", requireApiKey: true, allowedHosts: [] }))
    const settings = await run(dataDir, Effect.flatMap(ServerSettings, service => service.networkAccess), active)
    expect(settings.pending).toBe(false)
  })

  it("rejects an address that is not an IP address", async () => {
    const result = await run(fresh(), Effect.flatMap(ServerSettings, service => service.setNetworkAccess({
      enabled: Option.some(true), bind: Option.some({ _tag: "Address", address: "laptop.local" }), requireApiKey: Option.none(), remoteApp: Option.none(),
    })).pipe(Effect.either))
    expect(result._tag).toBe("Left")
  })

  it("reports a container's network access as the container sets it, and refuses changes from Settings", async () => {
    const container = Option.some({ networkKey: Option.some("a-key-from-the-environment"), allowedHosts: [] })
    const active = resolveNetworkAccess(Option.some({ enabled: true, apiKey: "a-key-from-the-environment", requireApiKey: true, remoteApp: true, allowedHosts: [] }))
    const [settings, change, regenerate] = await run(fresh(), Effect.gen(function* () {
      const service = yield* ServerSettings
      return [yield* service.networkAccess,
        yield* service.setNetworkAccess({ enabled: Option.some(false), bind: Option.none(), requireApiKey: Option.none(), remoteApp: Option.none() }).pipe(Effect.either),
        yield* service.regenerateNetworkApiKey.pipe(Effect.either)] as const
    }), active, container)
    expect(settings).toMatchObject({ enabled: true, requireApiKey: true, remoteApp: true, apiKey: Option.some("a-key-from-the-environment"), pending: false, container: true })
    expect([change._tag, regenerate._tag]).toEqual(["Left", "Left"])
  })

  it("replaces the key when regenerated", async () => {
    const [before, after] = await run(fresh(), Effect.gen(function* () {
      const service = yield* ServerSettings
      yield* service.setNetworkAccess({ enabled: Option.some(true), bind: Option.none(), requireApiKey: Option.none(), remoteApp: Option.none() })
      const first = yield* service.networkAccess
      yield* service.regenerateNetworkApiKey
      const second = yield* service.networkAccess
      return [first.apiKey, second.apiKey] as const
    }))
    expect(Option.isSome(before) && Option.isSome(after) && before.value !== after.value).toBe(true)
  })

  it("preserves network.port in config.json when updating network access settings", async () => {
    const dataDir = fresh()
    writeFileSync(join(dataDir, "config.json"), JSON.stringify({ network: { enabled: false, port: 10200 } }))
    await run(dataDir, Effect.flatMap(ServerSettings, service => service.setNetworkAccess({
      enabled: Option.some(true), bind: Option.none(), requireApiKey: Option.none(), remoteApp: Option.none(),
    })))
    const saved = JSON.parse(readFileSync(join(dataDir, "config.json"), "utf8")) as { network: { enabled: boolean; port?: number } }
    expect(saved.network.enabled).toBe(true)
    expect(saved.network.port).toBe(10200)
  })
})

describe("served addresses", () => {
  const interfaces = [{ name: "en0", address: "192.168.1.67", kind: "lan" as const }, { name: "utun4", address: "100.70.1.2", kind: "tailscale" as const }]
  it("is empty while the service listens on loopback only", () => {
    expect(servedAddresses(LOOPBACK_ONLY, interfaces)).toEqual([])
  })
  it("is every interface address when the service listens on all interfaces", () => {
    expect(servedAddresses(resolveNetworkAccess(Option.some({ enabled: true, requireApiKey: true, allowedHosts: [] })), interfaces)).toEqual(["192.168.1.67", "100.70.1.2"])
  })
  it("is the one address the service listens on beside loopback", () => {
    expect(servedAddresses(resolveNetworkAccess(Option.some({ enabled: true, bind: "100.70.1.2", requireApiKey: true, allowedHosts: [] })), interfaces)).toEqual(["100.70.1.2"])
  })
  it("leaves out a loopback bind, which other devices cannot reach", () => {
    expect(servedAddresses(resolveNetworkAccess(Option.some({ enabled: true, bind: "127.0.0.1", requireApiKey: true, allowedHosts: [] })), interfaces)).toEqual([])
  })
})

describe("directory browsing", () => {
  it("lists visible child folders in name order with the parent", async () => {
    const root = fresh()
    for (const name of ["b", "a10", "a2", ".hidden"]) mkdirSync(join(root, name))
    writeFileSync(join(root, "model.gguf"), "")
    const listing = await run(fresh(), Effect.flatMap(ServerSettings, service => service.browseDirectories(Option.some(root))))
    expect(listing.directories.map(entry => entry.name)).toEqual(["a2", "a10", "b"])
    expect(listing.parent).toEqual(Option.some(join(root, "..").replace(/\/$/, "")).pipe(Option.map(path => join(path))))
  })

  it("fails clearly for a folder that cannot be read", async () => {
    const result = await run(fresh(), Effect.flatMap(ServerSettings, service => service.browseDirectories(Option.some(join(fresh(), "missing")))).pipe(Effect.either))
    expect(result._tag).toBe("Left")
  })

  it("has no parent at the filesystem root", async () => {
    const listing = await run(fresh(), Effect.flatMap(ServerSettings, service => service.browseDirectories(Option.some("/"))))
    expect(listing.parent).toEqual(Option.none())
  })
})

describe("default chat permissions", () => {
  const readMode = Effect.flatMap(ServerSettings, service => service.defaultChatMode)

  it("starts with full access and saves each choice without changing other settings", async () => {
    const dir = fresh()
    const path = join(dir, "config.json")
    expect(await run(dir, readMode)).toBe("full")
    writeFileSync(path, JSON.stringify({ appearance: "dark" }))
    for (const mode of ["read_only", "full"] as const) {
      await run(dir, Effect.flatMap(ServerSettings, service => service.setDefaultChatMode(mode)))
      expect(JSON.parse(readFileSync(path, "utf8"))).toEqual({ appearance: "dark", defaultChatMode: mode })
      expect(await run(dir, readMode)).toBe(mode)
    }
  })

  it("reads a manually configured mode and reports an invalid value", async () => {
    const dir = fresh()
    const path = join(dir, "config.json")
    writeFileSync(path, JSON.stringify({ defaultChatMode: "read_only" }))
    expect(await run(dir, readMode)).toBe("read_only")
    writeFileSync(path, JSON.stringify({ defaultChatMode: "other" }))
    expect((await run(dir, Effect.either(readMode)))._tag).toBe("Left")
  })
})

describe("onboarding", () => {
  it("is pending when the configuration doesn't record it, even with other settings saved", async () => {
    const dataDir = fresh()
    writeFileSync(join(dataDir, "config.json"), JSON.stringify({ appearance: "dark" }))
    const settings = await run(dataDir, Effect.flatMap(ServerSettings, service => service.onboarding))
    expect(settings).toEqual({ onboarding: "Pending" })
  })

  it("stays completed once completed and tells other clients", async () => {
    const dataDir = fresh()
    const [settings, pokes] = await run(dataDir, Effect.gen(function* () {
      const changes = yield* AcnChanges
      const service = yield* ServerSettings
      const received = yield* changes.stream.pipe(Stream.take(1), Stream.runCollect, Effect.fork)
      yield* Effect.sleep("10 millis")
      yield* service.completeOnboarding
      yield* service.completeOnboarding
      return [yield* service.onboarding, Chunk.toReadonlyArray(yield* received.await.pipe(Effect.flatten))] as const
    }))
    expect(settings).toEqual({ onboarding: "Completed" })
    expect(pokes).toEqual([{ operation: "GetOnboarding" }])
    const opened = await run(dataDir, Effect.flatMap(ServerSettings, service => service.onboarding))
    expect(opened).toEqual({ onboarding: "Completed" })
  })
})

describe("gpu devices", () => {
  it("refreshes LocalInferenceHardware before setGpuDevices resolves so immediate reads see the new mode", async () => {
    const dataDir = fresh()
    const order: string[] = []
    let mode: "automatic" | "custom" = "automatic"
    let deviceIds: readonly string[] = ["cuda:0", "cuda:1"]
    let cachedMode: "automatic" | "custom" = "automatic"

    const stubIcn = {
      system: {
        setHardwareDevices: ({ payload }: { payload: { mode: "automatic" | "custom"; deviceIds: Option.Option<readonly string[]> } }) => {
          order.push("icn.setHardwareDevices")
          mode = payload.mode
          deviceIds = Option.getOrElse(payload.deviceIds, () => [])
          return Effect.succeed({ mode, deviceIds })
        },
      },
    } as unknown as IcnClientService

    const stubHardware: LocalInferenceHardwareApi = {
      state: Effect.die("unused"),
      changes: Stream.empty,
      refresh: Effect.sync(() => {
        order.push("localHardware.refresh")
        cachedMode = mode
      }),
    }

    const layer = ServerSettingsLive.pipe(
      Layer.provideMerge(AcnChangesLive),
      Layer.provide(Layer.succeed(IcnClient, stubIcn)),
      Layer.provide(Layer.succeed(LocalInferenceHardware, stubHardware)),
      Layer.provide(Layer.succeed(AcnHost, { dataDir, port: 10100, activeNetwork: LOOPBACK_ONLY, container: Option.none() })),
      Layer.provide(BunContext.layer),
    )

    const result = await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const service = yield* ServerSettings
      return yield* service.setGpuDevices({ mode: "custom", deviceIds: ["cuda:0"] })
    }).pipe(Effect.provide(layer))))

    expect(result).toEqual({ mode: "custom", deviceIds: ["cuda:0"] })
    expect(order).toEqual(["icn.setHardwareDevices", "localHardware.refresh"])
    expect(cachedMode).toBe("custom")
  })
})

describe("model idle timeout", () => {
  it("defaults to 60 minutes when unset and preserves custom or null values from config.json", async () => {
    const dataDir = fresh()
    expect(await run(dataDir, Effect.flatMap(ServerSettings, service => service.modelIdleTimeout)))
      .toEqual({ minutes: 60 })

    writeFileSync(join(dataDir, "config.json"), JSON.stringify({ modelIdleTimeoutMinutes: 90 }))
    expect(await run(dataDir, Effect.flatMap(ServerSettings, service => service.modelIdleTimeout)))
      .toEqual({ minutes: 90 })

    writeFileSync(join(dataDir, "config.json"), JSON.stringify({ modelIdleTimeoutMinutes: null }))
    expect(await run(dataDir, Effect.flatMap(ServerSettings, service => service.modelIdleTimeout)))
      .toEqual({ minutes: null })

    writeFileSync(join(dataDir, "config.json"), JSON.stringify({ modelIdleTimeoutMinutes: 0 }))
    expect(await run(dataDir, Effect.flatMap(ServerSettings, service => service.modelIdleTimeout)))
      .toEqual({ minutes: 60 })
  })

  it("persists changes without a running ICN and notifies clients", async () => {
    const dataDir = fresh()
    const [updated, readBack, pokes] = await run(dataDir, Effect.gen(function* () {
      const changes = yield* AcnChanges
      const service = yield* ServerSettings
      const received = yield* changes.stream.pipe(Stream.take(1), Stream.runCollect, Effect.fork)
      yield* Effect.sleep("10 millis")
      const saved = yield* service.setModelIdleTimeout(null)
      return [
        saved,
        yield* service.modelIdleTimeout,
        Chunk.toReadonlyArray(yield* received.await.pipe(Effect.flatten)),
      ] as const
    }))
    expect(updated).toEqual({ minutes: null })
    expect(readBack).toEqual({ minutes: null })
    expect(pokes).toEqual([{ operation: "GetModelIdleTimeout" }])
  })

  it("pushes live updates to running ICN and leaves config.json untouched if ICN fails", async () => {
    const dataDir = fresh()
    const calls: Array<number | null> = []
    const stubIcn = {
      system: {
        setModelIdleTimeout: ({ payload }: { payload: { minutes: number | null } }) => {
          calls.push(payload.minutes)
          return Effect.succeed({ minutes: payload.minutes })
        },
      },
    } as unknown as IcnClientService
    const layer = ServerSettingsLive.pipe(
      Layer.provideMerge(AcnChangesLive),
      Layer.provide(Layer.succeed(IcnClient, stubIcn)),
      Layer.provide(Layer.succeed(AcnHost, { dataDir, port: 10100, activeNetwork: LOOPBACK_ONLY, container: Option.none() })),
      Layer.provide(BunContext.layer),
    )
    const [updated, readBack] = await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const service = yield* ServerSettings
      const saved = yield* service.setModelIdleTimeout(15)
      return [saved, yield* service.modelIdleTimeout] as const
    }).pipe(Effect.provide(layer))))
    expect(calls).toEqual([15])
    expect(updated).toEqual({ minutes: 15 })
    expect(readBack).toEqual({ minutes: 15 })

    const failingIcn = {
      system: {
        setModelIdleTimeout: () => Effect.fail({
          _tag: "GeneratedClientRemoteError",
          body: { error: { message: "Inference engine rejected timeout." } },
        }),
      },
    } as unknown as IcnClientService
    const failingLayer = ServerSettingsLive.pipe(
      Layer.provideMerge(AcnChangesLive),
      Layer.provide(Layer.succeed(IcnClient, failingIcn)),
      Layer.provide(Layer.succeed(AcnHost, { dataDir, port: 10100, activeNetwork: LOOPBACK_ONLY, container: Option.none() })),
      Layer.provide(BunContext.layer),
    )
    const [failed, stillSaved] = await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const service = yield* ServerSettings
      const res = yield* service.setModelIdleTimeout(240).pipe(Effect.either)
      return [res, yield* service.modelIdleTimeout] as const
    }).pipe(Effect.provide(failingLayer))))
    expect(failed._tag).toBe("Left")
    if (failed._tag === "Left") expect(failed.left.message).toBe("Inference engine rejected timeout.")
    expect(stillSaved).toEqual({ minutes: 15 })
  })
})

describe("memory limits", () => {
  it("persists flat memoryLimits, omits on reset to automatic, and refreshes LocalInferenceHardware", async () => {
    const dataDir = fresh()
    const order: string[] = []
    const GIB = 1024 ** 3
    let activeLimits: {
      host: Option.Option<{ maxBytes: Option.Option<number>; reserveBytes: Option.Option<number> }>
      vram: Option.Option<{ maxBytes: Option.Option<number>; reserveBytes: Option.Option<number> }>
      devices: Option.Option<Record<string, { maxBytes: Option.Option<number>; reserveBytes: Option.Option<number> }>>
    } = { host: Option.none(), vram: Option.none(), devices: Option.none() }

    const stubIcn = {
      system: {
        getHardwareMemoryLimits: () => Effect.succeed(activeLimits),
        setHardwareMemoryLimits: ({ payload }: { payload: typeof activeLimits }) => {
          order.push("icn.setHardwareMemoryLimits")
          activeLimits = payload
          return Effect.succeed(activeLimits)
        },
      },
    } as unknown as IcnClientService

    const stubHardware: LocalInferenceHardwareApi = {
      state: Effect.die("unused"),
      changes: Stream.empty,
      refresh: Effect.sync(() => {
        order.push("localHardware.refresh")
      }),
    }

    const layer = ServerSettingsLive.pipe(
      Layer.provideMerge(AcnChangesLive),
      Layer.provide(Layer.succeed(IcnClient, stubIcn)),
      Layer.provide(Layer.succeed(LocalInferenceHardware, stubHardware)),
      Layer.provide(Layer.succeed(AcnHost, { dataDir, port: 10100, activeNetwork: LOOPBACK_ONLY, container: Option.none() })),
      Layer.provide(BunContext.layer),
    )

    const applied = await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const service = yield* ServerSettings
      return yield* service.setMemoryLimits({
        host: { maxBytes: 44 * GIB },
        vram: { maxBytes: 16 * GIB },
        devices: { "uuid:11111111111111111111111111111111": { maxBytes: 12 * GIB } },
      })
    }).pipe(Effect.provide(layer))))

    expect(applied).toEqual({
      host: { maxBytes: 44 * GIB },
      vram: { maxBytes: 16 * GIB },
      devices: { "uuid:11111111111111111111111111111111": { maxBytes: 12 * GIB } },
    })
    expect(order).toEqual(["icn.setHardwareMemoryLimits", "localHardware.refresh"])
    const saved = JSON.parse(readFileSync(join(dataDir, "config.json"), "utf8"))
    expect(saved.memoryLimits).toEqual(applied)

    // Resetting to {} omits memoryLimits completely from config.json.
    const reset = await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const service = yield* ServerSettings
      return yield* service.setMemoryLimits({})
    }).pipe(Effect.provide(layer))))
    expect(reset).toEqual({})
    const afterReset = JSON.parse(readFileSync(join(dataDir, "config.json"), "utf8"))
    expect("memoryLimits" in afterReset).toBe(false)
  })

  it("reads default 100 and persists custom or unlimited maxToolCallsPerTurn to config.json", async () => {
    const dataDir = mkdtempSync(join(tmpdir(), "magnitude-tool-limit-settings-"))
    const layer = layerFor(dataDir)
    const initial = await Effect.runPromise(Effect.scoped(
      Effect.flatMap(ServerSettings, s => s.maxToolCallsPerTurn).pipe(Effect.provide(layer)),
    ))
    expect(initial).toEqual({ maxToolCallsPerTurn: 100 })

    const updated = await Effect.runPromise(Effect.scoped(
      Effect.flatMap(ServerSettings, s => s.setMaxToolCallsPerTurn(250)).pipe(Effect.provide(layer)),
    ))
    expect(updated).toEqual({ maxToolCallsPerTurn: 250 })
    expect(JSON.parse(readFileSync(join(dataDir, "config.json"), "utf8")).maxToolCallsPerTurn).toBe(250)

    const unlimited = await Effect.runPromise(Effect.scoped(
      Effect.flatMap(ServerSettings, s => s.setMaxToolCallsPerTurn(null)).pipe(Effect.provide(layer)),
    ))
    expect(unlimited).toEqual({ maxToolCallsPerTurn: null })
    expect(JSON.parse(readFileSync(join(dataDir, "config.json"), "utf8")).maxToolCallsPerTurn).toBeNull()
  })
})

describe("chat instructions and base system prompt override", () => {
  it("defaults to empty, saves trimmed instructions, omits on clear, and notifies clients", async () => {
    const dataDir = fresh()
    const configPath = join(dataDir, "config.json")

    const initial = await run(dataDir, Effect.flatMap(ServerSettings, s => s.chatInstructions))
    expect(initial).toEqual({ instructions: Option.none(), hasSystemPromptOverride: false })

    const [saved, pokes] = await run(dataDir, Effect.gen(function* () {
      const changes = yield* AcnChanges
      const service = yield* ServerSettings
      const received = yield* changes.stream.pipe(Stream.take(1), Stream.runCollect, Effect.fork)
      yield* Effect.sleep("10 millis")
      const next = yield* service.setChatInstructions(Option.some("  Always explain tradeoffs first.  \n"))
      return [next, Chunk.toReadonlyArray(yield* received.await.pipe(Effect.flatten))] as const
    }))
    expect(saved).toEqual({
      instructions: Option.some("Always explain tradeoffs first."),
      hasSystemPromptOverride: false,
    })
    expect(pokes).toEqual([{ operation: "GetChatInstructions" }])
    expect(JSON.parse(readFileSync(configPath, "utf8")).chatInstructions).toBe("Always explain tradeoffs first.")

    // Whitespace-only clears and omits the key from config.json.
    const cleared = await run(dataDir, Effect.flatMap(ServerSettings, s => s.setChatInstructions(Option.some("   \n  "))))
    expect(cleared).toEqual({ instructions: Option.none(), hasSystemPromptOverride: false })
    expect("chatInstructions" in JSON.parse(readFileSync(configPath, "utf8"))).toBe(false)
  })

  it("reports chatSystemPrompt override from config.json and preserves it when editing or clearing chatInstructions", async () => {
    const dataDir = fresh()
    const configPath = join(dataDir, "config.json")
    writeFileSync(configPath, JSON.stringify({
      chatSystemPrompt: "  You are a focused systems assistant.  ",
      appearance: "dark",
    }))

    const readSettings = await run(dataDir, Effect.flatMap(ServerSettings, s => s.chatInstructions))
    expect(readSettings).toEqual({ instructions: Option.none(), hasSystemPromptOverride: true })

    const promptSettings = await Effect.runPromise(
      readAgentPromptSettings(configPath).pipe(Effect.provide(BunContext.layer)),
    )
    expect(promptSettings).toEqual({
      systemPrompt: Option.some("You are a focused systems assistant."),
      instructions: Option.none(),
    })

    const saved = await run(dataDir, Effect.flatMap(ServerSettings, s => s.setChatInstructions(Option.some("Use bullet points."))))
    expect(saved).toEqual({
      instructions: Option.some("Use bullet points."),
      hasSystemPromptOverride: true,
    })
    const diskAfterSave = JSON.parse(readFileSync(configPath, "utf8"))
    expect(diskAfterSave.chatInstructions).toBe("Use bullet points.")
    expect(diskAfterSave.chatSystemPrompt).toBe("  You are a focused systems assistant.  ")
    expect(diskAfterSave.appearance).toBe("dark")

    const cleared = await run(dataDir, Effect.flatMap(ServerSettings, s => s.setChatInstructions(Option.none())))
    expect(cleared).toEqual({ instructions: Option.none(), hasSystemPromptOverride: true })
    const diskAfterClear = JSON.parse(readFileSync(configPath, "utf8"))
    expect("chatInstructions" in diskAfterClear).toBe(false)
    expect(diskAfterClear.chatSystemPrompt).toBe("  You are a focused systems assistant.  ")
  })

  it("reads chatInstructions and chatSystemPrompt independently when one is invalid", async () => {
    const dataDir = fresh()
    const configPath = join(dataDir, "config.json")
    writeFileSync(configPath, JSON.stringify({
      chatInstructions: "Keep answers short.",
      chatSystemPrompt: 12345,
    }))
    const prompt = await Effect.runPromise(
      readAgentPromptSettings(configPath).pipe(Effect.provide(BunContext.layer)),
    )
    expect(prompt).toEqual({
      systemPrompt: Option.none(),
      instructions: Option.some("Keep answers short."),
    })
  })
})

describe("chat font size", () => {
  it("defaults to default, persists every preset while preserving other config keys, and notifies clients", async () => {
    const dataDir = fresh()
    const configPath = join(dataDir, "config.json")

    const initial = await run(dataDir, Effect.flatMap(ServerSettings, s => s.chatFontSize))
    expect(initial).toEqual({ chatFontSize: "default" })

    writeFileSync(configPath, JSON.stringify({ appearance: "dark", uiZoom: 1.2 }))

    const [saved, pokes] = await run(dataDir, Effect.gen(function* () {
      const changes = yield* AcnChanges
      const service = yield* ServerSettings
      const received = yield* changes.stream.pipe(Stream.take(1), Stream.runCollect, Effect.fork)
      yield* Effect.sleep("10 millis")
      const next = yield* service.setChatFontSize("large")
      return [next, Chunk.toReadonlyArray(yield* received.await.pipe(Effect.flatten))] as const
    }))
    expect(saved).toEqual({ chatFontSize: "large" })
    expect(pokes).toEqual([{ operation: "GetChatFontSize" }])
    expect(JSON.parse(readFileSync(configPath, "utf8"))).toEqual({
      appearance: "dark",
      uiZoom: 1.2,
      chatFontSize: "large",
    })

    for (const size of ["small", "default", "large", "xlarge"] as const) {
      const updated = await run(dataDir, Effect.flatMap(ServerSettings, s => s.setChatFontSize(size)))
      expect(updated).toEqual({ chatFontSize: size })
      expect(await run(dataDir, Effect.flatMap(ServerSettings, s => s.chatFontSize))).toEqual({ chatFontSize: size })
    }
  })

  it("reports ServerSettingsFailed without modifying config.json when chatFontSize is invalid", async () => {
    const dataDir = fresh()
    const configPath = join(dataDir, "config.json")
    const invalid = '{"chatFontSize":"giant"}'
    writeFileSync(configPath, invalid)

    const result = await run(dataDir, Effect.flatMap(ServerSettings, s => s.chatFontSize.pipe(Effect.either)))
    expect(result._tag).toBe("Left")
    expect(readFileSync(configPath, "utf8")).toBe(invalid)
  })
})

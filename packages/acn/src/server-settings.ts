import { FileSystem } from "@effect/platform"
import { Context, Effect, Layer, Option, Ref } from "effect"
import { IcnClient } from "@magnitudedev/icn"
import type { AgentPromptSettings } from "@magnitudedev/agent"
import { isIP } from "node:net"
import { homedir, networkInterfaces } from "node:os"
import { dirname, isAbsolute, join, normalize, parse, resolve } from "node:path"
import {
  Configuration,
  DEFAULT_CHAT_FONT_SIZE,
  DEFAULT_MAX_TOOL_CALLS_PER_TURN,
  DirectoryPathSchema,
  emptySessionConfig,
  type AgentMode,
  type ChatFontSize,
  type ChatFontSizeSettings,
  type ChatInstructionsSettings,
  Files,
  type MaxToolCallsPerTurn,
  type MaxToolCallsPerTurnSettings,
  Models,
  ServerSettingsFailed,
  type DirectoryListing,
  type GpuDevicesChange,
  type GpuDevicesSettings,
  type MemoryLimitsChange,
  type MemoryLimitsSettings,
  type ModelIdleTimeoutMinutes,
  type ModelIdleTimeoutSettings,
  type ModelStorageSettings,
  type StoreMemoryLimit,
  type NetworkAccessChange,
  type NetworkAccessSettings,
  type NetworkInterfaceAddress,
  type OnboardingSettings,
  type ServerMachine,
} from "@magnitudedev/acn-protocol"
import {
  ALL_INTERFACES_BIND,
  DEFAULT_MODEL_IDLE_TIMEOUT_MINUTES,
  GlobalStorage,
  LOOPBACK_ONLY,
  isLoopbackAddress,
  MagnitudeConfigSchema,
  generateApiKey,
  makeConfigStorage,
  makeGlobalStorage,
  normalizeChatPrompt,
  normalizeMemoryLimitsConfig,
  readStructuredFile,
  canWriteModelStore,
  isPathInsideDirectory,
  modelStoreInsideInstallationMessage,
  resolveInstallationDirectory,
  resolveModelStoreLocation,
  resolveNetworkAccess,
  resolveUsableModelStoreLocation,
  type NetworkAccess,
  type NetworkAccessConfig,
  type NetworkTls,
} from "@magnitudedev/storage"
import { AcnChanges } from "./changes"
import { containerNetworkConfig, type ContainerInstallation } from "./container"
import { LocalInferenceHardware } from "./local-inference-hardware"

/** Facts about this ACN process fixed at startup: where it keeps data, what it serves, and whether a container runs it. */
export interface AcnHostApi {
  readonly dataDir: string
  readonly port: number
  readonly activeNetwork: NetworkAccess
  readonly container: Option.Option<ContainerInstallation>
  readonly installationDir?: Option.Option<string>
}
export class AcnHost extends Context.Tag("AcnHost")<AcnHost, AcnHostApi>() {}

export interface ServerSettingsApi {
  readonly modelStorage: Effect.Effect<ModelStorageSettings, ServerSettingsFailed>
  readonly setModelStorage: (path: Option.Option<string>) => Effect.Effect<void, ServerSettingsFailed>
  readonly modelIdleTimeout: Effect.Effect<ModelIdleTimeoutSettings, ServerSettingsFailed>
  readonly setModelIdleTimeout: (minutes: ModelIdleTimeoutMinutes) => Effect.Effect<ModelIdleTimeoutSettings, ServerSettingsFailed>
  readonly gpuDevices: Effect.Effect<GpuDevicesSettings, ServerSettingsFailed>
  readonly setGpuDevices: (change: GpuDevicesChange) => Effect.Effect<GpuDevicesSettings, ServerSettingsFailed>
  readonly memoryLimits: Effect.Effect<MemoryLimitsSettings, ServerSettingsFailed>
  readonly setMemoryLimits: (change: MemoryLimitsChange) => Effect.Effect<MemoryLimitsSettings, ServerSettingsFailed>
  readonly browseDirectories: (path: Option.Option<string>) => Effect.Effect<DirectoryListing, ServerSettingsFailed>
  readonly networkAccess: Effect.Effect<NetworkAccessSettings, ServerSettingsFailed>
  readonly setNetworkAccess: (change: NetworkAccessChange) => Effect.Effect<void, ServerSettingsFailed>
  readonly regenerateNetworkApiKey: Effect.Effect<void, ServerSettingsFailed>
  readonly machine: Effect.Effect<ServerMachine>
  readonly defaultChatMode: Effect.Effect<AgentMode, ServerSettingsFailed>
  readonly setDefaultChatMode: (mode: AgentMode) => Effect.Effect<void, ServerSettingsFailed>
  readonly maxToolCallsPerTurn: Effect.Effect<MaxToolCallsPerTurnSettings, ServerSettingsFailed>
  readonly setMaxToolCallsPerTurn: (maxToolCallsPerTurn: MaxToolCallsPerTurn) => Effect.Effect<MaxToolCallsPerTurnSettings, ServerSettingsFailed>
  readonly chatInstructions: Effect.Effect<ChatInstructionsSettings, ServerSettingsFailed>
  readonly setChatInstructions: (instructions: Option.Option<string>) => Effect.Effect<ChatInstructionsSettings, ServerSettingsFailed>
  readonly chatFontSize: Effect.Effect<ChatFontSizeSettings, ServerSettingsFailed>
  readonly setChatFontSize: (chatFontSize: ChatFontSize) => Effect.Effect<ChatFontSizeSettings, ServerSettingsFailed>
  readonly onboarding: Effect.Effect<OnboardingSettings, ServerSettingsFailed>
  readonly completeOnboarding: Effect.Effect<void, ServerSettingsFailed>
  readonly recentMentions: Effect.Effect<ReadonlyArray<string>, ServerSettingsFailed>
  readonly recordMentions: (paths: ReadonlyArray<string>) => Effect.Effect<void, ServerSettingsFailed>
}
export class ServerSettings extends Context.Tag("ServerSettings")<ServerSettings, ServerSettingsApi>() {}

/** What the service actually enforces; two settings that resolve the same way need no restart. */
export const networkAccessEquals = (a: NetworkAccess, b: NetworkAccess): boolean =>
  a.enabled === b.enabled && a.bind === b.bind && a.requireApiKey === b.requireApiKey
  && a.remoteApp === b.remoteApp
  && Option.getOrNull(a.apiKey) === Option.getOrNull(b.apiKey)
  && Option.getEquivalence<NetworkTls>((x, y) => x.certificate === y.certificate && x.key === y.key)(a.tls, b.tls)
  && a.allowedHosts.length === b.allowedHosts.length && a.allowedHosts.every((host, index) => host === b.allowedHosts[index])

const isTailscaleAddress = (address: string) => {
  const [first, second] = address.split(".").map(Number)
  return first === 100 && second !== undefined && second >= 64 && second <= 127
}
const VIRTUAL_INTERFACE = /^(bridge|vmnet|vboxnet|docker|veth|br-|virbr|utun|tun|tap|wg|ppp|llw|awdl|anpi|ap\d|vEthernet|VirtualBox|VMware)/i
const KIND_ORDER: Record<NetworkInterfaceAddress["kind"], number> = { lan: 0, tailscale: 1, virtual: 2 }

/** IPv4 addresses other devices could use: physical networks first, then Tailscale, then virtual adapters. */
export const listNetworkInterfaces = (interfaces: ReturnType<typeof networkInterfaces> = networkInterfaces()): ReadonlyArray<NetworkInterfaceAddress> =>
  Object.entries(interfaces).flatMap(([name, entries]) => (entries ?? [])
    .filter(entry => entry.family === "IPv4" && !entry.internal && !entry.address.startsWith("169.254."))
    .map(entry => ({ name, address: entry.address, kind: isTailscaleAddress(entry.address) ? "tailscale" as const : VIRTUAL_INTERFACE.test(name) ? "virtual" as const : "lan" as const })))
    .sort((a, b) => KIND_ORDER[a.kind] - KIND_ORDER[b.kind])

/** The addresses other devices can reach the running service at; loopback, which always listens, is not one. */
export const servedAddresses = (active: NetworkAccess, interfaces: ReadonlyArray<NetworkInterfaceAddress>): ReadonlyArray<string> =>
  !active.enabled ? []
    : active.bind === ALL_INTERFACES_BIND ? interfaces.map(entry => entry.address)
    : isLoopbackAddress(active.bind) ? [] : [active.bind]

/** Reads `chatFontSize` from `config.json`, returning `DEFAULT_CHAT_FONT_SIZE` when absent. */
export const readChatFontSize = (configFile: string) =>
  readStructuredFile(configFile, MagnitudeConfigSchema.pick("chatFontSize")).pipe(
    Effect.flatMap((result): Effect.Effect<ChatFontSize, unknown> =>
      result._tag === "Invalid"
        ? Effect.fail(result.error)
        : Effect.succeed(
            result._tag === "Present"
              ? Option.getOrElse(result.value.chatFontSize, () => DEFAULT_CHAT_FONT_SIZE)
              : DEFAULT_CHAT_FONT_SIZE,
          ),
    ),
  )

/** Reads `maxToolCallsPerTurn` from `config.json`, returning `DEFAULT_MAX_TOOL_CALLS_PER_TURN` when absent. */
export const readMaxToolCallsPerTurn = (configFile: string) =>
  readStructuredFile(configFile, MagnitudeConfigSchema.pick("maxToolCallsPerTurn")).pipe(
    Effect.map((result): MaxToolCallsPerTurn =>
      result._tag === "Present"
        ? Option.getOrElse(result.value.maxToolCallsPerTurn, () => DEFAULT_MAX_TOOL_CALLS_PER_TURN)
        : DEFAULT_MAX_TOOL_CALLS_PER_TURN,
    ),
  )

/**
 * Reads `chatSystemPrompt` and `chatInstructions` from `config.json` independently so an invalid
 * value in one field never masks the other, normalizing whitespace-only strings to `Option.none()`.
 */
export const readAgentPromptSettings = (configFile: string) =>
  Effect.all({
    systemPrompt: readStructuredFile(configFile, MagnitudeConfigSchema.pick("chatSystemPrompt")).pipe(
      Effect.map((result) =>
        result._tag === "Present"
          ? Option.flatMap(result.value.chatSystemPrompt, normalizeChatPrompt)
          : Option.none<string>(),
      ),
    ),
    instructions: readStructuredFile(configFile, MagnitudeConfigSchema.pick("chatInstructions")).pipe(
      Effect.map((result) =>
        result._tag === "Present"
          ? Option.flatMap(result.value.chatInstructions, normalizeChatPrompt)
          : Option.none<string>(),
      ),
    ),
  }).pipe(Effect.map((settings): AgentPromptSettings => settings))

export const ServerSettingsLive = Layer.effect(ServerSettings, Effect.gen(function* () {
  const fs = yield* FileSystem.FileSystem
  const host = yield* AcnHost
  const changes = yield* AcnChanges
  const icnClient = yield* Effect.serviceOption(IcnClient)
  const localHardware = yield* Effect.serviceOption(LocalInferenceHardware)
  const storage = makeGlobalStorage({ root: host.dataDir })
  const config = yield* makeConfigStorage().pipe(Effect.provideService(GlobalStorage, storage))
  const writes = yield* Effect.makeSemaphore(1)
  const readModelsDirectory = readStructuredFile(storage.paths.configFile, MagnitudeConfigSchema.pick("modelsDirectory")).pipe(
    Effect.provideService(FileSystem.FileSystem, fs),
    Effect.flatMap(result => result._tag === "Invalid" ? Effect.fail(result.error) : Effect.succeed(result._tag === "Missing" ? Option.none<string>() : result.value.modelsDirectory)),
  )
  const installationDir = host.installationDir ?? resolveInstallationDirectory()
  // The engine receives its initial store at spawn, and swaps live when setModelStorage is called.
  const initialActive = yield* readModelsDirectory.pipe(
    Effect.orElseSucceed(() => Option.none<string>()),
    Effect.flatMap(configured => resolveUsableModelStoreLocation(host.dataDir, configured, installationDir)),
    Effect.provideService(FileSystem.FileSystem, fs),
  )
  const active = yield* Ref.make(initialActive.path)
  const defaultPath = (yield* resolveModelStoreLocation(host.dataDir, Option.none()).pipe(Effect.provideService(FileSystem.FileSystem, fs))).path

  const readNetwork = readStructuredFile(storage.paths.configFile, MagnitudeConfigSchema.pick("network")).pipe(
    Effect.provideService(FileSystem.FileSystem, fs),
    Effect.flatMap(result => result._tag === "Invalid" ? Effect.fail(result.error) : Effect.succeed(result._tag === "Missing" ? Option.none<NetworkAccessConfig>() : result.value.network)),
  )
  const writeNetwork = (f: (current: Option.Option<NetworkAccessConfig>) => NetworkAccessConfig) =>
    config.update(current => ({ ...current, network: Option.some(f(current.network)) })).pipe(
      Effect.asVoid,
      Effect.mapError(() => new ServerSettingsFailed({ message: "Network access could not be saved. Check access to the Magnitude configuration and try again." })),
    )
  const networkBase = (current: Option.Option<NetworkAccessConfig>): NetworkAccessConfig => Option.getOrElse(current, () => ({ enabled: false, requireApiKey: true, allowedHosts: [] }))
  const poke = (operation: string) => changes.publish({ operation })
  const containerManaged = Option.isSome(host.container)
    ? Effect.fail(new ServerSettingsFailed({ message: "A container keeps network access on with a key. Set the key with MAGNITUDE_NETWORK_KEY and host names with MAGNITUDE_ALLOWED_HOSTS, then recreate the container." }))
    : Effect.void

  const readOnboarding = readStructuredFile(storage.paths.configFile, MagnitudeConfigSchema.pick("onboarding")).pipe(
    Effect.provideService(FileSystem.FileSystem, fs),
    Effect.flatMap(result => result._tag === "Invalid" ? Effect.fail(result.error) : Effect.succeed(result._tag === "Missing" ? Option.none<OnboardingSettings["onboarding"]>() : result.value.onboarding)),
    Effect.map((saved): OnboardingSettings => ({ onboarding: Option.getOrElse(saved, () => "Pending" as const) })),
    Effect.mapError(() => new ServerSettingsFailed({ message: "The onboarding state could not be read. Check access to the Magnitude configuration and try again." })),
  )

  const machine = Effect.succeed<ServerMachine>({
    platform: process.platform,
    homeDirectory: DirectoryPathSchema.make(resolve(homedir())),
  })

  const icnErrorMessage = (error: unknown, fallback: string): string => {
    if (error && typeof error === "object" && "_tag" in error && (error as { _tag?: unknown })._tag === "GeneratedClientRemoteError") {
      const message = (error as { body?: { error?: { message?: unknown } } }).body?.error?.message
      if (typeof message === "string" && message.trim().length > 0) return message
    }
    return fallback
  }

  return ServerSettings.of({
    modelStorage: Effect.all([
      Ref.get(active),
      readModelsDirectory.pipe(
        Effect.flatMap(configured => resolveUsableModelStoreLocation(host.dataDir, configured, installationDir).pipe(Effect.provideService(FileSystem.FileSystem, fs))),
      ),
    ]).pipe(
      Effect.map(([activePath, current]): ModelStorageSettings => ({ active: activePath, path: current.path, source: current.source, defaultPath, warning: current.warning })),
      Effect.mapError(() => new ServerSettingsFailed({ message: "The saved model storage location could not be read. Using the default folder." })),
    ),
    setModelStorage: path => Effect.gen(function* () {
      const trimmed = Option.map(path, value => value.trim())
      if (Option.isSome(trimmed) && (trimmed.value.length === 0 || !isAbsolute(trimmed.value))) {
        return yield* new ServerSettingsFailed({ message: "Choose a full folder path for model storage." })
      }
      if (Option.isSome(trimmed) && Option.isSome(installationDir) && isPathInsideDirectory(normalize(trimmed.value), installationDir.value)) {
        return yield* new ServerSettingsFailed({ message: modelStoreInsideInstallationMessage(installationDir.value) })
      }
      const target = yield* resolveModelStoreLocation(host.dataDir, trimmed).pipe(Effect.provideService(FileSystem.FileSystem, fs))
      if (Option.isSome(trimmed) && Option.isSome(installationDir) && isPathInsideDirectory(target.root, installationDir.value)) {
        return yield* new ServerSettingsFailed({ message: modelStoreInsideInstallationMessage(installationDir.value) })
      }
      if (Option.isSome(trimmed) && !(yield* canWriteModelStore(normalize(trimmed.value)).pipe(Effect.provideService(FileSystem.FileSystem, fs)))) {
        return yield* new ServerSettingsFailed({ message: `Magnitude can't create or write files in ${trimmed.value}. Choose a folder the Magnitude service can write to.` })
      }
      yield* writes.withPermits(1)(Effect.gen(function* () {
        if (Option.isSome(icnClient)) {
          yield* icnClient.value.system.setModelStore({ payload: { root: target.root } }).pipe(
            Effect.mapError((error) => new ServerSettingsFailed({
              message: icnErrorMessage(error, `Magnitude couldn't switch model storage to ${target.path}.`),
            })),
          )
        }
        yield* config.update(current => ({ ...current, modelsDirectory: trimmed })).pipe(
          Effect.mapError(() => new ServerSettingsFailed({ message: "The model storage location could not be saved. Check access to the Magnitude configuration and try again." })),
        )
        if (Option.isSome(icnClient)) {
          yield* Ref.set(active, target.path)
          if (Option.isSome(localHardware)) {
            yield* localHardware.value.refresh
          }
        }
      }))
      yield* poke(Configuration.getModelStorage._tag)
      if (Option.isSome(icnClient)) {
        yield* poke(Models.getLocalEnvironment._tag)
      }
    }),
    modelIdleTimeout: readStructuredFile(
      storage.paths.configFile,
      MagnitudeConfigSchema.pick("modelIdleTimeoutMinutes"),
    ).pipe(
      Effect.provideService(FileSystem.FileSystem, fs),
      Effect.map((result): ModelIdleTimeoutSettings => ({
        minutes: result._tag === "Present"
          ? Option.getOrElse(result.value.modelIdleTimeoutMinutes, () => DEFAULT_MODEL_IDLE_TIMEOUT_MINUTES)
          : DEFAULT_MODEL_IDLE_TIMEOUT_MINUTES,
      })),
      Effect.mapError(() => new ServerSettingsFailed({
        message: "The saved idle unload setting could not be read. Using one hour.",
      })),
    ),
    setModelIdleTimeout: (minutes) => Effect.gen(function* () {
      const applied = yield* writes.withPermits(1)(Effect.gen(function* () {
        let result: ModelIdleTimeoutSettings = { minutes }
        if (Option.isSome(icnClient)) {
          const updated = yield* icnClient.value.system.setModelIdleTimeout({
            payload: { minutes },
          }).pipe(
            Effect.mapError((error) => new ServerSettingsFailed({
              message: icnErrorMessage(error, "Magnitude couldn't update the idle unload timeout."),
            })),
          )
          result = { minutes: updated.minutes }
        }
        yield* config.update((current) => ({
          ...current,
          modelIdleTimeoutMinutes: Option.some(result.minutes),
        })).pipe(
          Effect.mapError(() => new ServerSettingsFailed({
            message: "The idle unload setting could not be saved. Check access to the Magnitude configuration and try again.",
          })),
        )
        return result
      }))
      yield* poke(Configuration.getModelIdleTimeout._tag)
      return applied
    }),
    gpuDevices: Effect.gen(function* () {
      if (Option.isSome(icnClient)) {
        const current = yield* icnClient.value.system.getHardwareDevices({}).pipe(
          Effect.mapError((error) => new ServerSettingsFailed({
            message: icnErrorMessage(error, "Magnitude couldn't read the active GPU selection."),
          })),
        )
        return { mode: current.mode, deviceIds: current.deviceIds }
      }
      const saved = yield* readStructuredFile(storage.paths.configFile, MagnitudeConfigSchema.pick("devices")).pipe(
        Effect.provideService(FileSystem.FileSystem, fs),
        Effect.map((result) => result._tag === "Present" ? result.value.devices : Option.none()),
        Effect.mapError(() => new ServerSettingsFailed({ message: "The saved GPU selection could not be read." })),
      )
      return Option.match(saved, {
        onNone: (): GpuDevicesSettings => ({ mode: "automatic", deviceIds: [] }),
        onSome: (value): GpuDevicesSettings => ({ mode: value.mode, deviceIds: [...value.deviceIds] }),
      })
    }),
    setGpuDevices: (change) => Effect.gen(function* () {
      const normalizedIds = change.mode === "automatic"
        ? []
        : [...new Set(change.deviceIds.map((id) => id.trim()).filter((id) => id.length > 0))]
      if (change.mode === "custom" && normalizedIds.length === 0) {
        return yield* new ServerSettingsFailed({ message: "Select at least one GPU when using custom GPU selection." })
      }
      const applied = yield* writes.withPermits(1)(Effect.gen(function* () {
        let result: GpuDevicesSettings = { mode: change.mode, deviceIds: normalizedIds }
        if (Option.isSome(icnClient)) {
          const updated = yield* icnClient.value.system.setHardwareDevices({
            payload: { mode: change.mode, deviceIds: Option.some(normalizedIds) },
          }).pipe(
            Effect.mapError((error) => new ServerSettingsFailed({
              message: icnErrorMessage(error, "Magnitude couldn't update GPU selection."),
            })),
          )
          result = { mode: updated.mode, deviceIds: updated.deviceIds }
        }
        yield* config.update((current) => ({
          ...current,
          devices: Option.some({
            mode: result.mode,
            deviceIds: result.mode === "automatic" ? [] : [...result.deviceIds],
          }),
        })).pipe(
          Effect.mapError(() => new ServerSettingsFailed({
            message: "GPU selection could not be saved. Check access to the Magnitude configuration and try again.",
          })),
        )
        if (Option.isSome(icnClient) && Option.isSome(localHardware)) {
          yield* localHardware.value.refresh
        }
        return result
      }))
      yield* poke(Configuration.getGpuDevices._tag)
      yield* poke(Models.getLocalEnvironment._tag)
      return applied
    }),
    memoryLimits: Effect.gen(function* () {
      const fromIcnLimit = (limit: {
        readonly maxBytes: Option.Option<number>
        readonly reserveBytes: Option.Option<number>
      }): StoreMemoryLimit | undefined => {
        const maxBytes = Option.getOrUndefined(limit.maxBytes)
        const reserveBytes = Option.getOrUndefined(limit.reserveBytes)
        if (maxBytes === undefined && (reserveBytes === undefined || reserveBytes <= 0)) return undefined
        return {
          ...(maxBytes !== undefined ? { maxBytes } : {}),
          ...(reserveBytes !== undefined && reserveBytes > 0 ? { reserveBytes } : {}),
        }
      }
      if (Option.isSome(icnClient)) {
        const current = yield* icnClient.value.system.getHardwareMemoryLimits({}).pipe(
          Effect.mapError((error) => new ServerSettingsFailed({
            message: icnErrorMessage(error, "Magnitude couldn't read the active memory limits."),
          })),
        )
        const hostLimit = Option.match(current.host, { onNone: () => undefined, onSome: fromIcnLimit })
        const vramLimit = Option.match(current.vram, { onNone: () => undefined, onSome: fromIcnLimit })
        const devicesRecord = Option.match(current.devices, {
          onNone: () => undefined,
          onSome: (record) => {
            const entries = Object.entries(record)
              .map(([key, val]) => [key, fromIcnLimit(val)] as const)
              .filter((entry): entry is readonly [string, StoreMemoryLimit] => entry[1] !== undefined)
            return entries.length > 0 ? Object.fromEntries(entries) : undefined
          },
        })
        return Option.getOrElse(
          normalizeMemoryLimitsConfig({
            ...(hostLimit !== undefined ? { host: hostLimit } : {}),
            ...(vramLimit !== undefined ? { vram: vramLimit } : {}),
            ...(devicesRecord !== undefined ? { devices: devicesRecord } : {}),
          }),
          (): MemoryLimitsSettings => ({}),
        )
      }
      const saved = yield* readStructuredFile(storage.paths.configFile, MagnitudeConfigSchema.pick("memoryLimits")).pipe(
        Effect.provideService(FileSystem.FileSystem, fs),
        Effect.map((result) => result._tag === "Present" ? result.value.memoryLimits : Option.none()),
        Effect.mapError(() => new ServerSettingsFailed({ message: "The saved memory limits could not be read." })),
      )
      return Option.getOrElse(
        Option.flatMap(saved, normalizeMemoryLimitsConfig),
        (): MemoryLimitsSettings => ({}),
      )
    }),
    setMemoryLimits: (change) => Effect.gen(function* () {
      const normalized = normalizeMemoryLimitsConfig(change)
      const toIcnLimit = (limit: StoreMemoryLimit) => ({
        maxBytes: Option.fromNullable(limit.maxBytes),
        reserveBytes: Option.fromNullable(limit.reserveBytes),
      })
      const fromIcnLimit = (limit: {
        readonly maxBytes: Option.Option<number>
        readonly reserveBytes: Option.Option<number>
      }): StoreMemoryLimit | undefined => {
        const maxBytes = Option.getOrUndefined(limit.maxBytes)
        const reserveBytes = Option.getOrUndefined(limit.reserveBytes)
        if (maxBytes === undefined && (reserveBytes === undefined || reserveBytes <= 0)) return undefined
        return {
          ...(maxBytes !== undefined ? { maxBytes } : {}),
          ...(reserveBytes !== undefined && reserveBytes > 0 ? { reserveBytes } : {}),
        }
      }
      const applied = yield* writes.withPermits(1)(Effect.gen(function* () {
        let nextNormalized = normalized
        if (Option.isSome(icnClient)) {
          const raw = Option.getOrUndefined(normalized)
          const updated = yield* icnClient.value.system.setHardwareMemoryLimits({
            payload: {
              host: raw?.host !== undefined ? Option.some(toIcnLimit(raw.host)) : Option.none(),
              vram: raw?.vram !== undefined ? Option.some(toIcnLimit(raw.vram)) : Option.none(),
              devices: raw?.devices !== undefined && Object.keys(raw.devices).length > 0
                ? Option.some(Object.fromEntries(
                    Object.entries(raw.devices).map(([key, val]) => [key, toIcnLimit(val)]),
                  ))
                : Option.none(),
            },
          }).pipe(
            Effect.mapError((error) => new ServerSettingsFailed({
              message: icnErrorMessage(error, "Magnitude couldn't update memory limits."),
            })),
          )
          const hostLimit = Option.match(updated.host, { onNone: () => undefined, onSome: fromIcnLimit })
          const vramLimit = Option.match(updated.vram, { onNone: () => undefined, onSome: fromIcnLimit })
          const devicesRecord = Option.match(updated.devices, {
            onNone: () => undefined,
            onSome: (record) => {
              const entries = Object.entries(record)
                .map(([key, val]) => [key, fromIcnLimit(val)] as const)
                .filter((entry): entry is readonly [string, StoreMemoryLimit] => entry[1] !== undefined)
              return entries.length > 0 ? Object.fromEntries(entries) : undefined
            },
          })
          nextNormalized = normalizeMemoryLimitsConfig({
            ...(hostLimit !== undefined ? { host: hostLimit } : {}),
            ...(vramLimit !== undefined ? { vram: vramLimit } : {}),
            ...(devicesRecord !== undefined ? { devices: devicesRecord } : {}),
          })
        }
        yield* Effect.uninterruptible(Effect.gen(function* () {
          yield* config.update((current) => ({
            ...current,
            memoryLimits: nextNormalized,
          })).pipe(
            Effect.mapError(() => new ServerSettingsFailed({
              message: "Memory limits could not be saved. Check access to the Magnitude configuration and try again.",
            })),
          )
          if (Option.isSome(icnClient) && Option.isSome(localHardware)) {
            yield* localHardware.value.refresh
          }
        }))
        return Option.getOrElse(nextNormalized, (): MemoryLimitsSettings => ({}))
      }))
      yield* poke(Configuration.getMemoryLimits._tag)
      yield* poke(Models.getLocalEnvironment._tag)
      return applied
    }),
    browseDirectories: (path) => Effect.gen(function* () {
      const target = normalize(Option.getOrElse(path, () => homedir()))
      if (!isAbsolute(target)) return yield* new ServerSettingsFailed({ message: "Choose a full folder path." })
      const names = yield* fs.readDirectory(target).pipe(Effect.mapError(() => new ServerSettingsFailed({ message: "This folder can't be opened. Check that it exists and that Magnitude can read it." })))
      const entries = yield* Effect.forEach(names.filter(name => !name.startsWith(".")), name => {
        const child = join(target, name)
        return fs.stat(child).pipe(
          Effect.map((info): Option.Option<{ readonly name: string; readonly path: string }> =>
            info.type === "Directory" ? Option.some({ name, path: child }) : Option.none()),
          Effect.orElseSucceed(() => Option.none<never>()),
        )
      }, { concurrency: 16 })
      const present = entries.flatMap(entry => Option.isSome(entry) ? [entry.value] : [])
      const byName = (a: { readonly name: string }, b: { readonly name: string }) => a.name.localeCompare(b.name, undefined, { numeric: true, sensitivity: "base" })
      const root = parse(target).root
      return {
        path: target,
        parent: target === root ? Option.none() : Option.some(dirname(target)),
        directories: present.sort(byName),
      }
    }),
    networkAccess: readNetwork.pipe(
      Effect.map((saved): NetworkAccessSettings => {
        const effective = containerNetworkConfig(host.container, saved)
        const resolved = Option.isNone(effective) ? LOOPBACK_ONLY : resolveNetworkAccess(effective)
        const current = networkBase(effective)
        const interfaces = listNetworkInterfaces()
        return {
          enabled: current.enabled,
          bind: Option.fromNullable(current.bind),
          requireApiKey: current.requireApiKey,
          remoteApp: current.remoteApp === true,
          apiKey: Option.fromNullable(current.apiKey),
          interfaces,
          port: host.port,
          tls: Option.isSome(host.activeNetwork.tls),
          reachableAddresses: servedAddresses(host.activeNetwork, interfaces),
          pending: !networkAccessEquals(resolved, host.activeNetwork),
          warning: Option.orElse(resolved.warning, () => host.activeNetwork.warning),
          container: Option.isSome(host.container),
        }
      }),
      Effect.mapError(() => new ServerSettingsFailed({ message: "The saved network access settings could not be read. Network access is off." })),
    ),
    setNetworkAccess: change => Effect.gen(function* () {
      yield* containerManaged
      if (Option.isSome(change.bind) && change.bind.value._tag === "Address" && isIP(change.bind.value.address) === 0) {
        return yield* new ServerSettingsFailed({ message: "Choose an address from the list, or all interfaces." })
      }
      yield* writes.withPermits(1)(writeNetwork(current => {
        const existing = networkBase(current)
        const enabled = Option.getOrElse(change.enabled, () => existing.enabled)
        const bind = Option.match(change.bind, {
          onNone: () => existing.bind,
          onSome: value => value._tag === "Address" ? value.address : undefined,
        })
        const remoteApp = Option.getOrElse(change.remoteApp, () => existing.remoteApp)
        return {
          ...existing,
          enabled,
          bind,
          requireApiKey: Option.getOrElse(change.requireApiKey, () => existing.requireApiKey),
          ...(remoteApp !== undefined ? { remoteApp } : {}),
          apiKey: existing.apiKey ?? (enabled ? generateApiKey() : undefined),
        }
      }))
      yield* poke(Configuration.getNetworkAccess._tag)
    }),
    regenerateNetworkApiKey: containerManaged.pipe(Effect.zipRight(writes.withPermits(1)(writeNetwork(current => ({ ...networkBase(current), apiKey: generateApiKey() }))).pipe(
      Effect.zipRight(poke(Configuration.getNetworkAccess._tag)),
    ))),
    machine,
    defaultChatMode: readStructuredFile(storage.paths.configFile, MagnitudeConfigSchema.pick("defaultChatMode")).pipe(
      Effect.provideService(FileSystem.FileSystem, fs),
      Effect.flatMap(result => result._tag === "Invalid" ? Effect.fail(result.error)
        : Effect.succeed(result._tag === "Missing" ? emptySessionConfig.mode : Option.getOrElse(result.value.defaultChatMode, () => emptySessionConfig.mode))),
      Effect.mapError(() => new ServerSettingsFailed({ message: "Couldn’t read default permissions. Check defaultChatMode in config.json." })),
    ),
    setDefaultChatMode: mode => writes.withPermits(1)(config.update(current => ({ ...current, defaultChatMode: Option.some(mode) }))).pipe(
      Effect.mapError(() => new ServerSettingsFailed({ message: "Couldn’t save default permissions. Check access to config.json." })),
      Effect.zipRight(poke(Configuration.getDefaultChatMode._tag)),
    ),
    maxToolCallsPerTurn: readMaxToolCallsPerTurn(storage.paths.configFile).pipe(
      Effect.provideService(FileSystem.FileSystem, fs),
      Effect.map((maxToolCallsPerTurn): MaxToolCallsPerTurnSettings => ({ maxToolCallsPerTurn })),
      Effect.mapError(() => new ServerSettingsFailed({
        message: "The saved tool-call limit could not be read. Using 100 tool calls per turn.",
      })),
    ),
    setMaxToolCallsPerTurn: (maxToolCallsPerTurn) => Effect.gen(function* () {
      yield* writes.withPermits(1)(config.update((current) => ({
        ...current,
        maxToolCallsPerTurn: Option.some(maxToolCallsPerTurn),
      }))).pipe(
        Effect.mapError(() => new ServerSettingsFailed({
          message: "The tool-call limit could not be saved. Check access to the Magnitude configuration and try again.",
        })),
      )
      yield* poke(Configuration.getMaxToolCallsPerTurn._tag)
      return { maxToolCallsPerTurn } satisfies MaxToolCallsPerTurnSettings
    }),
    chatInstructions: readAgentPromptSettings(storage.paths.configFile).pipe(
      Effect.provideService(FileSystem.FileSystem, fs),
      Effect.map((prompt): ChatInstructionsSettings => ({
        instructions: prompt.instructions,
        hasSystemPromptOverride: Option.isSome(prompt.systemPrompt),
      })),
      Effect.mapError(() => new ServerSettingsFailed({
        message: "The saved custom instructions could not be read.",
      })),
    ),
    setChatInstructions: (instructions) => Effect.gen(function* () {
      const normalized = normalizeChatPrompt(Option.getOrUndefined(instructions))
      const updated = yield* writes.withPermits(1)(config.update((current) => ({
        ...current,
        chatInstructions: normalized,
      }))).pipe(
        Effect.mapError(() => new ServerSettingsFailed({
          message: "Custom instructions could not be saved. Check access to the Magnitude configuration and try again.",
        })),
      )
      yield* poke(Configuration.getChatInstructions._tag)
      return {
        instructions: normalized,
        hasSystemPromptOverride: Option.isSome(Option.flatMap(updated.chatSystemPrompt, normalizeChatPrompt)),
      } satisfies ChatInstructionsSettings
    }),
    chatFontSize: readChatFontSize(storage.paths.configFile).pipe(
      Effect.provideService(FileSystem.FileSystem, fs),
      Effect.map((chatFontSize): ChatFontSizeSettings => ({ chatFontSize })),
      Effect.mapError(() => new ServerSettingsFailed({
        message: "The saved text size could not be read. Using Default text size.",
      })),
    ),
    setChatFontSize: (chatFontSize) => Effect.gen(function* () {
      yield* writes.withPermits(1)(config.update((current) => ({
        ...current,
        chatFontSize: Option.some(chatFontSize),
      }))).pipe(
        Effect.mapError(() => new ServerSettingsFailed({
          message: "Text size could not be saved. Check access to the Magnitude configuration and try again.",
        })),
      )
      yield* poke(Configuration.getChatFontSize._tag)
      return { chatFontSize } satisfies ChatFontSizeSettings
    }),
    onboarding: readOnboarding,
    completeOnboarding: writes.withPermits(1)(config.update(current => ({ ...current, onboarding: Option.some("Completed" as const) }))).pipe(
      Effect.mapError(() => new ServerSettingsFailed({ message: "Onboarding could not be saved. Check access to the Magnitude configuration and try again." })),
      Effect.zipRight(poke(Configuration.getOnboarding._tag)),
    ),
    recentMentions: readStructuredFile(storage.paths.configFile, MagnitudeConfigSchema.pick("recentMentions")).pipe(
      Effect.provideService(FileSystem.FileSystem, fs),
      Effect.flatMap(result => result._tag === "Invalid" ? Effect.fail(result.error) : Effect.succeed(result._tag === "Missing" ? [] as ReadonlyArray<string> : Option.getOrElse(result.value.recentMentions, () => [] as ReadonlyArray<string>))),
      Effect.mapError(() => new ServerSettingsFailed({ message: "Recent mentions could not be read. Check access to the Magnitude configuration and try again." })),
    ),
    recordMentions: (paths: ReadonlyArray<string>) => paths.length === 0 ? Effect.void : writes.withPermits(1)(config.update((saved) => {
      const previous = Option.getOrElse(saved.recentMentions, () => [] as ReadonlyArray<string>)
      return { ...saved, recentMentions: Option.some([...new Set([...[...paths].reverse(), ...previous])].slice(0, 64)) }
    })).pipe(
      Effect.mapError(() => new ServerSettingsFailed({ message: "Recent mentions could not be saved. Check access to the Magnitude configuration and try again." })),
      Effect.zipRight(poke(Files.searchMentions._tag)),
    ),
  })
}))

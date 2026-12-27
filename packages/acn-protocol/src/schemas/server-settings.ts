import { Schema } from "effect"
import { MaxToolCallsPerTurn } from "./agent-event"
import { DirectoryPathSchema } from "./paths"

const optional = <A, I, R>(schema: Schema.Schema<A, I, R>) => Schema.optionalWith(schema, { as: "Option", exact: true })

/** Where downloaded models are stored. The engine reads the folder once when the service starts. */
export const ModelStorageSettings = Schema.Struct({
  active: Schema.String,
  path: Schema.String,
  source: Schema.Literal("Default", "Configured"),
  defaultPath: Schema.String,
  warning: optional(Schema.String),
})
export type ModelStorageSettings = typeof ModelStorageSettings.Type

export const ModelStorageChange = Schema.Struct({ path: optional(Schema.String) })
export type ModelStorageChange = typeof ModelStorageChange.Type

export const DirectoryEntry = Schema.Struct({ name: Schema.String, path: Schema.String })
export const DirectoryListing = Schema.Struct({
  path: Schema.String,
  parent: optional(Schema.String),
  directories: Schema.Array(DirectoryEntry),
})
export type DirectoryListing = typeof DirectoryListing.Type

export const NetworkInterfaceAddress = Schema.Struct({
  name: Schema.String,
  address: Schema.String,
  kind: Schema.Literal("lan", "tailscale", "virtual"),
})
export type NetworkInterfaceAddress = typeof NetworkInterfaceAddress.Type

/**
 * The saved network access settings beside what the running service serves. `reachableAddresses` are the
 * addresses other devices can use now; `pending` means the saved settings apply only after a restart.
 * `container`: a container runs the service, and its environment and config.json set network access, not Settings.
 */
export const NetworkAccessSettings = Schema.Struct({
  enabled: Schema.Boolean,
  bind: optional(Schema.String),
  requireApiKey: Schema.Boolean,
  remoteApp: Schema.Boolean,
  apiKey: optional(Schema.String),
  interfaces: Schema.Array(NetworkInterfaceAddress),
  port: Schema.Int,
  tls: Schema.Boolean,
  reachableAddresses: Schema.Array(Schema.String),
  pending: Schema.Boolean,
  warning: optional(Schema.String),
  container: Schema.Boolean,
})
export type NetworkAccessSettings = typeof NetworkAccessSettings.Type

/** Whether first-run onboarding has been finished; absent from configuration means `Pending`. */
export const Onboarding = Schema.Literal("Pending", "Completed")
export type Onboarding = typeof Onboarding.Type
export const OnboardingSettings = Schema.Struct({ onboarding: Onboarding })
export type OnboardingSettings = typeof OnboardingSettings.Type

/** All interfaces, or one IP address of the machine running Magnitude. */
export const NetworkBind = Schema.Union(
  Schema.TaggedStruct("AllInterfaces", {}),
  Schema.TaggedStruct("Address", { address: Schema.String }),
)
export type NetworkBind = typeof NetworkBind.Type
export const NetworkAccessChange = Schema.Struct({
  enabled: optional(Schema.Boolean),
  bind: optional(NetworkBind),
  requireApiKey: optional(Schema.Boolean),
  remoteApp: optional(Schema.Boolean),
})
export type NetworkAccessChange = typeof NetworkAccessChange.Type

/** The machine running Magnitude: its OS and home folder, for commands and folder paths. */
export const ServerMachine = Schema.Struct({
  platform: Schema.String,
  homeDirectory: DirectoryPathSchema,
})
export type ServerMachine = typeof ServerMachine.Type

/** Active GPU selection mode on the inference host. */
export const GpuDeviceMode = Schema.Literal("automatic", "custom")
export type GpuDeviceMode = typeof GpuDeviceMode.Type

/** Active GPU device selection on the inference host. */
export const GpuDevicesSettings = Schema.Struct({
  mode: GpuDeviceMode,
  deviceIds: Schema.Array(Schema.String),
})
export type GpuDevicesSettings = typeof GpuDevicesSettings.Type

export const GpuDevicesChange = Schema.Struct({
  mode: GpuDeviceMode,
  deviceIds: Schema.optionalWith(Schema.Array(Schema.String), { default: () => [] }),
})
export type GpuDevicesChange = typeof GpuDevicesChange.Type

/** Minutes a loaded model stays loaded without requests, or `null` to never unload automatically. */
export const ModelIdleTimeoutMinutes = Schema.NullOr(Schema.Int.pipe(Schema.between(1, 65_535)))
export type ModelIdleTimeoutMinutes = typeof ModelIdleTimeoutMinutes.Type

export const ModelIdleTimeoutSettings = Schema.Struct({
  minutes: ModelIdleTimeoutMinutes,
})
export type ModelIdleTimeoutSettings = typeof ModelIdleTimeoutSettings.Type

export const ModelIdleTimeoutChange = Schema.Struct({
  minutes: ModelIdleTimeoutMinutes,
})
export type ModelIdleTimeoutChange = typeof ModelIdleTimeoutChange.Type

export const MaxToolCallsPerTurnSettings = Schema.Struct({
  maxToolCallsPerTurn: MaxToolCallsPerTurn,
})
export type MaxToolCallsPerTurnSettings = typeof MaxToolCallsPerTurnSettings.Type

export const MaxToolCallsPerTurnChange = Schema.Struct({
  maxToolCallsPerTurn: MaxToolCallsPerTurn,
})
export type MaxToolCallsPerTurnChange = typeof MaxToolCallsPerTurnChange.Type

/** Maximum character length for `chatInstructions` and `chatSystemPrompt`. */
export const MAX_CHAT_PROMPT_LENGTH = 65_536

export const ChatPromptText = Schema.String.pipe(Schema.maxLength(MAX_CHAT_PROMPT_LENGTH))
export type ChatPromptText = typeof ChatPromptText.Type

export const ChatInstructionsSettings = Schema.Struct({
  instructions: optional(ChatPromptText),
  hasSystemPromptOverride: Schema.Boolean,
})
export type ChatInstructionsSettings = typeof ChatInstructionsSettings.Type

export const ChatInstructionsChange = Schema.Struct({
  instructions: optional(ChatPromptText),
})
export type ChatInstructionsChange = typeof ChatInstructionsChange.Type

const NonNegativeSafeInt = Schema.Number.pipe(
  Schema.int(),
  Schema.nonNegative(),
  Schema.lessThanOrEqualTo(Number.MAX_SAFE_INTEGER),
)

/** Per-store memory ceiling and optional OS reserve. Absent fields mean automatic. */
export const StoreMemoryLimit = Schema.Struct({
  maxBytes: Schema.optional(NonNegativeSafeInt),
  reserveBytes: Schema.optional(NonNegativeSafeInt),
})
export type StoreMemoryLimit = typeof StoreMemoryLimit.Type

/** Active configured memory limits on the inference host. Empty object means automatic. */
export const MemoryLimitsSettings = Schema.Struct({
  host: Schema.optional(StoreMemoryLimit),
  vram: Schema.optional(StoreMemoryLimit),
  devices: Schema.optional(Schema.Record({ key: Schema.String, value: StoreMemoryLimit })),
})
export type MemoryLimitsSettings = typeof MemoryLimitsSettings.Type

export const MemoryLimitsChange = MemoryLimitsSettings
export type MemoryLimitsChange = typeof MemoryLimitsChange.Type

export class ServerSettingsFailed extends Schema.TaggedError<ServerSettingsFailed>()("ServerSettingsFailed", {
  message: Schema.String,
}) {}

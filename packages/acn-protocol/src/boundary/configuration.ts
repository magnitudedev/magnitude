import { Rpc } from "@effect/rpc"
import { atMostOnce, replaySafe } from "../transport/recovery"
import { Schema } from "effect"
import { AgentMode } from "../schemas/agent-event"
import {
  ChatFontSizeChange,
  ChatFontSizeSettings,
  ChatInstructionsChange,
  ChatInstructionsSettings,
  DirectoryListing,
  GpuDevicesChange,
  GpuDevicesSettings,
  MaxToolCallsPerTurnChange,
  MaxToolCallsPerTurnSettings,
  MemoryLimitsChange,
  MemoryLimitsSettings,
  ModelIdleTimeoutChange,
  ModelIdleTimeoutSettings,
  ModelStorageChange,
  ModelStorageSettings,
  NetworkAccessChange,
  NetworkAccessSettings,
  OnboardingSettings,
  ServerMachine,
  ServerSettingsFailed,
} from "../schemas/server-settings"

const GetModelStorage = Rpc.make("GetModelStorage", {
  payload: Schema.Struct({}),
  success: ModelStorageSettings,
  error: ServerSettingsFailed,
}).pipe(replaySafe)

/** Saves the folder the engine uses after the next service start; `None` restores the default. */
const SetModelStorage = Rpc.make("SetModelStorage", {
  payload: ModelStorageChange,
  success: Schema.Struct({}),
  error: ServerSettingsFailed,
}).pipe(atMostOnce)

/** Child directories on the machine running Magnitude, for choosing a model folder. */
const BrowseDirectories = Rpc.make("BrowseDirectories", {
  payload: Schema.Struct({
    path: Schema.optionalWith(Schema.String, { as: "Option", exact: true }),
  }),
  success: DirectoryListing,
  error: ServerSettingsFailed,
}).pipe(replaySafe)

const GetNetworkAccess = Rpc.make("GetNetworkAccess", {
  payload: Schema.Struct({}),
  success: NetworkAccessSettings,
  error: ServerSettingsFailed,
}).pipe(replaySafe)

const SetNetworkAccess = Rpc.make("SetNetworkAccess", {
  payload: NetworkAccessChange,
  success: Schema.Struct({}),
  error: ServerSettingsFailed,
}).pipe(atMostOnce)

const RegenerateNetworkApiKey = Rpc.make("RegenerateNetworkApiKey", {
  payload: Schema.Struct({}),
  success: Schema.Struct({}),
  error: ServerSettingsFailed,
}).pipe(atMostOnce)

const GetServerMachine = Rpc.make("GetServerMachine", {
  payload: Schema.Struct({}),
  success: ServerMachine,
}).pipe(replaySafe)

const GetDefaultChatMode = Rpc.make("GetDefaultChatMode", {
  payload: Schema.Struct({}),
  success: AgentMode,
  error: ServerSettingsFailed,
}).pipe(replaySafe)

const SetDefaultChatMode = Rpc.make("SetDefaultChatMode", {
  payload: Schema.Struct({ mode: AgentMode }),
  success: Schema.Struct({}),
  error: ServerSettingsFailed,
}).pipe(atMostOnce)

const GetMaxToolCallsPerTurn = Rpc.make("GetMaxToolCallsPerTurn", {
  payload: Schema.Struct({}),
  success: MaxToolCallsPerTurnSettings,
  error: ServerSettingsFailed,
}).pipe(replaySafe)

/** Updates how many tool calls an agent turn runs before pausing for the user (`null` = unlimited). */
const SetMaxToolCallsPerTurn = Rpc.make("SetMaxToolCallsPerTurn", {
  payload: MaxToolCallsPerTurnChange,
  success: MaxToolCallsPerTurnSettings,
  error: ServerSettingsFailed,
}).pipe(atMostOnce)

const GetChatInstructions = Rpc.make("GetChatInstructions", {
  payload: Schema.Struct({}),
  success: ChatInstructionsSettings,
  error: ServerSettingsFailed,
}).pipe(replaySafe)

/** Updates additive custom instructions appended to Magnitude's system prompt in Chat (`None` clears). */
const SetChatInstructions = Rpc.make("SetChatInstructions", {
  payload: ChatInstructionsChange,
  success: ChatInstructionsSettings,
  error: ServerSettingsFailed,
}).pipe(atMostOnce)

const GetChatFontSize = Rpc.make("GetChatFontSize", {
  payload: Schema.Struct({}),
  success: ChatFontSizeSettings,
  error: ServerSettingsFailed,
}).pipe(replaySafe)

/** Updates the chat reading text size preset persisted in `config.json`. */
const SetChatFontSize = Rpc.make("SetChatFontSize", {
  payload: ChatFontSizeChange,
  success: ChatFontSizeSettings,
  error: ServerSettingsFailed,
}).pipe(atMostOnce)

const GetOnboarding = Rpc.make("GetOnboarding", {
  payload: Schema.Struct({}),
  success: OnboardingSettings,
  error: ServerSettingsFailed,
}).pipe(replaySafe)

/** Marks first-run onboarding finished; completing it again changes nothing. */
const CompleteOnboarding = Rpc.make("CompleteOnboarding", {
  payload: Schema.Struct({}),
  success: Schema.Struct({}),
  error: ServerSettingsFailed,
}).pipe(replaySafe)

const GetGpuDevices = Rpc.make("GetGpuDevices", {
  payload: Schema.Struct({}),
  success: GpuDevicesSettings,
  error: ServerSettingsFailed,
}).pipe(replaySafe)

/** Updates which GPUs the inference engine pools without restarting the service. */
const SetGpuDevices = Rpc.make("SetGpuDevices", {
  payload: GpuDevicesChange,
  success: GpuDevicesSettings,
  error: ServerSettingsFailed,
}).pipe(atMostOnce)

const GetModelIdleTimeout = Rpc.make("GetModelIdleTimeout", {
  payload: Schema.Struct({}),
  success: ModelIdleTimeoutSettings,
  error: ServerSettingsFailed,
}).pipe(replaySafe)

/** Updates how long a loaded model stays loaded without requests, applying immediately without restarting. */
const SetModelIdleTimeout = Rpc.make("SetModelIdleTimeout", {
  payload: ModelIdleTimeoutChange,
  success: ModelIdleTimeoutSettings,
  error: ServerSettingsFailed,
}).pipe(atMostOnce)

const GetMemoryLimits = Rpc.make("GetMemoryLimits", {
  payload: Schema.Struct({}),
  success: MemoryLimitsSettings,
  error: ServerSettingsFailed,
}).pipe(replaySafe)

/** Updates RAM and VRAM memory limits on the inference host without restarting the service. */
const SetMemoryLimits = Rpc.make("SetMemoryLimits", {
  payload: MemoryLimitsChange,
  success: MemoryLimitsSettings,
  error: ServerSettingsFailed,
}).pipe(atMostOnce)

export const Configuration = {
  getModelStorage: GetModelStorage,
  setModelStorage: SetModelStorage,
  getModelIdleTimeout: GetModelIdleTimeout,
  setModelIdleTimeout: SetModelIdleTimeout,
  getGpuDevices: GetGpuDevices,
  setGpuDevices: SetGpuDevices,
  getMemoryLimits: GetMemoryLimits,
  setMemoryLimits: SetMemoryLimits,
  browseDirectories: BrowseDirectories,
  getNetworkAccess: GetNetworkAccess,
  setNetworkAccess: SetNetworkAccess,
  regenerateNetworkApiKey: RegenerateNetworkApiKey,
  getServerMachine: GetServerMachine,
  getDefaultChatMode: GetDefaultChatMode,
  setDefaultChatMode: SetDefaultChatMode,
  getMaxToolCallsPerTurn: GetMaxToolCallsPerTurn,
  setMaxToolCallsPerTurn: SetMaxToolCallsPerTurn,
  getChatInstructions: GetChatInstructions,
  setChatInstructions: SetChatInstructions,
  getChatFontSize: GetChatFontSize,
  setChatFontSize: SetChatFontSize,
  getOnboarding: GetOnboarding,
  completeOnboarding: CompleteOnboarding,
}

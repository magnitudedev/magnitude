import { AgentMode, MaxToolCallsPerTurn } from '@magnitudedev/acn-protocol/schemas/agent-event'
import {
  CHAT_FONT_SIZES,
  ChatFontSize,
  ChatPromptText,
  DEFAULT_CHAT_FONT_SIZE,
  DEFAULT_UI_ZOOM,
  MAX_CHAT_PROMPT_LENGTH,
  MAX_UI_ZOOM,
  MIN_UI_ZOOM,
  UI_ZOOM_LEVELS,
  AccentHue,
  UiZoom,
  formatUiZoomPercent,
  snapUiZoom,
  stepUiZoom,
} from '@magnitudedev/acn-protocol/schemas/server-settings'
import { Option, Schema } from 'effect'
import { CustomModelsConfigSchema } from './custom-models'

export {
  CHAT_FONT_SIZES,
  ChatFontSize,
  DEFAULT_CHAT_FONT_SIZE,
  DEFAULT_UI_ZOOM,
  MAX_CHAT_PROMPT_LENGTH,
  MAX_UI_ZOOM,
  MIN_UI_ZOOM,
  UI_ZOOM_LEVELS,
  UiZoom,
  formatUiZoomPercent,
  snapUiZoom,
  stepUiZoom,
}

/**
 * Normalizes a configured chat prompt (`chatInstructions` or `chatSystemPrompt`).
 * Trims surrounding whitespace and returns `Option.none()` for empty or whitespace-only text
 * so `config.json` omits the key when unset.
 */
export function normalizeChatPrompt(value: string | undefined | null): Option.Option<string> {
  if (value === undefined || value === null) return Option.none()
  const trimmed = value.trim()
  return trimmed.length === 0 ? Option.none() : Option.some(trimmed)
}

const NullableOptional = <A, I, R>(schema: Schema.Schema<A, I, R>) =>
  Schema.optionalWith(Schema.NullishOr(schema), {
    default: (): A | null => null,
  })

export const ContextLimitPolicySchema = Schema.Struct({
  softCapRatio: Schema.optional(Schema.Number),
  softCapMaxTokens: NullableOptional(Schema.Number),
})
export interface ContextLimitPolicy extends Omit<Schema.Schema.Type<typeof ContextLimitPolicySchema>, 'softCapMaxTokens'> {
  softCapMaxTokens: number | null
}

const SerializableOptional = <A, I, R>(schema: Schema.Schema<A, I, R>) =>
  Schema.optionalWith(schema, { as: 'Option', exact: true } as const)

export const NetworkAccessConfigSchema = Schema.Struct({
  enabled: Schema.optionalWith(Schema.Boolean, { default: () => false }),
  bind: Schema.optional(Schema.NonEmptyTrimmedString),
  port: Schema.optional(Schema.Int.pipe(Schema.between(1, 65535))),
  apiKey: Schema.optional(Schema.NonEmptyTrimmedString),
  requireApiKey: Schema.optionalWith(Schema.Boolean, { default: () => true }),
  remoteApp: Schema.optional(Schema.Boolean),
  allowedHosts: Schema.optionalWith(Schema.Array(Schema.NonEmptyTrimmedString), { default: () => [] }),
  tls: Schema.optional(Schema.Struct({
    certificate: Schema.NonEmptyTrimmedString,
    key: Schema.NonEmptyTrimmedString,
  })),
})
export type NetworkAccessConfig = Schema.Schema.Type<typeof NetworkAccessConfigSchema>

/**
 * Each model's saved chat defaults by serving model ID. Entries are kept as written and decoded one
 * at a time by their reader, so an entry a later version can't read never makes the file unreadable.
 */
export const ChatModelDefaultsConfigSchema = Schema.Record({ key: Schema.String, value: Schema.Unknown })

export const GpuDevicesConfigSchema = Schema.Struct({
  mode: Schema.Literal("automatic", "custom"),
  deviceIds: Schema.optionalWith(Schema.Array(Schema.NonEmptyTrimmedString), { default: () => [] }),
})
export type GpuDevicesConfig = Schema.Schema.Type<typeof GpuDevicesConfigSchema>

const NonNegativeSafeInt = Schema.Number.pipe(
  Schema.int(),
  Schema.nonNegative(),
  Schema.lessThanOrEqualTo(Number.MAX_SAFE_INTEGER),
)

export const StoreMemoryLimitConfigSchema = Schema.Struct({
  maxBytes: Schema.optional(NonNegativeSafeInt),
  reserveBytes: Schema.optional(NonNegativeSafeInt),
})
export type StoreMemoryLimitConfig = Schema.Schema.Type<typeof StoreMemoryLimitConfigSchema>

export const MemoryLimitsConfigSchema = Schema.Struct({
  host: Schema.optional(StoreMemoryLimitConfigSchema),
  vram: Schema.optional(StoreMemoryLimitConfigSchema),
  devices: Schema.optional(
    Schema.Record({
      key: Schema.NonEmptyTrimmedString,
      value: StoreMemoryLimitConfigSchema,
    }),
  ),
})
export type MemoryLimitsConfig = Schema.Schema.Type<typeof MemoryLimitsConfigSchema>

const normalizeStoreMemoryLimit = (
  limit: StoreMemoryLimitConfig | undefined,
): StoreMemoryLimitConfig | undefined => {
  if (!limit) return undefined
  const maxBytes = limit.maxBytes !== undefined ? Math.trunc(limit.maxBytes) : undefined
  const reserveBytes = limit.reserveBytes !== undefined && limit.reserveBytes > 0
    ? Math.trunc(limit.reserveBytes)
    : undefined
  if (maxBytes === undefined && reserveBytes === undefined) return undefined
  return {
    ...(maxBytes !== undefined ? { maxBytes } : {}),
    ...(reserveBytes !== undefined ? { reserveBytes } : {}),
  }
}

/**
 * Strips empty entries and returns `Option.none()` when no limits are set, so
 * `config.json` omits `memoryLimits` entirely in automatic mode (100% no-op).
 */
export function normalizeMemoryLimitsConfig(
  limits: MemoryLimitsConfig | undefined | null,
): Option.Option<MemoryLimitsConfig> {
  if (!limits) return Option.none()
  const host = normalizeStoreMemoryLimit(limits.host)
  const vram = normalizeStoreMemoryLimit(limits.vram)
  const deviceEntries = Object.entries(limits.devices ?? {})
    .map(([key, value]) => [key.trim(), normalizeStoreMemoryLimit(value)] as const)
    .filter((entry): entry is readonly [string, StoreMemoryLimitConfig] =>
      entry[0].length > 0 && entry[1] !== undefined,
    )
    .sort(([a], [b]) => a.localeCompare(b))
  const devices = deviceEntries.length > 0 ? Object.fromEntries(deviceEntries) : undefined
  if (!host && !vram && !devices) return Option.none()
  return Option.some({
    ...(host ? { host } : {}),
    ...(vram ? { vram } : {}),
    ...(devices ? { devices } : {}),
  })
}

const MEMORY_SIZE_PATTERN = /^(\d+(?:\.\d+)?)\s*(b|k|kb|kib|m|mb|mib|g|gb|gib|t|tb|tib)?$/i
const MEMORY_SIZE_UNITS: Readonly<Record<string, number>> = {
  "": 1,
  b: 1,
  k: 1024,
  kb: 1024,
  kib: 1024,
  m: 1024 ** 2,
  mb: 1024 ** 2,
  mib: 1024 ** 2,
  g: 1024 ** 3,
  gb: 1024 ** 3,
  gib: 1024 ** 3,
  t: 1024 ** 4,
  tb: 1024 ** 4,
  tib: 1024 ** 4,
}

/**
 * Parses a human-readable memory size string (e.g. `44G`, `16GiB`, `512M`, `1.5GB`,
 * or raw byte integer `47244640256`) into a non-negative safe integer byte count.
 * Binary (1024-based) units are used for RAM/VRAM limits to match OS & engine GiB/MiB accounting.
 */
export function parseMemorySizeBytes(input: string): Option.Option<number> {
  const trimmed = input.trim()
  if (trimmed.length === 0) return Option.none()
  const match = MEMORY_SIZE_PATTERN.exec(trimmed)
  if (!match) return Option.none()
  const numeric = Number(match[1])
  if (!Number.isFinite(numeric) || numeric < 0) return Option.none()
  const unit = (match[2] ?? "").toLowerCase()
  const multiplier = MEMORY_SIZE_UNITS[unit]
  if (multiplier === undefined) return Option.none()
  const bytes = Math.round(numeric * multiplier)
  if (!Number.isSafeInteger(bytes) || bytes < 0) return Option.none()
  return Option.some(bytes)
}

const SemverVersionSchema = Schema.String.pipe(
  Schema.maxLength(96),
  Schema.pattern(/^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)(?:-[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?$/),
)

export const InferenceConfigSchema = Schema.Struct({
  enginePort: Schema.optional(Schema.Int.pipe(Schema.between(1, 65535))),
})
export type InferenceConfig = Schema.Schema.Type<typeof InferenceConfigSchema>

export const DEFAULT_MODEL_IDLE_TIMEOUT_MINUTES = 60

export const ModelIdleTimeoutMinutesSchema = Schema.NullOr(
  Schema.Int.pipe(Schema.between(1, 65_535)),
)
export type ModelIdleTimeoutMinutes = Schema.Schema.Type<typeof ModelIdleTimeoutMinutesSchema>

/**
 * The user's skill settings: folders they added, built-in folders they switched off, and how each skill is used,
 * by the skill folder's path. A skill without an entry is used as its own file says.
 */
export const SkillsConfigSchema = Schema.Struct({
  addedFolders: Schema.optionalWith(Schema.Array(Schema.Struct({ path: Schema.NonEmptyTrimmedString, enabled: Schema.Boolean })), { default: () => [] }),
  disabledBuiltInFolders: Schema.optionalWith(Schema.Array(Schema.NonEmptyTrimmedString), { default: () => [] }),
  uses: Schema.optionalWith(Schema.Record({ key: Schema.String, value: Schema.Literal("Automatic", "Manual", "Off") }), { default: () => ({}) }),
})
export type SkillsConfig = Schema.Schema.Type<typeof SkillsConfigSchema>

export const MagnitudeConfigSchema = Schema.Struct({
  contextLimits: Schema.optional(ContextLimitPolicySchema),
  autoDownloadUpdates: SerializableOptional(Schema.Boolean),
  pinnedVersion: SerializableOptional(SemverVersionSchema),
  appearance: SerializableOptional(Schema.Literal("system", "light", "dark")),
  accentHue: SerializableOptional(AccentHue),
  uiZoom: SerializableOptional(UiZoom),
  chatFontSize: SerializableOptional(ChatFontSize),
  modelsDirectory: SerializableOptional(Schema.NonEmptyTrimmedString.pipe(Schema.maxLength(4_096))),
  devices: SerializableOptional(GpuDevicesConfigSchema),
  // Minutes a loaded model stays resident without requests; null disables idle unloading, absent means 60.
  modelIdleTimeoutMinutes: SerializableOptional(ModelIdleTimeoutMinutesSchema),
  memoryLimits: SerializableOptional(MemoryLimitsConfigSchema),
  network: SerializableOptional(NetworkAccessConfigSchema),
  inference: SerializableOptional(InferenceConfigSchema),
  models: SerializableOptional(CustomModelsConfigSchema),
  defaultChatMode: SerializableOptional(AgentMode),
  // Maximum tool calls per agent turn before pausing for the user; null disables the limit, absent means 100.
  maxToolCallsPerTurn: SerializableOptional(MaxToolCallsPerTurn),
  // Additive custom instructions appended to Magnitude's system prompt in Chat; absent means none.
  chatInstructions: SerializableOptional(ChatPromptText),
  // Full replacement for Magnitude's base system prompt in Chat (config.json only); absent uses built-in.
  chatSystemPrompt: SerializableOptional(ChatPromptText),
  chatModelDefaults: SerializableOptional(ChatModelDefaultsConfigSchema),
  onboarding: SerializableOptional(Schema.Literal("Pending", "Completed")),
  recentMentions: SerializableOptional(Schema.Array(Schema.String)),
  skills: SerializableOptional(SkillsConfigSchema),
})

export type MagnitudeConfig = Schema.Schema.Type<typeof MagnitudeConfigSchema>

// =============================================================================
// Context limit policy defaults and helpers
// =============================================================================

export const DEFAULT_CONTEXT_LIMIT_POLICY = {
  softCapRatio: 0.9,
  softCapMaxTokens: 200_000,
} as const

export interface ResolvedContextLimitPolicy {
  readonly softCapRatio: number
  readonly softCapMaxTokens: number | null
}

export function resolveContextLimitPolicy(
  config: MagnitudeConfig
): ResolvedContextLimitPolicy {
  return {
    softCapRatio:
      config.contextLimits?.softCapRatio ??
      DEFAULT_CONTEXT_LIMIT_POLICY.softCapRatio,
    softCapMaxTokens: config.contextLimits?.softCapMaxTokens ?? null,
  }
}

export function computeContextLimits(
  hardCap: number,
  policy: ContextLimitPolicy
): { hardCap: number; softCap: number } {
  const softCapRatio =
    policy.softCapRatio ?? DEFAULT_CONTEXT_LIMIT_POLICY.softCapRatio
  const softCapMaxTokens = policy.softCapMaxTokens
  const ratioCap = Math.floor(hardCap * softCapRatio)
  const softCap =
    softCapMaxTokens == null ? ratioCap : Math.min(ratioCap, softCapMaxTokens)

  return { hardCap, softCap }
}

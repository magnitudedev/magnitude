import { Schema } from 'effect'
import { CustomEndpointDeclarationsSchema } from './custom-endpoints'
import { CustomModelsConfigSchema } from './custom-models'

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
  apiKey: Schema.optional(Schema.NonEmptyTrimmedString),
  requireApiKey: Schema.optionalWith(Schema.Boolean, { default: () => true }),
  remoteApp: Schema.optional(Schema.Boolean),
  allowedHosts: Schema.optionalWith(Schema.Array(Schema.NonEmptyTrimmedString), { default: () => [] }),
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

export const MagnitudeConfigSchema = Schema.Struct({
  contextLimits: Schema.optional(ContextLimitPolicySchema),
  providers: SerializableOptional(CustomEndpointDeclarationsSchema),
  autoDownloadUpdates: SerializableOptional(Schema.Boolean),
  pinnedVersion: SerializableOptional(SemverVersionSchema),
  appearance: SerializableOptional(Schema.Literal("system", "light", "dark")),
  modelsDirectory: SerializableOptional(Schema.NonEmptyTrimmedString.pipe(Schema.maxLength(4_096))),
  devices: SerializableOptional(GpuDevicesConfigSchema),
  // Minutes a loaded model stays resident without requests; null disables idle unloading, absent means 60.
  modelIdleTimeoutMinutes: SerializableOptional(ModelIdleTimeoutMinutesSchema),
  network: SerializableOptional(NetworkAccessConfigSchema),
  inference: SerializableOptional(InferenceConfigSchema),
  models: SerializableOptional(CustomModelsConfigSchema),
  chatModelDefaults: SerializableOptional(ChatModelDefaultsConfigSchema),
  onboarding: SerializableOptional(Schema.Literal("Pending", "Completed")),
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

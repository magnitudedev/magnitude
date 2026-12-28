import { Schema } from "effect"

export const ReasoningEffortSchema = Schema.String.pipe(
  Schema.minLength(1),
  Schema.maxLength(256),
  Schema.brand("ReasoningEffort"),
)
export type ReasoningEffort = typeof ReasoningEffortSchema.Type

export const ProviderIdSchema = Schema.String.pipe(Schema.minLength(1), Schema.maxLength(256), Schema.brand("ProviderId"))
export type ProviderId = typeof ProviderIdSchema.Type

export const ProviderModelIdSchema = Schema.String.pipe(Schema.minLength(1), Schema.maxLength(4096), Schema.brand("ProviderModelId"))
export type ProviderModelId = typeof ProviderModelIdSchema.Type

export const ModelFamilyIdSchema = Schema.String.pipe(Schema.minLength(1), Schema.maxLength(512), Schema.brand("ModelFamilyId"))
export type ModelFamilyId = typeof ModelFamilyIdSchema.Type

/** The provider id under which local models are offered. */
export const LOCAL_PROVIDER_ID = ProviderIdSchema.make("local")

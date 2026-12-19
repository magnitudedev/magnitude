import { Option, Schema } from "effect"
import {
  AcnInstallationPhaseSchema, AcnInstallationPlanSchema, AcnStartupProgressSchema, AcnStartupRetrySchema, type AcnHealthState,
} from "./schemas/acn-health"

export const ServiceStartingPhaseSchema = Schema.Literal(
  "PreparingAcn", "WaitingForOwner", "ResolvingLocalInference", "LaunchingLocalInference",
)

/** Startup observations shared by in-process hosts and public health. No ownership data. */
export const ServiceStartProgressSchema = Schema.Union(
  Schema.TaggedStruct("Starting", {
    phase: ServiceStartingPhaseSchema,
    retry: Schema.optional(AcnStartupRetrySchema),
  }),
  Schema.TaggedStruct("Installing", {
    phase: AcnInstallationPhaseSchema,
    plan: AcnInstallationPlanSchema,
    progress: Schema.optionalWith(AcnStartupProgressSchema, { as: "Option", exact: true }),
    retry: Schema.optional(AcnStartupRetrySchema),
  }),
)
export type ServiceStartProgress = typeof ServiceStartProgressSchema.Type

export const serviceProgressFromHealth = (state: AcnHealthState): Option.Option<ServiceStartProgress> => {
  if (state._tag !== "Starting") return Option.none()
  const retry = Option.isSome(state.retry) ? { retry: state.retry.value } : {}
  if (typeof state.activity !== "string") return Option.some(
    { _tag: "Installing", phase: state.activity.phase, plan: state.activity.plan, progress: state.progress, ...retry })
  const phases = {
    WaitingForOwnership: "WaitingForOwner",
    Resolving: "ResolvingLocalInference",
    Starting: "LaunchingLocalInference",
  } as const
  return Option.some({ _tag: "Starting", phase: phases[state.activity], ...retry })
}

import { Context, type Deferred, type Effect, type Option, type Ref, type Scope, type SubscriptionRef } from "effect"
import type { SessionConfig } from "@magnitudedev/acn-protocol/schemas/transcript"
import type { GenerationParams, MaxToolCallsPerTurn } from "@magnitudedev/acn-protocol/schemas/agent-event"
import type { SessionId, StepId } from "@magnitudedev/acn-protocol/schemas/identifier"
import type { ResponseTimings, ResponseUsage } from "@magnitudedev/acn-protocol/schemas/model-call"
import type { ServingModelId } from "@magnitudedev/acn-protocol/schemas/serving-usage"
import type { AgentModelCapabilities } from "./capabilities"
import type { AgentPromptSettings } from "./prompt"

/** A skill currently offered to the agent (live ambient; never persisted as an event). */
export interface OfferedSkill {
  readonly name: string
  readonly description: string
  readonly path: string
}

/** Live per-step model, generation params, and observed capabilities (never persisted outside `step_started.{model,params}`). */
export interface StepConfig {
  readonly model: ServingModelId
  readonly params: GenerationParams
  readonly capabilities: AgentModelCapabilities
}

/** Ephemeral in-memory skills baseline + step-boundary diffs for 100% KV prefix-cache preservation without persisting `skills_offered`. */
export interface EphemeralSkillsDiff {
  readonly atEntryCount: number
  readonly text: string
}

export interface EphemeralSkillsState {
  readonly epoch: string
  readonly baseline: ReadonlyArray<OfferedSkill>
  readonly current: ReadonlyArray<OfferedSkill>
  readonly diffs: ReadonlyArray<EphemeralSkillsDiff>
}

export interface StepReportRef {
  readonly stepId: StepId
  readonly usage: ResponseUsage
  readonly timings: ResponseTimings
}

export interface BackoffWake {
  readonly wake: Effect.Effect<void>
  readonly wait: (delayMs: number) => Effect.Effect<void>
}

/** The session an engine instance runs: its identity, folder, and ephemeral runtime refs. */
export interface CurrentSession {
  readonly id: SessionId
  readonly directory: string
  readonly preferences: SubscriptionRef.SubscriptionRef<SessionConfig>
  readonly config: Ref.Ref<Option.Option<StepConfig>>
  readonly skills: Ref.Ref<Option.Option<EphemeralSkillsState>>
  readonly stepReport: Ref.Ref<Option.Option<StepReportRef>>
  readonly stepLimit: Ref.Ref<Option.Option<number>>
  readonly backoff: BackoffWake
}
export const CurrentSession = Context.GenericTag<CurrentSession>("@magnitudedev/agent/CurrentSession")

export interface ModelCallUsage {
  readonly id: string
  readonly model: ServingModelId
  readonly completedAt: number
  readonly input: number | null
  readonly cached: number | null
  readonly output: number | null
  readonly generationMs: number | null
  readonly firstTokenMs: number | null
  readonly complete: boolean
}

/** What the host observes of model calls: an active request while one streams, and each call's usage. */
export interface InferenceObserver {
  readonly hold: Effect.Effect<void, never, Scope.Scope>
  readonly record: (usage: ModelCallUsage) => Effect.Effect<void>
}
export const InferenceObserver = Context.GenericTag<InferenceObserver>("@magnitudedev/agent/InferenceObserver")

/** The skills the agent may start, as the host has them now: set to start automatically and readable. */
export interface AgentSkills {
  readonly offered: Effect.Effect<ReadonlyArray<OfferedSkill>>
}
export const AgentSkills = Context.GenericTag<AgentSkills>("@magnitudedev/agent/AgentSkills")

/** Live agent settings resolved from host configuration when each turn or step runs. */
export interface AgentSettings {
  readonly maxToolCallsPerTurn: Effect.Effect<MaxToolCallsPerTurn>
  readonly prompt: Effect.Effect<AgentPromptSettings>
}
export const AgentSettings = Context.GenericTag<AgentSettings>("@magnitudedev/agent/AgentSettings")

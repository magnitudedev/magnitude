import { Context, type Effect, type Scope } from "effect"
import type { SessionId } from "@magnitudedev/acn-protocol/schemas/identifier"
import type { ServingModelId } from "@magnitudedev/acn-protocol/schemas/serving-usage"
import type { OfferedSkill } from "@magnitudedev/acn-protocol/schemas/agent-event"

/** The session an engine instance runs: its identity and the folder it keeps its files in. */
export interface CurrentSession {
  readonly id: SessionId
  readonly directory: string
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

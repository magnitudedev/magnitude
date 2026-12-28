import { FileSystem } from "@effect/platform"
import { Effect, Layer } from "effect"
import {
  AgentSettings,
  AgentSkills,
  EMPTY_AGENT_PROMPT_SETTINGS,
  InferenceObserver,
  SessionListObserver,
} from "@magnitudedev/agent"
import { DEFAULT_MAX_TOOL_CALLS_PER_TURN, Session } from "@magnitudedev/acn-protocol"
import { makeGlobalStorage } from "@magnitudedev/storage"
import { AcnChanges } from "./changes"
import { InferenceActivity } from "./inference-activity"
import { readAgentPromptSettings, readMaxToolCallsPerTurn } from "./server-settings"
import { ServingUsage, ServingUsageRecord } from "./serving-usage"
import { SkillCatalog } from "./skills/service"

// What ACN gives the agent: each model call counted as inference activity and recorded as serving
// usage, the session list told when it may have changed, and the skills it may start.

export const AgentInferenceObserverLive = Layer.effect(
  InferenceObserver,
  Effect.gen(function* () {
    const activity = yield* InferenceActivity
    const usage = yield* ServingUsage
    return InferenceObserver.of({
      hold: activity.hold,
      record: (call) => usage.record({
        id: ServingUsageRecord.fields.id.make(call.id),
        model: call.model,
        completedAt: call.completedAt,
        input: call.input,
        cached: call.cached,
        output: call.output,
        generationMs: call.generationMs,
        firstTokenMs: call.firstTokenMs,
        complete: call.complete,
      }),
    })
  }),
)

export const AgentSessionListObserverLive = Layer.effect(
  SessionListObserver,
  Effect.map(AcnChanges, (changes) => SessionListObserver.of({ changed: changes.publish({ operation: Session.list._tag }) })),
)

export const AgentSkillsLive = Layer.effect(
  AgentSkills,
  Effect.map(SkillCatalog, (catalog) => AgentSkills.of({ offered: catalog.offered })),
)

export const AgentSettingsLive = (dataDir: string) =>
  Layer.effect(
    AgentSettings,
    Effect.map(FileSystem.FileSystem, (fs) => {
      const { configFile } = makeGlobalStorage({ root: dataDir }).paths
      return AgentSettings.of({
        maxToolCallsPerTurn: readMaxToolCallsPerTurn(configFile).pipe(
          Effect.provideService(FileSystem.FileSystem, fs),
          Effect.orElseSucceed(() => DEFAULT_MAX_TOOL_CALLS_PER_TURN),
        ),
        prompt: readAgentPromptSettings(configFile).pipe(
          Effect.provideService(FileSystem.FileSystem, fs),
          Effect.orElseSucceed(() => EMPTY_AGENT_PROMPT_SETTINGS),
        ),
      })
    }),
  )

import { Option } from "effect"
import { Projection } from "@magnitudedev/event-engine"
import { LiveState } from "@magnitudedev/acn-protocol/schemas/transcript"
import { ActivityAmbient, AgentEngine, TurnIdle } from "../engine"

// What is happening now (spec 5.1), from the activity ambient. Text grows by appended chunks so the
// watch stream sends small additions; recording a group of output moves it from here to the
// transcript in the same settlement, so a client never shows output twice or drops it.

export const emptyLive: LiveState = {
  stepId: Option.none(),
  phase: Option.none(),
  text: [],
  reasoning: [],
  reasoningStarted: Option.none(),
  toolInput: Option.none(),
  toolOutput: Option.none(),
  retryAt: Option.none(),
  compacting: false,
  usage: Option.none(),
  timings: Option.none(),
}

export const Live = AgentEngine.Projection.singleton({
  name: "Live",
  state: LiveState,
  initial: emptyLive,
  handlers: (on) => [
    on.event("step_started", ({ event, state }) => Projection.set<LiveState>({
      ...emptyLive,
      stepId: Option.some(event.stepId),
      compacting: state.compacting,
    })),
    on.ambient(ActivityAmbient, ({ value, state }) => Option.match(value, {
      onNone: () => Projection.keep,
      onSome: (activity): ReturnType<typeof Projection.set<LiveState>> | typeof Projection.keep => {
        switch (activity._tag) {
          case "phase":
            return Projection.set<LiveState>({ ...state, phase: Option.some(activity.phase), retryAt: Option.none() })
          case "output":
            return activity.part === "text"
              ? Projection.set<LiveState>({ ...state, text: [...state.text, activity.delta] })
              : Projection.set<LiveState>({
                ...state,
                reasoning: [...state.reasoning, activity.delta],
                reasoningStarted: state.reasoning.length === 0 ? Option.some(activity.at) : state.reasoningStarted,
              })
          case "tool_input":
            return Projection.set<LiveState>({
              ...state,
              toolInput: Option.some(Option.match(state.toolInput, {
                onNone: () => ({ name: activity.name, chunks: [activity.delta] }),
                onSome: (current) => current.name === activity.name
                  ? { name: current.name, chunks: [...current.chunks, activity.delta] }
                  : { name: activity.name, chunks: [activity.delta] },
              })),
            })
          case "tool_output":
            return Projection.set<LiveState>({ ...state, toolOutput: Option.some({ callId: activity.callId, tail: activity.tail }) })
          case "report":
            return Projection.set<LiveState>({ ...state, usage: Option.some(activity.usage), timings: Option.some(activity.timings) })
          case "retry":
            return Projection.set<LiveState>({ ...state, retryAt: Option.some(activity.at) })
          case "compacting":
            return Projection.set<LiveState>({ ...state, compacting: activity.active, phase: activity.active ? activity.phase : Option.none() })
        }
      },
    })),
    on.event("step_output", ({ event, state }) => Projection.set<LiveState>(
      event.part === "text" ? { ...state, text: [] } : { ...state, reasoning: [], reasoningStarted: Option.none() },
    )),
    on.event("step_tool_call", ({ state }) => Projection.set<LiveState>({ ...state, toolInput: Option.none() })),
    on.event("tool_call_ended", ({ state }) => Projection.set<LiveState>({ ...state, toolOutput: Option.none() })),
    on.event("step_ended", ({ state }) => Projection.set<LiveState>({ ...emptyLive, compacting: state.compacting })),
    on.signal(TurnIdle, () => Projection.set<LiveState>(emptyLive)),
  ],
})

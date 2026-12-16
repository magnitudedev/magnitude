import { Array as Arr, DateTime, Effect, Option } from "effect"
import { Projection } from "@magnitudedev/event-engine"
import type { ToolCallOutcome } from "@magnitudedev/acn-protocol/schemas/agent-event"
import {
  MAX_TOOL_CALLS_PER_TURN,
  type OutputPart,
  type StepEntry,
  type ToolCallEntry,
  type ToolCallResult,
  Transcript as TranscriptSchema,
  type TranscriptEntry,
} from "@magnitudedev/acn-protocol/schemas/transcript"
import type { Transcript as TranscriptState } from "@magnitudedev/acn-protocol/schemas/transcript"
import type { StepId, ToolCallId } from "@magnitudedev/acn-protocol/schemas/identifier"
import { Session } from "./session"
import { AgentEngine } from "../engine"
import { MAX_CONSECUTIVE_FAILURES, retryable } from "../policy"

// What clients show (spec 5.1), never shortened. Updates reuse every unchanged object, so the
// watch stream's diff is proportional to the change.

const PREVIEW_CHARS = 4000

const ms = (time: DateTime.Utc) => DateTime.toEpochMillis(time)

const previewOf = (outcome: Extract<ToolCallOutcome, { _tag: "success" }>) => {
  const text = outcome.modelText
  if (text.length <= PREVIEW_CHARS) return text
  return outcome.display._tag === "shell" ? text.slice(-PREVIEW_CHARS) : text.slice(0, PREVIEW_CHARS)
}

const resultOf = (outcome: ToolCallOutcome): ToolCallResult => {
  switch (outcome._tag) {
    case "success":
      return { _tag: "success", display: outcome.display, preview: previewOf(outcome), images: outcome.images, cut: outcome.cut }
    case "error":
      return { _tag: "error", message: outcome.message }
    case "interrupted":
      return { _tag: "interrupted", by: outcome.by, started: outcome.started }
  }
}

const updateStep = (entries: ReadonlyArray<TranscriptEntry>, stepId: StepId, update: (entry: StepEntry) => StepEntry) => {
  const index = entries.findLastIndex((entry) => entry._tag === "step" && entry.id === stepId)
  const entry = entries[index]
  return entry?._tag === "step" ? Arr.replace(entries, index, update(entry)) : entries
}

const updateCall = (entries: ReadonlyArray<TranscriptEntry>, callId: ToolCallId, update: (call: ToolCallEntry) => ToolCallEntry) => {
  const index = entries.findLastIndex((entry) => entry._tag === "step" && entry.toolCalls.some((call) => call.id === callId))
  const entry = entries[index]
  if (entry?._tag !== "step") return entries
  const callIndex = entry.toolCalls.findIndex((call) => call.id === callId)
  return Arr.replace(entries, index, { ...entry, toolCalls: Arr.replace(entry.toolCalls, callIndex, update(entry.toolCalls[callIndex]!)) })
}

const appendPart = (parts: ReadonlyArray<OutputPart>, part: OutputPart): ReadonlyArray<OutputPart> => {
  const last = parts.at(-1)
  return last !== undefined && last._tag === part._tag
    ? Arr.replace(parts, parts.length - 1, { ...last, text: last.text + part.text, time: { started: last.time.started, ended: part.time.ended } })
    : [...parts, part]
}

export const Transcript = AgentEngine.Projection.singleton({
  name: "Transcript",
  state: TranscriptSchema,
  initial: { entries: [], pending: [] } as TranscriptState,
  reads: [Session],
  handlers: (on) => [
      on.event("model_selected", ({ event, state }) => {
        // A switch the user made; a change observed in the same model is not one.
        const hasSteps = state.entries.some((entry) => entry._tag === "step")
        return hasSteps && event.cause === "user"
          ? Projection.set<TranscriptState>({ ...state, entries: [...state.entries, { _tag: "model_switched", time: ms(event.time), model: event.model }] })
          : Projection.keep
      }),
      on.event("message_sent", ({ event, state }) => Projection.set<TranscriptState>({
        ...state,
        pending: [...state.pending, { id: event.messageId, time: ms(event.time), text: event.text, attachments: event.attachments }],
      })),
      on.event("messages_withdrawn", ({ event, state }) => Projection.set<TranscriptState>({
        ...state,
        pending: state.pending.filter((message) => !event.messageIds.includes(message.id)),
      })),
      on.event("step_started", ({ event, state, read }) => Effect.map(read.get(Session), (session) => Option.match(session.model, {
        onNone: () => Projection.keep,
        onSome: (model) => Projection.set<TranscriptState>({
          entries: [
            ...state.entries,
            ...state.pending.map((message): TranscriptEntry => ({ _tag: "user", ...message })),
            { _tag: "step", id: event.stepId, turnId: event.turnId, model, started: ms(event.time), parts: [], toolCalls: [], end: Option.none() },
          ],
          pending: [],
        }),
      }))),
      on.event("step_output", ({ event, state }) => Projection.set<TranscriptState>({
        ...state,
        entries: updateStep(state.entries, event.stepId, (step) => ({
          ...step,
          parts: appendPart(step.parts, {
            _tag: event.part,
            text: event.deltas.join(""),
            time: { started: ms(event.time), ended: ms(event.time) + Arr.lastNonEmpty(event.at) },
          }),
        })),
      })),
      on.event("step_tool_call", ({ event, state }) => Projection.set<TranscriptState>({
        ...state,
        entries: updateStep(state.entries, event.stepId, (step) => ({
          ...step,
          toolCalls: [...step.toolCalls, { id: event.callId, name: event.name, input: event.input, started: Option.none(), end: Option.none() }],
        })),
      })),
      on.event("tool_call_started", ({ event, state }) => Projection.set<TranscriptState>({
        ...state,
        entries: updateCall(state.entries, event.callId, (call) => ({ ...call, started: Option.some(ms(event.time)) })),
      })),
      on.event("tool_call_ended", ({ event, state }) => Projection.set<TranscriptState>({
        ...state,
        entries: updateCall(state.entries, event.callId, (call) => ({ ...call, end: Option.some({ time: ms(event.time), result: resultOf(event.outcome) }) })),
      })),
      on.event("step_ended", ({ event, state }) => {
        const entries = updateStep(state.entries, event.stepId, (step) => ({
          ...step,
          end: Option.some({ time: ms(event.time), outcome: event.outcome, usage: event.usage, timings: event.timings }),
        }))
        const step = entries.findLast((entry): entry is StepEntry => entry._tag === "step" && entry.id === event.stepId)
        if (step === undefined) return Projection.set<TranscriptState>({ ...state, entries })
        const turnSteps = entries.filter((entry): entry is StepEntry => entry._tag === "step" && entry.turnId === step.turnId)
        const toolCalls = turnSteps.reduce((sum, entry) => sum + entry.toolCalls.length, 0)
        const notice = (kind: "tool_limit" | "failed"): TranscriptEntry => ({ _tag: "notice", time: ms(event.time), turnId: step.turnId, kind })
        if (event.outcome._tag === "finished" && step.toolCalls.length > 0 && toolCalls >= MAX_TOOL_CALLS_PER_TURN) {
          return Projection.set<TranscriptState>({ ...state, entries: [...entries, notice("tool_limit")] })
        }
        if (event.outcome._tag === "failed") {
          const failed = event.outcome
          const consecutive = turnSteps.slice().reverse().findIndex((entry) => Option.exists(entry.end, (end) => end.outcome._tag !== "failed"))
          const failures = consecutive === -1 ? turnSteps.length : consecutive
          if (!retryable(failed.failure) || failures >= MAX_CONSECUTIVE_FAILURES) {
            return Projection.set<TranscriptState>({ ...state, entries: [...entries, notice("failed")] })
          }
        }
        return Projection.set<TranscriptState>({ ...state, entries })
      }),
      on.event("turn_stopped", ({ event, state }) => Projection.set<TranscriptState>({
        ...state,
        entries: [...state.entries, { _tag: "notice", time: ms(event.time), turnId: event.turnId, kind: event.by === "shutdown" ? "closed" : "stopped" }],
      })),
      on.event("compaction_started", ({ event, state }) => Projection.set<TranscriptState>({
        ...state,
        entries: [...state.entries, { _tag: "compaction", id: event.compactionId, started: ms(event.time), end: Option.none() }],
      })),
      on.event("compaction_ended", ({ event, state }) => {
        const index = state.entries.findLastIndex((entry) => entry._tag === "compaction" && entry.id === event.compactionId)
        const entry = state.entries[index]
        return entry?._tag === "compaction"
          ? Projection.set<TranscriptState>({ ...state, entries: Arr.replace(state.entries, index, { ...entry, end: Option.some({ time: ms(event.time), outcome: event.outcome }) }) })
          : Projection.keep
      }),
  ],
})

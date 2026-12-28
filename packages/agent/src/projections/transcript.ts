import { Array as Arr, DateTime, Option } from "effect"
import { Projection } from "@magnitudedev/event-engine"
import type { ContentBlock, ToolCallOutcome } from "@magnitudedev/acn-protocol/schemas/agent-event"
import {
  type OutputPart,
  type StepEntry,
  type ToolCallEntry,
  Transcript as TranscriptSchema,
  type TranscriptEntry,
} from "@magnitudedev/acn-protocol/schemas/transcript"
import type { Transcript as TranscriptState } from "@magnitudedev/acn-protocol/schemas/transcript"
import type { StepId, ToolCallId } from "@magnitudedev/acn-protocol/schemas/identifier"
import { AgentEngine } from "../engine"

// Pure durable UI transcript folded solely from `events.sqlite` (zero host I/O, zero ambients,
// zero duplicated retry/tool-limit inference — reads `turn_ended` directly).
// Updates reuse unchanged objects so `patchStream` diffs stay proportional to the change.

const PREVIEW_CHARS = 4000

const ms = (time: DateTime.Utc) => DateTime.toEpochMillis(time)

const previewBlocks = (
  blocks: ReadonlyArray<ContentBlock>,
  keep: "head" | "tail",
): ReadonlyArray<ContentBlock> =>
  blocks.map((block) => {
    if (block._tag !== "text" || block.text.length <= PREVIEW_CHARS) return block
    return {
      ...block,
      text: keep === "tail" ? block.text.slice(-PREVIEW_CHARS) : block.text.slice(0, PREVIEW_CHARS),
    }
  })

const previewOutcome = (outcome: ToolCallOutcome): ToolCallOutcome => {
  const keep = Option.exists(outcome.details, (d) => d._tag === "command") ? "tail" : "head"
  switch (outcome._tag) {
    case "completed":
      return { ...outcome, content: previewBlocks(outcome.content, keep) }
    case "failed":
      return { ...outcome, content: Option.map(outcome.content, (blocks) => previewBlocks(blocks, keep)) }
    case "interrupted":
      return { ...outcome, content: Option.map(outcome.content, (blocks) => previewBlocks(blocks, keep)) }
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

const lastStepModel = (entries: ReadonlyArray<TranscriptEntry>) => {
  for (let i = entries.length - 1; i >= 0; i--) {
    const entry = entries[i]!
    if (entry._tag === "step") return Option.some(entry.model)
  }
  return Option.none()
}

export const Transcript = AgentEngine.Projection.singleton({
  name: "Transcript",
  state: TranscriptSchema,
  initial: { entries: [], pending: [] } as TranscriptState,
  handlers: (on) => [
    on.event("message_sent", ({ event, state }) =>
      Projection.set<TranscriptState>({
        ...state,
        pending: [...state.pending, { id: event.messageId, time: ms(event.time), parts: event.parts }],
      }),
    ),
    on.event("message_withdrawn", ({ event, state }) =>
      Projection.set<TranscriptState>({
        ...state,
        pending: state.pending.filter((message) => message.id !== event.messageId),
      }),
    ),
    on.event("step_started", ({ event, state }) => {
      const previousModel = lastStepModel(state.entries)
      const switched: ReadonlyArray<TranscriptEntry> = Option.exists(previousModel, (prev) => prev !== event.model)
        ? [{ _tag: "model_switched", time: ms(event.time), model: event.model }]
        : []
      return Projection.set<TranscriptState>({
        entries: [
          ...state.entries,
          ...switched,
          ...state.pending.map((message): TranscriptEntry => ({ _tag: "user", ...message })),
          {
            _tag: "step",
            id: event.stepId,
            turnId: event.turnId,
            model: event.model,
            started: ms(event.time),
            parts: [],
            toolCalls: [],
            end: Option.none(),
          },
        ],
        pending: [],
      })
    }),
    on.event("step_output", ({ event, state }) => {
      const started = ms(event.time)
      const ended = started + Option.getOrElse(event.durationMs, () => 0)
      return Projection.set<TranscriptState>({
        ...state,
        entries: updateStep(state.entries, event.stepId, (step) => ({
          ...step,
          parts: appendPart(step.parts, {
            _tag: event.part,
            text: event.text,
            time: { started, ended },
          }),
        })),
      })
    }),
    on.event("step_tool_call", ({ event, state }) =>
      Projection.set<TranscriptState>({
        ...state,
        entries: updateStep(state.entries, event.stepId, (step) => ({
          ...step,
          toolCalls: [...step.toolCalls, { id: event.callId, name: event.name, input: event.input, started: Option.none(), end: Option.none() }],
        })),
      }),
    ),
    on.event("tool_call_started", ({ event, state }) =>
      Projection.set<TranscriptState>({
        ...state,
        entries: updateCall(state.entries, event.callId, (call) => ({ ...call, started: Option.some(ms(event.time)) })),
      }),
    ),
    on.event("tool_call_ended", ({ event, state }) =>
      Projection.set<TranscriptState>({
        ...state,
        entries: updateCall(state.entries, event.callId, (call) => ({
          ...call,
          end: Option.some({ time: ms(event.time), outcome: previewOutcome(event.outcome) }),
        })),
      }),
    ),
    on.event("step_ended", ({ event, state }) =>
      Projection.set<TranscriptState>({
        ...state,
        entries: updateStep(state.entries, event.stepId, (step) => ({
          ...step,
          end: Option.some({ time: ms(event.time), outcome: event.outcome, usage: event.usage, timings: event.timings }),
        })),
      }),
    ),
    on.event("turn_ended", ({ event, state }) => {
      const notice = (
        kind: "stopped" | "closed" | "tool_limit" | "failed" | "compaction_failed",
        toolCallLimit: Option.Option<number> = Option.none(),
      ): TranscriptEntry => ({
        _tag: "notice",
        time: ms(event.time),
        turnId: event.turnId,
        kind,
        toolCallLimit,
      })
      switch (event.outcome._tag) {
        case "completed": {
          const { toolCallLimit } = event.outcome
          return Option.match(event.outcome.limit, {
            onNone: () => Projection.keep,
            onSome: () => Projection.set<TranscriptState>({
              ...state,
              entries: [...state.entries, notice("tool_limit", toolCallLimit)],
            }),
          })
        }
        case "failed":
          return Projection.set<TranscriptState>({
            ...state,
            entries: [...state.entries, notice(event.outcome.reason === "compaction_failed" ? "compaction_failed" : "failed")],
          })
        case "interrupted":
          return Projection.set<TranscriptState>({
            // User Stop withdraws pending messages; shutdown preserves pending messages.
            pending: event.outcome.by === "user" ? [] : state.pending,
            entries: [...state.entries, notice(event.outcome.by === "shutdown" ? "closed" : "stopped")],
          })
      }
    }),
    on.event("compaction_started", ({ event, state }) =>
      Projection.set<TranscriptState>({
        ...state,
        entries: [...state.entries, { _tag: "compaction", id: event.compactionId, started: ms(event.time), end: Option.none() }],
      }),
    ),
    on.event("compaction_ended", ({ event, state }) => {
      const index = state.entries.findLastIndex((entry) => entry._tag === "compaction" && entry.id === event.compactionId)
      const entry = state.entries[index]
      return entry?._tag === "compaction"
        ? Projection.set<TranscriptState>({
            ...state,
            entries: Arr.replace(state.entries, index, {
              ...entry,
              end: Option.some({ time: ms(event.time), outcome: event.outcome, usage: event.usage, timings: event.timings }),
            }),
          })
        : Projection.keep
    }),
  ],
})

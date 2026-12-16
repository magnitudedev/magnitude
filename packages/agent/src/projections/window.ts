import { Array as Arr, Option, Schema } from "effect"
import { Projection } from "@magnitudedev/event-engine"
import { Attachment, SavedImage } from "@magnitudedev/acn-protocol/schemas/agent-event"
import { CompactionId, MessageId, StepId, ToolCallId } from "@magnitudedev/acn-protocol/schemas/identifier"
import { ServingModelId } from "@magnitudedev/acn-protocol/schemas/serving-usage"
import { AgentEngine, CompactionNeeded } from "../engine"
import { COMPACTION_RATIO, exceedsContext, tokensOfChars } from "../policy"
import { environmentMessage, skillsNote } from "../prompt"

// What the model is sent (spec 5.1): the conversation as entries, each rendered the same way every
// time. Failed steps leave nothing; pending messages wait outside until the step that delivers them;
// a compaction keeps every entry and records how many the summary replaces. The Window also decides
// when the conversation must be summarized: after a step, or as a turn starts, when the prompt has
// crossed the soft limit of the model's context, or when the engine refused it as too long.

export const WindowToolCall = Schema.Struct({
  callId: ToolCallId,
  name: Schema.String,
  input: Schema.String,
})
export type WindowToolCall = typeof WindowToolCall.Type

export const WindowEntry = Schema.Union(
  Schema.TaggedStruct("user", { messageId: MessageId, text: Schema.String, attachments: Schema.Array(Attachment) }),
  Schema.TaggedStruct("assistant", {
    stepId: StepId,
    model: ServingModelId,
    text: Schema.String,
    reasoning: Schema.String,
    toolCalls: Schema.Array(WindowToolCall),
  }),
  Schema.TaggedStruct("tool", { callId: ToolCallId, modelText: Schema.String, images: Schema.Array(SavedImage) }),
  Schema.TaggedStruct("note", { text: Schema.String }),
)
export type WindowEntry = typeof WindowEntry.Type

const PendingMessage = Schema.Struct({ messageId: MessageId, text: Schema.String, attachments: Schema.Array(Attachment) })

export const WindowState = Schema.Struct({
  entries: Schema.Array(WindowEntry),
  pending: Schema.Array(PendingMessage),
  step: Schema.Option(Schema.Struct({ stepId: StepId, model: ServingModelId, text: Schema.String, reasoning: Schema.String, toolCalls: Schema.Array(WindowToolCall) })),
  model: Schema.Option(ServingModelId),
  summary: Schema.Option(Schema.Struct({ text: Schema.String, through: Schema.Number })),
  promptTokens: Schema.Option(Schema.Number),
  tokensSinceReport: Schema.Number,
  stepResultTokens: Schema.Number,
  note: Schema.Option(Schema.String),
  limit: Schema.Option(Schema.Number),
  prefixTokens: Schema.Number,
  compaction: Schema.Literal("none", "due", "forced"),
  summarizing: Schema.Option(CompactionId),
  unfit: Schema.Boolean,
  skills: Schema.Option(Schema.Struct({ index: Schema.Number, text: Schema.String })),
})
export type WindowState = typeof WindowState.Type

const charsOf = (entry: WindowEntry): number => {
  switch (entry._tag) {
    case "user":
      return entry.text.length + entry.attachments.reduce((sum, attachment) => sum + attachmentChars(attachment), 0)
    case "assistant":
      return entry.text.length + entry.reasoning.length + entry.toolCalls.reduce((sum, call) => sum + call.input.length + call.name.length, 0)
    case "tool":
      return entry.modelText.length + entry.images.length * 3000
    case "note":
      return entry.text.length
  }
}

const attachmentChars = (attachment: Attachment) => {
  switch (attachment._tag) {
    case "text_file":
    case "mentioned_file":
      return attachment.content.length
    case "mentioned_directory":
      return attachment.listing.length
    case "image":
    case "mentioned_image":
      return 3000
    case "skill":
      return attachment.content.length
    case "file":
    case "mentioned_other":
      return 100
  }
}

const added = (state: WindowState, entries: ReadonlyArray<WindowEntry>): WindowState => ({
  ...state,
  entries: [...state.entries, ...entries],
  tokensSinceReport: state.tokensSinceReport + tokensOfChars(entries.reduce((sum, entry) => sum + charsOf(entry), 0)),
})

/** The step's output so far as the entry it leaves. Reasoning is kept for a later step of the same model. */
const stepEntry = (step: NonNullable<Option.Option.Value<WindowState["step"]>>): WindowEntry => ({ _tag: "assistant", ...step })

const STOPPED_NOTE = "The user stopped the previous turn."
const SHUTDOWN_NOTE = "Magnitude closed before the previous turn finished."

export const Window = AgentEngine.Projection.singleton({
  name: "Window",
  state: WindowState,
  initial: {
    entries: [],
    pending: [],
    step: Option.none(),
    model: Option.none(),
    summary: Option.none(),
    promptTokens: Option.none(),
    tokensSinceReport: 0,
    stepResultTokens: 0,
    note: Option.none(),
    limit: Option.none(),
    prefixTokens: 0,
    compaction: "none",
    summarizing: Option.none(),
    unfit: false,
    skills: Option.none(),
  } as WindowState,
  emits: [CompactionNeeded],
  handlers: (on) => [
    on.event("session_started", ({ event, state }) => Projection.set<WindowState>({
      ...state,
      prefixTokens: tokensOfChars(event.context.systemPrompt.length + event.context.tools.length + environmentMessage(event.context).length),
    })),
    on.event("model_selected", ({ event, state }) => Projection.set<WindowState>({ ...state, model: Option.some(event.model), limit: event.capabilities.contextLength })),
    on.event("turn_started", ({ state, emit }) => {
      const next = compactionDecided(state, false, emit)
      return next === state ? Projection.keep : Projection.set<WindowState>(next)
    }),
    // The skills on offer join the conversation where they changed; the latest is kept so a summary that
    // replaces it can be followed by it again.
    on.event("skills_offered", ({ event, state }) => {
      const text = skillsNote(event.skills, Option.getOrUndefined(state.limit))
      return Projection.set<WindowState>({ ...added(state, [{ _tag: "note", text }]), skills: Option.some({ index: state.entries.length, text }) })
    }),
    on.event("message_sent", ({ event, state }) => Projection.set<WindowState>({
      ...state,
      pending: Arr.append(state.pending, { messageId: event.messageId, text: event.text, attachments: event.attachments }),
    })),
    on.event("messages_withdrawn", ({ event, state }) => Projection.set<WindowState>({
      ...state,
      pending: state.pending.filter((message) => !event.messageIds.includes(message.messageId)),
    })),
    on.event("step_started", ({ event, state }) => Option.match(state.model, {
      onNone: () => Projection.keep,
      onSome: (model) => Projection.set<WindowState>({
        ...added(state, [
          ...Option.match(state.note, { onNone: (): WindowEntry[] => [], onSome: (text): WindowEntry[] => [{ _tag: "note", text }] }),
          ...state.pending.map((message): WindowEntry => ({ _tag: "user", ...message })),
        ]),
        pending: [],
        note: Option.none(),
        stepResultTokens: 0,
        step: Option.some({ stepId: event.stepId, model, text: "", reasoning: "", toolCalls: [] }),
      }),
    })),
    on.event("step_output", ({ event, state }) => Option.match(Option.filter(state.step, (step) => step.stepId === event.stepId), {
      onNone: () => Projection.keep,
      onSome: (step) => Projection.set<WindowState>({
        ...state,
        step: Option.some(event.part === "text"
          ? { ...step, text: step.text + event.deltas.join("") }
          : { ...step, reasoning: step.reasoning + event.deltas.join("") }),
      }),
    })),
    on.event("step_tool_call", ({ event, state }) => Option.match(Option.filter(state.step, (step) => step.stepId === event.stepId), {
      onNone: () => Projection.keep,
      onSome: (step) => Projection.set<WindowState>({
        ...state,
        step: Option.some({ ...step, toolCalls: [...step.toolCalls, { callId: event.callId, name: event.name, input: event.input }] }),
      }),
    })),
    // The step's assistant message precedes its tool results, so it joins the entries before the first result.
    on.event("tool_call_ended", ({ event, state }) => {
      const flushed = Option.match(state.step, {
        onNone: () => state,
        onSome: (step) => ({ ...added(state, [stepEntry(step)]), step: Option.none() }),
      })
      const entry: WindowEntry = {
        _tag: "tool",
        callId: event.callId,
        modelText: event.outcome.modelText,
        images: event.outcome._tag === "success" ? event.outcome.images : [],
      }
      return Projection.set<WindowState>({ ...added(flushed, [entry]), stepResultTokens: flushed.stepResultTokens + entryTokens(entry) })
    }),
    // The engine's report covers the prompt the step was sent, so its tool results, recorded after the model
    // call, are still to be counted on top of it.
    on.event("step_ended", ({ event, state, emit }) => {
      const reported: WindowState = Option.match(event.usage, {
        onNone: () => ({ ...state, unfit: false }),
        onSome: (usage) => ({ ...state, unfit: false, promptTokens: Option.some(usage.promptTokens + usage.completionTokens), tokensSinceReport: state.stepResultTokens }),
      })
      const ended: WindowState = event.outcome._tag === "failed"
        ? { ...reported, step: Option.none() }
        : Option.match(state.step, {
            onNone: () => reported,
            onSome: (step) => step.text.length === 0 && step.reasoning.length === 0 && step.toolCalls.length === 0
              ? { ...reported, step: Option.none() }
              : { ...added(reported, [stepEntry(step)]), step: Option.none() },
          })
      const refused = event.outcome._tag === "failed" && exceedsContext(event.outcome.failure)
      return Projection.set<WindowState>(compactionDecided(ended, refused, emit))
    }),
    // One note opens the next step, after the stopped step's own output and results.
    on.event("turn_stopped", ({ event, state }) =>
      Projection.set<WindowState>({ ...state, note: Option.some(event.by === "user" ? STOPPED_NOTE : SHUTDOWN_NOTE) })),
    on.event("compaction_started", ({ event, state }) => Projection.set<WindowState>({ ...state, summarizing: Option.some(event.compactionId) })),
    // A failed summary that the engine's refusal forced leaves a conversation the model cannot read.
    on.event("compaction_ended", ({ event, state }) => event.outcome._tag === "completed"
      ? Projection.set<WindowState>({
          ...state,
          compaction: "none",
          summarizing: Option.none(),
          summary: Option.some({ text: event.outcome.summary, through: event.outcome.through }),
          promptTokens: Option.none(),
          tokensSinceReport: tokensOfChars(event.outcome.summary.length)
            + tokensOfChars(state.entries.slice(event.outcome.through).reduce((sum, entry) => sum + charsOf(entry), 0)),
        })
      : Projection.set<WindowState>({ ...state, compaction: "none", summarizing: Option.none(), unfit: event.outcome._tag === "failed" && state.compaction === "forced" })),
  ],
})

/**
 * Whether the conversation must be summarized before the next step: the engine refused it as too long, or
 * its estimate crossed the soft limit, and it has more than its last exchange to summarize.
 */
const compactionDecided = (state: WindowState, refused: boolean, emit: (signal: typeof CompactionNeeded, payload: { readonly forced: boolean }) => void): WindowState => {
  const crossed = Option.exists(state.limit, (limit) => estimatedPromptTokens(state) > limit * COMPACTION_RATIO)
  const forced = refused || state.compaction === "forced"
  // A summary decided earlier and no longer needed (a model with more context was chosen since) is dropped.
  if (!(forced || crossed) || visibleEntries(state).length <= 2) return state.compaction === "none" ? state : { ...state, compaction: "none" }
  emit(CompactionNeeded, { forced })
  return { ...state, compaction: forced ? "forced" : "due" }
}

/** The entries the next request carries, after any compaction's summary. */
export const visibleEntries = (state: WindowState): ReadonlyArray<WindowEntry> =>
  Option.match(state.summary, { onNone: () => state.entries, onSome: ({ through }) => state.entries.slice(through) })

/** The prompt's size as last reported, plus an estimate of what joined it since. */
export const estimatedPromptTokens = (state: WindowState) =>
  Option.getOrElse(state.promptTokens, () => state.prefixTokens) + state.tokensSinceReport
    + tokensOfChars(state.pending.reduce((sum, message) => sum + charsOf({ _tag: "user", ...message }), 0))

/** Estimated tokens of entries, for choosing compaction's verbatim tail. */
export const entryTokens = (entry: WindowEntry) => tokensOfChars(charsOf(entry))

/**
 * The conversation as the summary request carries it, within `budget` estimated tokens: whole when it fits,
 * which keeps the engine's cached prompt; otherwise the oldest tool results give way to a line saying what
 * was there until it fits. Entries keep their places, so the compaction's boundary still counts the same
 * entries.
 */
export const fitForSummary = (state: WindowState, budget: number): WindowState => {
  const from = Option.match(state.summary, { onNone: () => 0, onSome: ({ through }) => through })
  const summaryTokens = Option.match(state.summary, { onNone: () => 0, onSome: ({ text }) => tokensOfChars(text.length) })
  let total = summaryTokens + state.entries.slice(from).reduce((sum, entry) => sum + entryTokens(entry), 0)
  if (total <= budget) return state
  const entries = [...state.entries]
  for (let index = from; index < entries.length && total > budget; index++) {
    const entry = entries[index]!
    if (entry._tag !== "tool") continue
    const removed: WindowEntry = { ...entry, modelText: `[This result (${Math.ceil(entry.modelText.length / 1024)} KB) was left out so the conversation fits for its summary.]`, images: [] }
    total -= entryTokens(entry) - entryTokens(removed)
    entries[index] = removed
  }
  return { ...state, entries }
}

import { Array as Arr, Option, Schema } from "effect"
import { Projection } from "@magnitudedev/event-engine"
import {
  AgentMode,
  CompactionThrough,
  ContentBlock,
  ToolCallOutcome,
  UserPart,
} from "@magnitudedev/acn-protocol/schemas/agent-event"
import { CompactionId, MessageId, StepId, ToolCallId } from "@magnitudedev/acn-protocol/schemas/identifier"
import { ServingModelId } from "@magnitudedev/acn-protocol/schemas/serving-usage"
import { AgentEngine } from "../engine"
import { exceedsContext, tokensOfChars } from "../policy"

// Pure durable conversation window folded solely from `events.sqlite` (zero host I/O, zero ambients):
// - Stores immutable `UserPart[]`, `ContentBlock[]`, `ToolDetails`, and `ToolCallOutcome`.
// - Anchors compaction strictly by immutable logical ID (`CompactionThrough`: `step { stepId }` or
//   `message { messageId }`) resolved against logical conversation units (an assistant step + all its
//   tool results form one atomic unit).
// - Validates on append that `through` is a closed unit in scope, monotone across repeated compactions,
//   and leaves pending messages outside coverage.

export const WindowToolCall = Schema.Struct({
  callId: ToolCallId,
  name: Schema.String,
  input: Schema.String,
})
export type WindowToolCall = typeof WindowToolCall.Type

export const WindowEntry = Schema.Union(
  Schema.TaggedStruct("user", { messageId: MessageId, parts: Schema.Array(UserPart) }),
  Schema.TaggedStruct("assistant", {
    stepId: StepId,
    model: ServingModelId,
    text: Schema.String,
    reasoning: Schema.String,
    toolCalls: Schema.Array(WindowToolCall),
  }),
  Schema.TaggedStruct("tool", {
    stepId: StepId,
    callId: ToolCallId,
    name: Schema.String,
    input: Schema.String,
    started: Schema.Boolean,
    outcome: ToolCallOutcome,
  }),
  Schema.TaggedStruct("mode", { mode: AgentMode }),
  Schema.TaggedStruct("note", { text: Schema.String }),
)
export type WindowEntry = typeof WindowEntry.Type

const PendingMessage = Schema.Struct({ messageId: MessageId, parts: Schema.Array(UserPart) })

const OpenCallMeta = Schema.Struct({
  stepId: StepId,
  callId: ToolCallId,
  name: Schema.String,
  input: Schema.String,
  started: Schema.Boolean,
})

export const WindowSummary = Schema.Struct({
  through: CompactionThrough,
  content: Schema.NonEmptyArray(ContentBlock),
})
export type WindowSummary = typeof WindowSummary.Type

const ActiveTurn = Schema.Struct({
  startEntryCount: Schema.Number,
  hadAssistantProgress: Schema.Boolean,
})

export const WindowState = Schema.Struct({
  mode: AgentMode,
  entries: Schema.Array(WindowEntry),
  pending: Schema.Array(PendingMessage),
  step: Schema.Option(
    Schema.Struct({
      stepId: StepId,
      model: ServingModelId,
      text: Schema.String,
      reasoning: Schema.String,
      toolCalls: Schema.Array(WindowToolCall),
    }),
  ),
  openCalls: Schema.Array(OpenCallMeta),
  summary: Schema.Option(WindowSummary),
  promptTokens: Schema.Option(Schema.Number),
  tokensSinceReport: Schema.Number,
  stepResultTokens: Schema.Number,
  note: Schema.Option(Schema.String),
  forcedCompaction: Schema.Boolean,
  summarizing: Schema.Option(CompactionId),
  activeTurn: Schema.Option(ActiveTurn),
})
export type WindowState = typeof WindowState.Type

export const contentBlockChars = (block: ContentBlock): number => {
  switch (block._tag) {
    case "text":
      return block.text.length + (Option.isSome(block.saved) ? 120 : 0)
    case "file":
      if (block.file.mediaType.startsWith("image/")) return 3000
      if (block.file.mediaType.startsWith("text/")) return Math.min(block.file.bytes, 500 * 1024)
      return 120
  }
}

export const userPartChars = (part: UserPart): number => {
  switch (part._tag) {
    case "text":
      return part.text.length
    case "file":
      return contentBlockChars({ _tag: "file", file: part.file })
    case "file_mention":
      return part.path.length + Option.match(part.snapshot, {
        onNone: () => 40,
        onSome: (snapshot) => snapshot.content.reduce((sum, block) => sum + contentBlockChars(block), 0),
      })
    case "directory_mention":
      return part.path.length + Option.match(part.snapshot, {
        onNone: () => 40,
        onSome: (snapshot) => snapshot.entries.reduce((sum, e) => sum + e.length + 1, 0),
      })
    case "skill":
      return part.path.length + part.name.length + Option.match(part.snapshot, {
        onNone: () => 40,
        onSome: (snapshot) => snapshot.skillMd.length + snapshot.files.reduce((sum, f) => sum + f.length + 1, 0),
      })
  }
}

export const outcomeChars = (outcome: ToolCallOutcome): number => {
  switch (outcome._tag) {
    case "completed":
      return outcome.content.reduce((sum, block) => sum + contentBlockChars(block), 0) + 120
    case "failed":
      return outcome.message.length + Option.match(outcome.content, {
        onNone: () => 0,
        onSome: (blocks) => blocks.reduce((sum, block) => sum + contentBlockChars(block), 0),
      }) + 60
    case "interrupted":
      return Option.match(outcome.content, {
        onNone: () => 60,
        onSome: (blocks) => blocks.reduce((sum, block) => sum + contentBlockChars(block), 0) + 60,
      })
  }
}

const charsOf = (entry: WindowEntry): number => {
  switch (entry._tag) {
    case "user":
      return entry.parts.reduce((sum, part) => sum + userPartChars(part), 0)
    case "assistant":
      return entry.text.length + entry.reasoning.length + entry.toolCalls.reduce((sum, call) => sum + call.input.length + call.name.length, 0)
    case "tool":
      return outcomeChars(entry.outcome)
    case "mode":
      return entry.mode === "read_only" ? 150 : 110
    case "note":
      return entry.text.length
  }
}

/** Estimated tokens of a single entry. */
export const entryTokens = (entry: WindowEntry) => tokensOfChars(charsOf(entry))

const added = (state: WindowState, entries: ReadonlyArray<WindowEntry>): WindowState => ({
  ...state,
  entries: [...state.entries, ...entries],
  tokensSinceReport: state.tokensSinceReport + tokensOfChars(entries.reduce((sum, entry) => sum + charsOf(entry), 0)),
})

const stepEntry = (step: NonNullable<Option.Option.Value<WindowState["step"]>>): WindowEntry => ({
  _tag: "assistant",
  ...step,
})

const markAssistantProgress = (activeTurn: WindowState["activeTurn"]): WindowState["activeTurn"] =>
  Option.map(activeTurn, (turn) => (turn.hadAssistantProgress ? turn : { ...turn, hadAssistantProgress: true }))

const STOPPED_NOTE = "The user stopped the previous turn."
const SHUTDOWN_NOTE = "Magnitude closed before the previous turn finished."

/**
 * Resolves a `CompactionThrough` anchor to the exclusive slice index in `entries` (everything at or
 * after the returned index remains visible verbatim).
 * - `message { messageId }`: slices immediately after the matching `user` entry.
 * - `step { stepId }`: slices immediately after the matching `assistant` entry AND all of its
 *   corresponding `tool` entries (structurally atomic).
 * Returns `undefined` if the anchor is not found in `entries`.
 */
export const resolveCompactionIndex = (
  entries: ReadonlyArray<WindowEntry>,
  through: CompactionThrough,
): number | undefined => {
  if (through._tag === "message") {
    const idx = entries.findIndex((entry) => entry._tag === "user" && entry.messageId === through.messageId)
    return idx === -1 ? undefined : idx + 1
  }
  let last = -1
  for (let i = 0; i < entries.length; i++) {
    const entry = entries[i]!
    if ((entry._tag === "assistant" || entry._tag === "tool") && entry.stepId === through.stepId) {
      last = i
    }
  }
  return last === -1 ? undefined : last + 1
}

/** Whether `through` refers to a completely closed logical unit in `state` (no open step/tool calls). */
const isClosedUnit = (state: WindowState, through: CompactionThrough): boolean => {
  if (through._tag === "message") {
    return state.entries.some((entry) => entry._tag === "user" && entry.messageId === through.messageId)
  }
  if (Option.exists(state.step, (open) => open.stepId === through.stepId)) return false
  if (state.openCalls.some((call) => call.stepId === through.stepId)) return false
  const assistant = state.entries.find(
    (entry): entry is Extract<WindowEntry, { _tag: "assistant" }> => entry._tag === "assistant" && entry.stepId === through.stepId,
  )
  if (assistant === undefined) return false
  const resultIds = new Set(
    state.entries
      .filter((entry): entry is Extract<WindowEntry, { _tag: "tool" }> => entry._tag === "tool" && entry.stepId === through.stepId)
      .map((entry) => entry.callId),
  )
  return assistant.toolCalls.every((call) => resultIds.has(call.callId))
}

export const Window = AgentEngine.Projection.singleton({
  name: "Window",
  state: WindowState,
  initial: {
    mode: "full",
    entries: [],
    pending: [],
    step: Option.none(),
    openCalls: [],
    summary: Option.none(),
    promptTokens: Option.none(),
    tokensSinceReport: 0,
    stepResultTokens: 0,
    note: Option.none(),
    forcedCompaction: false,
    summarizing: Option.none(),
    activeTurn: Option.none(),
  } as WindowState,
  handlers: (on) => [
    on.event("turn_started", ({ state }) =>
      Projection.set<WindowState>({
        ...state,
        activeTurn: Option.some({ startEntryCount: state.entries.length, hadAssistantProgress: false }),
      }),
    ),
    on.event("message_sent", ({ event, state }) =>
      Projection.set<WindowState>({
        ...state,
        pending: Arr.append(state.pending, { messageId: event.messageId, parts: event.parts }),
      }),
    ),
    on.event("message_withdrawn", ({ event, state }) =>
      Projection.set<WindowState>({
        ...state,
        pending: state.pending.filter((message) => message.messageId !== event.messageId),
      }),
    ),
    on.event("step_started", ({ event, state }) =>
      Projection.set<WindowState>({
        ...added(state, [
          ...Option.match(state.note, {
            onNone: (): WindowEntry[] => [],
            onSome: (text): WindowEntry[] => [{ _tag: "note", text }],
          }),
          ...state.pending.map((message): WindowEntry => ({ _tag: "user", ...message })),
          ...(event.mode === state.mode ? [] : [{ _tag: "mode" as const, mode: event.mode }]),
        ]),
        mode: event.mode,
        pending: [],
        note: Option.none(),
        stepResultTokens: 0,
        openCalls: [],
        step: Option.some({ stepId: event.stepId, model: event.model, text: "", reasoning: "", toolCalls: [] }),
      }),
    ),
    on.event("step_output", ({ event, state }) =>
      Option.match(Option.filter(state.step, (step) => step.stepId === event.stepId), {
        onNone: () => Projection.keep,
        onSome: (step) =>
          Projection.set<WindowState>({
            ...state,
            step: Option.some(
              event.part === "text"
                ? { ...step, text: step.text + event.text }
                : { ...step, reasoning: step.reasoning + event.text },
            ),
          }),
      }),
    ),
    on.event("step_tool_call", ({ event, state }) =>
      Option.match(Option.filter(state.step, (step) => step.stepId === event.stepId), {
        onNone: () => Projection.keep,
        onSome: (step) =>
          Projection.set<WindowState>({
            ...state,
            step: Option.some({
              ...step,
              toolCalls: [...step.toolCalls, { callId: event.callId, name: event.name, input: event.input }],
            }),
            openCalls: [
              ...state.openCalls,
              { stepId: event.stepId, callId: event.callId, name: event.name, input: event.input, started: false },
            ],
          }),
      }),
    ),
    on.event("tool_call_started", ({ event, state }) =>
      Projection.set<WindowState>({
        ...state,
        openCalls: state.openCalls.map((call) => (call.callId === event.callId ? { ...call, started: true } : call)),
      }),
    ),
    // The step's assistant message precedes its tool results, so it joins entries before the first result.
    on.event("tool_call_ended", ({ event, state }) => {
      const meta = state.openCalls.find((call) => call.callId === event.callId)
      const remainingCalls = state.openCalls.filter((call) => call.callId !== event.callId)
      const flushed = Option.match(state.step, {
        onNone: () => state,
        onSome: (step) => ({
          ...added(state, [stepEntry(step)]),
          step: Option.none(),
          activeTurn: markAssistantProgress(state.activeTurn),
        }),
      })
      if (meta === undefined) {
        return Projection.set<WindowState>({ ...flushed, openCalls: remainingCalls })
      }
      const entry: WindowEntry = {
        _tag: "tool",
        stepId: meta.stepId,
        callId: event.callId,
        name: meta.name,
        input: meta.input,
        started: meta.started,
        outcome: event.outcome,
      }
      return Projection.set<WindowState>({
        ...added(flushed, [entry]),
        openCalls: remainingCalls,
        stepResultTokens: flushed.stepResultTokens + entryTokens(entry),
      })
    }),
    on.event("step_ended", ({ event, state }) => {
      const reported: WindowState = Option.match(event.usage, {
        onNone: () => state,
        onSome: (usage) => ({
          ...state,
          promptTokens: Option.some(usage.inputTokens + usage.outputTokens),
          tokensSinceReport: state.stepResultTokens,
        }),
      })
      const ended: WindowState = event.outcome._tag === "failed"
        ? { ...reported, step: Option.none(), openCalls: [] }
        : Option.match(state.step, {
            onNone: () => ({ ...reported, openCalls: [] }),
            onSome: (step) =>
              step.text.length === 0 && step.reasoning.length === 0 && step.toolCalls.length === 0
                ? { ...reported, step: Option.none(), openCalls: [] }
                : {
                    ...added(reported, [stepEntry(step)]),
                    step: Option.none(),
                    openCalls: [],
                    activeTurn: markAssistantProgress(reported.activeTurn),
                  },
          })
      const forcedCompaction = event.outcome._tag === "failed" && exceedsContext(event.outcome.failure)
      return Projection.set<WindowState>({ ...ended, forcedCompaction })
    }),
    // A forced compaction ends with the turn that needed it, so the next message always gets a step.
    // If a turn fails with `compaction_failed` before any assistant progress, roll back its unaccepted
    // user entries from the prompt window (while Transcript retains them) so follow-up messages recover.
    on.event("turn_ended", ({ event, state }) => {
      const rollbackUnacceptedUsers =
        event.outcome._tag === "failed"
        && event.outcome.reason === "compaction_failed"
        && Option.isSome(state.activeTurn)
        && !state.activeTurn.value.hadAssistantProgress

      let entries = state.entries
      let tokensSinceReport = state.tokensSinceReport
      if (rollbackUnacceptedUsers) {
        const startIdx = compactionStartIndex(state)
        const floor = Math.max(state.activeTurn.value.startEntryCount, startIdx)
        const kept: WindowEntry[] = []
        let removedChars = 0
        for (let i = 0; i < state.entries.length; i++) {
          const entry = state.entries[i]!
          if (i >= floor && entry._tag === "user") {
            removedChars += charsOf(entry)
            continue
          }
          kept.push(entry)
        }
        entries = kept
        if (Option.isNone(state.promptTokens)) {
          const summaryTokens = Option.match(state.summary, {
            onNone: () => 0,
            onSome: ({ content }) => tokensOfChars(content.reduce((sum, b) => sum + contentBlockChars(b), 0)),
          })
          const tailChars = kept.slice(startIdx).reduce((sum, entry) => sum + charsOf(entry), 0)
          tokensSinceReport = summaryTokens + tokensOfChars(tailChars)
        } else {
          tokensSinceReport = Math.max(0, state.tokensSinceReport - tokensOfChars(removedChars))
        }
      }

      const ended: WindowState = {
        ...state,
        entries,
        tokensSinceReport,
        forcedCompaction: false,
        activeTurn: Option.none(),
      }
      if (event.outcome._tag !== "interrupted") return Projection.set<WindowState>(ended)
      return Projection.set<WindowState>({
        ...ended,
        // User Stop withdraws pending messages; shutdown leaves pending messages intact.
        pending: event.outcome.by === "user" ? [] : state.pending,
        note: Option.some(event.outcome.by === "user" ? STOPPED_NOTE : SHUTDOWN_NOTE),
      })
    }),
    on.event("compaction_started", ({ event, state }) =>
      Projection.set<WindowState>({ ...state, summarizing: Option.some(event.compactionId) }),
    ),
    on.event("compaction_ended", ({ event, state }) => {
      if (event.outcome._tag !== "completed") {
        return Projection.set<WindowState>({
          ...state,
          summarizing: Option.none(),
          forcedCompaction: false,
        })
      }
      const nextIndex = validateCompactionThrough(state, event.outcome.through)
      if (Option.isNone(nextIndex)) {
        return Projection.set<WindowState>({
          ...state,
          summarizing: Option.none(),
          forcedCompaction: false,
        })
      }
      const summaryChars = event.outcome.summary.reduce((sum, block) => sum + contentBlockChars(block), 0)
      const tailChars = state.entries.slice(nextIndex.value).reduce((sum, entry) => sum + charsOf(entry), 0)
      return Projection.set<WindowState>({
        ...state,
        summarizing: Option.none(),
        forcedCompaction: false,
        summary: Option.some({ through: event.outcome.through, content: event.outcome.summary }),
        promptTokens: Option.none(),
        tokensSinceReport: tokensOfChars(summaryChars) + tokensOfChars(tailChars),
        activeTurn: Option.map(state.activeTurn, (turn) => ({
          ...turn,
          startEntryCount: Math.max(turn.startEntryCount, nextIndex.value),
        })),
      })
    }),
  ],
})

/** The exclusive slice index of the active compaction boundary (0 if never compacted). */
export const compactionStartIndex = (state: WindowState): number =>
  Option.match(state.summary, {
    onNone: () => 0,
    onSome: ({ through }) => resolveCompactionIndex(state.entries, through) ?? 0,
  })

/** The mode at the end of the summarized prefix, independent of any later toggles. */
export const modeAtCompactionCut = (state: WindowState): AgentMode => {
  for (let i = compactionStartIndex(state) - 1; i >= 0; i--) {
    const entry = state.entries[i]!
    if (entry._tag === "mode") return entry.mode
  }
  return "full"
}

/**
 * Single validator for a `CompactionThrough` boundary: resolves its exclusive slice index in `state.entries`,
 * requiring that it refers to a closed logical unit strictly advancing past any existing compaction boundary.
 */
export const validateCompactionThrough = (
  state: WindowState,
  through: CompactionThrough,
): Option.Option<number> => {
  const nextIndex = resolveCompactionIndex(state.entries, through)
  const currentIndex = compactionStartIndex(state)
  if (nextIndex === undefined || nextIndex <= currentIndex || !isClosedUnit(state, through)) {
    return Option.none()
  }
  return Option.some(nextIndex)
}

/**
 * Slices `state` at the validated `through` boundary so the summarization request covers ONLY the
 * prefix being replaced (`[currentIndex, nextIndex)`) and never the retained verbatim tail.
 */
export const sliceForCompaction = (
  state: WindowState,
  through: CompactionThrough,
): Option.Option<WindowState> =>
  Option.map(validateCompactionThrough(state, through), (nextIndex): WindowState => ({
    ...state,
    entries: state.entries.slice(0, nextIndex),
    pending: [],
    step: Option.none(),
    openCalls: [],
  }))

/** The entries the next request carries, after any compaction's summary. */
export const visibleEntries = (state: WindowState): ReadonlyArray<WindowEntry> =>
  state.entries.slice(compactionStartIndex(state))

/** Logical atomic units inside `visibleEntries(state)`: each unit has a `CompactionThrough` anchor and its entries. */
export interface LogicalUnit {
  readonly through: CompactionThrough
  readonly entries: ReadonlyArray<WindowEntry>
  readonly tokens: number
}

/**
 * Partitions `visibleEntries(state)` into atomic logical units so compaction boundaries can NEVER
 * split an assistant step from its tool results.
 */
export const visibleLogicalUnits = (state: WindowState): ReadonlyArray<LogicalUnit> => {
  const visible = visibleEntries(state)
  const units: LogicalUnit[] = []
  let leadingNotes: WindowEntry[] = []

  let i = 0
  while (i < visible.length) {
    const entry = visible[i]!
    if (entry._tag === "note" || entry._tag === "mode") {
      leadingNotes.push(entry)
      i += 1
      continue
    }
    if (entry._tag === "user") {
      const group = [...leadingNotes, entry]
      leadingNotes = []
      units.push({
        through: { _tag: "message", messageId: entry.messageId },
        entries: group,
        tokens: group.reduce((sum, e) => sum + entryTokens(e), 0),
      })
      i += 1
      continue
    }
    if (entry._tag === "assistant") {
      const group: WindowEntry[] = [...leadingNotes, entry]
      leadingNotes = []
      let j = i + 1
      while (j < visible.length) {
        const next = visible[j]!
        if (next._tag === "tool" && next.stepId === entry.stepId) {
          group.push(next)
          j += 1
        } else {
          break
        }
      }
      units.push({
        through: { _tag: "step", stepId: entry.stepId },
        entries: group,
        tokens: group.reduce((sum, e) => sum + entryTokens(e), 0),
      })
      i = j
      continue
    }
    // Defensive: orphan tool entry (cannot happen in well-formed logs)
    i += 1
  }
  return units
}

/**
 * Selects the `CompactionThrough` boundary that keeps up to `keepTailTokens` of the newest logical
 * units verbatim, while summarizing at least one closed logical unit. Returns `Option.none()` when
 * there aren't enough closed logical units to compact (<= 1 unit).
 */
export const selectCompactionThrough = (
  state: WindowState,
  keepTailTokens: number,
): Option.Option<CompactionThrough> => {
  const units = visibleLogicalUnits(state).filter((unit) => isClosedUnit(state, unit.through))
  if (units.length <= 1) return Option.none()
  let tail = 0
  let cutUnits = units.length
  while (cutUnits > 1 && tail + units[cutUnits - 1]!.tokens <= keepTailTokens) {
    cutUnits -= 1
    tail += units[cutUnits]!.tokens
  }
  // Always summarize at least one logical unit (and keep at least the newest unit if possible, unless cutUnits == units.length -> summarize all but last).
  const targetIndex = Math.min(cutUnits, units.length - 1) - 1
  if (targetIndex < 0) return Option.none()
  return Option.some(units[targetIndex]!.through)
}

/** The prompt's size as last reported, plus an estimate of what joined it since. */
export const estimatedPromptTokens = (state: WindowState, prefixTokens: number) =>
  Option.getOrElse(state.promptTokens, () => prefixTokens) +
  state.tokensSinceReport +
  tokensOfChars(state.pending.reduce((sum, message) => sum + charsOf({ _tag: "user", ...message }), 0))

/** Estimated tokens currently carried in the visible summary window (active summary + visible entries). */
export const summaryWindowTokens = (state: WindowState): number => {
  const from = compactionStartIndex(state)
  const summaryTokens = Option.match(state.summary, {
    onNone: () => 0,
    onSome: ({ content }) => tokensOfChars(content.reduce((sum, b) => sum + contentBlockChars(b), 0)),
  })
  return summaryTokens + state.entries.slice(from).reduce((sum, entry) => sum + entryTokens(entry), 0)
}

/**
 * The conversation as the summary request carries it, within `budget` estimated tokens: whole when it
 * fits (preserving KV prefix cache); otherwise the oldest tool results give way to a short placeholder
 * until it fits, followed by oversized user messages if still above budget. Entries keep their IDs
 * and positions, so `CompactionThrough` resolves identically.
 */
export const fitForSummary = (state: WindowState, budget: number): WindowState => {
  const from = compactionStartIndex(state)
  let total = summaryWindowTokens(state)
  if (total <= budget) return state
  const entries = [...state.entries]
  for (let index = from; index < entries.length && total > budget; index++) {
    const entry = entries[index]!
    if (entry._tag !== "tool") continue
    const sizeKb = Math.max(1, Math.ceil(charsOf(entry) / 1024))
    const removed: WindowEntry = {
      ...entry,
      outcome: {
        _tag: "completed",
        content: [{
          _tag: "text",
          text: `[This result (${sizeKb} KB) was left out so the conversation fits for its summary.]`,
          saved: Option.none(),
          truncated: Option.none(),
        }],
        details: Option.none(),
      },
    }
    const delta = entryTokens(entry) - entryTokens(removed)
    if (delta > 0) {
      total -= delta
      entries[index] = removed
    }
  }
  for (let index = from; index < entries.length && total > budget; index++) {
    const entry = entries[index]!
    if (entry._tag !== "user") continue
    const sizeKb = Math.max(1, Math.ceil(charsOf(entry) / 1024))
    const preview = entry.parts
      .filter((part): part is Extract<UserPart, { _tag: "text" }> => part._tag === "text")
      .map((part) => part.text)
      .join("\n")
      .slice(0, 200)
      .trimEnd()
    const note = `[This message (${sizeKb} KB) was abbreviated so the conversation fits for its summary.]`
    const abbreviated: WindowEntry = {
      _tag: "user",
      messageId: entry.messageId,
      parts: [{
        _tag: "text",
        text: preview.length > 0 ? `${preview}\n${note}` : note,
      }],
    }
    const delta = entryTokens(entry) - entryTokens(abbreviated)
    if (delta > 0) {
      total -= delta
      entries[index] = abbreviated
    }
  }
  return { ...state, entries }
}

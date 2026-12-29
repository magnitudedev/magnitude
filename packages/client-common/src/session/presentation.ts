import { englishPresentation, type PresentationText } from "../utils/presentation-text"
import { Option } from "effect"
import { decodeRate } from "@magnitudedev/sdk"
import type {
  CommandDetails,
  CompactionEntry,
  FileChange,
  LiveState,
  ModelCallFailure,
  ModelSwitchedEntry,
  NoticeEntry,
  StepEntry,
  ToolCallEntry,
  TranscriptEntry,
  UserEntry,
} from "@magnitudedev/sdk"

// How a session's transcript is presented: pure functions of what the server sends, so every
// client presents tool calls, blocks, failures, and turns the same way.

export type ToolKind = "read" | "write" | "edit" | "glob" | "grep" | "shell" | "skill" | "other"
export type ToolTone = "pending" | "running" | "done" | "error" | "stopped"

export interface ToolLine {
  readonly kind: ToolKind
  readonly tone: ToolTone
  readonly label: string
  readonly target: Option.Option<string>
  readonly path: Option.Option<string>
  readonly detail: Option.Option<string>
}

const kinds: ReadonlyArray<ToolKind> = ["read", "write", "edit", "glob", "grep", "shell", "skill"]
const kindOf = (name: string): ToolKind => (kinds as ReadonlyArray<string>).includes(name) ? name as ToolKind : "other"

const parseInput = (input: string): Record<string, unknown> => {
  try {
    const parsed = JSON.parse(input) as unknown
    return typeof parsed === "object" && parsed !== null ? parsed as Record<string, unknown> : {}
  } catch {
    return {}
  }
}

const text = (value: unknown) => typeof value === "string" ? value : undefined

/**
 * Resolves a `FileChange`'s effective `before`/`after` text for display: uses persisted overrides when
 * present, otherwise derives ordinary exact-edit / verbatim-write text from the tool call's input.
 */
export const resolvedFileChange = (
  call: Pick<ToolCallEntry, "name" | "input">,
  change: FileChange,
  index = 0,
): { readonly before: Option.Option<string>; readonly after: Option.Option<string> } => {
  if (index !== 0) return { before: change.before, after: change.after }
  const input = parseInput(call.input)
  if (call.name === "edit") {
    return {
      before: Option.orElse(change.before, () => Option.fromNullable(text(input.oldString))),
      after: Option.orElse(change.after, () => Option.fromNullable(text(input.newString))),
    }
  }
  if (call.name === "write") {
    return {
      before: change.before,
      after: Option.orElse(change.after, () => Option.fromNullable(text(input.content))),
    }
  }
  return { before: change.before, after: change.after }
}

/** A path's last part, for a short label. */
export const baseName = (path: string) => path.replace(/[\\/]+$/, "").split(/[\\/]/).pop() || path

const quote = (value: string) => value.length > 40 ? `'${value.slice(0, 40)}…'` : `'${value}'`
const plural = (count: number, one: string, many = `${one}s`) => `${count} ${count === 1 ? one : many}`

export type DiffLine = { readonly _tag: "same" | "added" | "removed"; readonly text: string }

/**
 * An edit as lines kept, removed and added. The lines kept are the longest common subsequence of the old and
 * new text; an edit too large to compare shows as its old lines removed and its new ones added.
 */
export const editDiff = (oldString: string, newString: string): ReadonlyArray<DiffLine> => {
  const before = oldString.length === 0 ? [] : oldString.split("\n")
  const after = newString.length === 0 ? [] : newString.split("\n")
  const replaced = (): ReadonlyArray<DiffLine> => [
    ...before.map((text): DiffLine => ({ _tag: "removed", text })),
    ...after.map((text): DiffLine => ({ _tag: "added", text })),
  ]
  if (before.length * after.length > 4_000_000) return replaced()
  // kept[i][j]: the longest common subsequence of before[i..] and after[j..].
  const kept = Array.from({ length: before.length + 1 }, () => new Uint32Array(after.length + 1))
  for (let i = before.length - 1; i >= 0; i--) {
    for (let j = after.length - 1; j >= 0; j--) {
      kept[i]![j] = before[i] === after[j] ? kept[i + 1]![j + 1]! + 1 : Math.max(kept[i + 1]![j]!, kept[i]![j + 1]!)
    }
  }
  const lines: Array<DiffLine> = []
  let i = 0
  let j = 0
  while (i < before.length || j < after.length) {
    if (i < before.length && j < after.length && before[i] === after[j]) {
      lines.push({ _tag: "same", text: before[i]! })
      i += 1
      j += 1
    } else if (i < before.length && (j === after.length || kept[i + 1]![j]! >= kept[i]![j + 1]!)) {
      lines.push({ _tag: "removed", text: before[i]! })
      i += 1
    } else {
      lines.push({ _tag: "added", text: after[j]! })
      j += 1
    }
  }
  return lines
}

/** A command's saved output as it was printed: each state of a line redrawn with a lone carriage return on a line of its own, since a page would otherwise run them together. */
export const printedOutput = (text: string) => text.replace(/\r+\n/g, "\n").replace(/^\r+|\r+$/gm, "").replace(/\r+/g, "\n")

/** Lines added and removed by an edit, from its old and new text. */
export const editLineCounts = (oldString: string, newString: string) => {
  const lines = editDiff(oldString, newString)
  return { added: lines.filter((line) => line._tag === "added").length, removed: lines.filter((line) => line._tag === "removed").length }
}

export const toneOf = (call: ToolCallEntry): ToolTone => Option.match(call.end, {
  onNone: () => Option.isSome(call.started) ? "running" : "pending",
  onSome: ({ outcome }) => outcome._tag === "completed" ? "done" : outcome._tag === "failed" ? "error" : "stopped",
})

/** How long a turn worked: "45s", "1m 15s", then "2h 5m". */
export const duration = (ms: number) => {
  const total = Math.max(0, Math.floor(ms / 1000))
  if (total < 60) return `${total}s`
  if (total < 3600) return `${Math.floor(total / 60)}m ${total % 60}s`
  return `${Math.floor(total / 3600)}h ${Math.floor((total % 3600) / 60)}m`
}

/** Formats a shell timeout or short command duration concisely for UI: "180ms", "1.5s", "120s". */
export const formatCommandDuration = (ms: number): string => {
  const roundedMs = Math.round(Math.max(0, ms))
  if (roundedMs < 1000) return `${roundedMs}ms`
  const seconds = roundedMs / 1000
  return Number.isInteger(seconds) ? `${seconds}s` : `${Number(seconds.toFixed(1))}s`
}

/**
 * Concise status/timing note shown when expanding a completed shell call:
 * always present when timed out, when a custom timeout was requested, or when there is no output
 * (so expanding never renders blank).
 */
export const commandDetailsNote = (
  call: Pick<ToolCallEntry, "input">,
  details: CommandDetails,
  hasOutput: boolean,
  trUi: PresentationText = englishPresentation,
): string | undefined => {
  const took = formatCommandDuration(details.durationMs)
  if (details.timedOut) {
    return Option.match(details.timeoutMs, {
      onNone: () => trUi("Timed out. Took {duration}.", { duration: took }),
      onSome: (limitMs) => trUi("Timed out after {limit} limit. Took {duration}.", { limit: formatCommandDuration(limitMs), duration: took }),
    })
  }
  const input = parseInput(call.input)
  const customTimeout = typeof input.timeoutSeconds === "number" || typeof input.timeout === "number"
  const timeoutPart = customTimeout && Option.isSome(details.timeoutMs)
    ? trUi(" ({limit} timeout)", { limit: formatCommandDuration(details.timeoutMs.value) })
    : ""
  if (!hasOutput) {
    const status = Option.isSome(details.exitCode) && details.exitCode.value !== 0
      ? trUi(" Exit code {code}.", { code: details.exitCode.value })
      : Option.isSome(details.signal)
      ? trUi(" Ended by signal {signal}.", { signal: details.signal.value })
      : ""
    return trUi("No output.{status} Took {duration}{timeout}.", { status, duration: took, timeout: timeoutPart })
  }
  if (customTimeout && Option.isSome(details.timeoutMs)) {
    return trUi("Took {duration} ({limit} timeout).", { duration: took, limit: formatCommandDuration(details.timeoutMs.value) })
  }
  return undefined
}

/** Whether a call was cut off before `tool_call_started`, so it never ran. */
export const notRun = (call: ToolCallEntry) =>
  Option.isNone(call.started) && Option.exists(call.end, ({ outcome }) => outcome._tag === "interrupted")

/** One line for a tool call: derived from structured `ToolDetails` with clean generic fallback when `details` is omitted. */
export const toolLine = (call: ToolCallEntry, trUi: PresentationText = englishPresentation): ToolLine => {
  const kind = kindOf(call.name)
  const tone = toneOf(call)
  const input = parseInput(call.input)
  const done = tone === "done"
  const details = Option.flatMap(call.end, ({ outcome }) => outcome.details)
  const failure = Option.flatMap(call.end, ({ outcome }) =>
    outcome._tag === "failed" ? Option.some(outcome.message) : Option.none(),
  )
  // A call cut off reads as stopped, whatever it was doing, or as not run if it never started.
  const line = (label: string, target?: string, path?: string, detail?: string): ToolLine => ({
    kind,
    tone,
    label: tone === "stopped" ? (notRun(call) ? trUi("Not run") : trUi("Stopped")) : label,
    target: Option.fromNullable(target),
    path: Option.fromNullable(path),
    detail: Option.orElse(Option.fromNullable(detail), () => failure),
  })
  const pathInput = text(input.path)
  switch (kind) {
    case "read": {
      const d = Option.getOrUndefined(details)
      const resolvedPath = d?._tag === "file_read" ? d.path : pathInput
      const listing = d?._tag === "file_read" && d.kind === "directory"
      return line(done ? (listing ? trUi("Listed") : trUi("Read")) : tone === "error" ? trUi("Couldn't read") : trUi("Reading"), resolvedPath && baseName(resolvedPath), resolvedPath)
    }
    case "write": {
      const d = Option.getOrUndefined(details)
      const change = d?._tag === "file_change" ? d.changes[0] : undefined
      const resolvedPath = change?.path ?? pathInput
      const created = change?.type === "create"
      const lines = change !== undefined && Option.isSome(change.lines) ? ` (${trUi(change.lines.value === 1 ? "{count} line" : "{count} lines", { count: change.lines.value })})` : ""
      return line(done ? (created ? trUi("Created") : trUi("Wrote")) : tone === "error" ? trUi("Couldn't write") : trUi("Writing"), resolvedPath && `${baseName(resolvedPath)}${done ? lines : ""}`, resolvedPath)
    }
    case "edit": {
      const d = Option.getOrUndefined(details)
      const change = d?._tag === "file_change" ? d.changes[0] : undefined
      const resolvedPath = change?.path ?? pathInput
      const resolved = change !== undefined ? resolvedFileChange(call, change, 0) : undefined
      const counts = resolved !== undefined && Option.isSome(resolved.before) && Option.isSome(resolved.after)
        ? editLineCounts(resolved.before.value, resolved.after.value)
        : undefined
      const delta = counts ? ` +${counts.added} −${counts.removed}` : ""
      return line(done ? trUi("Edited") : tone === "error" ? trUi("Edit failed") : trUi("Editing"), resolvedPath && `${baseName(resolvedPath)}${delta}`, resolvedPath)
    }
    case "glob": {
      const d = Option.getOrUndefined(details)
      const pattern = text(input.pattern) ?? ""
      return d?._tag === "search"
        ? line(d.matches === 0 ? trUi("Found no files") : trUi(d.matches === 1 ? "Found {count} file{extra}" : "Found {count} files{extra}", { count: d.matches, extra: d.truncated ? "+" : "" }), trUi("matching {pattern}", { pattern }))
        : line(tone === "error" ? trUi("Couldn't search for") : trUi("Finding"), trUi("files matching {pattern}", { pattern }))
    }
    case "grep": {
      const d = Option.getOrUndefined(details)
      const pattern = text(input.pattern) ?? ""
      return d?._tag === "search"
        ? line(
            trUi("Searched {pattern}", { pattern: quote(pattern) }),
            d.matches === 0
              ? trUi("no matches")
              : Option.match(d.files, {
                  onNone: () => trUi(d.matches === 1 ? "{count} match{extra}" : "{count} matches{extra}", { count: d.matches, extra: d.truncated ? "+" : "" }),
                  onSome: (files) => trUi(d.matches === 1 ? (files === 1 ? "{count} match in {files} file" : "{count} match in {files} files") : (files === 1 ? "{count} matches in {files} file" : "{count} matches in {files} files"), { count: d.matches, files }),
                }),
          )
        : line(tone === "error" ? trUi("Couldn't search") : trUi("Searching"), quote(pattern))
    }
    case "shell": {
      const command = text(input.command) ?? ""
      const d = Option.getOrUndefined(details)
      const exit = d?._tag === "command" ? Option.getOrUndefined(d.exitCode) : undefined
      const detail = d?._tag === "command" && d.timedOut
        ? Option.match(d.timeoutMs, {
            onNone: () => trUi("timed out"),
            onSome: (timeoutMs) => trUi("timed out after {duration}", { duration: formatCommandDuration(timeoutMs) }),
          })
        : exit !== undefined && exit !== 0
        ? trUi("exit code {code}", { code: exit })
        : d?._tag === "command" && Option.isSome(d.signal)
        ? trUi("signal {signal}", { signal: d.signal.value })
        : undefined
      return line(done ? trUi("Ran") : tone === "error" ? trUi("Couldn't run") : trUi("Running"), command.split("\n")[0], undefined, detail)
    }
    case "skill": {
      const name = text(input.name) ?? ""
      return line(done ? trUi("Used the skill") : tone === "error" ? trUi("Couldn't use the skill") : trUi("Starting the skill"), name)
    }
    case "other":
      return line(done ? trUi("Used {name}", { name: call.name }) : tone === "error" ? trUi("{name} failed", { name: call.name }) : trUi("Using {name}", { name: call.name }))
  }
}

/** A finished block's summary: each kind of call that ran counted, in the order they first appear, then the calls that never ran. */
export const blockSummary = (calls: ReadonlyArray<ToolCallEntry>): string => {
  const counts = new Map<ToolKind, number>()
  for (const call of calls.filter((call) => !notRun(call))) counts.set(kindOf(call.name), (counts.get(kindOf(call.name)) ?? 0) + 1)
  const parts = [...counts.entries()].map(([kind, count], index) => {
    const verb = (first: string, rest: string) => index === 0 ? first : rest
    switch (kind) {
      case "read": return `${verb("Read", "read")} ${plural(count, "file")}`
      case "write": return `${verb("Wrote", "wrote")} ${plural(count, "file")}`
      case "edit": return `${verb("Edited", "edited")} ${plural(count, "file")}`
      case "glob": return `${verb("Searched for files", "searched for files")} ${count === 1 ? "once" : `${count} times`}`
      case "grep": return `${verb("Searched files", "searched files")} ${count === 1 ? "once" : `${count} times`}`
      case "shell": return `${verb("Ran", "ran")} ${plural(count, "command")}`
      case "skill": return `${verb("Used", "used")} ${plural(count, "skill")}`
      case "other": return `${verb("Used", "used")} ${plural(count, "tool")}`
    }
  })
  const skipped = calls.filter(notRun).length
  if (skipped === 0) return parts.join(", ")
  return parts.length === 0 ? `${plural(skipped, "call")} not run` : `${parts.join(", ")}, ${skipped} not run`
}

export type BlockItem =
  | { readonly _tag: "call"; readonly call: ToolCallEntry }
  | { readonly _tag: "thought"; readonly key: string; readonly text: string; readonly active: boolean; readonly started: number; readonly ended: Option.Option<number> }

export type TimelineItem =
  | { readonly _tag: "user"; readonly key: string; readonly entry: UserEntry }
  | { readonly _tag: "text"; readonly key: string; readonly text: string; readonly streaming: boolean }
  | { readonly _tag: "activity"; readonly key: string; readonly items: ReadonlyArray<BlockItem>; readonly calls: ReadonlyArray<ToolCallEntry>; readonly running: boolean }
  | { readonly _tag: "turn_end"; readonly key: string; readonly steps: ReadonlyArray<StepEntry>; readonly text: string; readonly started: number; readonly ended: Option.Option<number> }
  | { readonly _tag: "notice"; readonly key: string; readonly entry: NoticeEntry }
  | { readonly _tag: "compaction"; readonly key: string; readonly entry: CompactionEntry }
  | { readonly _tag: "model_switched"; readonly key: string; readonly entry: ModelSwitchedEntry }
  | { readonly _tag: "failure"; readonly key: string; readonly headline: string; readonly detail: string }

/** A session's live state with nothing streaming. */
export const idleLive: LiveState = {
  stepId: Option.none(), phase: Option.none(), text: [], reasoning: [], reasoningStarted: Option.none(), toolInput: Option.none(),
  toolOutput: Option.none(), retryAt: Option.none(), compacting: false, usage: Option.none(), timings: Option.none(),
}

/** One plain sentence for why a model call failed; normalized once on `ModelFailure.type`. */
export const failureHeadline = (failure: ModelCallFailure, trUi: PresentationText = englishPresentation): string => {
  switch (failure.type) {
    case "model_unavailable":
      return trUi("The model couldn’t load.")
    case "context_exceeded":
      return trUi("The conversation is longer than the model’s context.")
    case "rate_limit":
      return trUi("The model is temporarily rate limited.")
    case "auth":
      return trUi("Authentication with the model provider failed.")
    case "transport":
      return trUi("Magnitude couldn’t reach the inference service.")
    case "invalid_request":
      return failure.message
    case "invalid_response":
      return trUi("The model’s reply couldn’t be read.")
    case "server":
    case "unknown":
      return trUi("The model stopped with an error.")
  }
}

const failureOf = (step: StepEntry) => Option.flatMap(step.end, (end) =>
  end.outcome._tag === "failed" ? Option.some(end.outcome.failure) : Option.none())

/**
 * The transcript as a timeline: user messages, the agent's text, and activity. Everything the agent does
 * between two pieces of its text, thinking and tool calls across steps, forms one activity row; the last
 * row of a running turn is the one in progress. Every turn ends with a footer counting the time from the
 * message that began it, still open while the turn runs.
 */
export const timeline = (entries: ReadonlyArray<TranscriptEntry>, live: LiveState, running: boolean, trUi: PresentationText = englishPresentation): ReadonlyArray<TimelineItem> => {
  const items: TimelineItem[] = []
  let block: { key: string; items: BlockItem[]; calls: ToolCallEntry[] } | null = null
  let turnSteps: StepEntry[] = []
  let turnText: string[] = []
  let turnStarted: number | undefined
  const closeBlock = () => {
    if (block === null) return
    const calls = block.calls
    items.push({ _tag: "activity", key: block.key, items: block.items, calls, running: calls.some((call) => Option.isNone(call.end)) })
    block = null
  }
  const closeTurn = (open: boolean) => {
    if (turnSteps.length === 0) return
    closeBlock()
    const first = turnSteps[0]!
    const last = turnSteps.at(-1)!
    if (open) {
      const latest = items.at(-1)
      if (latest?._tag === "activity") items[items.length - 1] = { ...latest, running: true }
    }
    items.push({
      _tag: "turn_end",
      key: `end:${first.turnId}`,
      steps: turnSteps,
      text: turnText.join("\n\n"),
      started: turnStarted ?? first.started,
      ended: open ? Option.none() : Option.some(Option.match(last.end, { onNone: () => last.started, onSome: (end) => end.time })),
    })
    turnSteps = []
    turnText = []
    turnStarted = undefined
  }
  const liveStep = Option.getOrUndefined(live.stepId)
  entries.forEach((entry, index) => {
    switch (entry._tag) {
      case "user": {
        // A message delivered between a turn's steps sits inside that turn rather than ending it.
        const next = entries.slice(index + 1).find((later) => later._tag === "step")
        if (turnSteps.length > 0 && next?._tag === "step" && next.turnId === turnSteps[0]!.turnId) closeBlock()
        else {
          closeTurn(false)
          turnStarted = entry.time
        }
        items.push({ _tag: "user", key: entry.id, entry })
        return
      }
      case "step": {
        if (turnSteps.length > 0 && turnSteps[0]!.turnId !== entry.turnId) closeTurn(false)
        turnSteps.push(entry)
        const isLive = entry.id === liveStep && Option.isNone(entry.end)
        // A failed step's partial output is left out, as it is for the model: a retried request would otherwise
        // show the same thought once per attempt.
        const failed = Option.exists(entry.end, (end) => end.outcome._tag === "failed")
        const parts = failed ? [] : [...entry.parts]
        const liveReasoning = isLive ? live.reasoning.join("") : ""
        const liveText = isLive ? live.text.join("") : ""
        const pieces: Array<{ _tag: "text" | "reasoning"; text: string; active: boolean; time: { started: number; ended: number } }> = parts.map((part) => ({
          _tag: part._tag,
          text: part.text,
          active: false,
          time: part.time,
        }))
        if (liveReasoning.length > 0) {
          const last = pieces.at(-1)
          // Thinking still streaming continues the thought already recorded, or began when its first token arrived.
          if (last?._tag === "reasoning") pieces[pieces.length - 1] = { ...last, text: last.text + liveReasoning, active: true }
          else {
            const started = Option.getOrElse(live.reasoningStarted, () => entry.started)
            pieces.push({ _tag: "reasoning", text: liveReasoning, active: true, time: { started, ended: started } })
          }
        }
        if (liveText.length > 0) {
          const last = pieces.at(-1)
          if (last?._tag === "text") pieces[pieces.length - 1] = { ...last, text: last.text + liveText }
          else pieces.push({ _tag: "text", text: liveText, active: true, time: { started: entry.started, ended: entry.started } })
        }
        pieces.forEach((piece, i) => {
          const key = `${entry.id}:${i}`
          if (piece._tag === "text") {
            if (piece.text.trim().length === 0) return
            closeBlock()
            items.push({ _tag: "text", key, text: piece.text, streaming: isLive })
            turnText.push(piece.text)
            return
          }
          if (piece.text.trim().length === 0) return
          block ??= { key: `block:${entry.id}:${i}`, items: [], calls: [] }
          const active = piece.active && isLive
          block.items.push({ _tag: "thought", key, text: piece.text, active, started: piece.time.started, ended: active ? Option.none() : Option.some(piece.time.ended) })
        })
        for (const call of entry.toolCalls) {
          block ??= { key: `block:${entry.id}:calls`, items: [], calls: [] }
          block.items.push({ _tag: "call", call })
          block.calls.push(call)
        }
        Option.map(failureOf(entry), (failure) => {
          const last = entries.slice(index + 1).find((later) => later._tag === "step" || later._tag === "notice" || later._tag === "user")
          if (last === undefined || last._tag === "notice") {
            closeBlock()
            items.push({ _tag: "failure", key: `failure:${entry.id}`, headline: failureHeadline(failure, trUi), detail: failure.message })
          }
        })
        return
      }
      case "notice":
        closeBlock()
        if (entry.kind === "failed" && items.at(-1)?._tag === "failure") return
        items.push({ _tag: "notice", key: `notice:${index}`, entry })
        return
      case "compaction":
        closeBlock()
        items.push({ _tag: "compaction", key: entry.id, entry })
        return
      case "model_switched":
        closeTurn(false)
        items.push({ _tag: "model_switched", key: `switch:${index}`, entry })
        return
    }
  })
  closeTurn(running)
  closeBlock()
  // A turn asked for but not yet begun still counts its time from the message.
  const latest = items.at(-1)
  if (running && latest?._tag === "user") {
    items.push({ _tag: "turn_end", key: `end:${latest.key}`, steps: [], text: "", started: latest.entry.time, ended: Option.none() })
  }
  return items
}

/** How long the model thought, or has been thinking: "Thought for 45s", "Thinking for 1m 5s"; under a second, "Thought for <1s" and "Thinking". */
export const thoughtLabel = (ms: number, active: boolean, trUi: PresentationText = englishPresentation): string => {
  if (active) return ms < 1000 ? trUi("Thinking") : trUi("Thinking for {duration}", { duration: duration(ms) })
  return ms < 1000 ? trUi("Thought for <1s") : trUi("Thought for {duration}", { duration: duration(ms) })
}

/** How long a finished thought took, from its first token to its last. */
export const thoughtMs = (item: Extract<BlockItem, { _tag: "thought" }>) => Option.getOrElse(item.ended, () => item.started) - item.started

/** An activity row's summary once it is done: the call it made, the kinds of calls counted, or how long it only thought. */
export const activitySummary = (row: { readonly items: ReadonlyArray<BlockItem>; readonly calls: ReadonlyArray<ToolCallEntry> }, trUi: PresentationText = englishPresentation): string => {
  const calls = row.calls
  if (calls.length === 0) return thoughtLabel(row.items.reduce((sum, item) => item._tag === "thought" ? sum + thoughtMs(item) : sum, 0), false, trUi)
  if (calls.length === 1) {
    const line = toolLine(calls[0]!, trUi)
    return Option.match(line.target, { onNone: () => line.label, onSome: (target) => `${line.label} ${target}` })
  }
  return blockSummary(calls)
}

/** Only pair a step's tokens with its own measured time. Tool latency is outside both rates. */
export const turnMetrics = (steps: ReadonlyArray<StepEntry>) => {
  let output = 0
  let input = 0
  let cached = 0
  let prefillTokens = 0
  let prefillMs = 0
  let timedResponses = 0
  let timedOutput = 0
  let decodeMs = 0
  for (const step of steps) {
    if (Option.isNone(step.end)) continue
    const end = step.end.value
    const timings = Option.getOrUndefined(end.timings)
    if (Option.isNone(end.usage)) continue
    const usage = end.usage.value
    const hits = Option.getOrElse(usage.cachedTokens, () => 0)
    output += usage.outputTokens
    input = Math.max(input, usage.inputTokens)
    cached = Math.max(cached, hits)
    if (!timings) continue
    if (Option.isSome(timings.prefillMs) && timings.prefillMs.value > 0) {
      prefillTokens += usage.inputTokens - hits
      prefillMs += timings.prefillMs.value
    }
    if (Option.isSome(timings.decodeMs) && timings.decodeMs.value > 0) {
      timedResponses++
      timedOutput += usage.outputTokens
      decodeMs += timings.decodeMs.value
    }
  }
  return {
    outputTokens: output,
    inputTokens: input,
    cachedTokens: cached,
    prefillTokensPerSecond: prefillMs > 0 ? (prefillTokens / prefillMs) * 1000 : undefined,
    tokensPerSecond: Option.getOrUndefined(decodeRate(timedOutput, decodeMs, timedResponses)),
    toolCalls: steps.reduce((sum, step) => sum + step.toolCalls.length, 0),
  }
}

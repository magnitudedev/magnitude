import { Option } from "effect"
import { describe, expect, it } from "vitest"
import type { StepEntry, ToolCallEntry, TranscriptEntry } from "@magnitudedev/sdk"
import { emptyDraft, mergeDrafts, restoreToDraft } from "./draft"
import { activitySummary, blockSummary, commandDetailsNote, duration, editDiff, editLineCounts, formatCommandDuration, idleLive, printedOutput, resolvedFileChange, thoughtLabel, thoughtMs, timeline, toolLine, type TimelineItem } from "./presentation"

const live = idleLive

const call = (id: string, name: string, input: Record<string, unknown>, end?: ToolCallEntry["end"]): ToolCallEntry => ({
  id: id as never, name, input: JSON.stringify(input), started: end !== undefined ? Option.some(0) : Option.none(), end: end ?? Option.none(),
})

const done = (details: unknown): ToolCallEntry["end"] => Option.some({
  time: 1, outcome: { _tag: "completed", content: [], details: Option.some(details as never) },
})

const step = (id: string, turn: string, parts: StepEntry["parts"], toolCalls: ReadonlyArray<ToolCallEntry>, ended = true): StepEntry => ({
  _tag: "step", id: id as never, turnId: turn as never, model: "m" as never, started: 0, parts, toolCalls,
  end: ended ? Option.some({ time: 10, outcome: { _tag: "completed", finishReason: "stop" }, usage: Option.none(), timings: Option.none() }) : Option.none(),
})

const user = (id: string, text: string): TranscriptEntry => ({ _tag: "user", id: id as never, time: 0, parts: [{ _tag: "text", text }] })

describe("tool lines", () => {
  it("say what a call does, in the present while running and the past once done", () => {
    expect(toolLine(call("1", "read", { path: "/u/notes.md" })).label).toBe("Reading")
    const read = toolLine(call("1", "read", { path: "/u/notes.md" }, done({ _tag: "file_read", path: "/u/notes.md", kind: "file", startLine: Option.some(1), endLine: Option.some(3), totalLines: Option.some(3) })))
    expect([read.label, Option.getOrUndefined(read.target), Option.getOrUndefined(read.path)]).toEqual(["Read", "notes.md", "/u/notes.md"])
    const ran = toolLine(call("2", "shell", { command: "ls -la" }, done({ _tag: "command", workdir: Option.some("/u"), exitCode: Option.some(2), signal: Option.none(), durationMs: 5, timedOut: false, timeoutMs: Option.some(120_000) })))
    expect([ran.label, Option.getOrUndefined(ran.detail)]).toEqual(["Ran", "exit code 2"])
  })

  it("shows the effective timeout on timed-out shell calls and formats expanded command notes", () => {
    expect([0, 180, 999, 1_000, 1_500, 120_000, 120_100].map(formatCommandDuration)).toEqual([
      "0ms", "180ms", "999ms", "1s", "1.5s", "120s", "120.1s",
    ])

    const timedOut120 = call("t1", "shell", { command: "sleep 300" }, done({
      _tag: "command", workdir: Option.some("/u"), exitCode: Option.none(), signal: Option.none(),
      durationMs: 120_100, timedOut: true, timeoutMs: Option.some(120_000),
    }))
    expect(Option.getOrUndefined(toolLine(timedOut120).detail)).toBe("timed out after 120s")

    const timedOutLegacyMs = call("t2", "shell", { command: "sleep 1", timeout: 180 }, done({
      _tag: "command", workdir: Option.some("/u"), exitCode: Option.none(), signal: Option.none(),
      durationMs: 185, timedOut: true, timeoutMs: Option.some(180),
    }))
    expect(Option.getOrUndefined(toolLine(timedOutLegacyMs).detail)).toBe("timed out after 180ms")

    const timedOutLegacyNone = call("t3", "shell", { command: "sleep 300" }, done({
      _tag: "command", workdir: Option.some("/u"), exitCode: Option.none(), signal: Option.none(),
      durationMs: 120_100, timedOut: true, timeoutMs: Option.none(),
    }))
    expect(Option.getOrUndefined(toolLine(timedOutLegacyNone).detail)).toBe("timed out")

    expect(commandDetailsNote(timedOut120, {
      _tag: "command", workdir: Option.some("/u"), exitCode: Option.none(), signal: Option.none(),
      durationMs: 120_100, timedOut: true, timeoutMs: Option.some(120_000),
    }, false)).toBe("Timed out after 120s limit. Took 120.1s.")

    expect(commandDetailsNote(timedOutLegacyMs, {
      _tag: "command", workdir: Option.some("/u"), exitCode: Option.none(), signal: Option.none(),
      durationMs: 185, timedOut: true, timeoutMs: Option.some(180),
    }, true)).toBe("Timed out after 180ms limit. Took 185ms.")

    expect(commandDetailsNote(timedOutLegacyNone, {
      _tag: "command", workdir: Option.some("/u"), exitCode: Option.none(), signal: Option.none(),
      durationMs: 120_100, timedOut: true, timeoutMs: Option.none(),
    }, false)).toBe("Timed out. Took 120.1s.")

    const customCall = call("t4", "shell", { command: "make", timeoutSeconds: 300 })
    const customDetails = {
      _tag: "command" as const, workdir: Option.some("/u"), exitCode: Option.some(0), signal: Option.none(),
      durationMs: 4_200, timedOut: false, timeoutMs: Option.some(300_000),
    }
    expect(commandDetailsNote(customCall, customDetails, true)).toBe("Took 4.2s (300s timeout).")
    expect(commandDetailsNote(customCall, customDetails, false)).toBe("No output. Took 4.2s (300s timeout).")

    const defaultCall = call("t5", "shell", { command: "mkdir foo" })
    const defaultDetails = {
      _tag: "command" as const, workdir: Option.some("/u"), exitCode: Option.some(0), signal: Option.none(),
      durationMs: 15, timedOut: false, timeoutMs: Option.some(120_000),
    }
    expect(commandDetailsNote(defaultCall, defaultDetails, false)).toBe("No output. Took 15ms.")
    expect(commandDetailsNote(defaultCall, defaultDetails, true)).toBeUndefined()
    expect(commandDetailsNote(defaultCall, { ...defaultDetails, exitCode: Option.some(2) }, false)).toBe("No output. Exit code 2. Took 15ms.")
    expect(commandDetailsNote(defaultCall, { ...defaultDetails, exitCode: Option.none(), signal: Option.some("SIGSEGV") }, false)).toBe("No output. Ended by signal SIGSEGV. Took 15ms.")
  })

  it("read a call cut off as stopped", () => {
    const stopped = toolLine(call("3", "shell", { command: "sleep 90" }, Option.some({ time: 1, outcome: { _tag: "interrupted", content: Option.none(), details: Option.none() } })))
    expect([stopped.label, stopped.tone, Option.getOrUndefined(stopped.target)]).toEqual(["Stopped", "stopped", "sleep 90"])
  })

  it("read a call stopped before it started as not run, and count only calls that ran", () => {
    const interrupted: ToolCallEntry["end"] = Option.some({ time: 1, outcome: { _tag: "interrupted", content: Option.none(), details: Option.none() } })
    const stopped = call("4", "shell", { command: "sleep 40" }, interrupted)
    const skipped = { ...call("5", "shell", { command: "echo second" }, interrupted), started: Option.none() }
    expect([toolLine(stopped).label, toolLine(skipped).label]).toEqual(["Stopped", "Not run"])
    expect(blockSummary([stopped, skipped])).toBe("Ran 1 command, 1 not run")
    expect(blockSummary([skipped])).toBe("1 call not run")
  })

  it("says how long a turn worked in seconds, then minutes and seconds, then hours and minutes", () => {
    expect([0, 15_000, 45_900, 60_000, 75_000, 3_599_000, 7_500_000].map(duration)).toEqual(["0s", "15s", "45s", "1m 0s", "1m 15s", "59m 59s", "2h 5m"])
  })

  it("shows saved output as printed, each redrawn state of a line on its own", () => {
    expect(printedOutput("\rUploading 10%\rUploading 20%\rUploading 50%\nfinished\n")).toBe("Uploading 10%\nUploading 20%\nUploading 50%\nfinished\n")
    expect(printedOutput("a\r\nb\r\r\nc")).toBe("a\nb\nc")
  })

  it("counts an edit's added and removed lines", () => {
    expect(editLineCounts("a\nb\nc", "a\nB\nc\nd")).toEqual({ added: 2, removed: 1 })
  })

  it("shows an edit with its unchanged lines as context, matching its counts", () => {
    const diff = editDiff("- Dana: draft\n- Luis: fix\n- Priya: schedule", "- Dana: send\n- Luis: fix\n- Priya: schedule\n- Tom: call")
    expect(diff.map((line) => `${line._tag === "same" ? " " : line._tag === "added" ? "+" : "-"}${line.text}`)).toEqual([
      "-- Dana: draft", "+- Dana: send", " - Luis: fix", " - Priya: schedule", "+- Tom: call",
    ])
  })
})

describe("timeline", () => {
  it("merges consecutive tool calls across steps into one block and summarizes it once done", () => {
    const reads = [1, 2, 3].map((n) => call(`r${n}`, "read", { path: `/f${n}` }, done({ _tag: "file_read", path: `/f${n}`, kind: "file", startLine: Option.some(1), endLine: Option.some(1), totalLines: Option.some(1) })))
    const entries = [
      user("u1", "go"),
      step("s1", "t1", [{ _tag: "reasoning", text: "think", time: { started: 0, ended: 1 } }], reads.slice(0, 2)),
      step("s2", "t1", [], reads.slice(2)),
      step("s3", "t1", [{ _tag: "text", text: "All read.", time: { started: 0, ended: 1 } }], []),
    ]
    const items = timeline(entries, live, false)
    expect(items.map((item) => item._tag)).toEqual(["user", "activity", "text", "turn_end"])
    const block = items[1]!
    expect(block._tag === "activity" && block.calls.length).toBe(3)
    expect(block._tag === "activity" && block.items.some((item) => item._tag === "thought")).toBe(true)
    expect(block._tag === "activity" && block.running).toBe(false)
    expect(activitySummary({ items: [], calls: reads })).toBe("Read 3 files")
  })

  it("says plainly why a turn failed, keeping the engine's message as detail and dropping the repeated notice", () => {
    const failed: StepEntry = {
      ...step("s1", "t1", [], []),
      end: Option.some({ time: 10, outcome: { _tag: "failed", failure: { type: "model_unavailable", message: "worker lost during load", retryable: true } }, usage: Option.none(), timings: Option.none() }),
    }
    const items = timeline([user("u1", "go"), failed, { _tag: "notice", time: 11, turnId: "t1" as never, kind: "failed", toolCallLimit: Option.none() }], live, false)
    expect(items.map((item) => item._tag)).toEqual(["user", "failure", "turn_end"])
    const failure = items[1]!
    expect(failure._tag === "failure" && [failure.headline, failure.detail]).toEqual(["The model couldn’t load.", "worker lost during load"])
  })

  it("shows a retried step's thinking once, leaving out what the failed attempts produced", () => {
    const thinking = [{ _tag: "reasoning" as const, text: "Let me look.", time: { started: 0, ended: 1400 } }]
    const attempt = (id: string): StepEntry => ({
      ...step(id, "t1", thinking, []),
      end: Option.some({ time: 10, outcome: { _tag: "failed", failure: { type: "server", message: "0 are available", retryable: true } }, usage: Option.none(), timings: Option.none() }),
    })
    const entries = [user("u1", "go"), attempt("s1"), attempt("s2"), step("s3", "t1", [...thinking, { _tag: "text", text: "Done.", time: { started: 1400, ended: 1500 } }], [])]
    expect(timeline(entries, live, false).map((item) => item._tag)).toEqual(["user", "activity", "text", "turn_end"])
  })

  it("keeps a message delivered between a turn's steps inside that turn, ending it once", () => {
    const ran = call("c1", "shell", { command: "ls" }, done({ _tag: "command", workdir: Option.some("/u"), exitCode: Option.some(0), signal: Option.none(), durationMs: 5, timedOut: false, timeoutMs: Option.some(120_000) }))
    const entries = [
      user("u1", "list files"),
      step("s1", "t1", [], [ran]),
      user("u2", "and count lines"),
      step("s2", "t1", [{ _tag: "text", text: "Done.", time: { started: 0, ended: 1 } }], []),
      user("u3", "next"),
      step("s3", "t2", [{ _tag: "text", text: "Ok.", time: { started: 0, ended: 1 } }], []),
    ]
    expect(timeline(entries, live, false).map((item) => item._tag)).toEqual(["user", "activity", "user", "text", "turn_end", "user", "text", "turn_end"])
  })

  it("shows the running step's live text and leaves the turn open", () => {
    const entries = [user("u1", "hi"), step("s1", "t1", [], [], false)]
    const items = timeline(entries, { ...live, stepId: Option.some("s1" as never), text: ["Hel", "lo"] }, true)
    expect(items.map((item) => item._tag)).toEqual(["user", "text", "turn_end"])
    expect(items[1]!._tag === "text" && items[1]!.text).toBe("Hello")
    expect(Option.isNone(footer(items).ended)).toBe(true)
  })
})

const footer = (items: ReadonlyArray<TimelineItem>) => {
  const last = items.at(-1)!
  if (last._tag !== "turn_end") throw new Error(`expected a footer, got ${last._tag}`)
  return last
}
const activities = (items: ReadonlyArray<TimelineItem>) =>
  items.flatMap((item) => item._tag === "activity" ? [item] : [])
const thought = (text: string) => ({ _tag: "reasoning" as const, text, time: { started: 0, ended: 1 } })
const said = (text: string) => ({ _tag: "text" as const, text, time: { started: 0, ended: 1 } })
const sentAt = (id: string, text: string, time: number): TranscriptEntry => ({ _tag: "user", id: id as never, time, parts: [{ _tag: "text", text }] })
const endingAt = (entry: StepEntry, time: number): StepEntry => ({ ...entry, end: Option.map(entry.end, (end) => ({ ...end, time })) })
const ran = (id: string, command: string, exit = 0) =>
  call(id, "shell", { command }, done({ _tag: "command", workdir: Option.some("/u"), exitCode: Option.some(exit), signal: Option.none(), durationMs: 5, timedOut: false, timeoutMs: Option.some(120_000) }))
const edited = (id: string, path: string) =>
  call(id, "edit", { path }, done({
    _tag: "file_change",
    changes: [{ path, type: "edit", lines: Option.some(1), replacements: Option.some(1), startLine: Option.some(1), before: Option.some("a"), after: Option.some("b") }],
  }))
const failed = (id: string, path: string): ToolCallEntry =>
  call(id, "read", { path }, Option.some({ time: 1, outcome: { _tag: "failed", message: "No such file", content: Option.none(), details: Option.none() } }))

describe("activity rows and the turn footer", () => {
  it("gives a turn with only text no rows, and a footer timed from the message to the last step", () => {
    const items = timeline([sentAt("u1", "hi", 1_000), endingAt(step("s1", "t1", [said("Hello!")], []), 13_500)], live, false)
    expect(items.map((item) => item._tag)).toEqual(["user", "text", "turn_end"])
    const end = footer(items)
    expect([end.started, Option.getOrUndefined(end.ended), duration(Option.getOrThrow(end.ended) - end.started)]).toEqual([1_000, 13_500, "12s"])
    expect(end.text).toBe("Hello!")
  })

  it("shows thinking with no calls as its own row, summarized as thought", () => {
    const items = timeline([user("u1", "why"), step("s1", "t1", [thought("Hmm."), said("Because.")], [])], live, false)
    expect(items.map((item) => item._tag)).toEqual(["user", "activity", "text", "turn_end"])
    const [row] = activities(items)
    expect([row!.items.map((item) => item._tag), row!.running, activitySummary(row!)]).toEqual([["thought"], false, "Thought for <1s"])
  })

  it("summarizes a row of one call as that call", () => {
    const items = timeline([user("u1", "go"), step("s1", "t1", [], [ran("c1", "bun test")]), step("s2", "t1", [said("Passed.")], [])], live, false)
    const [row] = activities(items)
    expect(activitySummary(row!)).toBe("Ran bun test")
  })

  it("splits activity into a row per stretch between pieces of text, each summarized on its own", () => {
    const entries = [
      user("u1", "fix the loader"),
      step("s1", "t1", [thought("Look first.")], [ran("c1", "rg loadConfig"), ran("c2", "cat loader.ts")]),
      step("s2", "t1", [said("It reads two places. I'll merge them."), thought("Edit both.")], [edited("e1", "/a.ts"), edited("e2", "/b.ts")]),
      step("s3", "t1", [], [ran("c3", "bun test")]),
      step("s4", "t1", [said("Done.")], []),
    ]
    const items = timeline(entries, live, false)
    expect(items.map((item) => item._tag)).toEqual(["user", "activity", "text", "activity", "text", "turn_end"])
    expect(activities(items).map((row) => activitySummary(row))).toEqual(["Ran 2 commands", "Edited 2 files, ran 1 command"])
    expect(activities(items).map((row) => row.items.map((item) => item._tag))).toEqual([["thought", "call", "call"], ["thought", "call", "call", "call"]])
    expect(activities(items).every((row) => !row.running)).toBe(true)
    expect(footer(items).text).toBe("It reads two places. I'll merge them.\n\nDone.")
  })

  it("keeps a failed call in its row for the warning, alongside the calls that worked", () => {
    const items = timeline([user("u1", "go"), step("s1", "t1", [], [ran("c1", "ls"), failed("r1", "/gone")]), step("s2", "t1", [said("It's gone.")], [])], live, false)
    const [row] = activities(items)
    expect(row!.calls.filter((c) => Option.exists(c.end, ({ outcome }) => outcome._tag === "failed")).length).toBe(1)
    expect(activitySummary(row!)).toBe("Ran 1 command, read 1 file")
  })

  it("marks the last row of a running turn as in progress, with earlier rows done and the footer open", () => {
    const running: ToolCallEntry = { ...call("c2", "shell", { command: "bun test" }), started: Option.some(5) }
    const entries = [
      sentAt("u1", "go", 100),
      step("s1", "t1", [], [ran("c1", "ls")]),
      step("s2", "t1", [said("Now the tests.")], [running], false),
    ]
    const items = timeline(entries, { ...live, stepId: Option.some("s2" as never) }, true)
    expect(items.map((item) => item._tag)).toEqual(["user", "activity", "text", "activity", "turn_end"])
    expect(activities(items).map((row) => row.running)).toEqual([false, true])
    const end = footer(items)
    expect([end.started, Option.isNone(end.ended)]).toEqual([100, true])
  })

  it("keeps the last row in progress while the model thinks after a call that finished", () => {
    const entries = [user("u1", "go"), step("s1", "t1", [], [ran("c1", "ls")]), step("s2", "t1", [], [], false)]
    const items = timeline(entries, { ...live, stepId: Option.some("s2" as never), reasoning: ["Next I should"] }, true)
    const [row] = activities(items)
    expect([row!.running, row!.items.map((item) => item._tag)]).toEqual([true, ["call", "thought"]])
    const last = row!.items.at(-1)!
    expect(last._tag === "thought" && last.active).toBe(true)
  })

  it("times a thought from its first token to its last, and a row of only thinking by its thoughts added up", () => {
    const thinking = (text: string, started: number, ended: number) => ({ _tag: "reasoning" as const, text, time: { started, ended } })
    const entries = [
      user("u1", "why"),
      step("s1", "t1", [thinking("First.", 1_000, 46_000)], []),
      step("s2", "t1", [thinking("Then.", 50_000, 130_400), said("Because.")], []),
    ]
    const [row] = activities(timeline(entries, live, false))
    const thoughts = row!.items.flatMap((item) => item._tag === "thought" ? [item] : [])
    expect(thoughts.map((item) => [item.started, Option.getOrUndefined(item.ended), thoughtLabel(thoughtMs(item), false)])).toEqual([
      [1_000, 46_000, "Thought for 45s"],
      [50_000, 130_400, "Thought for 1m 20s"],
    ])
    expect(activitySummary(row!)).toBe("Thought for 2m 5s")
  })

  it("counts live thinking from its first token, continuing a thought already recorded", () => {
    const running = (parts: StepEntry["parts"], reasoningStarted: number) => {
      const entries = [user("u1", "go"), step("s1", "t1", parts, [], false)]
      const items = timeline(entries, { ...live, stepId: Option.some("s1" as never), reasoning: ["more"], reasoningStarted: Option.some(reasoningStarted) }, true)
      return activities(items)[0]!.items.at(-1)!
    }
    const fresh = running([], 7_000)
    expect(fresh._tag === "thought" && [fresh.active, fresh.started, Option.isNone(fresh.ended)]).toEqual([true, 7_000, true])
    const continued = running([{ _tag: "reasoning", text: "Start", time: { started: 2_000, ended: 6_000 } }], 7_000)
    expect(continued._tag === "thought" && [continued.text, continued.started]).toEqual(["Startmore", 2_000])
  })

  it("labels thinking under a second plainly, then by its time", () => {
    expect([thoughtLabel(400, false), thoughtLabel(400, true), thoughtLabel(4_000, true), thoughtLabel(125_000, false)])
      .toEqual(["Thought for <1s", "Thinking", "Thinking for 4s", "Thought for 2m 5s"])
  })

  it("ends a row once the model starts writing text, leaving only the footer counting", () => {
    const entries = [user("u1", "go"), step("s1", "t1", [], [ran("c1", "ls")]), step("s2", "t1", [], [], false)]
    const items = timeline(entries, { ...live, stepId: Option.some("s2" as never), text: ["Here is"] }, true)
    expect(items.map((item) => item._tag)).toEqual(["user", "activity", "text", "turn_end"])
    expect(activities(items)[0]!.running).toBe(false)
    expect(Option.isNone(footer(items).ended)).toBe(true)
  })

  it("counts a turn asked for but not yet begun from its message", () => {
    const items = timeline([sentAt("u1", "go", 42)], live, true)
    expect(items.map((item) => item._tag)).toEqual(["user", "turn_end"])
    expect([footer(items).started, Option.isNone(footer(items).ended)]).toEqual([42, true])
    expect(timeline([sentAt("u1", "go", 42)], live, false).map((item) => item._tag)).toEqual(["user"])
  })

  it("times each turn from its own message", () => {
    const entries = [
      sentAt("u1", "one", 0), endingAt(step("s1", "t1", [said("A")], []), 5_000),
      sentAt("u2", "two", 60_000), endingAt(step("s2", "t2", [said("B")], []), 135_000),
    ]
    const ends = timeline(entries, live, false).flatMap((item) => item._tag === "turn_end" ? [duration(Option.getOrThrow(item.ended) - item.started)] : [])
    expect(ends).toEqual(["5s", "1m 15s"])
  })
})

describe("resolvedFileChange (Finding 2) and draft merging/restoration (Finding 7)", () => {
  it("derives exact-edit diffs and verbatim-write content from call input, using overrides only when persisted", () => {
    const exactEdit = call(
      "e1",
      "edit",
      { path: "/repo/a.ts", oldString: "const x = 1", newString: "const x = 2\nconst y = 3" },
      done({
        _tag: "file_change",
        changes: [{ path: "/repo/a.ts", type: "edit", lines: Option.some(2), replacements: Option.some(1), startLine: Option.some(1), before: Option.none(), after: Option.none() }],
      }),
    )
    expect(toolLine(exactEdit).target).toEqual(Option.some("a.ts +2 −1"))

    const writeCall = call(
      "w1",
      "write",
      { path: "/repo/b.ts", content: "export const b = 42\n" },
      done({
        _tag: "file_change",
        changes: [{ path: "/repo/b.ts", type: "create", lines: Option.some(1), replacements: Option.none(), startLine: Option.none(), before: Option.none(), after: Option.none() }],
      }),
    )
    const writeChange = Option.getOrThrow(writeCall.end).outcome
    if (writeChange._tag !== "completed" || Option.isNone(writeChange.details) || writeChange.details.value._tag !== "file_change") throw new Error("expected file_change")
    const resolved = resolvedFileChange(writeCall, writeChange.details.value.changes[0]!, 0)
    expect(Option.getOrUndefined(resolved.after)).toBe("export const b = 42\n")
  })

  it("shifts inline mention offsets on failed-send merge and assigns unique occurrence IDs across repeated withdrawals", () => {
    // 1. User sent `current` ("Check @a.ts"), which failed while user typed `typed` ("Also see @b.ts").
    const current = {
      ...emptyDraft,
      text: "Check @a.ts",
      mentions: [{ occurrenceId: "m-1", attachment: { type: "mention_file" as const, path: "a.ts" }, placement: { _tag: "inline" as const, start: 6, end: 11 } }],
    }
    const typed = {
      ...emptyDraft,
      text: "Also see @b.ts",
      mentions: [{ occurrenceId: "m-2", attachment: { type: "mention_file" as const, path: "b.ts" }, placement: { _tag: "inline" as const, start: 9, end: 14 } }],
    }
    let merged = mergeDrafts(current, typed)
    expect(merged.text).toBe("Check @a.ts\n\nAlso see @b.ts")

    // 2. Restore two more withdrawn messages separately, each with an inline mention.
    merged = restoreToDraft(merged, [{
      parts: [
        { _tag: "text", text: "First " },
        { _tag: "file_mention", path: "/c.ts", range: Option.none(), snapshot: Option.none() },
      ],
    }])
    merged = restoreToDraft(merged, [{
      parts: [
        { _tag: "text", text: "Zero " },
        { _tag: "file_mention", path: "/d.ts", range: Option.none(), snapshot: Option.none() },
      ],
    }])

    // Every mention must have a unique occurrenceId AND point to its exact token substring!
    const ids = merged.mentions.map((m) => m.occurrenceId)
    expect(new Set(ids).size).toBe(4)
    for (const m of merged.mentions) {
      expect(m.placement._tag).toBe("inline")
      if (m.placement._tag === "inline") {
        const slice = merged.text.slice(m.placement.start, m.placement.end)
        expect(slice).toBe(`@${m.attachment.path}`)
      }
    }

    // Removing one mention by occurrenceId leaves the other 3 intact!
    const removedId = merged.mentions[1]!.occurrenceId
    const remaining = merged.mentions.filter((m) => m.occurrenceId !== removedId)
    expect(remaining).toHaveLength(3)
    expect(remaining.map((m) => m.attachment.path)).toEqual(["/d.ts", "a.ts", "b.ts"])
  })
})

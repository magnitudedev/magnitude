import { renderToStaticMarkup } from "react-dom/server"
import { describe, expect, it } from "vitest"
import { Option } from "effect"
import type { BlobId, LiveState, SessionId, StepEntry, StoredFile, ToolCallEntry, TranscriptEntry } from "@magnitudedev/sdk"
import { idleLive, timeline } from "@magnitudedev/client-common"
import { ActivityRow, Transcript, type TranscriptActions } from "./transcript"
import { ToolLineRow } from "./tool-line"

const actions: TranscriptActions = {
  sessionId: "s" as SessionId,
  notify: () => {},
  openFile: () => {},
  openBlob: () => {},
  openPart: () => {},
  modelName: (id) => id,
}

const user = (id: string, time: number): TranscriptEntry => ({ _tag: "user", id: id as never, time, parts: [{ _tag: "text", text: "go" }] })
const step = (id: string, parts: StepEntry["parts"], toolCalls: ReadonlyArray<ToolCallEntry>, ended?: number): StepEntry => ({
  _tag: "step", id: id as never, turnId: "t1" as never, model: "m" as never, started: 0, parts, toolCalls,
  end: ended === undefined ? Option.none() : Option.some({ time: ended, outcome: { _tag: "completed", finishReason: "stop" }, usage: Option.none(), timings: Option.none() }),
})
const said = (text: string) => ({ _tag: "text" as const, text, time: { started: 0, ended: 1 } })
const thought = (text: string) => ({ _tag: "reasoning" as const, text, time: { started: 0, ended: 1 } })
const ran = (id: string, command: string): ToolCallEntry => ({
  id: id as never, name: "shell", input: JSON.stringify({ command }), started: Option.some(0),
  end: Option.some({
    time: 1,
    outcome: {
      _tag: "completed",
      content: [],
      details: Option.some({ _tag: "command", workdir: Option.some("/u"), exitCode: Option.some(0), signal: Option.none(), durationMs: 1, timedOut: false, timeoutMs: Option.none() }),
    },
  }),
})
const failedRead = (id: string): ToolCallEntry => ({
  id: id as never, name: "read", input: JSON.stringify({ path: "/gone.txt" }), started: Option.some(0),
  end: Option.some({ time: 1, outcome: { _tag: "failed", message: "No such file", content: Option.none(), details: Option.none() } }),
})
const running = (id: string, command: string): ToolCallEntry => ({ id: id as never, name: "shell", input: JSON.stringify({ command }), started: Option.some(0), end: Option.none() })

const render = (entries: ReadonlyArray<TranscriptEntry>, live: LiveState = idleLive, isRunning = false) =>
  renderToStaticMarkup(<Transcript entries={entries} live={live} running={isRunning} actions={actions} />)
const rows = (html: string) => [...html.matchAll(/class="chat-tool-label( chat-status-shimmer)?">([^<]*)</g)].map((m) => `${m[1] ? "~" : ""}${m[2]}`)

describe("the transcript's activity rows and footer", () => {
  it("shows only the footer for a turn of text, with the hover details after it", () => {
    const html = render([user("u1", 0), step("s1", [said("Hello!")], [], 12_000)])
    expect(rows(html)).toEqual([])
    expect(html).toContain("Worked for 12s")
    expect(html.indexOf("Worked for")).toBeLessThan(html.lastIndexOf("chat-message-actions"))
    expect(html).toContain('aria-label="Copy response"')
  })

  it("shows only weighted prefill and decode speeds for a multi-step turn", () => {
    const measured = (id: string, ms: number): StepEntry => ({
      ...step(id, [], []),
      end: Option.some({
        time: ms, outcome: { _tag: "completed", finishReason: "stop" },
        usage: Option.some({
          inputTokens: 150, cachedTokens: Option.some(100), outputTokens: 11,
          cacheWriteTokens: Option.none(), reasoningTokens: Option.none(), draftTokens: Option.none(), acceptedDraftTokens: Option.none(),
        }),
        timings: Option.some({ prefillMs: Option.some(ms), decodeMs: Option.some(ms * 2), timeToFirstTokenMs: Option.some(ms + 10) }),
      }),
    })
    const html = render([user("u1", 0), measured("a", 100), measured("b", 300), step("c", [said("Done.")], [], 2000)])
    expect(html).not.toContain("TTFT")
    expect(html).toContain("Prefill 250 tok/s")
    expect(html).toContain("Decode 25 tok/s")

    const half = render([user("u1", 0), measured("a", 800), step("b", [said("Done.")], [], 2000)])
    expect(half).toContain("Prefill 63 tok/s")
    expect(half).toContain("Decode 6 tok/s")
    const below = render([user("u1", 0), measured("a", 400), step("b", [said("Done.")], [], 2000)])
    expect(below).toContain("Decode 13 tok/s")
  })

  it("shows a row per stretch of activity between text, with the commands behind a disclosure", () => {
    const html = render([
      user("u1", 0),
      step("s1", [thought("look")], [ran("c1", "ls"), ran("c2", "cat a")], 1),
      step("s2", [said("Merging."), thought("edit")], [ran("c3", "bun test")], 2),
      step("s3", [said("Done.")], [], 125_000),
    ])
    expect(rows(html)).toEqual(["Worked for &lt;1s", "Worked for &lt;1s"])
    expect(html).toContain("Worked for 2m 5s")
    expect(html).not.toContain("bun test")
    expect(html).toContain('aria-expanded="false"')
  })

  it("summarizes a row of only thinking by how long it thought", () => {
    const thinking = { _tag: "reasoning" as const, text: "hmm", time: { started: 1_000, ended: 46_000 } }
    expect(rows(render([user("u1", 0), step("s1", [thinking, said("Because.")], [], 50_000)]))).toEqual(["Thought for 45s"])
    expect(rows(render([user("u1", 0), step("s1", [thought("hmm"), said("Because.")], [], 3_000)]))).toEqual(["Thought for &lt;1s"])
  })

  it("keeps a recovered tool failure out of the activity summary", () => {
    const html = render([user("u1", 0), step("s1", [], [ran("c1", "ls"), failedRead("r1")], 1), step("s2", [said("Gone.")], [], 2_000)])
    expect(rows(html)).toEqual(["Worked for &lt;1s"])
    expect(html).not.toContain("chat-tool-icon-error")
    expect(html).not.toContain("1 failed")
  })

  it("marks a row whose call was stopped with the stop icon instead of a checkmark", () => {
    const stoppedCall: ToolCallEntry = { ...running("c1", "sleep 45"), end: Option.some({ time: 1, outcome: { _tag: "interrupted", content: Option.none(), details: Option.none() } }) }
    const html = render([user("u1", 0), step("s1", [thought("run it")], [stoppedCall], 1)])
    expect(html).toContain('data-tone="stopped"')
    expect(html).not.toContain(">stopped<")
  })

  it("does not repeat that a row's only call failed", () => {
    const html = render([user("u1", 0), step("s1", [thought("look")], [failedRead("r1")], 1), step("s2", [said("Gone.")], [], 2_000)])
    expect(rows(html)).toEqual(["Worked for &lt;1s"])
    expect(html).not.toContain("1 failed")
  })

  it("shows the active tool without an additional working status", () => {
    const now = Date.now()
    const html = render(
      [user("u1", now - 5_000), step("s1", [], [ran("c1", "ls")], 1), step("s2", [said("Testing now.")], [running("c2", "bun test")])],
      { ...idleLive, stepId: Option.some("s2" as never) },
      true,
    )
    expect(rows(html)).toEqual(["Ran", "~Running"])
    expect(html).toContain(">ls</span>")
    expect(html).toContain(">bun test</span>")
    expect(html).not.toContain("chat-turn-end")
    expect(html).not.toContain("chat-status-line")
  })

  it("collapses a single-action activity group into one level instead of nested disclosures", () => {
    const singleThought = timeline(
      [user("u1", 0), step("s1", [{ _tag: "reasoning", text: "quick check", time: { started: 1_000, ended: 2_000 } }, said("Done.")], [], 3_000)],
      idleLive,
      false,
    ).find((item) => item._tag === "activity")!
    const thoughtHtml = renderToStaticMarkup(<ActivityRow item={singleThought} live={idleLive} actions={actions} running={false} initialOpen />)
    expect(thoughtHtml.match(/<button /g)).toHaveLength(1)
    expect(thoughtHtml).toContain("Thought for 1s")
    expect(thoughtHtml).toContain("quick check")
    expect(thoughtHtml).not.toContain("chat-tool-line")

    const singleCall = timeline(
      [user("u1", 0), step("s1", [], [ran("c1", "git status")], 1), step("s2", [said("Clean.")], [], 2)],
      idleLive,
      false,
    ).find((item) => item._tag === "activity")!
    const callHtml = renderToStaticMarkup(<ActivityRow item={singleCall} live={idleLive} actions={actions} running={false} initialOpen />)
    expect(callHtml.match(/<button /g)).toHaveLength(1)
    expect(callHtml).toContain("workspace-activity-single")
    expect(callHtml).toContain("git status")
    expect(callHtml).toContain("chat-tool-details")
    expect(callHtml).not.toContain("Worked for")

    const multi = timeline(
      [user("u1", 0), step("s1", [thought("check status")], [ran("c1", "git status")], 1), step("s2", [said("Clean.")], [], 2)],
      idleLive,
      false,
    ).find((item) => item._tag === "activity")!
    const multiHtml = renderToStaticMarkup(<ActivityRow item={multi} live={idleLive} actions={actions} running={false} initialOpen />)
    expect(multiHtml).toContain("Worked for")
    expect(multiHtml.match(/<button /g)).toHaveLength(3)
  })

  it("shows thinking in progress as a shimmering row counting from its first token", () => {
    const thinking = (startedAgo: number) => rows(render([user("u1", Date.now()), step("s1", [], [])],
      { ...idleLive, stepId: Option.some("s1" as never), reasoning: ["Let me"], reasoningStarted: Option.some(Date.now() - startedAgo) }, true))
    expect(thinking(0)).toEqual(["~Thinking"])
    expect(thinking(4_000)[0]).toMatch(/^~Thinking for \d+s$/)
  })

  it("counts a turn that has not begun yet from its message", () => {
    const html = render([user("u1", Date.now() - 2_000)], idleLive, true)
    expect(html).toContain(">Working<")
    expect(html).toMatch(/role="timer"[^>]*>[12]s</)
  })

  it("shows one inline loading phase with elapsed time, including after a tool finishes", () => {
    const live: LiveState = {
      ...idleLive, stepId: Option.some("s2" as never),
      phase: Option.some({ phase: { _tag: "model_loading", stage: "initializing" }, progress: Option.none() }),
    }
    for (const prior of [[], [step("s1", [], [ran("c1", "ls")], 1)]]) {
      const html = render([user("u1", Date.now() - 7_000), ...prior, step("s2", [], [])], live, true)
      expect(html.match(/chat-status-shimmer/g)).toHaveLength(1)
      expect(html).toContain(">Loading kernels<")
      expect(html).toContain("Preparing execution graph")
      expect(html).toMatch(/role="timer"[^>]*>[67]s</)
      expect(html).not.toContain("Working")
    }
  })

  it("shows one inline status during compaction", () => {
    const html = render([user("u1", 0), step("s1", [], [], 1),
      { _tag: "compaction", id: "cmp1" as never, started: 2, end: Option.none() },
    ], { ...idleLive, compacting: true }, true)
    expect(html.match(/role="status"/g)).toHaveLength(1)
    expect(html).toContain("Compacting conversation")
  })

  it("distinguishes stopped compaction from failed compaction", () => {
    const stopped = render([
      user("u1", 0),
      { _tag: "compaction", id: "cmp1" as never, started: 1, end: Option.some({ time: 2, outcome: { _tag: "interrupted" }, usage: Option.none(), timings: Option.none() }) },
    ])
    const failed = render([
      user("u1", 0),
      { _tag: "compaction", id: "cmp2" as never, started: 1, end: Option.some({ time: 2, outcome: { _tag: "failed", failure: { type: "server", message: "boom", retryable: true } }, usage: Option.none(), timings: Option.none() }) },
    ])
    expect(stopped).toContain("Stopped summarizing")
    expect(stopped).not.toContain("Couldn&#x27;t summarize")
    expect(failed).toContain("Couldn&#x27;t summarize the earlier conversation")
  })

  it("renders tool-limit pause notices with the configured limit and falls back to 100 for legacy entries", () => {
    const custom250 = render([
      user("u1", 0),
      { _tag: "notice", time: 1, turnId: "t1" as never, kind: "tool_limit", toolCallLimit: Option.some(250) },
    ])
    expect(custom250).toContain("Paused after 250 tool calls. Send a message to continue.")

    const custom5 = render([
      user("u1", 0),
      { _tag: "notice", time: 1, turnId: "t1" as never, kind: "tool_limit", toolCallLimit: Option.some(5) },
    ])
    expect(custom5).toContain("Paused after 5 tool calls. Send a message to continue.")

    const singular = render([
      user("u1", 0),
      { _tag: "notice", time: 1, turnId: "t1" as never, kind: "tool_limit", toolCallLimit: Option.some(1) },
    ])
    expect(singular).toContain("Paused after 1 tool call. Send a message to continue.")

    const legacy = render([
      user("u1", 0),
      { _tag: "notice", time: 1, turnId: "t1" as never, kind: "tool_limit", toolCallLimit: Option.none() },
    ])
    expect(legacy).toContain("Paused after 100 tool calls. Send a message to continue.")
  })
})

describe("ToolLineRow preserves every recorded block, saved spill, interrupted/failed output, and multi-file change (Findings 2 & 6)", () => {
  const blob = (id: string, mediaType: string, name?: string): StoredFile => ({
    id: id as BlobId,
    mediaType,
    bytes: 128,
    name: Option.fromNullable(name),
    width: Option.none(),
    height: Option.none(),
    durationMs: Option.none(),
    truncated: Option.none(),
  })

  const renderOpen = (call: ToolCallEntry) =>
    renderToStaticMarkup(
      <ToolLineRow call={call} sessionId={"s1" as SessionId} openFile={() => {}} openBlob={() => {}} open onToggle={() => {}} />,
    )

  it.each(["read", "write"])("uses one file button instead of a disclosure for a completed %s", name => {
    const html = renderOpen({
      id: "file" as never, name, input: JSON.stringify({ path: "/repo/notes.md" }), started: Option.some(0),
      end: Option.some({ time: 1, outcome: { _tag: "completed", details: Option.none(), content: [] } }),
    })
    expect(html.match(/<button /g)).toHaveLength(1)
    expect(html).toContain('title="/repo/notes.md"')
    expect(html).toContain(">notes.md</span>")
    expect(html).not.toContain("aria-expanded")
    expect(html).not.toContain("chat-tool-details")
  })

  it.each(["read", "edit"])("renders a %s error once without an empty disclosure", name => {
    const html = renderOpen({ ...failedRead("failed"), name })
    expect(html.match(/No such file/g)).toHaveLength(1)
    expect(html).toContain("gone.txt")
    expect(html).not.toContain("<button")
    expect(html).not.toContain("aria-expanded")
    expect(html).not.toContain("chat-tool-details")
  })

  it("keeps one disclosure for a directory listing or a command", () => {
    const listing: ToolCallEntry = {
      id: "list" as never, name: "read", input: "{}", started: Option.some(0),
      end: Option.some({ time: 1, outcome: { _tag: "completed", content: [], details: Option.some({
        _tag: "file_read", path: "/repo", kind: "directory", startLine: Option.none(), endLine: Option.none(), totalLines: Option.none(),
      }) } }),
    }
    for (const call of [listing, ran("command", "ls")]) {
      const html = renderOpen(call)
      expect(html.match(/<button /g)).toHaveLength(1)
      expect(html).toContain('aria-expanded="true"')
      expect(html).toContain("chat-tool-details")
    }
  })

  it("renders two spilled text blocks with a clickable image chip between them in exact order", () => {
    const call: ToolCallEntry = {
      id: "c-multi" as never,
      name: "custom",
      input: "{}",
      started: Option.some(0),
      end: Option.some({
        time: 1,
        outcome: {
          _tag: "completed",
          content: [
            { _tag: "text", text: "PART_ONE", saved: Option.some(blob("b1", "text/plain")), truncated: Option.some(true) },
            { _tag: "file", file: blob("img1", "image/png", "chart.png") },
            { _tag: "text", text: "PART_TWO", saved: Option.some(blob("b2", "text/plain")), truncated: Option.some(true) },
          ],
          details: Option.none(),
        },
      }),
    }
    const html = renderOpen(call)
    const i1 = html.indexOf("PART_ONE")
    const iImg = html.indexOf("chart.png")
    const i2 = html.indexOf("PART_TWO")
    expect(i1).toBeGreaterThan(-1)
    expect(iImg).toBeGreaterThan(i1)
    expect(i2).toBeGreaterThan(iImg)
    expect(html.match(/Show full output/g)).toHaveLength(2)
    expect(html).toContain("chat-chip-open")
  })

  it("renders partial output and saved spill on interrupted and failed tool outcomes", () => {
    const interruptedCmd: ToolCallEntry = {
      id: "c-int" as never,
      name: "shell",
      input: JSON.stringify({ command: "tail -f log" }),
      started: Option.some(0),
      end: Option.some({
        time: 1,
        outcome: {
          _tag: "interrupted",
          content: Option.some([{ _tag: "text", text: "PARTIAL_LINE_42", saved: Option.some(blob("b-int", "text/plain")), truncated: Option.some(true) }]),
          details: Option.none(),
        },
      }),
    }
    const intHtml = renderOpen(interruptedCmd)
    expect(intHtml).toContain("Stopped before it finished.")
    expect(intHtml).toContain("PARTIAL_LINE_42")
    expect(intHtml).toContain("show full saved output")

    const failedWithSpill: ToolCallEntry = {
      id: "c-fail" as never,
      name: "custom",
      input: "{}",
      started: Option.some(0),
      end: Option.some({
        time: 1,
        outcome: {
          _tag: "failed",
          message: "Command failed",
          content: Option.some([{ _tag: "text", text: "STDERR_HEAD", saved: Option.some(blob("b-fail", "text/plain")), truncated: Option.some(true) }]),
          details: Option.none(),
        },
      }),
    }
    const failHtml = renderOpen(failedWithSpill)
    expect(failHtml.match(/Command failed/g)).toHaveLength(1)
    expect(failHtml).toContain("STDERR_HEAD")
    expect(failHtml).toContain("Show full output")
  })

  it("renders all files in a multi-file change and derives exact-edit diffs from call input", () => {
    const multiChange: ToolCallEntry = {
      id: "c-patch" as never,
      name: "apply_patch",
      input: "{}",
      started: Option.some(0),
      end: Option.some({
        time: 1,
        outcome: {
          _tag: "completed",
          content: [],
          details: Option.some({
            _tag: "file_change",
            changes: [
              { path: "/repo/first.ts", type: "edit", lines: Option.some(1), replacements: Option.some(1), startLine: Option.some(1), before: Option.some("old1"), after: Option.some("new1") },
              { path: "/repo/second.ts", type: "edit", lines: Option.some(1), replacements: Option.some(1), startLine: Option.some(1), before: Option.some("old2"), after: Option.some("new2") },
            ],
          }),
        },
      }),
    }
    const multiHtml = renderOpen(multiChange)
    expect(multiHtml).toContain("/repo/first.ts")
    expect(multiHtml).toContain("/repo/second.ts")
    expect(multiHtml).toContain("new1")
    expect(multiHtml).toContain("new2")
    expect(multiHtml.match(/chat-tool-diff/g)).toHaveLength(2)

    const exactEdit: ToolCallEntry = {
      id: "c-exact" as never,
      name: "edit",
      input: JSON.stringify({ path: "/repo/calc.ts", oldString: "return a - b", newString: "return a * b" }),
      started: Option.some(0),
      end: Option.some({
        time: 1,
        outcome: {
          _tag: "completed",
          content: [],
          details: Option.some({
            _tag: "file_change",
            changes: [{ path: "/repo/calc.ts", type: "edit", lines: Option.some(1), replacements: Option.some(1), startLine: Option.some(5), before: Option.none(), after: Option.none() }],
          }),
        },
      }),
    }
    const exactHtml = renderOpen(exactEdit)
    expect(exactHtml).toContain("chat-tool-diff")
    expect(exactHtml).toContain("return a - b")
    expect(exactHtml).toContain("return a * b")
  })

  it("shows timeout and duration info for timed-out, custom-timeout, and empty-output shell calls instead of blank details", () => {
    const timedOutEmpty: ToolCallEntry = {
      id: "c-to-empty" as never,
      name: "shell",
      input: JSON.stringify({ command: "sleep 300" }),
      started: Option.some(0),
      end: Option.some({
        time: 120_100,
        outcome: {
          _tag: "completed",
          content: [],
          details: Option.some({
            _tag: "command",
            workdir: Option.some("/u"),
            exitCode: Option.none(),
            signal: Option.none(),
            durationMs: 120_100,
            timedOut: true,
            timeoutMs: Option.some(120_000),
          }),
        },
      }),
    }
    const timedOutHtml = renderOpen(timedOutEmpty)
    expect(timedOutHtml).toContain("timed out after 120s")
    expect(timedOutHtml).toContain("Timed out after 120s limit. Took 120.1s.")

    const legacySubSecond: ToolCallEntry = {
      id: "c-to-ms" as never,
      name: "shell",
      input: JSON.stringify({ command: "sleep 5", timeout: 180 }),
      started: Option.some(0),
      end: Option.some({
        time: 185,
        outcome: {
          _tag: "completed",
          content: [{ _tag: "text", text: "partial stdout", saved: Option.none(), truncated: Option.none() }],
          details: Option.some({
            _tag: "command",
            workdir: Option.some("/u"),
            exitCode: Option.none(),
            signal: Option.none(),
            durationMs: 185,
            timedOut: true,
            timeoutMs: Option.some(180),
          }),
        },
      }),
    }
    const legacyMsHtml = renderOpen(legacySubSecond)
    expect(legacyMsHtml).toContain("timed out after 180ms")
    expect(legacyMsHtml).toContain("Timed out after 180ms limit. Took 185ms.")
    expect(legacyMsHtml).toContain("partial stdout")

    const legacyNone: ToolCallEntry = {
      id: "c-to-none" as never,
      name: "shell",
      input: JSON.stringify({ command: "sleep 300" }),
      started: Option.some(0),
      end: Option.some({
        time: 120_100,
        outcome: {
          _tag: "completed",
          content: [],
          details: Option.some({
            _tag: "command",
            workdir: Option.some("/u"),
            exitCode: Option.none(),
            signal: Option.none(),
            durationMs: 120_100,
            timedOut: true,
            timeoutMs: Option.none(),
          }),
        },
      }),
    }
    const legacyNoneHtml = renderOpen(legacyNone)
    expect(legacyNoneHtml).toContain(">timed out</span>")
    expect(legacyNoneHtml).toContain("Timed out. Took 120.1s.")

    const customTimeout: ToolCallEntry = {
      id: "c-custom-to" as never,
      name: "shell",
      input: JSON.stringify({ command: "make build", timeoutSeconds: 300 }),
      started: Option.some(0),
      end: Option.some({
        time: 4_200,
        outcome: {
          _tag: "completed",
          content: [{ _tag: "text", text: "Build succeeded", saved: Option.none(), truncated: Option.none() }],
          details: Option.some({
            _tag: "command",
            workdir: Option.some("/u"),
            exitCode: Option.some(0),
            signal: Option.none(),
            durationMs: 4_200,
            timedOut: false,
            timeoutMs: Option.some(300_000),
          }),
        },
      }),
    }
    const customHtml = renderOpen(customTimeout)
    expect(customHtml).toContain("Took 4.2s (300s timeout).")
    expect(customHtml).toContain("Build succeeded")

    const emptyOkHtml = renderOpen(ran("c-empty-ok", "mkdir -p dist"))
    expect(emptyOkHtml).toContain("No output. Took 1ms.")
  })
})

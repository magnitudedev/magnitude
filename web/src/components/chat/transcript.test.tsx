import { renderToStaticMarkup } from "react-dom/server"
import { describe, expect, it } from "vitest"
import { Option } from "effect"
import type { LiveState, SessionId, StepEntry, ToolCallEntry, TranscriptEntry } from "@magnitudedev/sdk"
import { idleLive } from "@magnitudedev/client-common"
import { Transcript, type TranscriptActions } from "./transcript"

const actions: TranscriptActions = {
  sessionId: "s" as SessionId,
  notify: () => {},
  openFile: () => {},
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
      details: Option.some({ _tag: "command", workdir: Option.some("/u"), exitCode: Option.some(0), signal: Option.none(), durationMs: 1, timedOut: false }),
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

  it("shows a row per stretch of activity between text, each with a checkmark and summary and no timer", () => {
    const html = render([
      user("u1", 0),
      step("s1", [thought("look")], [ran("c1", "ls"), ran("c2", "cat a")], 1),
      step("s2", [said("Merging."), thought("edit")], [ran("c3", "bun test")], 2),
      step("s3", [said("Done.")], [], 125_000),
    ])
    expect(rows(html)).toEqual(["Ran 2 commands", "Ran bun test"])
    expect(html).toContain("Worked for 2m 5s")
    expect(html.match(/ph-check|<path d="M229.66,77.66l-128,128/g)?.length ?? 0).toBeGreaterThan(0)
    expect(html).not.toMatch(/\d+s<\/span><button[^>]*chat-tool-caret/)
  })

  it("summarizes a row of only thinking by how long it thought", () => {
    const thinking = { _tag: "reasoning" as const, text: "hmm", time: { started: 1_000, ended: 46_000 } }
    expect(rows(render([user("u1", 0), step("s1", [thinking, said("Because.")], [], 50_000)]))).toEqual(["Thought for 45s"])
    expect(rows(render([user("u1", 0), step("s1", [thought("hmm"), said("Because.")], [], 3_000)]))).toEqual(["Thought for &lt;1s"])
  })

  it("marks a row with a failed call and says how many failed", () => {
    const html = render([user("u1", 0), step("s1", [], [ran("c1", "ls"), failedRead("r1")], 1), step("s2", [said("Gone.")], [], 2_000)])
    expect(rows(html)).toEqual(["Ran 1 command, read 1 file"])
    expect(html).toContain("chat-tool-icon-error")
    expect(html).toContain("1 failed")
  })

  it("marks a row whose call was stopped with the stop icon instead of a checkmark", () => {
    const stoppedCall: ToolCallEntry = { ...running("c1", "sleep 45"), end: Option.some({ time: 1, outcome: { _tag: "interrupted", content: Option.none(), details: Option.none() } }) }
    const html = render([user("u1", 0), step("s1", [thought("run it")], [stoppedCall], 1)])
    expect(html).toContain('data-tone="stopped"')
    expect(html).not.toContain(">stopped<")
  })

  it("does not repeat that a row's only call failed", () => {
    const html = render([user("u1", 0), step("s1", [thought("look")], [failedRead("r1")], 1), step("s2", [said("Gone.")], [], 2_000)])
    expect(rows(html)).toEqual(["Couldn&#x27;t read gone.txt"])
    expect(html).not.toContain("1 failed")
  })

  it("shimmers only the row in progress and counts the turn as working, without hover details", () => {
    const now = Date.now()
    const html = render(
      [user("u1", now - 5_000), step("s1", [], [ran("c1", "ls")], 1), step("s2", [said("Testing now.")], [running("c2", "bun test")])],
      { ...idleLive, stepId: Option.some("s2" as never) },
      true,
    )
    expect(rows(html)).toEqual(["Ran", "~Running"])
    const footer = html.slice(html.indexOf('class="chat-turn-end"'))
    expect(footer).toMatch(/Working for [45]s</)
    expect(footer).not.toContain("chat-message-actions")
  })

  it("shows thinking in progress as a shimmering row counting from its first token", () => {
    const thinking = (startedAgo: number) => rows(render([user("u1", Date.now()), step("s1", [], [])],
      { ...idleLive, stepId: Option.some("s1" as never), reasoning: ["Let me"], reasoningStarted: Option.some(Date.now() - startedAgo) }, true))
    expect(thinking(0)).toEqual(["~Thinking"])
    expect(thinking(4_000)[0]).toMatch(/^~Thinking for \d+s$/)
  })

  it("counts a turn that has not begun yet from its message", () => {
    expect(render([user("u1", Date.now() - 2_000)], idleLive, true)).toMatch(/Working for [12]s</)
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
})

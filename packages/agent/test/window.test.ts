import { Option } from "effect"
import { describe, expect, it } from "vitest"
import { MessageId, StepId, ToolCallId } from "@magnitudedev/acn-protocol/schemas/identifier"
import { ServingModelId } from "@magnitudedev/acn-protocol/schemas/serving-usage"
import {
  entryTokens,
  fitForSummary,
  resolveCompactionIndex,
  selectCompactionThrough,
  type WindowEntry,
  type WindowState,
} from "../src/projections/window"

const user = (id: string, text = id): WindowEntry => ({
  _tag: "user",
  messageId: MessageId.make(id),
  parts: [{ _tag: "text", text }],
})

const result = (stepId: string, id: string, kilobytes: number): WindowEntry => ({
  _tag: "tool",
  stepId: StepId.make(stepId),
  callId: ToolCallId.make(id),
  name: "read",
  input: "{}",
  started: true,
  outcome: {
    _tag: "completed",
    content: [{ _tag: "text", text: "x".repeat(kilobytes * 1024), saved: Option.none(), truncated: Option.none() }],
    details: Option.none(),
  },
})

const assistant = (stepId: string, callIds: ReadonlyArray<string> = []): WindowEntry => ({
  _tag: "assistant",
  stepId: StepId.make(stepId),
  model: ServingModelId.make("m"),
  text: "",
  reasoning: "",
  toolCalls: callIds.map((id) => ({ callId: ToolCallId.make(id), name: "read", input: "{}" })),
})

const windowState = (entries: ReadonlyArray<WindowEntry>): WindowState => ({
  mode: "full",
  entries,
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
})

const size = (state: WindowState) => state.entries.reduce((sum, entry) => sum + entryTokens(entry), 0)

describe("fitting the conversation for its summary", () => {
  it("leaves a conversation that fits as it is", () => {
    const state = windowState([user("hi"), assistant("s", ["a"]), result("s", "a", 3)])
    expect(fitForSummary(state, 10_000)).toBe(state)
  })

  it("leaves out the oldest results first until it fits, keeping every entry in its place", () => {
    const state = windowState([
      user("read them"),
      assistant("s", ["a", "b", "c"]),
      result("s", "a", 30),
      result("s", "b", 30),
      result("s", "c", 30),
    ])
    const fitted = fitForSummary(state, 15_000)
    expect(fitted.entries).toHaveLength(5)
    expect(size(fitted)).toBeLessThanOrEqual(15_000)
    expect(
      fitted.entries.map((entry) =>
        entry._tag === "tool"
        && entry.outcome._tag === "completed"
        && entry.outcome.content[0]?._tag === "text"
        && /^\[This result \(\d+ KB\) was left out/.test(entry.outcome.content[0].text),
      ),
    ).toEqual([false, false, true, true, false])
  })

  it("abbreviates oversized user messages (oldest first) when tool abbreviation is not enough, preserving IDs and positions", () => {
    const bigMention: WindowEntry = {
      _tag: "user",
      messageId: MessageId.make("m2"),
      parts: [{
        _tag: "file_mention",
        path: "/tmp/huge.txt",
        range: Option.none(),
        snapshot: Option.some({
          content: [{ _tag: "text", text: "y".repeat(30 * 1024), saved: Option.none(), truncated: Option.none() }],
        }),
      }],
    }
    const state = windowState([
      user("m1", "x".repeat(30 * 1024)),
      assistant("s1"),
      bigMention,
      assistant("s2"),
      user("m3", "short tail"),
    ])
    const fitted = fitForSummary(state, 500)
    expect(fitted.entries).toHaveLength(5)
    expect(size(fitted)).toBeLessThanOrEqual(500)
    expect(resolveCompactionIndex(fitted.entries, { _tag: "message", messageId: MessageId.make("m1") })).toBe(1)
    expect(resolveCompactionIndex(fitted.entries, { _tag: "message", messageId: MessageId.make("m2") })).toBe(3)
    expect(resolveCompactionIndex(fitted.entries, { _tag: "message", messageId: MessageId.make("m3") })).toBe(5)
    const u1 = fitted.entries[0]!
    const u2 = fitted.entries[2]!
    const u3 = fitted.entries[4]!
    expect(u1._tag === "user" && u1.parts[0]?._tag === "text" && /\[This message \(\d+ KB\) was abbreviated so the conversation fits for its summary\.\]$/.test(u1.parts[0].text)).toBe(true)
    expect(u2._tag === "user" && u2.parts[0]?._tag === "text" && /^\[This message \(\d+ KB\) was abbreviated so the conversation fits for its summary\.\]$/.test(u2.parts[0].text)).toBe(true)
    expect(u3._tag === "user" && u3.parts[0]?._tag === "text" && u3.parts[0].text).toBe("short tail")
  })
})

describe("compaction logical ID anchoring", () => {
  it("resolves step anchors atomically after all tool results of that step", () => {
    const entries: ReadonlyArray<WindowEntry> = [
      user("m1"),
      assistant("s1", ["c1", "c2"]),
      result("s1", "c1", 1),
      result("s1", "c2", 1),
      user("m2"),
      assistant("s2"),
    ]
    expect(resolveCompactionIndex(entries, { _tag: "message", messageId: MessageId.make("m1") })).toBe(1)
    expect(resolveCompactionIndex(entries, { _tag: "step", stepId: StepId.make("s1") })).toBe(4)
    expect(resolveCompactionIndex(entries, { _tag: "message", messageId: MessageId.make("m2") })).toBe(5)
    expect(resolveCompactionIndex(entries, { _tag: "step", stepId: StepId.make("s2") })).toBe(6)
  })

  it("selects a closed logical boundary without ever splitting an assistant step from its tool calls", () => {
    const state = windowState([
      user("m1", "a".repeat(300)),
      assistant("s1", ["c1", "c2"]),
      result("s1", "c1", 4),
      result("s1", "c2", 4),
      user("m2", "latest question"),
      assistant("s2"),
    ])
    const through = selectCompactionThrough(state, 500)
    expect(through).toEqual(Option.some({ _tag: "step", stepId: StepId.make("s1") }))
  })
})

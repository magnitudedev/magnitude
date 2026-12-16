import { Option } from "effect"
import { describe, expect, it } from "vitest"
import { MessageId, StepId, ToolCallId } from "@magnitudedev/acn-protocol/schemas/identifier"
import { ServingModelId } from "@magnitudedev/acn-protocol/schemas/serving-usage"
import { entryTokens, fitForSummary, type WindowEntry, type WindowState } from "../src/projections/window"

const user = (text: string): WindowEntry => ({ _tag: "user", messageId: MessageId.make(text), text, attachments: [] })
const result = (id: string, kilobytes: number): WindowEntry => ({ _tag: "tool", callId: ToolCallId.make(id), modelText: "x".repeat(kilobytes * 1024), images: [] })
const assistant: WindowEntry = { _tag: "assistant", stepId: StepId.make("s"), model: ServingModelId.make("m"), text: "", reasoning: "", toolCalls: [] }

const window = (entries: ReadonlyArray<WindowEntry>): WindowState => ({
  entries, pending: [], step: Option.none(), model: Option.none(), summary: Option.none(),
  promptTokens: Option.none(), tokensSinceReport: 0, stepResultTokens: 0, note: Option.none(),
  limit: Option.none(), prefixTokens: 0, compaction: "none", summarizing: Option.none(), unfit: false, skills: Option.none(),
})

const size = (state: WindowState) => state.entries.reduce((sum, entry) => sum + entryTokens(entry), 0)

describe("fitting the conversation for its summary", () => {
  it("leaves a conversation that fits as it is", () => {
    const state = window([user("hi"), assistant, result("a", 3)])
    expect(fitForSummary(state, 10_000)).toBe(state)
  })

  it("leaves out the oldest results first until it fits, keeping every entry in its place", () => {
    const state = window([user("read them"), assistant, result("a", 30), result("b", 30), result("c", 30)])
    const fitted = fitForSummary(state, 15_000)
    expect(fitted.entries).toHaveLength(5)
    expect(size(fitted)).toBeLessThanOrEqual(15_000)
    expect(fitted.entries.map((entry) => entry._tag === "tool" && entry.modelText.startsWith("[This result (30 KB) was left out"))).toEqual([false, false, true, true, false])
  })
})

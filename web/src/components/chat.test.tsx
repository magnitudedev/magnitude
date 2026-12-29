import { translateUi, type UiTranslator } from "../i18n/draft"
import { renderToStaticMarkup } from "react-dom/server"
import { Option } from "effect"
import { describe, expect, it } from "vitest"
import { StepId, TurnId, type LiveState, type NoticeEntry } from "@magnitudedev/sdk"
import { idleLive } from "@magnitudedev/client-common"
import { newToolLimitNotices, toolLimitPauseNotification } from "./chat"
import { TurnActivityStatus } from "./chat/activity"

const withPhase = (phase: NonNullable<Option.Option.Value<LiveState["phase"]>>["phase"], progress?: NonNullable<Option.Option.Value<LiveState["phase"]>>["progress"]): LiveState => ({
  ...idleLive,
  stepId: Option.some(StepId.make("s1")),
  phase: Option.some({ phase, progress: progress ?? Option.none() }),
})

describe("Turn activity status", () => {
  it("shows compacting status while context is being summarized", () => {
    const html = renderToStaticMarkup(<TurnActivityStatus live={{ ...idleLive, compacting: true }} now={1000} started={0} />)
    expect(html).toContain("Compacting conversation")
    expect(html).toContain("Summarizing earlier messages to make room")
  })

  it("shows model loading stages including compiling and initializing", () => {
    const compiling = renderToStaticMarkup(<TurnActivityStatus live={withPhase({ _tag: "model_loading", stage: "compiling" })} now={1000} started={0} />)
    expect(compiling).toContain("Compiling kernels")

    const initializing = renderToStaticMarkup(<TurnActivityStatus live={withPhase({ _tag: "model_loading", stage: "initializing" })} now={1000} started={0} />)
    expect(initializing).toContain("Loading kernels")
  })

  it("shows prefill progress and cached token count", () => {
    const html = renderToStaticMarkup(
      <TurnActivityStatus
        live={withPhase({ _tag: "prefill" }, Option.some({ _tag: "prefill", completedTokens: 256, totalTokens: 512, cachedTokens: 128 }))}
        now={1000} started={0}
      />,
    )
    expect(html).toContain("Processing prompt")
    expect(html).toContain("50%")
    expect(html).toContain("256 / 512 tokens")
    expect(html).toContain("128 cached")
  })

  it("shows nothing while generating tokens", () => {
    const html = renderToStaticMarkup(<TurnActivityStatus live={withPhase({ _tag: "generating" })} now={1000} started={0} />)
    expect(html).toBe("")
  })
})

describe("tool-call limit pause desktop notification", () => {
  const notice = (turnId: string, limit?: number): NoticeEntry => ({
    _tag: "notice",
    time: 1000,
    turnId: TurnId.make(turnId),
    kind: "tool_limit",
    toolCallLimit: Option.fromNullable(limit),
  })

  it("identifies only newly observed tool_limit notices and formats the pause notification", () => {
    const seen = new Set<string>([TurnId.make("t1")])
    const entries = [notice("t1", 100), notice("t2", 250)]
    const fresh = newToolLimitNotices(seen, entries)
    expect(fresh).toHaveLength(1)
    expect(fresh[0]!.turnId).toBe(TurnId.make("t2"))
    expect(toolLimitPauseNotification("Fix parser", fresh[0]!)).toEqual({
      title: "Agent paused",
      body: "Fix parser: Paused after 250 tool calls. Send a message to continue.",
    })
    expect(toolLimitPauseNotification("   ", notice("t3"))).toEqual({
      title: "Agent paused",
      body: "Paused after 100 tool calls. Send a message to continue.",
    })
  })
})

describe("localized desktop tool-limit notification", () => {
  it("keeps the exact user title and counter while translating first-party text", () => {
    const korean: UiTranslator = (source, params) => translateUi("ko", source, params)
    const entry: NoticeEntry = { _tag: "notice", time: 1000, kind: "tool_limit", turnId: TurnId.make("t-test"), toolCallLimit: Option.some(250) }
    const result = toolLimitPauseNotification("Keep <title>", entry, korean)
    expect(result.title).toBe("에이전트 일시 중지됨")
    expect(result.body).toContain("Keep <title>: ")
    expect(result.body).toContain("250회")
    expect(result.body).not.toContain("Paused after")
  })
})

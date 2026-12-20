import { renderToStaticMarkup } from "react-dom/server"
import { Option } from "effect"
import { describe, expect, it } from "vitest"
import { StepId, type LiveState } from "@magnitudedev/sdk"
import { idleLive } from "@magnitudedev/client-common"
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

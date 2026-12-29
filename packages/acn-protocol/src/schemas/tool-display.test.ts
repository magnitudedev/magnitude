import { DateTime, Option, Schema } from "effect"
import { describe, expect, it } from "vitest"
import { StoredAgentEvents, StoredAgentEventVersions } from "./agent-event"
import { ToolCallId } from "./identifier"
import { CommandDetails } from "./tool-display"

describe("CommandDetails and tool_call_ended schema compatibility", () => {
  it("decodes CommandDetails with or without timeoutMs and rejects negative values", () => {
    const withTimeout = Schema.decodeUnknownSync(CommandDetails)({
      type: "command",
      workdir: "/repo",
      exitCode: 0,
      durationMs: 250,
      timedOut: false,
      timeoutMs: 120_000,
    })
    expect(withTimeout.timeoutMs).toEqual(Option.some(120_000))
    expect(Schema.encodeSync(CommandDetails)(withTimeout)).toStrictEqual({
      type: "command",
      workdir: "/repo",
      exitCode: 0,
      durationMs: 250,
      timedOut: false,
      timeoutMs: 120_000,
    })

    const legacy = Schema.decodeUnknownSync(CommandDetails)({
      type: "command",
      durationMs: 250,
      timedOut: true,
    })
    expect(legacy.timeoutMs).toEqual(Option.none())
    expect(Schema.encodeSync(CommandDetails)(legacy)).toStrictEqual({
      type: "command",
      durationMs: 250,
      timedOut: true,
    })

    expect(
      Schema.decodeUnknownEither(CommandDetails)({
        type: "command",
        durationMs: 250,
        timedOut: false,
        timeoutMs: -1,
      })._tag,
    ).toBe("Left")
  })

  it("decodes persisted v1 tool_call_ended events cleanly with timeoutMs: None and encodes v2 events with timeoutMs", () => {
    expect(StoredAgentEventVersions.tool_call_ended).toBe(2)

    const v1Decoded = Schema.decodeUnknownSync(StoredAgentEvents.tool_call_ended, { onExcessProperty: "error" })({
      version: 1,
      value: {
        type: "tool_call_ended",
        time: 1_700_000_000_000,
        callId: "c1",
        outcome: {
          type: "completed",
          content: [],
          details: {
            type: "command",
            workdir: "/repo",
            durationMs: 120_100,
            timedOut: true,
          },
        },
      },
    })
    expect(v1Decoded.outcome._tag).toBe("completed")
    if (v1Decoded.outcome._tag === "completed") {
      expect(v1Decoded.outcome.details).toEqual(
        Option.some({
          _tag: "command",
          workdir: Option.some("/repo"),
          exitCode: Option.none(),
          signal: Option.none(),
          durationMs: 120_100,
          timedOut: true,
          timeoutMs: Option.none(),
        }),
      )
    }

    const v1WithUnexpectedTimeout = Schema.decodeUnknownEither(StoredAgentEvents.tool_call_ended, { onExcessProperty: "error" })({
      version: 1,
      value: {
        type: "tool_call_ended",
        time: 1_700_000_000_000,
        callId: "c1",
        outcome: {
          type: "completed",
          content: [],
          details: {
            type: "command",
            durationMs: 120_100,
            timedOut: true,
            timeoutMs: 120_000,
          },
        },
      },
    })
    expect(v1WithUnexpectedTimeout._tag).toBe("Left")

    const encoded = Schema.encodeSync(StoredAgentEvents.tool_call_ended)({
      _tag: "tool_call_ended",
      time: DateTime.unsafeMake(1_700_000_000_000),
      callId: ToolCallId.make("c2"),
      outcome: {
        _tag: "completed",
        content: [],
        details: Option.some({
          _tag: "command",
          workdir: Option.some("/repo"),
          exitCode: Option.none(),
          signal: Option.none(),
          durationMs: 120_100,
          timedOut: true,
          timeoutMs: Option.some(120_000),
        }),
      },
    })
    expect(encoded.version).toBe(2)

    const v2Decoded = Schema.decodeUnknownSync(StoredAgentEvents.tool_call_ended, { onExcessProperty: "error" })(encoded)
    expect(
      v2Decoded.outcome._tag === "completed"
      && Option.isSome(v2Decoded.outcome.details)
      && v2Decoded.outcome.details.value._tag === "command"
      && Option.getOrUndefined(v2Decoded.outcome.details.value.timeoutMs),
    ).toBe(120_000)
  })
})

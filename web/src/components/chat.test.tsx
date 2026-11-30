import { renderToStaticMarkup } from "react-dom/server"
import { Option, Schema } from "effect"
import { describe, expect, it } from "vitest"
import { ChatAssistantMessage, LiveResponse } from "@magnitudedev/sdk"
import { ChatActivityStatus } from "./chat/activity"
import { ChatResponse } from "./chat/response"

const answer = "**Answer**\n\n- One\n- Two\n\n```js\nconst answer = 42\n```"
const encoded = {
  type: "assistant",
  id: "response",
  model: "model",
  settings: { systemPrompt: "", stop: [] },
  started: 100,
  content: [{ type: "text", text: answer, time: { started: 350, ended: 1_000 } }],
  end: {
    time: 1_100,
    outcome: { type: "finished", finishReason: "stop" },
    usage: { promptTokens: 60, cachedTokens: 40, completionTokens: 20 },
    timings: { promptMs: 50, predictedMs: 500, samplerMs: 1, parserMs: 1, timeToFirstTokenMs: 240 },
  },
}
const response = (patch: Record<string, unknown> = {}) =>
  Schema.decodeUnknownSync(ChatAssistantMessage)({ ...encoded, ...patch })
/** A response that ended this way, with no measurements. */
const ended = (outcome: unknown, patch: Record<string, unknown> = {}) =>
  response({ content: [], end: { time: 1_100, outcome }, ...patch })
const running = (patch: Record<string, unknown> = {}) => {
  const { end: _, ...unended } = encoded
  return Schema.decodeUnknownSync(ChatAssistantMessage)({ ...unended, content: [], ...patch })
}
const live = (encodedPhase: unknown, progress?: unknown, report?: { readonly usage: unknown; readonly timings: unknown }) =>
  Option.some(Schema.decodeUnknownSync(LiveResponse)({
    id: "response",
    phase: { phase: encodedPhase, ...(progress === undefined ? {} : { progress }) },
    ...report,
  }))
const tuning = (operation?: string) => ({
  type: "model_loading",
  details: {
    kind: "tuning", measured_configurations: 155, formed_programs: 142, elapsed_ms: 18_900, budget_ms: 60_000,
    ...(operation ? { work: { entry: "attention_decode", operation } } : {}),
  },
})

describe("Chat presentation", () => {
  it("renders Markdown, real inline metrics and response actions without an assistant model heading", () => {
    const html = renderToStaticMarkup(
      <ChatResponse response={response()} retry={() => {}} notify={() => {}} />
    )
    expect(html).toContain("<strong>Answer</strong>")
    expect(html).toContain("<ul>")
    expect(html).toContain('aria-label="JavaScript code"')
    expect(html).toContain('aria-label="Copy code"')
    expect(html).toContain('class="hljs-keyword"')
    expect(html).toContain("38 tok/s")
    expect(html).toContain("TTFT 0.24s")
    expect(html).toContain("20 tokens")
    expect(html).toContain("Retry response")
    expect(html).not.toContain("model logo")
    expect(html).not.toContain("Response details")
  })

  it("shows every measurement on one line under a finished response, with nothing to expand", () => {
    const html = renderToStaticMarkup(<ChatResponse response={response()} retry={() => {}} notify={() => {}} />)
    expect(html).toContain(">Prefill 20 tokens at 400 tok/s (40 cached) · Decode 20 tokens at 38 tok/s · TTFT 0.24s · 0.74s total</p>")
    expect(html).not.toContain("Response metrics")
    expect(html).not.toContain('aria-expanded="')
    expect(html).not.toContain("<dl")
    expect(html).not.toContain("First answer")
  })

  it("rounds speeds to whole numbers, separates thousands, and leaves out a cached count of none", () => {
    const html = renderToStaticMarkup(<ChatResponse response={response({ content: [{ type: "text", text: answer, time: { started: 4_100, ended: 62_000 } }], end: {
      time: 62_700, outcome: { type: "finished", finishReason: "stop" },
      usage: { promptTokens: 54, cachedTokens: 0, completionTokens: 11_435 },
      timings: { promptMs: 30.6, predictedMs: 46_030, samplerMs: 1, parserMs: 1, timeToFirstTokenMs: 4_000 },
    } })} notify={() => {}} />)
    expect(html).toContain(">Prefill 54 tokens at 1,765 tok/s · Decode 11,435 tokens at 248 tok/s · TTFT 4.0s · 50.0s total</p>")
  })

  it("puts Retry after the time and copy button, revealed on hover with them", () => {
    const html = renderToStaticMarkup(<ChatResponse response={response()} retry={() => {}} notify={() => {}} />)
    expect(html).toMatch(/<span class="chat-message-actions"><time[^>]*>[^<]*<\/time><button[^>]*aria-label="Copy response"[^>]*>.*?<\/button><button type="button" class="chat-message-action" aria-label="Retry response"/)
  })
  it("does not execute model HTML, unsafe links or remote images", () => {
    const html = renderToStaticMarkup(
      <ChatResponse
        response={response({
          content: [{
            type: "text",
            text: "<script>alert(1)</script>\n\n[Click](javascript:alert(1))\n\n![Tracking](https://example.com/pixel.png)",
            time: { started: 350, ended: 1_000 },
          }],
        })}
        notify={() => {}}
      />
    )
    expect(html).not.toContain("<script>")
    expect(html).not.toContain('href="javascript:')
    expect(html).not.toContain("<img")
    expect(html).not.toContain('src="https://example.com')
  })
  it("keeps reasoning separate and distinguishes an output limit from Stop", () => {
    for (const [outcome, label] of [
      [{ type: "finished", finishReason: "length" }, "Output limit reached"],
      [{ type: "stopped", by: "user" }, "Stopped"],
    ] as const) {
      const html = renderToStaticMarkup(
        <ChatResponse
          response={ended(outcome, {
            content: [{ type: "reasoning", text: "Consider carefully", time: { started: 200, ended: 1_200 } }],
          })}
          notify={() => {}}
        />
      )
      expect(html).toContain("<details")
      expect(html).toContain("Thought for 1.0s")
      expect(html).toContain(label)
      expect(html).not.toContain("tok/s")
    }
  })
  it("counts how long a running response has been thinking while it reasons", () => {
    const started = Date.now() - 12_400
    const html = renderToStaticMarkup(
      <ChatResponse
        response={running({ content: [{ type: "reasoning", text: "Hm", time: { started, ended: started + 100 } }] })}
        notify={() => {}}
      />
    )
    expect(html).toMatch(/>Thinking for 1[23]s<\/summary>/)
  })
  it("shows how long it thought once the answer has begun", () => {
    const html = renderToStaticMarkup(
      <ChatResponse
        response={running({ content: [
          { type: "reasoning", text: "Hm", time: { started: 200, ended: 1_200 } },
          { type: "text", text: "Yes", time: { started: 1_300, ended: 1_400 } },
        ] })}
        notify={() => {}}
      />
    )
    expect(html).not.toContain("Thinking")
  })
  it("shows a message's copy and the time its response ended, revealed on hover", () => {
    const html = renderToStaticMarkup(<ChatResponse response={response()} notify={() => {}} />)
    expect(html).toContain("chat-hover-group")
    expect(html).toContain('aria-label="Copy response"')
    expect(html).toContain(`dateTime="${new Date(1_100).toISOString()}"`)
  })

  const statuses = [
    ["starting", Option.none(), "Starting request"],
    ["queued", live({ type: "queued" }), "Waiting for inference"],
    ["preparing", live({ type: "preparing" }), "Preparing prompt"],
    ["model queued", live({ type: "model_loading", stage: "queued" }), "Waiting for model"],
    ["model preparing", live({ type: "model_loading", stage: "preparing" }), "Preparing model"],
    ["compiling", live({ type: "model_loading", stage: "compiling" }), "Compiling kernels"],
    ["optimizing", live({ type: "model_loading", stage: "optimizing" }), "Optimizing model"],
    ["initializing", live({ type: "model_loading", stage: "initializing" }), "Loading kernels"],
    ["loading weights", live({ type: "model_loading", stage: "loading_weights" }), "Loading model"],
    ["finalizing", live({ type: "model_loading", stage: "finalizing" }), "Finalizing model"],
    ["prefill", live({ type: "prefill" }), "Processing prompt"],
  ] as const
  it.each(statuses)("renders the %s status with the activity's elapsed time", (kind, current, title) => {
    const html = renderToStaticMarkup(<ChatActivityStatus response={running()} live={current} now={1100} />)
    expect(html).toContain('role="status"')
    expect(html).toContain(`aria-label="${title}"`)
    expect(html).toContain('aria-label="Activity elapsed time"')
    expect(html).toContain(kind === "optimizing" ? "00:01 / 01:00" : "00:01")
    expect(html).not.toContain('role="progressbar"')
    expect(html).not.toContain("aria-expanded")
    expect(html).not.toContain("·")
  })
  it("renders Thinking with its live output rate while reasoning is generated, and nothing while the answer is", () => {
    const generating = live({ type: "generating" }, undefined, {
      usage: { promptTokens: 20, cachedTokens: 0, completionTokens: 1_234 },
      timings: { promptMs: 50, predictedMs: 30_000, samplerMs: 1, parserMs: 1, timeToFirstTokenMs: 240 },
    })
    const reasoning = running({ content: [{ type: "reasoning", text: "Hm", time: { started: 200, ended: 300 } }] })
    const thinking = renderToStaticMarkup(<ChatActivityStatus response={reasoning} live={generating} now={1100} />)
    expect(thinking).toContain('aria-label="Thinking"')
    expect(thinking).toContain("1,234 tokens")
    expect(thinking).toContain("41.1 tok/s")
    const answering = running({ content: [{ type: "text", text: "Hi", time: { started: 200, ended: 300 } }] })
    expect(renderToStaticMarkup(<ChatActivityStatus response={answering} live={generating} now={1100} />)).toBe("")
    expect(renderToStaticMarkup(<ChatActivityStatus response={running()} live={generating} now={1100} />)).toBe("")
  })
  it("renders compiled kernel count and compact percentage while compiling", () => {
    const html = renderToStaticMarkup(
      <ChatActivityStatus
        response={running()}
        live={live(
          { type: "model_loading", stage: "compiling" },
          { type: "model_loading", details: { kind: "compiling", compiled_programs: 142, total_programs: 315 } }
        )}
        now={1100}
      />
    )
    expect(html).toContain('aria-label="Compiling kernels"')
    expect(html).toContain("Building kernels for this device (one-time, usually under 1 min)")
    expect(html).toContain('aria-valuenow="45"')
    expect(html).toContain("142 / 315")
    expect(html).toContain("00:01")
  })
  it("renders live optimization sub-operations, budget target, and unclamped wrap-up past budget", () => {
    const html = renderToStaticMarkup(
      <ChatActivityStatus response={running()} live={live({ type: "model_loading", stage: "optimizing" }, tuning("measure"))} now={1100} />
    )
    expect(html).toContain("Benchmarking kernel variants (one-time, up to 1 min)")
    expect(html).toContain("155 tested")
    expect(html).toContain("00:01 / 01:00")
    expect(html).not.toContain("programs")
    expect(html).not.toContain("budget")
    expect(html).not.toContain("attention_decode")
    expect(html).not.toContain('role="progressbar"')
    const overBudget = renderToStaticMarkup(
      <ChatActivityStatus response={running()} live={live({ type: "model_loading", stage: "optimizing" }, tuning("measure"))} now={75_000} activityStartedAt={1_000} />
    )
    expect(overBudget).toContain("Finishing optimization (one-time)")
    expect(overBudget).toContain("01:14")
    expect(overBudget).not.toContain("01:00 /")
  })
  it("shows human-readable status for each tuning operation and compiled count before measurements begin", () => {
    const render = (operation?: string) => renderToStaticMarkup(
      <ChatActivityStatus response={running()} live={live({ type: "model_loading", stage: "optimizing" }, tuning(operation))} now={1100} />
    )
    expect(render()).toContain("Optimizing kernels for this device (one-time, up to 1 min)")
    expect(render("discovery")).toContain("Profiling baseline kernels (one-time, up to 1 min)")
    expect(render("form")).toContain("Compiling kernel variants (one-time, up to 1 min)")
    expect(render("measure")).toContain("Benchmarking kernel variants (one-time, up to 1 min)")
    expect(render("promote")).toContain("Validating fastest kernels (one-time, up to 1 min)")
    expect(render("confirm")).toContain("Validating fastest kernels (one-time, up to 1 min)")
    const forming = renderToStaticMarkup(
      <ChatActivityStatus
        response={running()}
        live={live({ type: "model_loading", stage: "optimizing" }, {
          type: "model_loading",
          details: {
            kind: "tuning", measured_configurations: 0, formed_programs: 18, elapsed_ms: 4_000, budget_ms: 60_000,
            work: { entry: "attention_decode", operation: "form" },
          },
        })}
        now={1100}
      />
    )
    expect(forming).toContain("Compiling kernel variants (one-time, up to 1 min)")
    expect(forming).toContain("18 compiled")
    expect(forming).not.toContain("0 tested")
  })
  it("renders measured prefill counts and compact percentage without a long progress bar", () => {
    const html = renderToStaticMarkup(
      <ChatActivityStatus
        response={running()}
        live={live({ type: "prefill" }, { type: "prefill", completedTokens: 2048, totalTokens: 8192, cachedTokens: 1536 })}
        now={1100}
      />
    )
    expect(html).toContain('aria-valuenow="25"')
    expect(html).toContain("2,048 / 8,192")
    expect(html).toContain("1,536 cached")
    expect(html).not.toContain("aria-expanded")
    expect(html).not.toContain('style="width:')
  })
  it("renders the weight bytes loaded and a compact percentage", () => {
    const html = renderToStaticMarkup(
      <ChatActivityStatus
        response={running()}
        live={live(
          { type: "model_loading", stage: "loading_weights" },
          { type: "model_loading", details: { kind: "weights", completed_bytes: 2 * 1024 ** 3, total_bytes: 8 * 1024 ** 3 } }
        )}
        now={1100}
      />
    )
    expect(html).toContain('aria-valuenow="25"')
    expect(html).toContain("2.0 / 8.0 GB")
  })
})

import { submitsChatMessage } from "./chat/keyboard"
it("makes room in a numbered list for its widest number, so 138 isn't cut to 38", () => {
  const list = (markdown: string) => renderToStaticMarkup(<ChatResponse response={response({ content: [{ type: "text", text: markdown, time: { started: 350, ended: 1_000 } }] })} notify={() => {}} />)
  expect(list("137. One\n138. Two")).toContain('<ol start="137" style="padding-left:calc(3ch + 1em)">')
  expect(list("1. One\n2. Two")).toContain('style="padding-left:calc(1ch + 1em)"')
  expect(list("9. One\n10. Two")).toContain('style="padding-left:calc(2ch + 1em)"')
})

it("keeps IME composition and Shift-Enter out of message submission", () => {
  expect(submitsChatMessage("Enter", false, false, 13)).toBe(true)
  expect(submitsChatMessage("Enter", true, false, 13)).toBe(false)
  expect(submitsChatMessage("Enter", false, true, 13)).toBe(false)
  expect(submitsChatMessage("Enter", false, false, 229)).toBe(false)
  expect(submitsChatMessage("a", false, false, 65)).toBe(false)
})

import { formatStopSequences, parseStopSequences } from "./chat/stop-sequences"
it("edits newline and literal backslash stop sequences without losing their value", () => {
  const sequences = ["\n", "END", "\t", String.raw`\n`, String.raw`\d+`]
  expect(parseStopSequences(formatStopSequences(sequences))).toEqual(sequences)
  expect(parseStopSequences("END\n\nSTOP")).toEqual(["END", "STOP"])
})

it("labels responses with no token measurements instead of showing an empty metrics control", () => {
  const failed = (outcome: unknown) =>
    renderToStaticMarkup(<ChatResponse response={ended(outcome)} notify={() => {}} />)
  const reported = failed({ type: "failed", error: { type: "inference", code: "server_error", message: "The engine stopped." } })
  expect(reported).toContain("Failed")
  expect(reported).toContain("The inference engine reported an error (server_error).")
  expect(reported).not.toContain("tok/s")
  const unfinished = failed({ type: "finished", finishReason: "tool_calls" })
  expect(unfinished).toContain("The model ended with tool_calls. This chat has no tools.")
})

it("labels a response a shutdown ended as interrupted, and one the user ended as stopped", () => {
  const render = (by: string) =>
    renderToStaticMarkup(<ChatResponse response={ended({ type: "stopped", by })} notify={() => {}} />)
  const interrupted = render("shutdown")
  expect(interrupted).toContain("Interrupted")
  expect(interrupted).toContain("The response ended before completion. Retry to continue.")
  const stopped = render("user")
  expect(stopped).toContain("Stopped")
  expect(stopped).not.toContain("Retry to continue")
})

it("shows no speed for a failed reply of one token, and counts it as one token", () => {
  const html = renderToStaticMarkup(
    <ChatResponse
      response={ended({ type: "failed", error: { type: "inference", code: "worker_exited", message: "x" } }, {
        end: { time: 1_100, outcome: { type: "failed", error: { type: "inference", code: "worker_exited", message: "x" } },
          usage: { ...encoded.end.usage, completionTokens: 1 }, timings: { ...encoded.end.timings, predictedMs: 0.02 } },
      })}
      notify={() => {}}
    />
  )
  // No decode speed; the prompt's prefill speed is its own figure.
  expect(html).toContain("Decode 1 token ·")
  expect(html).toContain("Prefill 20 tokens at 400 tok/s (40 cached)")
  expect(html).not.toContain("1 tokens")
})

it("shows a stopped response's token count from the engine's report", () => {
  const html = renderToStaticMarkup(
    <ChatResponse
      response={ended({ type: "stopped", by: "user" }, {
        end: { time: 1_100, outcome: { type: "stopped", by: "user" }, usage: encoded.end.usage, timings: encoded.end.timings },
      })}
      notify={() => {}}
    />
  )
  expect(html).toContain("20 tokens")
  expect(html).toContain("Stopped")
})

it("offers a new chat instead of a retry when the chat outgrew the model's served context", () => {
  const failed = ended({
    type: "failed",
    error: { type: "inference", code: "context_length_exceeded", message: "prompt is too long" },
  })
  const html = renderToStaticMarkup(
    <ChatResponse response={failed} retry={() => {}} newChat={() => {}} notify={() => {}} />
  )
  expect(html).toContain("longer than the context this computer serves this model at")
  expect(html).toContain('aria-label="New chat"')
  expect(html).not.toContain('aria-label="Retry response"')
  const other = renderToStaticMarkup(
    <ChatResponse
      response={ended({ type: "failed", error: { type: "inference", code: "backend", message: "boom" } })}
      retry={() => {}}
      newChat={() => {}}
      notify={() => {}}
    />
  )
  expect(other).toContain('aria-label="Retry response"')
})

it("says what an engine failure means, and keeps the engine's report collapsed under Details with a copy button", () => {
  const report = `worker lost during load: the worker ended before it was ready; worker diagnostics: ${"0x5a620e5e9763 - std::sys::backtrace at /home/ubuntu/inference/engine/scheduler/src/worker.rs:429:28 ".repeat(150)}`
  const html = renderToStaticMarkup(
    <ChatResponse response={ended({ type: "failed", error: { type: "inference", code: "worker_exited", message: report } })} notify={() => {}} />
  )
  const alert = html.match(/<p role="alert"[^>]*>(.*?)<\/p>/)?.[1]
  expect(alert).toBe("The model’s engine stopped unexpectedly. Try again, or choose another model.")
  expect(html).toMatch(/<details[^>]*><summary[^>]*>Details<\/summary>/)
  expect(html.indexOf("worker diagnostics")).toBeGreaterThan(html.indexOf("<details"))
  expect(html).toContain('aria-label="Copy details"')
})

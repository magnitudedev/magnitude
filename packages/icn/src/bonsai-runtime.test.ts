import { afterEach, describe, expect, test } from "bun:test"
import { BonsaiRuntime, prepareBonsaiRequest, normalizeBonsaiCompletion } from "./bonsai-runtime"
import { Schema } from "effect"
import { ChatCompletionChunk } from "@magnitudedev/icn-protocol/schemas"

const resources: BonsaiRuntime[] = []
afterEach(async () => { await Promise.all(resources.splice(0).map(runtime => runtime.dispose())) })

function fixture() {
  const calls: Request[] = []
  let stops = 0
  const runtime = new BonsaiRuntime({ executable: "unused", models: { bonsai: { model: "unused", context: 32768 } } },
    "http://127.0.0.1:1234", { authorization: "Bearer native-only" }, "unused", async (input, init) => {
      calls.push(new Request(input, init))
      return new Response('data: {"choices":[{"delta":{"reasoning_content":"thinking","tool_calls":[{"id":"call1"}]}}]}\n\ndata: [DONE]\n\n', {
        headers: { "content-type": "text/event-stream" },
      })
    })
  // Isolate protocol routing from actual model loading in these unit tests.
  ;(runtime as any).ready = async () => "http://127.0.0.1:5678"
  ;(runtime as any).stop = async () => { stops++ }
  resources.push(runtime)
  return { runtime, calls, stops: () => stops }
}

describe("Bonsai compatibility transport", () => {
  test("preserves images, tools, sampling and reasoning while translating native options", () => {
    const body = { model: "bonsai", messages: [{ role: "user", content: [{ type: "image_url", image_url: { url: "data:image/png;base64,AAA" } }] }],
      tools: [{ type: "function", function: { name: "hello", parameters: { type: "object" } } }], top_k: 20,
      reasoning_effort: "none", repetition_penalty: 1.1, thinking_budget_tokens: 128 }
    const result = prepareBonsaiRequest(body)
    expect(result.messages).toEqual(body.messages)
    expect(result.tools).toEqual(body.tools)
    expect(result.top_k).toBe(20)
    expect(result.chat_template_kwargs.enable_thinking).toBe(false)
    expect(result.repeat_penalty).toBe(1.1)
    expect(result.reasoning_budget).toBe(128)
  })
  test("routes configured models locally, strips native credentials, preserves streaming bytes", async () => {
    const { runtime, calls } = fixture()
    const response = await runtime.fetch("http://127.0.0.1:1234/v1/chat/completions", { method: "POST",
      headers: { authorization: "Bearer native-only", "content-type": "application/json" },
      body: JSON.stringify({ model: "bonsai", messages: [], stream: true }) })
    expect(calls[0]!.url).toBe("http://127.0.0.1:5678/v1/chat/completions")
    expect(calls[0]!.headers.get("authorization")).toMatch(/^Bearer [a-f0-9]{64}$/)
    expect(calls[0]!.headers.get("authorization")).not.toBe("Bearer native-only")
    expect(await response.text()).toContain('"reasoning_content":"thinking","tool_calls"')
    expect((runtime as any).users).toBe(0)
  })
  test("leaves unrelated origins untouched and releases GPU before native model loads", async () => {
    const { runtime, calls, stops } = fixture()
    await runtime.fetch("http://127.0.0.1:9999/v1/chat/completions", { method: "POST", body: "opaque" })
    expect(calls[0]!.url).toBe("http://127.0.0.1:9999/v1/chat/completions")
    expect(stops()).toBe(0)
    await runtime.fetch("http://127.0.0.1:1234/api/v1/instances", { method: "POST", body: "{}" })
    expect(stops()).toBe(1)
  })
  test("cancellation releases active request accounting", async () => {
    const { runtime } = fixture()
    const response = await runtime.fetch("http://127.0.0.1:1234/v1/chat/completions", { method: "POST", body: JSON.stringify({ model: "bonsai", stream: true }) })
    await response.body!.cancel()
    expect((runtime as any).users).toBe(0)
  })
  test("normalizes real llama.cpp null finish reasons and timing fields for Magnitude", () => {
    const chunk = { id: "chatcmpl-test", model: "bonsai", object: "chat.completion.chunk", created: 1,
      choices: [{ index: 0, delta: { content: "4" }, finish_reason: null }],
      timings: { cache_n: 0, prompt_n: 23, prompt_ms: 10, prompt_per_token_ms: 1, prompt_per_second: 23,
        predicted_n: 2, predicted_ms: 20, predicted_per_token_ms: 10, predicted_per_second: 100 } }
    expect(() => Schema.decodeUnknownSync(ChatCompletionChunk)(normalizeBonsaiCompletion(chunk, 15))).not.toThrow()
  })
})


import { describe, expect, it } from "vitest"
import { makeInferenceDebug } from "./inference-debug"

const prompt = JSON.stringify({ model: "qwen", messages: [{ role: "user", content: "test prompt" }] })
const request = () => new Request("http://localhost/inference/v1/chat/completions?private=hidden", {
  method: "POST", headers: { authorization: "Bearer private-secret", "content-type": "application/json" }, body: prompt,
})
const until = async (condition: () => boolean) => {
  for (let i = 0; i < 100 && !condition(); ++i) await new Promise(resolve => setTimeout(resolve, 5))
  expect(condition()).toBe(true)
}

describe("local inference debug", () => {
  it("is disabled by default and does not capture model list calls", () => {
    const debug = makeInferenceDebug()
    expect(debug.begin(request())).toBeUndefined()
    debug.start()
    expect(debug.begin(new Request("http://localhost/inference/v1/models"))).toBeUndefined()
    debug.stop()
  })
  it("shows admission immediately and preserves request bytes and sensitive headers stay out of snapshots", async () => {
    const debug = makeInferenceDebug()
    debug.start()
    try {
      const req = request()
      expect(debug.begin(req)).toBeDefined()
      const id = debug.snapshot().requests[0]!.id
      expect(debug.snapshot().requests[0]!.phase).toBe("waiting")
      expect(await req.text()).toBe(prompt)
      await until(() => debug.body(id) === prompt)
      expect(debug.snapshot().requests[0]!.model).toBe("qwen")
      const metadata = JSON.stringify(debug.snapshot())
      expect(metadata).not.toContain("private-secret")
      expect(metadata).not.toContain("private=hidden")
      expect(metadata).not.toContain("test prompt")
      debug.clear()
      expect(debug.body(id)).toBeNull()
      expect(debug.snapshot().requests).toHaveLength(0)
    } finally { debug.stop() }
  })
  it("reports streamed progress and first output while preserving the exact original SSE and status", async () => {
    const debug = makeInferenceDebug()
    debug.start()
    try {
      const req = request()
      const observer = debug.begin(req)!
      await req.text()
      const prefill = 'data: {"model":"qwen","progress":{"phase":"prefill","completed_tokens":25,"total_tokens":50,"cached_tokens":0}}\n\n'
      const token = 'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
      const ending = 'data: [DONE]\n\n'
      const encoder = new TextEncoder()
      const frames = [prefill, token, ending]
      const response = observer.observe(new Response(new ReadableStream({
        pull(controller) { const next = frames.shift(); if (next === undefined) controller.close(); else controller.enqueue(encoder.encode(next)) },
      }), { headers: { "content-type": "text/event-stream", "x-test": "preserved" } }))
      const reader = response.body!.getReader()
      const first = await reader.read()
      expect(new TextDecoder().decode(first.value)).toBe(prefill)
      expect(debug.snapshot().requests[0]!.progress).toMatchObject({ phase: "prefill", completed_tokens: 25 })
      const second = await reader.read()
      expect(new TextDecoder().decode(second.value)).toBe(token)
      expect(debug.snapshot().requests[0]!.phase).toBe("generating")
      expect(debug.snapshot().requests[0]!.outputEvents).toBe(1)
      expect(debug.snapshot().requests[0]!.firstTokenMs).not.toBeNull()
      expect(new TextDecoder().decode((await reader.read()).value)).toBe(ending)
      expect((await reader.read()).done).toBe(true)
      expect(debug.snapshot().requests[0]!.phase).toBe("complete")
      expect(response.headers.get("x-test")).toBe("preserved")
    } finally { debug.stop() }
  })
  it("bounds captures without truncating the original request", async () => {
    const debug = makeInferenceDebug()
    debug.start()
    try {
      const large = JSON.stringify({model: "qwen", messages: [{role: "user", content: "x".repeat(1100000)}]})
      const req = new Request("http://localhost/inference/v1/chat/completions", {method: "POST", body: large})
      debug.begin(req)
      expect(await req.text()).toBe(large)
      await until(() => debug.snapshot().requests[0]!.bodyState !== "pending")
      const row = debug.snapshot().requests[0]!
      expect(row.bodyState).toBe("truncated")
      expect(debug.body(row.id)?.length).toBeLessThanOrEqual(1024 * 1024)
      for (let i = 0; i < 9; i++) {
        const next = request()
        debug.begin(next)
        await next.text()
      }
      await until(() => debug.snapshot().requests.every(value => value.bodyState !== "pending"))
      expect(debug.snapshot().requests.filter(value => debug.body(value.id) !== null)).toHaveLength(8)
      expect(debug.body(row.id)).toBeNull()
    } finally { debug.stop() }
  })
  it("records errors and cancellation, without keeping capture after stop", async () => {
    const debug = makeInferenceDebug()
    debug.start()
    try {
      const req = request()
      const first = debug.begin(req)!
      await req.text()
      await first.observe(new Response("bad request", { status: 400 })).text()
      expect(debug.snapshot().requests[0]).toMatchObject({ phase: "error", status: 400 })
      const req2 = request()
      const second = debug.begin(req2)!
      await req2.text()
      const response = second.observe(new Response(new ReadableStream({ pull: () => new Promise(() => {}) })))
      await response.body!.cancel()
      expect(debug.snapshot().requests[0]!.phase).toBe("cancelled")
      const id = debug.snapshot().requests[0]!.id
      debug.stop()
      expect(debug.snapshot().enabled).toBe(false)
      expect(debug.body(id)).toBeNull()
    } finally { debug.stop() }
  })
})

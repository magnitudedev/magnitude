import { describe, expect, it } from "vitest"
import { makeInferenceDebug, prepareDebugTelemetry, stripDebugTelemetry } from "./inference-debug"

const prompt = JSON.stringify({ model: "qwen", messages: [{ role: "user", content: "test prompt" }] })
const request = () => new Request("http://localhost/inference/v1/chat/completions?private=hidden", {
  method: "POST", headers: { authorization: "Bearer private-secret", "content-type": "application/json" }, body: prompt,
})
const until = async (condition: () => boolean) => {
  for (let i = 0; i < 100 && !condition(); ++i) await new Promise(resolve => setTimeout(resolve, 5))
  expect(condition()).toBe(true)
}

describe("local inference debug", () => {
  it("tracks only in-flight generation while capture is disabled", async () => {
    const debug = makeInferenceDebug()
    const req = request()
    const observed = debug.begin(req)!
    expect(debug.snapshot()).toMatchObject({enabled:false, requests: []})
    const row = debug.snapshot().activeRequests[0]!
    expect(row.phase).toBe("waiting")
    expect(debug.body(row.id)).toBeNull()
    expect(await req.text()).toBe(prompt)
    expect(debug.begin(new Request("http://localhost/inference/v1/models"))).toBeUndefined()
    const encoder = new TextEncoder()
    let controller: ReadableStreamDefaultController<Uint8Array>
    const upstream = new ReadableStream<Uint8Array>({start(c) { controller = c }})
    const response = observed.observe(new Response(upstream, {headers: {"content-type": "text/event-stream"}}))
    const reader = response.body!.getReader()
    controller!.enqueue(encoder.encode('data: {"progress":{"phase":"prefill","completed_tokens":5,"total_tokens":10}}\n\n'))
    await reader.read()
    expect(debug.snapshot().activeRequests[0]!.progress).toMatchObject({phase:"prefill",completed_tokens:5})
    controller!.enqueue(encoder.encode('data: {"choices":[],"progress":{"phase":"generating"}}\n\n'))
    await reader.read()
    expect(debug.snapshot().activeRequests[0]).toMatchObject({phase:"generating",outputEvents:0,firstTokenMs:null})
    controller!.enqueue(encoder.encode('data: {"choices":[{"delta":{"role":"assistant"}}],"timings":{"predicted_n":1,"time_to_first_token_ms":20}}\n\n'))
    await reader.read()
    expect(debug.snapshot().activeRequests[0]).toMatchObject({phase:"generating",outputEvents:0,outputTokens:1,firstTokenMs:20})
    controller!.enqueue(encoder.encode('data: {"choices":[{"delta":{"content":"private response"}}]}\n\n'))
    await reader.read()
    expect(debug.snapshot().activeRequests[0]!.phase).toBe("generating")
    expect(JSON.stringify(debug.snapshot())).not.toContain("private response")
    debug.start()
    debug.stop()
    expect(debug.snapshot().activeRequests[0]!.phase).toBe("generating")
    controller!.close()
    await reader.read()
    expect(debug.snapshot()).toMatchObject({enabled:false,requests:[],activeRequests:[]})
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
  it.each([40, 0])("keeps Responses cached usage (%i tokens) in both live and completed rows", async cached => {
    const debug = makeInferenceDebug()
    debug.start()
    try {
      const req = new Request("http://localhost/inference/v1/responses", {method:"POST",body:'{"input":"test","stream":true}'})
      const observer = debug.begin(req)!
      await req.text()
      const usage = {input_tokens:100,input_tokens_details:{cached_tokens:cached},output_tokens:20,output_tokens_details:{reasoning_tokens:0},total_tokens:120}
      const frame = "data: "+JSON.stringify({type:"response.completed",response:{model:"model-a",usage}})+"\n\n"
      let controller: ReadableStreamDefaultController<Uint8Array>
      const response = observer.observe(new Response(new ReadableStream<Uint8Array>({start(c){controller=c}}),{headers:{"content-type":"text/event-stream"}}))
      const reader = response.body!.getReader()
      controller!.enqueue(new TextEncoder().encode(frame))
      expect(new TextDecoder().decode((await reader.read()).value)).toBe(frame)
      expect(debug.snapshot().activeRequests[0]).toMatchObject({inputTokens:100,cachedTokens:cached,outputTokens:20})
      controller!.close()
      expect((await reader.read()).done).toBe(true)
      expect(debug.snapshot().requests[0]).toMatchObject({phase:"complete",inputTokens:100,cachedTokens:cached,outputTokens:20})
    } finally {debug.stop()}
  })
  it("preserves measured Anthropic cached tokens but does not invent a cache miss on message_start", async () => {
    const debug = makeInferenceDebug()
    debug.start()
    try {
      const req = new Request("http://localhost/inference/anthropic/v1/messages",{method:"POST",body:'{"messages":[],"stream":true}'})
      const observer = debug.begin(req)!
      await req.text()
      const usage = {input_tokens:60,cache_creation_input_tokens:0,cache_read_input_tokens:40,output_tokens:20}
      let controller: ReadableStreamDefaultController<Uint8Array>
      const response = observer.observe(new Response(new ReadableStream<Uint8Array>({start(c){controller=c}}),{headers:{"content-type":"text/event-stream"}}))
      const reader = response.body!.getReader()
      const frame = (v:unknown) => "data: "+JSON.stringify(v)+"\n\n"
      const push = async (v:unknown) => {
        const data=frame(v)
        controller!.enqueue(new TextEncoder().encode(data))
        expect(new TextDecoder().decode((await reader.read()).value)).toBe(data)
      }
      await push({type:"message_start",message:{model:"model-a",usage:{...usage,input_tokens:100,cache_read_input_tokens:0,output_tokens:0}}})
      expect(debug.snapshot().activeRequests[0]!.cachedTokens ?? null).toBeNull()
      await push({type:"message_delta",delta:{stop_reason:"end_turn",stop_sequence:null},usage})
      expect(debug.snapshot().activeRequests[0]).toMatchObject({inputTokens:100,cachedTokens:40,outputTokens:20})
      await push({type:"message_stop"})
      controller!.close()
      expect((await reader.read()).done).toBe(true)
      expect(debug.snapshot().requests[0]).toMatchObject({phase:"complete",inputTokens:100,cachedTokens:40,outputTokens:20})
    } finally {debug.stop()}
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

describe("native diagnostic extension", () => {
  const streamRequest = (body: string, headers: HeadersInit = {}) => new Request("http://localhost/inference/v1/chat/completions", { method: "POST", body, headers })
  it("requests native extensions without numeric rounding or editing prompt content", async () => {
    const body = '{"model":"qwen","stream":true,"seed":9223372036854775807,"messages":[{"role":"user","content":"exact 👋"}]}'
    const result = await prepareDebugTelemetry(streamRequest(body))
    expect(result.stripProgress).toBe(true)
    expect(result.stripTimings).toBe(true)
    expect(result.request.headers.get("Magnitude-Include-Progress")).toBeNull()
    expect(result.request.headers.get("Magnitude-Include-Admitted-Progress")).toBe("true")
    const forwarded = await result.request.text()
    expect(forwarded).toContain('9223372036854775807')
    expect(JSON.parse(forwarded).messages).toEqual(JSON.parse(body).messages)
    expect(JSON.parse(forwarded).timings_per_token).toBe(true)
  })
  it("keeps explicitly requested early progress and does not inject it for ordinary clients", async () => {
    const explicit = await prepareDebugTelemetry(streamRequest('{"stream":true}', {"Magnitude-Include-Progress":"true"}))
    expect(explicit.request.headers.get("Magnitude-Include-Progress")).toBe("true")
    expect(explicit.request.headers.get("Magnitude-Include-Admitted-Progress")).toBeNull()
    expect(explicit.stripProgress).toBe(false)
    const ordinary = await prepareDebugTelemetry(streamRequest('{"stream":true}', {"Magnitude-Include-Progress":"false"}))
    expect(ordinary.request.headers.get("Magnitude-Include-Progress")).toBe("false")
    expect(ordinary.request.headers.get("Magnitude-Include-Admitted-Progress")).toBe("true")
    const failure = new Response('{"error":{"code":"context_length_exceeded"}}', {status:400, headers:{"content-type":"application/json"}})
    expect(stripDebugTelemetry(failure, ordinary)).toBe(failure)
  })
  it("leaves nonstreaming and explicitly opted-in requests unchanged", async () => {
    for (const req of [streamRequest('{"stream":false}'), streamRequest('{"stream":true,"timings_per_token":true}', {"Magnitude-Include-Progress":"true"})]) {
      expect((await prepareDebugTelemetry(req)).request).toBe(req)
    }
  })
  it("observes real prefill and output counts while hiding injected extensions from the client", async () => {
    const debug = makeInferenceDebug()
    debug.start()
    try {
      const req = streamRequest('{"model":"qwen","stream":true}')
      const obs = debug.begin(req)!
      const telemetry = await prepareDebugTelemetry(req)
      const timing = {cache_n:10,prompt_n:40,predicted_n:14,predicted_ms:1000,predicted_per_second:13,prompt_per_second:20,time_to_first_token_ms:2000}
      const progress = {model:"qwen", choices:[],progress:{phase:"prefill",completed_tokens:25,total_tokens:50,cached_tokens:10}}
      const delta = {choices:[{delta:{content:"hello 👋"}}],timings:timing}
      const terminal = {choices:[{delta:{},finish_reason:"stop"}],timings:timing}
      const data = (v: unknown) => "data: "+JSON.stringify(v)+"\n\n"
      const encoder = new TextEncoder()
      const bytes = encoder.encode(data(progress)+data(delta)+data(terminal)+"data: [DONE]\n\n")
      let offset=0
      const response = new Response(new ReadableStream<Uint8Array>({
        pull(controller) {
          if (offset >= bytes.length) controller.close()
          else { controller.enqueue(bytes.slice(offset, offset+7)); offset+=7 }
        }
      }), {headers:{"content-type":"text/event-stream"}})
      const client = stripDebugTelemetry(obs.observe(response), telemetry)
      const frames=(await client.text()).trim().split("\n\n")
      expect(frames).toHaveLength(3)
      expect(JSON.parse(frames[0]!.slice(6))).toEqual({choices:delta.choices})
      expect(JSON.parse(frames[1]!.slice(6))).toEqual(terminal)
      expect(frames[2]).toBe("data: [DONE]")
      expect(debug.snapshot().requests[0]).toMatchObject({phase:"complete",inputTokens:50,cachedTokens:10,outputTokens:14,generationTokensPerSecond:13,promptTokensPerSecond:20})
    } finally {debug.stop()}
  })
})

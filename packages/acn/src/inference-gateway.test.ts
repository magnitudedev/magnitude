import { describe, expect, test } from "vitest"
import {
  LOCAL_CODEX_MODEL_PREFIX,
  LOCAL_HERMES_MODEL_PREFIX,
  LOCAL_ANTHROPIC_MODEL_PREFIX,
  MAX_CODEX_ROUTING_BODY_BYTES,
  MAX_ANTHROPIC_ROUTING_BODY_BYTES,
  codexWebSocketTarget,
  proxyAnthropicInferenceRequest,
  proxyCodexInferenceRequest,
  proxyHermesInferenceRequest,
  proxyLocalAnthropicInferenceRequest,
  proxyOpenAiInferenceRequest,
  type InferenceFetch,
} from "./inference-gateway"

const icn = {
  origin: new URL("http://127.0.0.1:9999"),
  clientOptions: {
    headers: { authorization: "Bearer private-icn-token" },
  },
}

describe("Anthropic inference gateway", () => {
  test("removes only the anthropic-local prefix from canonical hf identities", async () => {
    const model = "hf:unsloth/Qwen-GGUF/quants/Qwen-Q4.gguf"
    let forwarded: Request | undefined
    await proxyAnthropicInferenceRequest(
      new Request("http://127.0.0.1:10100/inference/anthropic/proxies/claude-code/v1/messages", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({
          model: `${LOCAL_ANTHROPIC_MODEL_PREFIX}${model}`,
          messages: [],
        }),
      }),
      icn,
      async (input, init) => {
        forwarded = new Request(input, init)
        return Response.json({ ok: true })
      },
    )

    expect(forwarded?.headers.get("magnitude-gateway-model")).toBe(
      `anthropic-local/${model}`,
    )
    expect(await forwarded?.json()).toMatchObject({ model })
  })

  test("rewrites reserved local aliases and replaces caller credentials", async () => {
    let forwarded: Request | undefined
    const result = await proxyAnthropicInferenceRequest(
      new Request("http://127.0.0.1:10100/inference/anthropic/proxies/claude-code/v1/messages", {
        method: "POST",
        headers: {
          authorization: "Bearer caller-token",
          "x-api-key": "caller-key",
          "anthropic-version": "2023-06-01",
          "content-type": "application/json",
          "magnitude-gateway-model": "forged",
        },
        body: JSON.stringify({
          model: `${LOCAL_ANTHROPIC_MODEL_PREFIX}canonical:model`,
          max_tokens: 32,
          messages: [{ role: "user", content: "hello" }],
        }),
      }),
      icn,
      async (input, init) => {
        forwarded = new Request(input, init)
        return Response.json({ ok: true })
      },
    )

    expect(result.status).toBe(200)
    expect(forwarded?.url).toBe("http://127.0.0.1:9999/anthropic/v1/messages")
    expect(forwarded?.headers.get("authorization")).toBe("Bearer private-icn-token")
    expect(forwarded?.headers.get("x-api-key")).toBeNull()
    expect(forwarded?.headers.get("magnitude-gateway-model")).toBe(
      "anthropic-local/canonical:model",
    )
    expect(await forwarded?.json()).toMatchObject({ model: "canonical:model" })
  })

  test("changes only the local model string and leaves unknown JSON opaque", async () => {
    const body = `{
  "unknown_future_field": { "model": "nested", "raw": [1, 2, 3] },
  "model" : "anthropic-local/canonical:model",
  "messages": []
}`
    let forwardedBody = ""
    await proxyAnthropicInferenceRequest(
      new Request("http://127.0.0.1:10100/inference/anthropic/proxies/claude-code/v1/messages", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body,
      }),
      icn,
      async (input, init) => {
        forwardedBody = await new Request(input, init).text()
        return new Response("ok")
      },
    )

    expect(forwardedBody).toBe(body.replace(
      '"anthropic-local/canonical:model"',
      '"canonical:model"',
    ))
  })

  test("forwards non-reserved models and exact request bytes upstream", async () => {
    const body = '{ "model": "claude-sonnet-4-5", "max_tokens": 4, "messages": [] }'
    let forwarded: Request | undefined
    await proxyAnthropicInferenceRequest(
      new Request("http://127.0.0.1:10100/inference/anthropic/proxies/claude-code/v1/messages", {
        method: "POST",
        headers: {
          "x-api-key": "anthropic-key",
          "anthropic-version": "2023-06-01",
          "content-type": "application/json",
        },
        body,
      }),
      icn,
      async (input, init) => {
        forwarded = new Request(input, init)
        return new Response("ok")
      },
    )

    expect(forwarded?.url).toBe("https://api.anthropic.com/v1/messages")
    expect(forwarded?.headers.get("x-api-key")).toBe("anthropic-key")
    expect(await forwarded?.text()).toBe(body)
  })

  test("forwards Claude models carrying Magnitude's placeholder credential directly to ICN for resolution", async () => {
    const requests: Array<Request> = []
    const response = await proxyAnthropicInferenceRequest(
      new Request("http://127.0.0.1:10100/inference/anthropic/proxies/claude-code/v1/messages?beta=true", {
        method: "POST",
        headers: { authorization: "Bearer magnitude-local", "content-type": "application/json" },
        body: '{"model":"claude-opus-5","max_tokens":4,"messages":[]}',
      }),
      icn,
      async (input, init) => {
        const request = new Request(input, init)
        requests.push(request)
        return Response.json({ ok: true })
      },
    )

    expect(response.status).toBe(200)
    expect(requests.map(({ url }) => url)).toEqual([
      "http://127.0.0.1:9999/anthropic/v1/messages",
    ])
    expect(requests[0]?.headers.get("authorization")).toBe("Bearer private-icn-token")
    expect(requests[0]?.headers.get("magnitude-gateway-model")).toBeNull()
    expect(await requests[0]?.json()).toMatchObject({ model: "claude-opus-5", max_tokens: 4 })
  })

  test("forwards placeholder requests with omitted model directly to ICN", async () => {
    const requests: Array<Request> = []
    const response = await proxyAnthropicInferenceRequest(
      new Request("http://127.0.0.1:10100/inference/anthropic/proxies/claude-code/v1/messages", {
        method: "POST",
        headers: { "x-api-key": "magnitude-local", "content-type": "application/json" },
        body: '{"max_tokens":4,"messages":[]}',
      }),
      icn,
      async (input, init) => {
        const request = new Request(input, init)
        requests.push(request)
        return Response.json({ ok: true })
      },
    )

    expect(response.status).toBe(200)
    expect(requests.map(({ url }) => url)).toEqual([
      "http://127.0.0.1:9999/anthropic/v1/messages",
    ])
    expect(await requests[0]?.json()).toEqual({ max_tokens: 4, messages: [] })
  })

  test("forwards Claude models with a real bearer credential upstream unchanged", async () => {
    const body = '{"model":"claude-sonnet-5","messages":[]}'
    let forwarded: Request | undefined
    await proxyAnthropicInferenceRequest(
      new Request("http://127.0.0.1:10100/inference/anthropic/proxies/claude-code/v1/messages", {
        method: "POST",
        headers: { authorization: "Bearer sk-ant-oat-user" },
        body,
      }),
      icn,
      async (input, init) => {
        forwarded = new Request(input, init)
        return new Response("ok")
      },
    )

    expect(forwarded?.url).toBe("https://api.anthropic.com/v1/messages")
    expect(forwarded?.headers.get("authorization")).toBe("Bearer sk-ant-oat-user")
    expect(await forwarded?.text()).toBe(body)
  })

  test("preserves count-token bytes upstream and refuses the local operation", async () => {
    const upstreamBody = '{"model":"claude-upstream","future":true}'
    let forwarded: Request | undefined
    const upstream = await proxyAnthropicInferenceRequest(
      new Request("http://127.0.0.1:10100/inference/anthropic/proxies/claude-code/v1/messages/count_tokens?beta=1", {
        method: "POST",
        body: upstreamBody,
      }),
      icn,
      async (input, init) => {
        forwarded = new Request(input, init)
        return new Response("upstream", { status: 202, headers: { "x-upstream": "yes" } })
      },
    )
    expect(forwarded?.url).toBe(
      "https://api.anthropic.com/v1/messages/count_tokens?beta=1",
    )
    expect(await forwarded?.text()).toBe(upstreamBody)
    expect(upstream.status).toBe(202)
    expect(upstream.headers.get("x-upstream")).toBe("yes")

    let localForwarded: Request | undefined
    const local = await proxyAnthropicInferenceRequest(
      new Request("http://127.0.0.1:10100/inference/anthropic/proxies/claude-code/v1/messages/count_tokens", {
        method: "POST",
        body: '{"model":"anthropic-local/local:model"}',
      }),
      icn,
      async (input, init) => {
        localForwarded = new Request(input, init)
        return Response.json({ input_tokens: 7 })
      },
    )
    expect(local.status).toBe(200)
    expect(localForwarded?.url).toBe(
      "http://127.0.0.1:9999/anthropic/v1/messages/count_tokens",
    )
    expect(await localForwarded?.json()).toMatchObject({ model: "local:model" })
    expect(await local.json()).toEqual({ input_tokens: 7 })
  })

  test("bounds classification before parsing and rejects ambiguous model keys", async () => {
    const oversized = await proxyAnthropicInferenceRequest(
      new Request("http://127.0.0.1:10100/inference/anthropic/proxies/claude-code/v1/messages", {
        method: "POST",
        headers: {
          "content-length": String(MAX_ANTHROPIC_ROUTING_BODY_BYTES + 1),
        },
        body: '{"model":"claude-upstream"}',
      }),
      icn,
      async () => new Response("unexpected"),
    )
    expect(oversized.status).toBe(413)
    expect(await oversized.json()).toMatchObject({
      type: "error",
      error: { type: "request_too_large" },
    })

    const actualOversizedBody = new Uint8Array(
      MAX_ANTHROPIC_ROUTING_BODY_BYTES + 1,
    ).buffer
    const actualOversized = await proxyAnthropicInferenceRequest(
      new Request("http://127.0.0.1:10100/inference/anthropic/proxies/claude-code/v1/messages", {
        method: "POST",
        body: actualOversizedBody,
      }),
      icn,
      async () => new Response("unexpected"),
    )
    expect(actualOversized.status).toBe(413)

    const duplicate = await proxyAnthropicInferenceRequest(
      new Request("http://127.0.0.1:10100/inference/anthropic/proxies/claude-code/v1/messages", {
        method: "POST",
        body: '{"model":"claude-one","model":"claude-two"}',
      }),
      icn,
      async () => new Response("unexpected"),
    )
    expect(duplicate.status).toBe(400)
  })

  test("projects ICN models into Claude-compatible local aliases", async () => {
    const response = await proxyAnthropicInferenceRequest(
      new Request("http://127.0.0.1:10100/inference/anthropic/proxies/claude-code/v1/models", {
        headers: { "anthropic-version": "2023-06-01" },
      }),
      icn,
      async () => Response.json({
        object: "list",
        data: [{
          id: "local:model",
          object: "model",
          created: 0,
          owned_by: "magnitude",
          name: "Local Model",
          description: "A local fixture.",
          context_length: 32_768,
          architecture: { input_modalities: ["text"], output_modalities: ["text"] },
          supported_parameters: ["max_tokens", "tools", "tool_choice", "reasoning"],
          reasoning: {
            supported_efforts: ["none", "high"],
            default_effort: "high",
            default_enabled: true,
            mandatory: false,
          },
          top_provider: { context_length: 32_768, max_completion_tokens: 32_768 },
        }],
      }),
    )
    expect(await response.json()).toMatchObject({
      data: [{
        id: "anthropic-local/local:model",
        type: "model",
        display_name: "Local Model",
        description: "A local fixture.",
      }],
      has_more: false,
    })
  })

  test("paginates the local alias catalog without an upstream dependency", async () => {
    const catalog = {
      object: "list",
      data: ["c", "a", "b"].map((id) => ({
        id,
        object: "model",
        created: 0,
        owned_by: "magnitude",
        name: id,
        description: `Local ${id}.`,
        context_length: 32_768,
        architecture: { input_modalities: ["text"], output_modalities: ["text"] },
        supported_parameters: ["max_tokens"],
        top_provider: { context_length: 32_768, max_completion_tokens: 32_768 },
      })),
    }
    const fetchCatalog = async () => Response.json(catalog)
    const first = await proxyAnthropicInferenceRequest(
      new Request("http://127.0.0.1:10100/inference/anthropic/proxies/claude-code/v1/models?limit=2"),
      icn,
      fetchCatalog,
    )
    expect(await first.json()).toMatchObject({
      data: [
        { id: "anthropic-local/a" },
        { id: "anthropic-local/b" },
      ],
      has_more: true,
      last_id: "anthropic-local/b",
    })
    const second = await proxyAnthropicInferenceRequest(
      new Request(
        "http://127.0.0.1:10100/inference/anthropic/proxies/claude-code/v1/models?limit=2&after_id=anthropic-local%2Fb",
      ),
      icn,
      fetchCatalog,
    )
    expect(await second.json()).toMatchObject({
      data: [{ id: "anthropic-local/c" }],
      has_more: false,
    })
  })

  test("answers the optional warm-up probe without touching either backend", async () => {
    let called = false
    const response = await proxyAnthropicInferenceRequest(
      new Request("http://127.0.0.1:10100/inference/anthropic/proxies/claude-code/api/hello", {
        method: "HEAD",
      }),
      icn,
      async () => {
        called = true
        return new Response("unexpected")
      },
    )
    expect(response.status).toBe(204)
    expect(called).toBe(false)
  })
})

describe("Codex inference gateway", () => {
  test("forwards OpenAI request bytes and ChatGPT authentication unchanged", async () => {
    const body = '{ "model": "gpt-5.6-sol", "future": { "unknown": true } }'
    let forwarded: Request | undefined
    let decompress: boolean | undefined
    const response = await proxyCodexInferenceRequest(
      new Request("http://127.0.0.1:10100/inference/v1/proxies/codex/responses?beta=true", {
        method: "POST",
        headers: {
          authorization: "Bearer chatgpt-token",
          "chatgpt-account-id": "account-1",
          "content-type": "application/json",
        },
        body,
      }),
      icn,
      async (input, init) => {
        forwarded = new Request(input, init)
        decompress = init?.decompress
        return new Response("upstream", { status: 202 })
      },
    )

    expect(forwarded?.url).toBe("https://chatgpt.com/backend-api/codex/responses?beta=true")
    expect(forwarded?.headers.get("authorization")).toBe("Bearer chatgpt-token")
    expect(await forwarded?.text()).toBe(body)
    expect(decompress).toBe(false)
    expect(response.status).toBe(202)
  })

  test("routes API-key requests to the public OpenAI v1 origin", async () => {
    let forwarded = ""
    await proxyCodexInferenceRequest(
      new Request("http://127.0.0.1:10100/inference/v1/proxies/codex/responses", {
        method: "POST",
        headers: { authorization: "Bearer sk-test" },
        body: '{"model":"gpt-5.6-sol"}',
      }),
      icn,
      async (input) => {
        forwarded = String(input)
        return new Response("ok")
      },
    )
    expect(forwarded).toBe("https://api.openai.com/v1/responses")
  })

  test("removes ICN-owned response references before an upstream HTTP turn", async () => {
    let forwarded: Request | undefined
    await proxyCodexInferenceRequest(
      new Request("http://127.0.0.1:10100/inference/v1/proxies/codex/responses", {
        method: "POST",
        headers: { authorization: "Bearer sk-test", "content-type": "application/json" },
        body: JSON.stringify({
          model: "gpt-5.6-sol",
          previous_response_id: "resp_icn_1",
          input: [
            { type: "reasoning", id: "rs_icn_2", summary: [] },
            { type: "message", id: "msg_icn_2", role: "assistant", content: "local" },
          ],
        }),
      }),
      icn,
      async (input, init) => {
        forwarded = new Request(input, init)
        return new Response("ok")
      },
    )
    expect(await forwarded?.json()).toEqual({
      model: "gpt-5.6-sol",
      input: [{ type: "message", role: "assistant", content: "local" }],
    })
    expect(forwarded?.headers.get("authorization")).toBe("Bearer sk-test")
  })

  test("rewrites only a local model alias and isolates credentials", async () => {
    const body = `{
  "unknown": { "model": "nested", "value": [1, 2, 3] },
  "model" : "${LOCAL_CODEX_MODEL_PREFIX}canonical:model",
  "input": []
}`
    let forwarded: Request | undefined
    await proxyCodexInferenceRequest(
      new Request("http://127.0.0.1:10100/inference/v1/proxies/codex/responses", {
        method: "POST",
        headers: {
          authorization: "Bearer openai-secret",
          "x-api-key": "caller-secret",
          "content-type": "application/json",
        },
        body,
      }),
      icn,
      async (input, init) => {
        forwarded = new Request(input, init)
        return new Response("local")
      },
    )

    expect(forwarded?.url).toBe("http://127.0.0.1:9999/v1/responses")
    expect(forwarded?.headers.get("authorization")).toBe("Bearer private-icn-token")
    expect(forwarded?.headers.get("x-api-key")).toBeNull()
    expect(await forwarded?.text()).toBe(body.replace(
      `"${LOCAL_CODEX_MODEL_PREFIX}canonical:model"`,
      '"canonical:model"',
    ))
  })

  test("classifies zstd without changing upstream compressed bytes", async () => {
    const decoded = Buffer.from('{"model":"gpt-5.6-sol","input":[]}')
    const compressed = Bun.zstdCompressSync(decoded)
    let forwarded: Request | undefined
    await proxyCodexInferenceRequest(
      new Request("http://127.0.0.1:10100/inference/v1/proxies/codex/responses", {
        method: "POST",
        headers: { "content-encoding": "zstd" },
        body: Uint8Array.from(compressed).buffer,
      }),
      icn,
      async (input, init) => {
        forwarded = new Request(input, init)
        return new Response("ok")
      },
    )

    expect(forwarded?.headers.get("content-encoding")).toBe("zstd")
    expect(Buffer.from(await forwarded!.arrayBuffer())).toEqual(compressed)
  })

  test("decodes local zstd content and removes stale encoding metadata", async () => {
    const decoded = Buffer.from(`{"model":"${LOCAL_CODEX_MODEL_PREFIX}canonical:model","input":[]}`)
    const compressed = Bun.zstdCompressSync(decoded)
    let forwarded: Request | undefined
    await proxyCodexInferenceRequest(
      new Request("http://127.0.0.1:10100/inference/v1/proxies/codex/responses", {
        method: "POST",
        headers: { "content-encoding": "zstd" },
        body: Uint8Array.from(compressed).buffer,
      }),
      icn,
      async (input, init) => {
        forwarded = new Request(input, init)
        return new Response("ok")
      },
    )

    expect(forwarded?.headers.get("content-encoding")).toBeNull()
    expect(await forwarded?.text()).toBe('{"model":"canonical:model","input":[]}')
  })

  test("rejects unsupported encodings and oversized routing bodies", async () => {
    const unsupported = await proxyCodexInferenceRequest(
      new Request("http://127.0.0.1:10100/inference/v1/proxies/codex/responses", {
        method: "POST",
        headers: { "content-encoding": "br" },
        body: '{"model":"gpt-5.6-sol"}',
      }),
      icn,
      async () => new Response("unexpected"),
    )
    expect(unsupported.status).toBe(415)

    const oversized = await proxyCodexInferenceRequest(
      new Request("http://127.0.0.1:10100/inference/v1/proxies/codex/responses", {
        method: "POST",
        headers: { "content-length": String(MAX_CODEX_ROUTING_BODY_BYTES + 1) },
        body: '{"model":"gpt-5.6-sol"}',
      }),
      icn,
      async () => new Response("unexpected"),
    )
    expect(oversized.status).toBe(413)

    const mebibyte = 1024 * 1024
    const frame = Bun.zstdCompressSync(new Uint8Array(mebibyte))
    const expanding = Buffer.concat(
      Array.from({ length: MAX_CODEX_ROUTING_BODY_BYTES / mebibyte + 1 }, () => frame),
    )
    const oversizedDecoded = await proxyCodexInferenceRequest(
      new Request("http://127.0.0.1:10100/inference/v1/proxies/codex/responses", {
        method: "POST",
        headers: { "content-encoding": "zstd" },
        body: Uint8Array.from(expanding).buffer,
      }),
      icn,
      async () => new Response("unexpected"),
    )
    expect(oversizedDecoded.status).toBe(413)
  })

  test("rejects malformed, ambiguous, and empty local model selectors", async () => {
    for (const body of [
      '{"input":[]}',
      '{"model":42}',
      '{"model":"first","model":"second"}',
      '{"model":',
      `{"model":"${LOCAL_CODEX_MODEL_PREFIX}"}`,
    ]) {
      let forwarded = false
      const response = await proxyCodexInferenceRequest(
        new Request("http://127.0.0.1:10100/inference/v1/proxies/codex/responses", {
          method: "POST",
          body,
        }),
        icn,
        async () => {
          forwarded = true
          return new Response("unexpected")
        },
      )
      expect(response.status, body).toBe(400)
      expect(forwarded, body).toBe(false)
    }
  })

  test("passes non-routed Codex operations through without parsing their bodies", async () => {
    const body = new Uint8Array([0, 1, 2, 3])
    let forwarded: Request | undefined
    await proxyCodexInferenceRequest(
      new Request("http://127.0.0.1:10100/inference/v1/proxies/codex/responses/compact?mode=remote", {
        method: "POST",
        headers: { authorization: "Bearer token", "content-type": "application/octet-stream" },
        body,
      }),
      icn,
      async (input, init) => {
        forwarded = new Request(input, init)
        return new Response("ok")
      },
    )
    expect(forwarded?.url).toBe("https://api.openai.com/v1/responses/compact?mode=remote")
    expect(forwarded?.headers.get("authorization")).toBe("Bearer token")
    expect(new Uint8Array(await forwarded!.arrayBuffer())).toEqual(body)
  })

  test("preserves encoded upstream response bytes and headers", async () => {
    const encoded = new Uint8Array([0xce, 0xb2, 0xcf, 0x81])
    const response = await proxyCodexInferenceRequest(
      new Request("http://127.0.0.1:10100/inference/v1/proxies/codex/responses", {
        method: "POST",
        body: '{"model":"gpt-5.6-sol"}',
      }),
      icn,
      async (_input, init) => {
        expect(init?.decompress).toBe(false)
        return new Response(encoded, { headers: { "content-encoding": "br" } })
      },
    )
    expect(response.headers.get("content-encoding")).toBe("br")
    expect(new Uint8Array(await response.arrayBuffer())).toEqual(encoded)
  })
})

describe("Codex WebSocket gateway", () => {
  test("routes OpenAI models upstream without changing the first frame", () => {
    const firstMessage = '{"type":"response.create","model":"gpt-5.6-sol","input":[]}'
    const target = codexWebSocketTarget(
      firstMessage,
      new Headers({ authorization: "Bearer openai-token" }),
      icn,
    )
    expect(target._tag).toBe("Target")
    if (target._tag !== "Target") return
    expect(target.url.href).toBe("wss://api.openai.com/v1/responses")
    expect(target.headers.get("authorization")).toBe("Bearer openai-token")
    expect(target.firstMessage).toBe(firstMessage)
  })

  test("inlines local message history and omits non-portable local reasoning upstream", () => {
    const target = codexWebSocketTarget(
      JSON.stringify({
        type: "response.create",
        model: "gpt-5.6-luna",
        previous_response_id: "resp_icn_1",
        input: [
          { type: "reasoning", id: "rs_icn_2", summary: [], encrypted_content: null },
          { type: "message", id: "msg_icn_2", role: "assistant", content: [{ type: "output_text", text: "local" }] },
          { type: "message", id: "msg_user", role: "user", content: [{ type: "input_text", text: "next" }] },
        ],
      }),
      new Headers({ authorization: "Bearer openai-token" }),
      icn,
    )
    expect(target._tag).toBe("Target")
    if (target._tag !== "Target") return
    const frame = JSON.parse(new TextDecoder().decode(target.firstMessage as Uint8Array))
    expect(frame.previous_response_id).toBeUndefined()
    expect(frame.input).toEqual([
      { type: "message", role: "assistant", content: [{ type: "output_text", text: "local" }] },
      { type: "message", id: "msg_user", role: "user", content: [{ type: "input_text", text: "next" }] },
    ])
  })

  test("routes local models to ICN and changes only the model selector", () => {
    const firstMessage = `{
  "type": "response.create",
  "future": {"untouched": true},
  "model" : "${LOCAL_CODEX_MODEL_PREFIX}canonical:model",
  "input": []
}`
    const target = codexWebSocketTarget(
      firstMessage,
      new Headers({
        authorization: "Bearer caller-token",
        "content-encoding": "zstd",
      }),
      icn,
    )
    expect(target._tag).toBe("Target")
    if (target._tag !== "Target") return
    expect(target.url.href).toBe("ws://127.0.0.1:9999/v1/responses")
    expect(target.headers.get("authorization")).toBe("Bearer private-icn-token")
    expect(target.headers.has("content-encoding")).toBe(false)
    expect(new TextDecoder().decode(target.firstMessage as Uint8Array)).toBe(
      firstMessage.replace(`${LOCAL_CODEX_MODEL_PREFIX}canonical:model`, "canonical:model"),
    )
  })

  test("uses the ChatGPT Codex WebSocket origin and rejects an invalid first frame", () => {
    const upstream = codexWebSocketTarget(
      '{"type":"response.create","model":"gpt-5.6-luna","input":[]}',
      new Headers({ "chatgpt-account-id": "account" }),
      icn,
    )
    expect(upstream._tag).toBe("Target")
    if (upstream._tag === "Target") {
      expect(upstream.url.href).toBe("wss://chatgpt.com/backend-api/codex/responses")
    }
    expect(codexWebSocketTarget("{}", new Headers(), icn)).toMatchObject({
      _tag: "Invalid",
    })
  })
})

describe("generic Anthropic inference proxy", () => {
  test("keeps the ordinary Anthropic endpoint separate from Claude Code discovery", async () => {
    let forwarded: Request | undefined
    const response = await proxyLocalAnthropicInferenceRequest(
      new Request("http://127.0.0.1:10100/inference/anthropic/v1/models?source=generic", {
        headers: { authorization: "Bearer caller" },
      }),
      icn,
      async (input, init) => {
        forwarded = new Request(input, init)
        return new Response('{"generic":true}', { headers: { "content-type": "application/json" } })
      },
    )
    expect(forwarded?.url).toBe("http://127.0.0.1:9999/anthropic/v1/models?source=generic")
    expect(forwarded?.headers.get("authorization")).toBe("Bearer private-icn-token")
    expect(await response.json()).toEqual({ generic: true })
  })
})

// Bun's fetch drops a request after about five minutes without upstream bytes.
// A non-streaming local generation is silent that long, so only local engine
// requests disable the timeout; real upstreams keep Bun's default.
describe("upstream fetch timeout", () => {
  const timeoutOf = async (proxy: (fetchTarget: (input: RequestInfo | URL, init?: RequestInit & { readonly timeout?: boolean }) => Promise<Response>) => Promise<Response>) => {
    let timeout: boolean | undefined | "unset" = "unset"
    await proxy(async (_input, init) => {
      timeout = init?.timeout
      return new Response("{}", { headers: { "content-type": "application/json" } })
    })
    return timeout
  }
  const post = (url: string, body: string, headers: Record<string, string> = {}) =>
    new Request(url, { method: "POST", headers: { "content-type": "application/json", ...headers }, body })

  test("local OpenAI-compatible requests disable it", async () => {
    expect(await timeoutOf((fetchTarget) => proxyOpenAiInferenceRequest(
      post("http://127.0.0.1:10100/inference/v1/chat/completions", '{"model":"m","messages":[]}'),
      icn,
      fetchTarget,
    ))).toBe(false)
  })

  test("Codex local models disable it and OpenAI keeps the default", async () => {
    expect(await timeoutOf((fetchTarget) => proxyCodexInferenceRequest(
      post("http://127.0.0.1:10100/inference/v1/proxies/codex/responses", `{"model":"${LOCAL_CODEX_MODEL_PREFIX}m","input":[]}`),
      icn,
      fetchTarget,
    ))).toBe(false)
    expect(await timeoutOf((fetchTarget) => proxyCodexInferenceRequest(
      post("http://127.0.0.1:10100/inference/v1/proxies/codex/responses", '{"model":"gpt-5.6-sol"}', { authorization: "Bearer sk-test" }),
      icn,
      fetchTarget,
    ))).toBeUndefined()
  })

  test("Claude Code local models disable it and Anthropic keeps the default", async () => {
    expect(await timeoutOf((fetchTarget) => proxyAnthropicInferenceRequest(
      post("http://127.0.0.1:10100/inference/anthropic/proxies/claude-code/v1/messages", `{"model":"${LOCAL_ANTHROPIC_MODEL_PREFIX}m","max_tokens":4,"messages":[]}`),
      icn,
      fetchTarget,
    ))).toBe(false)
    expect(await timeoutOf((fetchTarget) => proxyAnthropicInferenceRequest(
      post("http://127.0.0.1:10100/inference/anthropic/proxies/claude-code/v1/messages", '{"model":"claude-sonnet-4-5","max_tokens":4,"messages":[]}', { "x-api-key": "k" }),
      icn,
      fetchTarget,
    ))).toBeUndefined()
  })

  test("the generic local Anthropic endpoint disables it", async () => {
    expect(await timeoutOf((fetchTarget) => proxyLocalAnthropicInferenceRequest(
      post("http://127.0.0.1:10100/inference/anthropic/v1/messages", '{"model":"m","max_tokens":4,"messages":[]}'),
      icn,
      fetchTarget,
    ))).toBe(false)
  })
})

// Every route derives forwarded headers from the bytes it forwards: the source's
// own bytes keep their body headers, rewritten bytes drop the stale encoding and
// length, and a request without a body carries no body headers at all.
describe("forwarded body headers", () => {
  const ENCODED = { "content-encoding": "zstd", "content-length": "123" } as const

  const captured = async (
    proxy: (fetchTarget: (input: RequestInfo | URL, init?: RequestInit) => Promise<Response>) => Promise<Response>,
  ): Promise<Array<{ readonly url: string; readonly headers: Headers; readonly body: string }>> => {
    const sent: Array<{ readonly url: string; readonly headers: Headers; readonly body: string }> = []
    await proxy(async (input, init) => {
      const url = String(input)
      sent.push({
        url,
        headers: new Headers(init?.headers),
        body: await new Response(init?.body ?? null).text(),
      })
      return url.endsWith("/api/v1/instances")
        ? Response.json({ instances: [{ modelId: "ready:model", lifecycle: { _tag: "Ready" } }] })
        : Response.json({ ok: true })
    })
    return sent
  }

  const describesSource = (headers: Headers) => {
    expect(headers.get("content-encoding")).toBe("zstd")
    expect(headers.get("content-length")).toBe("123")
  }
  const describesRewrite = (headers: Headers) => {
    expect(headers.get("content-encoding")).toBeNull()
    expect(headers.get("content-length")).toBeNull()
  }

  const zstdRequest = (url: string, json: string, headers: Record<string, string> = {}) => {
    const compressed = Bun.zstdCompressSync(Buffer.from(json))
    return new Request(url, {
      method: "POST",
      headers: { ...headers, ...ENCODED },
      body: Uint8Array.from(compressed).buffer,
    })
  }
  test("opaque passthrough routes keep the source's body headers", async () => {
    const opaque = () => new Request("http://127.0.0.1:10100/inference/v1/chat/completions", {
      method: "POST",
      headers: ENCODED,
      body: "opaque-encoded-bytes",
    })
    for (const sent of [
      await captured((fetchTarget) => proxyOpenAiInferenceRequest(opaque(), icn, fetchTarget)),
      await captured((fetchTarget) => proxyLocalAnthropicInferenceRequest(
        new Request("http://127.0.0.1:10100/inference/anthropic/v1/messages", opaque()),
        icn,
        fetchTarget,
      )),
      await captured((fetchTarget) => proxyCodexInferenceRequest(
        new Request("http://127.0.0.1:10100/inference/v1/proxies/codex/files", opaque()),
        icn,
        fetchTarget,
      )),
    ]) {
      expect(sent).toHaveLength(1)
      describesSource(sent[0]!.headers)
      expect(sent[0]!.body).toBe("opaque-encoded-bytes")
    }
  })

  test("Codex HTTP keeps headers for unchanged upstream bytes and drops them for rewrites", async () => {
    const url = "http://127.0.0.1:10100/inference/v1/proxies/codex/responses"
    const unchanged = await captured((fetchTarget) => proxyCodexInferenceRequest(
      zstdRequest(url, '{"model":"gpt-5.6-sol","input":[]}'),
      icn,
      fetchTarget,
    ))
    describesSource(unchanged[0]!.headers)

    const portable = await captured((fetchTarget) => proxyCodexInferenceRequest(
      zstdRequest(url, '{"model":"gpt-5.6-sol","previous_response_id":"resp_icn_1","input":[]}'),
      icn,
      fetchTarget,
    ))
    describesRewrite(portable[0]!.headers)
    expect(JSON.parse(portable[0]!.body)).toEqual({ model: "gpt-5.6-sol", input: [] })

    const local = await captured((fetchTarget) => proxyCodexInferenceRequest(
      zstdRequest(url, `{"model":"${LOCAL_CODEX_MODEL_PREFIX}canonical:model","input":[]}`),
      icn,
      fetchTarget,
    ))
    describesRewrite(local[0]!.headers)
    expect(local[0]!.body).toBe('{"model":"canonical:model","input":[]}')
  })

  test("Claude Code keeps headers upstream and drops them for local rewrites and model lookups", async () => {
    const url = "http://127.0.0.1:10100/inference/anthropic/proxies/claude-code/v1/messages"
    const request = (model: string, headers: Record<string, string>) => new Request(url, {
      method: "POST",
      headers: { ...ENCODED, "content-encoding": "identity", "content-type": "application/json", ...headers },
      body: `{"model":"${model}","messages":[]}`,
    })

    const upstream = await captured((fetchTarget) => proxyAnthropicInferenceRequest(
      request("claude-sonnet-5", { "x-api-key": "real" }),
      icn,
      fetchTarget,
    ))
    expect(upstream[0]!.headers.get("content-encoding")).toBe("identity")
    expect(upstream[0]!.headers.get("content-length")).toBe("123")

    const local = await captured((fetchTarget) => proxyAnthropicInferenceRequest(
      request(`${LOCAL_ANTHROPIC_MODEL_PREFIX}canonical:model`, { "x-api-key": "real" }),
      icn,
      fetchTarget,
    ))
    describesRewrite(local[0]!.headers)
    expect(local[0]!.headers.get("content-type")).toBe("application/json")

    const placeholder = await captured((fetchTarget) => proxyAnthropicInferenceRequest(
      request("claude-opus-5", { authorization: "Bearer magnitude-local" }),
      icn,
      fetchTarget,
    ))
    expect(placeholder.map(({ url }) => url)).toEqual([
      "http://127.0.0.1:9999/anthropic/v1/messages",
    ])
    expect(placeholder[0]!.headers.get("content-encoding")).toBe("identity")
    expect(placeholder[0]!.headers.get("content-length")).toBe("123")
    expect(JSON.parse(placeholder[0]!.body)).toMatchObject({ model: "claude-opus-5" })
  })

  const frame = (format: "string" | "binary", json: string): string | Uint8Array =>
    format === "string" ? json : new TextEncoder().encode(json)

  // The handshake opens a socket that later frames reuse, so it never describes a frame.
  test.each([
    ["unchanged upstream", "string", '{"type":"response.create","model":"gpt-5.6-sol","input":[]}'],
    ["unchanged upstream", "binary", '{"type":"response.create","model":"gpt-5.6-sol","input":[]}'],
    ["rewritten upstream", "string", '{"type":"response.create","model":"gpt-5.6-sol","previous_response_id":"resp_icn_1","input":[]}'],
    ["rewritten upstream", "binary", '{"type":"response.create","model":"gpt-5.6-sol","previous_response_id":"resp_icn_1","input":[]}'],
    ["local", "string", `{"type":"response.create","model":"${LOCAL_CODEX_MODEL_PREFIX}canonical:model","input":[]}`],
    ["local", "binary", `{"type":"response.create","model":"${LOCAL_CODEX_MODEL_PREFIX}canonical:model","input":[]}`],
  ] as const)("Codex WebSocket handshake for a %s %s frame carries no body headers", (_route, format, json) => {
    const sourceHeaders = new Headers({
      ...ENCODED,
      "content-type": "application/json",
      "content-digest": "sha-256=:stale:",
      authorization: "Bearer caller-token",
      "openai-beta": "responses_websockets=2026-02-06",
    })
    const target = codexWebSocketTarget(frame(format, json), sourceHeaders, icn)
    if (target._tag !== "Target") throw new Error("expected a target")
    describesRewrite(target.headers)
    expect(target.headers.get("content-type")).toBeNull()
    expect(target.headers.get("content-digest")).toBeNull()
    expect(target.headers.get("openai-beta")).toBe("responses_websockets=2026-02-06")
    expect(target.headers.get("authorization")).toBe(
      target.route === "local" ? "Bearer private-icn-token" : "Bearer caller-token",
    )
    describesSource(sourceHeaders)
  })

  test("rewritten HTTP bodies drop every header describing the original bytes", async () => {
    const digests = { "content-md5": "stale", digest: "sha-256=stale", "content-digest": "sha-256=:stale:", "repr-digest": "sha-256=:stale:" }
    const sent = await captured((fetchTarget) => proxyCodexInferenceRequest(
      zstdRequest(
        "http://127.0.0.1:10100/inference/v1/proxies/codex/responses",
        `{"model":"${LOCAL_CODEX_MODEL_PREFIX}canonical:model","input":[]}`,
        digests,
      ),
      icn,
      fetchTarget,
    ))
    describesRewrite(sent[0]!.headers)
    for (const header of Object.keys(digests)) expect(sent[0]!.headers.get(header)).toBeNull()
  })

  test("Codex portableCodexBody converts local compaction items into inline user summaries for OpenAI upstream", async () => {
    const encoded = `mag_cmp_v1:${Buffer.from("Stage summary: ALPHA_42", "utf8").toString("base64")}`
    const sent = await captured((fetchTarget) => proxyCodexInferenceRequest(
      new Request("http://127.0.0.1:10100/inference/v1/proxies/codex/responses", {
        method: "POST",
        headers: {
          "content-type": "application/json",
          authorization: "Bearer sk-upstream",
        },
        body: JSON.stringify({
          model: "gpt-5.6-sol",
          input: [
            { type: "compaction", encrypted_content: encoded },
            { type: "compaction", id: "cmp_icn_2", encrypted_content: "mag_cmp_v1:" },
            { type: "compaction", encrypted_content: "openai_opaque_blob" },
            { role: "user", content: "continue" },
          ],
        }),
      }),
      icn,
      fetchTarget,
    ))
    expect(sent).toHaveLength(1)
    expect(sent[0]!.url).toBe("https://api.openai.com/v1/responses")
    expect(JSON.parse(sent[0]!.body)).toEqual({
      model: "gpt-5.6-sol",
      input: [
        {
          type: "message",
          role: "user",
          content: "<conversation_summary>\nStage summary: ALPHA_42\n</conversation_summary>",
        },
        { type: "compaction", encrypted_content: "openai_opaque_blob" },
        { role: "user", content: "continue" },
      ],
    })
  })

  test("Hermes proxy prefixes /models IDs and strips magnitude-local/ on chat and responses requests", async () => {
    const calls: Array<{ url: string; method: string; body: string; auth: string | null }> = []
    const fetchTarget: InferenceFetch = async (input, init) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url
      const headers = new Headers(init?.headers)
      const body = init?.body ? new TextDecoder().decode(init.body as ArrayBuffer) : ""
      calls.push({ url, method: init?.method ?? "GET", body, auth: headers.get("authorization") })
      if (url.endsWith("/v1/models")) {
        return Response.json({
          object: "list",
          data: [
            { id: "hf:org/model:Q4_K_M", object: "model", context_length: 65536 },
            { id: "local:custom-model", object: "model", context_length: 32768 },
          ],
        })
      }
      return Response.json({ ok: true })
    }

    const modelsResponse = await proxyHermesInferenceRequest(
      new Request("http://127.0.0.1:10100/inference/v1/proxies/hermes/models", { method: "GET" }),
      icn,
      fetchTarget,
    )
    expect(modelsResponse.status).toBe(200)
    expect(await modelsResponse.json()).toEqual({
      object: "list",
      data: [
        { id: `${LOCAL_HERMES_MODEL_PREFIX}hf:org/model:Q4_K_M`, object: "model", context_length: 65536 },
        { id: `${LOCAL_HERMES_MODEL_PREFIX}local:custom-model`, object: "model", context_length: 32768 },
      ],
    })

    const chatResponse = await proxyHermesInferenceRequest(
      new Request("http://127.0.0.1:10100/inference/v1/proxies/hermes/chat/completions", {
        method: "POST",
        headers: { "content-type": "application/json", authorization: "Bearer magnitude-local" },
        body: JSON.stringify({ model: `${LOCAL_HERMES_MODEL_PREFIX}hf:org/model:Q4_K_M`, messages: [] }),
      }),
      icn,
      fetchTarget,
    )
    expect(chatResponse.status).toBe(200)
    expect(calls[1]!.url).toBe("http://127.0.0.1:9999/v1/chat/completions")
    expect(calls[1]!.auth).toBe("Bearer private-icn-token")
    expect(JSON.parse(calls[1]!.body)).toEqual({ model: "hf:org/model:Q4_K_M", messages: [] })

    // Unprefixed legacy model IDs continue to pass through.
    const legacyResponse = await proxyHermesInferenceRequest(
      new Request("http://127.0.0.1:10100/inference/v1/proxies/hermes/chat/completions", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ model: "hf:org/model:Q4_K_M", messages: [] }),
      }),
      icn,
      fetchTarget,
    )
    expect(legacyResponse.status).toBe(200)
    expect(JSON.parse(calls[2]!.body)).toEqual({ model: "hf:org/model:Q4_K_M", messages: [] })

    // Omitted model passes through unchanged so ICN can resolve the active model.
    const omittedResponse = await proxyHermesInferenceRequest(
      new Request("http://127.0.0.1:10100/inference/v1/proxies/hermes/chat/completions", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ messages: [{ role: "user", content: "hi" }] }),
      }),
      icn,
      fetchTarget,
    )
    expect(omittedResponse.status).toBe(200)
    expect(JSON.parse(calls[3]!.body)).toEqual({ messages: [{ role: "user", content: "hi" }] })

    // Empty alias is rejected cleanly.
    const emptyAlias = await proxyHermesInferenceRequest(
      new Request("http://127.0.0.1:10100/inference/v1/proxies/hermes/chat/completions", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ model: LOCAL_HERMES_MODEL_PREFIX, messages: [] }),
      }),
      icn,
      fetchTarget,
    )
    expect(emptyAlias.status).toBe(400)
  })
})

import { describe, expect, it } from "vitest"
import { redactSecrets } from "./redact-secrets"

describe("redactSecrets", () => {
  it("hides Hugging Face tokens and authorization credentials", () => {
    expect(redactSecrets("token hf_oauth_AbC123_x leaked")).toBe("token hf_*** leaked")
    expect(redactSecrets("Authorization: Bearer abc.def-ghi")).toBe("Authorization: Bearer ***")
    expect(redactSecrets(`{"authorization":"Bearer secret"}`)).toBe(`{"authorization":"Bearer ***"}`)
    expect(redactSecrets("authorization=basic dXNlcjpwYXNz rest")).toBe("authorization=basic *** rest")
  })

  it("hides credential assignments in diagnostics", () => {
    expect(redactSecrets(`{"apiKey":"mag-123456"}`)).toBe(`{"apiKey":"***"}`)
    expect(redactSecrets("OPENAI_API_KEY=sk-test-value")).toBe("OPENAI_API_KEY=***")
    expect(redactSecrets("access_token: abc123, model: qwen")).toBe("access_token: ***, model: qwen")
    expect(redactSecrets("password='hunter2' next=value")).toBe("password='***' next=value")
  })

  it("leaves ordinary diagnostics alone", () => {
    expect(redactSecrets("downloaded owner/model-GGUF in 3s")).toBe("downloaded owner/model-GGUF in 3s")
    expect(redactSecrets("context 64K, backend cuda, free 12 GiB")).toBe("context 64K, backend cuda, free 12 GiB")
  })
})

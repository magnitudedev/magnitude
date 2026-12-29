import { Option, Schema } from "effect"
import { parse as parseJsonc } from "jsonc-parser"
import { parse as parseToml } from "smol-toml"
import { parse as parseYaml } from "yaml"
import { describe, expect, it } from "vitest"
import { HARNESS_PRIORITY, ProviderModelIdSchema, ReasoningEffortSchema, harnessCommand } from "@magnitudedev/sdk"
import { HarnessModelSchema } from "./contract"
import { hermesProviderConfig } from "./connectors/hermes"
import { openCodeProviderConfig } from "./connectors/opencode"
import { piProviderConfig } from "./connectors/pi"
import { LOCAL_TOKEN, harnessEndpoints, hermesLocalModelId } from "./shared"
import { describeHarnessSetup, type SetupPlatform } from "./setup"

const high = ReasoningEffortSchema.make("high")
const model = Schema.decodeUnknownSync(HarnessModelSchema)({
  id: ProviderModelIdSchema.make("qwen3.5-4b:gguf:q4"),
  name: "Qwen3.5 4B (Q4)",
  description: "A local test model.",
  contextWindow: 65_536,
  maxOutputTokens: 16_384,
  capabilities: { vision: true, tools: true, structuredOutput: true, reasoning: { supported: true, efforts: [high], defaultEffort: high } },
})
const nonReasoningModel = Schema.decodeUnknownSync(HarnessModelSchema)({
  id: ProviderModelIdSchema.make("llama3.2-3b:gguf:q4"),
  name: "Llama 3.2 3B (Q4)",
  description: "A non-reasoning local test model.",
  contextWindow: 32_768,
  maxOutputTokens: 16_384,
  capabilities: { vision: false, tools: true, structuredOutput: true, reasoning: { supported: false, efforts: [] } },
})
const key = "mag-test-network-key"
const origin = "http://192.168.1.20:10100"
const updatedAt = "2026-10-08T20:00:00.000Z"

/** Every fenced block in a prompt, with the language the prompt labels it with. */
const blocks = (prompt: string) => [...prompt.matchAll(/```(\w+)\n([\s\S]*?)\n```/g)].map(([, format, body]) => ({ format: format!, body: body! }))
const parsed = ({ format, body }: { format: string; body: string }): unknown =>
  format === "json" || format === "json5" ? parseJsonc(body) : format === "yaml" ? parseYaml(body) : parseToml(body)

describe("browser harness setup", () => {
  for (const harness of HARNESS_PRIORITY) for (const platform of ["darwin", "linux", "win32"] as const satisfies readonly SetupPlatform[]) for (const remote of [true, false]) {
    it(`${harness} on ${platform}${remote ? " from another device" : " on the server"}`, () => {
      const setup = describeHarnessSetup({ harness, models: [model], model, platform, origin, key: remote ? Option.some(key) : Option.none(), updatedAt })
      expect(setup.runCommand).toBe(harnessCommand(harness, model.id, platform, Option.none()))
      expect(setup.prompt).toContain(setup.runCommand)
      expect(setup.prompt).toContain(model.id)
      expect(setup.docsUrl).toBe(`https://docs.magnitude.dev/integrations/${harness}`)
      expect(setup.prompt.includes(key)).toBe(remote)
      const home = platform !== "win32" ? "~/" : harness === "hermes" ? "%LOCALAPPDATA%\\hermes\\" : "%USERPROFILE%\\"
      expect(setup.prompt).toContain(home)
      expect(setup.prompt).not.toContain(platform === "win32" ? "~/." : "%USERPROFILE%")
      expect(setup.prompt).toContain(platform === "win32" ? "curl.exe" : "curl -s")
      const configs = blocks(setup.prompt)
      expect(configs.length).toBeGreaterThan(0)
      // Every block is valid in its own format and points at this Magnitude, never at loopback.
      for (const block of configs) expect(parsed(block)).toBeTypeOf("object")
      const all = configs.map(block => block.body).join("\n")
      expect(all).toContain(origin)
      expect(all).not.toContain("127.0.0.1")
      if (harness !== "claude-code") expect(setup.prompt.includes(remote ? key : LOCAL_TOKEN)).toBe(true)
    })
  }

  it("carries the model's own limits rather than placeholder values", () => {
    const setup = describeHarnessSetup({ harness: "opencode" as never, models: [model], model, platform: "darwin", origin, key: Option.none(), updatedAt })
    expect(setup.prompt).toContain("65536")
    expect(setup.prompt).toContain("16384")
    expect(setup.prompt).not.toContain("32768")
  })

  it("renders the same provider the one-click connectors write", () => {
    const endpoints = harnessEndpoints(origin)
    const pi = parsed(blocks(describeHarnessSetup({ harness: "pi" as never, models: [model], model, platform: "darwin", origin, key: Option.none(), updatedAt }).prompt)[0]!)
    expect(pi).toEqual({ providers: { magnitude: piProviderConfig([model], endpoints.openai) } })
    const opencode = parsed(blocks(describeHarnessSetup({ harness: "opencode" as never, models: [model], model, platform: "darwin", origin, key: Option.none(), updatedAt }).prompt)[0]!)
    expect(opencode).toEqual({ provider: { magnitude: openCodeProviderConfig([model], endpoints.openai) }, model: `magnitude/${model.id}` })
    const cline = parsed(blocks(describeHarnessSetup({ harness: "cline" as never, models: [model], model, platform: "linux", origin, key: Option.some(key), updatedAt }).prompt)[0]!)
    expect(cline).toMatchObject({ modes: {}, providers: { "openai-compatible": { updatedAt, tokenSource: "manual", settings: { baseUrl: endpoints.openai, apiKey: key } } } })
  })

  it("asks Codex for the key through its environment and Claude Code through its token only from another device", () => {
    const codex = describeHarnessSetup({ harness: "codex" as never, models: [model], model, platform: "linux", origin, key: Option.some(key), updatedAt })
    expect(parsed(blocks(codex.prompt)[0]!)).toMatchObject({ model_provider: "magnitude", model_providers: { magnitude: { env_key: "MAGNITUDE_API_KEY", base_url: `${origin}/inference/v1/proxies/codex` } } })
    expect(codex.prompt).toContain(`MAGNITUDE_API_KEY=${key}`)
    const remoteClaude = parsed(blocks(describeHarnessSetup({ harness: "claude-code" as never, models: [model], model, platform: "darwin", origin, key: Option.some(key), updatedAt }).prompt)[0]!)
    expect(remoteClaude).toMatchObject({ env: { ANTHROPIC_AUTH_TOKEN: key, ANTHROPIC_BASE_URL: `${origin}/inference/anthropic/proxies/claude-code` } })
    const localClaude = parsed(blocks(describeHarnessSetup({ harness: "claude-code" as never, models: [model], model, platform: "darwin", origin, key: Option.none(), updatedAt }).prompt)[0]!)
    expect(localClaude).not.toHaveProperty("env.ANTHROPIC_AUTH_TOKEN")
  })

  it("omits Hermes agent.reasoning_overrides for reasoning-only models and includes none only for non-reasoning models", () => {
    const endpoints = harnessEndpoints(origin)
    const reasoningOnlySetup = describeHarnessSetup({ harness: "hermes" as never, models: [model], model, platform: "darwin", origin, key: Option.none(), updatedAt })
    const reasoningOnlyConfig = parsed(blocks(reasoningOnlySetup.prompt)[0]!)
    expect(reasoningOnlyConfig).toEqual({
      providers: { magnitude: { ...hermesProviderConfig([model], endpoints.hermes), api_key: LOCAL_TOKEN } },
      model: { provider: "custom:magnitude", default: hermesLocalModelId(model.id) },
    })
    expect(reasoningOnlyConfig).not.toHaveProperty("agent")
    expect(reasoningOnlySetup.prompt).toContain("— the Magnitude provider and default model")

    const mixedSetup = describeHarnessSetup({ harness: "hermes" as never, models: [model, nonReasoningModel], model, platform: "darwin", origin, key: Option.none(), updatedAt })
    const mixedConfig = parsed(blocks(mixedSetup.prompt)[0]!)
    expect(mixedConfig).toEqual({
      providers: { magnitude: { ...hermesProviderConfig([model, nonReasoningModel], endpoints.hermes), api_key: LOCAL_TOKEN } },
      model: { provider: "custom:magnitude", default: hermesLocalModelId(model.id) },
      agent: { reasoning_overrides: { [hermesLocalModelId(nonReasoningModel.id)]: "none" } },
    })
    expect(mixedSetup.prompt).toContain("— the Magnitude provider, default model, and reasoning setting")
  })
})

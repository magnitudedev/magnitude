import { CommandExecutor, FileSystem, Path } from "@effect/platform"
import { BunContext } from "@effect/platform-bun"
import { Effect, Option } from "effect"
import { mkdtemp, rm } from "node:fs/promises"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { ProviderModelIdSchema } from "@magnitudedev/sdk"
import { describe, expect, it } from "vitest"
import { makeClaudeCodeConnector } from "./claude-code"
import { harnessConnectionPaths, type HarnessConnectionPaths } from "../paths"
import type { HarnessModel } from "../contract"

const model = (id: string, contextWindow: number): HarnessModel => ({
  id: ProviderModelIdSchema.make(id),
  name: id,
  description: "",
  contextWindow,
  maxOutputTokens: Math.min(contextWindow, 32_768),
  capabilities: {
    vision: false,
    tools: true,
    structuredOutput: true,
    reasoning: { supported: false, efforts: [] },
  },
})

const installation = { executable: "/usr/bin/claude" }

const runWithTempPaths = async <A>(
  fn: (paths: HarnessConnectionPaths) => Effect.Effect<A, unknown, FileSystem.FileSystem | Path.Path | CommandExecutor.CommandExecutor>,
): Promise<A> => {
  const home = await mkdtemp(join(tmpdir(), "mag-claude-ctx-"))
  try {
    const paths = harnessConnectionPaths(home, {}, "linux")
    return await Effect.runPromise(fn(paths).pipe(Effect.provide(BunContext.layer)))
  } finally {
    await rm(home, { recursive: true, force: true })
  }
}

describe("Claude Code declared context window", () => {
  it("excludes < 32K tight-fit models from the unselected fallback floor when standard models exist", async () => {
    const settings = await runWithTempPaths((paths) => Effect.gen(function* () {
      const connector = makeClaudeCodeConnector(paths)
      const models = [
        model("hf:a/b/tight-q8.gguf", 24_576),
        model("hf:a/b/main-q4.gguf", 65_536),
        model("hf:a/b/large-q4.gguf", 131_072),
      ]
      yield* connector.connect({ models, model: Option.none(), installation, previousModels: [] })
      const fs = yield* FileSystem.FileSystem
      return JSON.parse(yield* fs.readFileString(paths.claude)) as { env?: Record<string, string> }
    }))
    expect(settings.env?.CLAUDE_CODE_MAX_CONTEXT_TOKENS).toBe("65536")
  })

  it("uses the exact < 32K context when that model is explicitly selected", async () => {
    const settings = await runWithTempPaths((paths) => Effect.gen(function* () {
      const connector = makeClaudeCodeConnector(paths)
      const tightId = ProviderModelIdSchema.make("hf:a/b/tight-q8.gguf")
      const models = [
        model("hf:a/b/tight-q8.gguf", 24_576),
        model("hf:a/b/main-q4.gguf", 65_536),
      ]
      yield* connector.connect({ models, model: Option.some(tightId), installation, previousModels: [] })
      const fs = yield* FileSystem.FileSystem
      return JSON.parse(yield* fs.readFileString(paths.claude)) as { env?: Record<string, string> }
    }))
    expect(settings.env?.CLAUDE_CODE_MAX_CONTEXT_TOKENS).toBe("24576")
  })

  it("falls back to < 32K models if every offered model is below 32K", async () => {
    const settings = await runWithTempPaths((paths) => Effect.gen(function* () {
      const connector = makeClaudeCodeConnector(paths)
      const models = [
        model("hf:a/b/tight-a.gguf", 16_384),
        model("hf:a/b/tight-b.gguf", 24_576),
      ]
      yield* connector.connect({ models, model: Option.none(), installation, previousModels: [] })
      const fs = yield* FileSystem.FileSystem
      return JSON.parse(yield* fs.readFileString(paths.claude)) as { env?: Record<string, string> }
    }))
    expect(settings.env?.CLAUDE_CODE_MAX_CONTEXT_TOKENS).toBe("16384")
  })
})

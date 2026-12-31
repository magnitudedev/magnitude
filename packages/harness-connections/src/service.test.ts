import { BunSqliteDriverLayer } from "@magnitudedev/storage/sqlite/bun"
import { FetchHttpClient } from "@effect/platform"
import * as FileSystem from "@effect/platform/FileSystem"
import { BunContext } from "@effect/platform-bun"
import { HARNESS_PRIORITY, HarnessIdSchema } from "@magnitudedev/sdk"
import { ProviderModelIdSchema, ReasoningEffortSchema } from "@magnitudedev/sdk"
import { Brand, Effect, Option, Schema } from "effect"
import { parse } from "jsonc-parser"
import { delimiter, dirname, resolve } from "node:path"
import { parseDocument } from "yaml"
import { describe, expect, it, vi } from "vitest"
import { fixturePackageFiles, piPackageFiles } from "./pi-package-fixture"
import { inspectPluginContent } from "@magnitudedev/release/plugin-content"
import { MAGNITUDE_RPC_VERSION } from "@magnitudedev/sdk"
import { HarnessModelSchema, type HarnessCompanionPackage, type HarnessModel } from "./contract"
import { skillText } from "./inspection"
import { jsonObject, valueAt } from "./shared"
import { PiPackageSourceSchema } from "./connectors/pi-package-state"
import { PiPackageEntrySchema } from "./connectors/pi-settings"
import {
  ANTHROPIC_BASE_URL,
  CLAUDE_AUTH_TOKEN_PLACEHOLDER,
  CLAUDE_GATEWAY_DISCOVERY,
  CODEX_PROXY_BASE_URL,
  HERMES_PROXY_BASE_URL,
  OPENAI_BASE_URL,
  PI_COMPANION_EXTENSION_PATH,
  PI_COMPANION_PACKAGE_IDENTITY,
  anthropicLocalModelId,
  clineModelCatalog,
  clineModelRegistryEntry,
  clineProviderSettings,
  codexLocalModelId,
  codexModelCatalog,
  harnessExecutableSearchPath,
  hermesLocalModelId,
  hermesProviderConfig,
  hermesReasoningOverrides,
  makeHarnessConnectionService,
  makeHarnessConnectorRegistry,
  ohMyPiProviderConfig,
  openClawAgentConfig,
  openClawProviderConfig,
  openCodeProviderConfig,
  piPackageExtensionEnabled,
  piProviderConfig,
  updateJsonc,
  updateYaml,
  type HarnessConnectionPaths,
} from "./service"

const PI_COMPANION_PACKAGE_SOURCE = PiPackageSourceSchema.make("npm:@magnitudedev/pi-extension@0.0.2")

const model = ProviderModelIdSchema.make("local/model")
const secondModel = ProviderModelIdSchema.make("local/second-model")
const high = ReasoningEffortSchema.make("high")
const none = ReasoningEffortSchema.make("none")
const low = ReasoningEffortSchema.make("low")
const xhigh = ReasoningEffortSchema.make("xhigh")
const adaptive = ReasoningEffortSchema.make("adaptive")
const deliberate = ReasoningEffortSchema.make("deliberate")
const models = [
  {
    id: model,
    name: "Local Model (Q4)",
    description: "A local test model.",
    contextWindow: 50_000,
    maxOutputTokens: 32_768,
    capabilities: {
      vision: false,
      tools: true,
      structuredOutput: true,
      reasoning: { supported: true, efforts: [high], defaultEffort: high },
    },
  },
  {
    id: secondModel,
    name: "Second Model (Q6)",
    description: "Another local test model.",
    contextWindow: 32_768,
    maxOutputTokens: 32_768,
    capabilities: {
      vision: true,
      tools: true,
      structuredOutput: true,
      reasoning: { supported: false, efforts: [] },
    },
  },
] as const

const bundledCodexCatalog = {
  future_root_field: { preserved: true },
  models: [{
    slug: "gpt-openai-fixture",
    display_name: "OpenAI Fixture",
    visibility: "list",
    unknown_future_field: { preserved: true },
  }],
}

const fixturePaths = (root: string): HarnessConnectionPaths => ({
  manifest: `${root}/magnitude/harness-connections.json`,
  piExecutables: [],
  piModels: `${root}/pi/models.json`,
  piSettings: `${root}/pi/settings.json`,
  opencode: `${root}/opencode/opencode.json`,
  hermes: `${root}/hermes/config.yaml`,
  openclaw: `${root}/openclaw/openclaw.json`,
  codex: `${root}/codex/magnitude.config.toml`,
  codexUser: `${root}/codex/config.toml`,
  codexModels: `${root}/codex/magnitude.models.json`,
  claude: `${root}/claude/settings.json`,
  claudeLogin: {
    credentialFiles: [`${root}/claude/.credentials.json`],
    globalConfigFiles: [`${root}/claude.json`],
    keychainItems: [],
  },
  ompModels: `${root}/omp/models.yml`,
  ompSettings: `${root}/omp/config.yml`,
  clineProviders: `${root}/cline/providers.json`,
  clineModels: `${root}/cline/models.json`,
  skillInstallations: {
    "shared-agents": {
      skillFile: `${root}/skills/agents/magnitude/SKILL.md`,
    },
    "hermes-user": {
      skillFile: `${root}/skills/hermes/magnitude/SKILL.md`,
    },
    "claude-user": {
      skillFile: `${root}/skills/claude/magnitude/SKILL.md`,
    },
    "cline-user": {
      skillFile: `${root}/skills/cline/magnitude/SKILL.md`,
    },
  },
})

const stringifyJson = Schema.encodeSync(Schema.parseJson(Schema.Unknown, { space: 2 }))
const readJson = (source: string): unknown => parse(source)
const readYaml = (source: string): unknown => parseDocument(source).toJS()

const testPiCompanion: HarnessCompanionPackage = {
  inspect: Effect.succeed(true),
  description: {
    name: "Magnitude for Pi",
    source: "npm:@magnitudedev/pi-extension@0.0.1",
    securityNotice: "Pi extensions execute with your user permissions.",
  },
  activationInstructions: Option.some("Restart existing Pi sessions or run /reload to activate the extension."),
  reconcile: ({ previous }) => Effect.succeed({
    state: Option.getOrElse(previous, () => ({
      identity: "@magnitudedev/pi-extension",
      source: PI_COMPANION_PACKAGE_SOURCE,
      ownership: "magnitude" as const,
    })),
    status: Option.isSome(previous) ? "already-installed" as const : "installed" as const,
  }),
  disconnect: () => Effect.void,
}

const installedService = (paths: HarnessConnectionPaths, resolvedModels = models as ReadonlyArray<(typeof models)[number]>, serviceEndpoint?: string) =>
  makeHarnessConnectionService({
    paths,
    ...(serviceEndpoint === undefined ? {} : { serviceEndpoint }),
    registry: makeHarnessConnectorRegistry(paths, {
      ...(serviceEndpoint === undefined ? {} : { serviceEndpoint }),
      readCodexBundledCatalog: () => Effect.succeed(bundledCodexCatalog),
      piCompanion: testPiCompanion,
    }),
    detect: (connector) => Effect.succeed(Option.some({ executable: `/installed/${connector.id}` })),
    resolveModels: Effect.succeed(resolvedModels),
    now: () => new Date("2026-08-26T00:00:00.000Z"),
    installStartup: Effect.void,
  })

const initialFiles = (paths: HarnessConnectionPaths): Readonly<Record<string, string>> => ({
  [paths.piModels]: stringifyJson({ theme: "dark", providers: {} }),
  [paths.piSettings]: stringifyJson({ theme: "dark", defaultProvider: "user", defaultModel: "user/model" }),
  [paths.opencode]: stringifyJson({ theme: "dark", provider: {}, model: "user/model" }),
  [paths.hermes]: "theme: dark\nmodel:\n  provider: user\n  default: model\n",
  [paths.openclaw]: stringifyJson({
    theme: "dark",
    models: { providers: {} },
    agents: {
      defaults: { model: { primary: "user/model" } },
      entries: { main: { model: "user/model", default: true } },
    },
  }),
  [paths.codexUser]: 'model_provider = "openai"\nmodel = "user/model"\n',
  [paths.claude]: stringifyJson({ theme: "dark", model: "user/model", env: { USER_KEY: "preserve" } }),
  [paths.ompModels]: "theme: dark\n",
  [paths.ompSettings]: "theme: dark\nmodelRoles:\n  default: user/model\n",
  [paths.clineProviders]: stringifyJson({
    version: 1,
    modes: { keep: true },
    providers: { "user-provider": { settings: { provider: "user-provider", model: "user/model" } } },
    lastUsedProvider: "user-provider",
  }),
  [paths.clineModels]: stringifyJson({ version: 1, providers: {} }),
})

const writeFixtures = (files: Readonly<Record<string, string>>) => Effect.gen(function* () {
  const fs = yield* FileSystem.FileSystem
  for (const [file, contents] of Object.entries(files)) {
    yield* fs.makeDirectory(file.slice(0, file.lastIndexOf("/")), { recursive: true })
    yield* fs.writeFileString(file, contents.endsWith("\n") ? contents : `${contents}\n`)
  }
})

const writeFakePiExecutable = (
  paths: HarnessConnectionPaths,
  failCommand?: "install" | "remove" | "install-after" | "remove-after",
  version = "0.83.0",
) => Effect.gen(function* () {
  const fs = yield* FileSystem.FileSystem
  const executable = `${paths.piSettings.slice(0, paths.piSettings.lastIndexOf("/"))}/pi-test`
  const encodedFailCommand = failCommand === undefined ? "undefined" : stringifyJson(failCommand)
const source = `#!/usr/bin/env bun
import { dirname, isAbsolute, relative, resolve } from "node:path"
const settingsPath = new URL("./settings.json", import.meta.url).pathname
const logPath = new URL("./package-commands.jsonl", import.meta.url).pathname
const [command, source] = process.argv.slice(2)
if (command === "--version") { console.log(${JSON.stringify(version)}); process.exit(0) }
if (command === ${encodedFailCommand}) process.exit(9)
const settings = await Bun.file(settingsPath).exists() ? await Bun.file(settingsPath).json() : {}
const packages = Array.isArray(settings.packages) ? settings.packages : []
const storedSource = isAbsolute(source) ? relative(dirname(settingsPath), source) : source
const equalSource = (value) => value === source || (!value.startsWith("npm:") && resolve(dirname(settingsPath), value) === resolve(dirname(settingsPath), source))
if (command === "install") {
  settings.packages = packages.some((entry) => equalSource(typeof entry === "string" ? entry : entry.source)) ? packages : [...packages, storedSource]
  const root = source.startsWith("npm:") ? resolve(dirname(settingsPath), "npm/node_modules/@magnitudedev/pi-extension") : source
  for (const [path, contents] of Object.entries(${JSON.stringify(fixturePackageFiles)})) await Bun.write(resolve(root, path), contents)
}
else if (command === "remove") settings.packages = packages.filter((entry) => {
  const value = typeof entry === "string" ? entry : entry?.source
  return typeof value !== "string" || !equalSource(value)
})
else process.exit(2)
await Bun.write(settingsPath, JSON.stringify(settings, null, 2) + "\\n")
const previous = await Bun.file(logPath).exists() ? await Bun.file(logPath).text() : ""
await Bun.write(logPath, previous + JSON.stringify({ command, source }) + "\\n")
if (command + "-after" === ${encodedFailCommand}) { console.error("failed after native mutation"); process.exit(9) }
`
  yield* fs.writeFileString(executable, source)
  yield* fs.chmod(executable, 0o755)
  return executable
})

describe("HarnessModel persistence", () => {
  it("derives the 32K-bounded output ceiling for existing descriptors", () => {
    const { maxOutputTokens: _, ...persisted } = models[0]

    const decoded = Schema.decodeUnknownSync(HarnessModelSchema)(persisted)

    expect(decoded.maxOutputTokens).toBe(32_768)
  })
})

describe("HarnessConnector contract and registry", () => {
  it("rejects the removed Magnitude destination", () => {
    expect(Schema.is(HarnessIdSchema)("magnitude")).toBe(false)
  })

  it("composes one complete connector module per harness in canonical order", () => {
    const registry = makeHarnessConnectorRegistry(fixturePaths("/tmp/contract"))
    expect(registry.ordered.map(({ id }) => id)).toEqual(HARNESS_PRIORITY)
    for (const connector of registry.ordered) {
      expect(connector.name.length).toBeGreaterThan(0)
      expect(typeof connector.detect).toBe("function")
      expect(typeof connector.connect).toBe("function")
      expect(typeof connector.disconnect).toBe("function")
      expect(connector).not.toHaveProperty("launch")
      expect(connector.skillInstallationTarget.length).toBeGreaterThan(0)
    }
  })

  it("maps interoperable harnesses to one shared skill target", () => {
    const registry = makeHarnessConnectorRegistry(fixturePaths("/tmp/skill-targets"))
    expect(Object.fromEntries(registry.ordered.map(({ id, skillInstallationTarget }) => [
      id,
      skillInstallationTarget,
    ]))).toEqual({
      pi: "shared-agents",
      opencode: "shared-agents",
      hermes: "hermes-user",
      openclaw: "shared-agents",
      codex: "shared-agents",
      "claude-code": "claude-user",
      "oh-my-pi": "shared-agents",
      cline: "cline-user",
    })
  })

  it("does not detect repository dependencies as installed harnesses", () => {
    expect(harnessExecutableSearchPath([
      "/workspace/node_modules/.bin", "/Users/developer/node_modules/.bin",
      "/Users/developer/.local/bin", "/usr/bin",
    ].join(delimiter))).toBe(["/Users/developer/.local/bin", "/usr/bin"].join(delimiter))
  })

  it("uses all models in model-enumerating provider formats", () => {
    expect(piProviderConfig(models).models.map(({ id }) => id)).toEqual([model, secondModel])
    expect(openCodeProviderConfig(models).models).toMatchObject({
      [model]: { name: "Local Model (Q4)", variants: { high: { reasoningEffort: "high" } } },
      [secondModel]: { name: "Second Model (Q6)", variants: {} },
    })
    expect(openClawProviderConfig(models).models.map(({ id }) => id)).toEqual([model, secondModel])
    expect(ohMyPiProviderConfig(models).models.map(({ id }) => id)).toEqual([model, secondModel])
    expect(clineModelCatalog(models)).toEqual({
      [model]: expect.objectContaining({ id: model, name: "Local Model (Q4)", contextWindow: 50_000 }),
      [secondModel]: expect.objectContaining({ id: secondModel, name: "Second Model (Q6)", contextWindow: 32_768 }),
    })
    expect(hermesProviderConfig(models)).toMatchObject({
      base_url: HERMES_PROXY_BASE_URL,
      transport: "chat_completions",
      models: {
        [hermesLocalModelId(model)]: { context_length: 50_000 },
        [hermesLocalModelId(secondModel)]: { context_length: 32_768 },
      },
    })
    expect(clineProviderSettings(Option.none())).not.toHaveProperty("model")
    expect(clineProviderSettings(Option.some(model))).toHaveProperty("model", model)
  })

  it("keeps protocol assignments explicit", () => {
    expect(OPENAI_BASE_URL).toBe("http://127.0.0.1:10100/inference/v1")
    expect(CODEX_PROXY_BASE_URL).toBe("http://127.0.0.1:10100/inference/v1/proxies/codex")
    expect(HERMES_PROXY_BASE_URL).toBe("http://127.0.0.1:10100/inference/v1/proxies/hermes")
    expect(ANTHROPIC_BASE_URL).toBe(
      "http://127.0.0.1:10100/inference/anthropic/proxies/claude-code",
    )
    expect(piProviderConfig(models).api).toBe("openai-completions")
    expect(openCodeProviderConfig(models).npm).toBe("@ai-sdk/openai-compatible")
    expect(openClawProviderConfig(models).api).toBe("openai-completions")
    expect(ohMyPiProviderConfig(models).api).toBe("openai-completions")
  })

  it("preserves unrelated JSONC while applying managed keys", () => {
    const source = `{ // user comment\n  "theme": "dark"\n}\n`
    const result = updateJsonc(source, [[["provider", "magnitude"], { api: "openai-completions" }]])
    expect(result).toContain("// user comment")
    expect(readJson(result)).toMatchObject({ theme: "dark", provider: { magnitude: { api: "openai-completions" } } })
  })

  it("projects exact model-relative reasoning domains without changing harness globals", () => {
    const piModels = piProviderConfig(models).models
    expect(piModels[0]).toMatchObject({
      reasoning: true,
      thinkingLevelMap: { off: null, medium: null, high: "high" },
      compat: { supportsReasoningEffort: true },
    })
    expect(piModels[1]).toMatchObject({ reasoning: false })

    expect(ohMyPiProviderConfig(models).models[0]).toMatchObject({
      reasoning: true,
      thinking: {
        efforts: ["high"],
        defaultLevel: "high",
        effortMap: { high: "high" },
        requiresEffort: true,
      },
    })
    expect(openClawProviderConfig(models).models[0]).toMatchObject({
      reasoning: true,
      thinkingLevelMap: { medium: null, high: "high" },
      compat: { supportedReasoningEfforts: ["high"] },
    })
    expect(clineModelCatalog(models)[model]).toMatchObject({
      reasoningOptions: [{ type: "effort", values: ["default", "high"] }],
    })
  })

  it("keeps harness controls distinct from named model efforts", () => {
    const adaptiveModel = {
      ...models[0],
      capabilities: {
        ...models[0].capabilities,
        reasoning: { supported: true, efforts: [adaptive, high], defaultEffort: adaptive },
      },
    } as const
    const namedOnlyModel = {
      ...models[0],
      capabilities: {
        ...models[0].capabilities,
        reasoning: { supported: true, efforts: [deliberate], defaultEffort: deliberate },
      },
    } as const

    expect(piProviderConfig([adaptiveModel]).models[0]?.thinkingLevelMap).toMatchObject({
      medium: "adaptive",
      high: "high",
    })
    expect(openClawProviderConfig([adaptiveModel]).models[0]?.thinkingLevelMap).toMatchObject({
      medium: "adaptive",
      high: "high",
    })
    expect(openClawAgentConfig(adaptiveModel)).toEqual({
      model: `magnitude/${model}`,
      thinkingDefault: "medium",
    })
    expect(ohMyPiProviderConfig([adaptiveModel]).models[0]?.thinking).toMatchObject({
      efforts: ["medium", "high"],
      defaultLevel: "medium",
      effortMap: { medium: "adaptive", high: "high" },
    })
    expect(clineModelCatalog([adaptiveModel])[model]).toMatchObject({
      reasoningOptions: [{ type: "effort", values: ["default", "high"] }],
    })

    expect(piProviderConfig([namedOnlyModel]).models[0]?.thinkingLevelMap).toMatchObject({ high: "deliberate" })
    expect(openClawAgentConfig(namedOnlyModel).thinkingDefault).toBe("high")
    expect(ohMyPiProviderConfig([namedOnlyModel]).models[0]?.thinking).toMatchObject({
      efforts: ["high"],
      defaultLevel: "high",
      effortMap: { high: "deliberate" },
    })
  })

  it("projects disabled defaults and sparse effort domains without filling holes", () => {
    const toggleModel = {
      ...models[0],
      capabilities: {
        ...models[0].capabilities,
        reasoning: { supported: true, efforts: [none, high], defaultEffort: none },
      },
    } as const
    const sparseModel = {
      ...models[0],
      capabilities: {
        ...models[0].capabilities,
        reasoning: { supported: true, efforts: [none, low, xhigh], defaultEffort: xhigh },
      },
    } as const

    expect(piProviderConfig([sparseModel]).models[0]?.thinkingLevelMap).toEqual({
      off: "none",
      minimal: null,
      low: "low",
      medium: null,
      high: null,
      xhigh: "xhigh",
      max: null,
    })
    expect(openClawAgentConfig(toggleModel).thinkingDefault).toBe("off")
    expect(openClawAgentConfig(sparseModel).thinkingDefault).toBe("xhigh")
    expect(ohMyPiProviderConfig([toggleModel]).models[0]?.thinking).toEqual({
      mode: "effort",
      efforts: ["high"],
      effortMap: { high: "high" },
      requiresEffort: false,
    })
    expect(clineModelCatalog([sparseModel])[model]).toMatchObject({
      reasoningOptions: [
        { type: "toggle" },
        { type: "effort", values: ["default", "low", "xhigh"] },
      ],
    })
  })
})

describe("Pi without a bundled extension", () => {
  it("connects models and skills without installing or changing Pi packages", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-pi-no-extension-" })
      const paths = fixturePaths(root)
      const packages = ["npm:user-owned-extension"]
      yield* writeFixtures({ ...initialFiles(paths), [paths.piSettings]: stringifyJson({ packages }) })
      const executable = yield* writeFakePiExecutable(paths)
      const service = yield* makeHarnessConnectionService({ paths,
        detect: () => Effect.succeed(Option.some({ executable })), resolveModels: Effect.succeed(models), installStartup: Effect.void })
      const result = yield* service.connect(HarnessIdSchema.make("pi"), { model: Option.some(model), installSkill: true })
      expect(Option.isNone(result.companion)).toBe(true)
      expect(result.skillInstalled).toBe(true)
      expect(readJson(yield* fs.readFileString(paths.piModels))).toMatchObject({ providers: { magnitude: piProviderConfig(models) } })
      expect(readJson(yield* fs.readFileString(paths.piSettings))).toMatchObject({ packages, defaultProvider: "magnitude", defaultModel: model })
      expect(yield* fs.exists(`${root}/pi/package-commands.jsonl`)).toBe(false)
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })
})

describe("Pi companion package lifecycle", () => {
  it.each([
    '{"packages":{}}',
    '{"packages":[{"source":"npm:@magnitudedev/pi-extension@0.0.1","extensions":[42]}]}',
    '{"packages":[{"source":"npm:@magnitudedev/pi-extension@0.0.1","autoload":"false"}]}',
    '{"packages":[{"extensions":[]}]}',
  ])("rejects invalid settings before native package operations: %s", async (settings) => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-pi-invalid-settings-" })
      const paths = fixturePaths(root)
      yield* writeFixtures({ ...initialFiles(paths), [paths.piSettings]: settings })
      const beforeSettings = yield* fs.readFileString(paths.piSettings)
      const beforeModels = yield* fs.readFileString(paths.piModels)
      const executable = yield* writeFakePiExecutable(paths)
      const service = yield* makeHarnessConnectionService({ registry: makeHarnessConnectorRegistry(paths, { piCompanionSource: PI_COMPANION_PACKAGE_SOURCE }), paths, detect: () => Effect.succeed(Option.some({ executable })), resolveModels: Effect.succeed(models), installStartup: Effect.void })
      const exit = yield* Effect.exit(service.connect(HarnessIdSchema.make("pi"), { model: Option.none() }))
      expect(String(exit)).toContain("Invalid Pi settings")
      expect(String(exit)).toContain(paths.piSettings)
      expect(yield* fs.readFileString(paths.piSettings)).toBe(beforeSettings)
      expect(yield* fs.readFileString(paths.piModels)).toBe(beforeModels)
      expect(yield* fs.exists(`${root}/pi/package-commands.jsonl`)).toBe(false)
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })

  it("preserves JSONC comments and unrelated fields while enabling and restoring a borrowed package", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-pi-jsonc-" })
      const paths = fixturePaths(root)
      const settings = `{
  // Preserve the user's theme.
  "theme": "dark",
  "packages": [{
    "source": "${PI_COMPANION_PACKAGE_SOURCE}",
    // This package also supplies prompts.
    "prompts": ["./prompts"],
    "future": {"preserve": true},
    "autoload": false,
  }],
}`
      yield* writeFixtures({
        ...initialFiles(paths),
        [paths.piSettings]: settings,
        ...piPackageFiles(`${root}/pi/npm/node_modules/@magnitudedev/pi-extension`),
      })
      const executable = yield* writeFakePiExecutable(paths)
      const service = yield* makeHarnessConnectionService({ registry: makeHarnessConnectorRegistry(paths, { piCompanionSource: PI_COMPANION_PACKAGE_SOURCE }), paths, detect: () => Effect.succeed(Option.some({ executable })), resolveModels: Effect.succeed(models), installStartup: Effect.void })
      yield* service.connect(HarnessIdSchema.make("pi"), { model: Option.none() })
      const connected = yield* fs.readFileString(paths.piSettings)
      expect(connected).toContain("// Preserve the user's theme.")
      expect(connected).toContain("// This package also supplies prompts.")
      expect(readJson(connected)).toMatchObject({ packages: [{ extensions: [`+${PI_COMPANION_EXTENSION_PATH}`], future: { preserve: true } }] })
      yield* service.disconnect(HarnessIdSchema.make("pi"))
      const restored = yield* fs.readFileString(paths.piSettings)
      expect(restored).toContain("// Preserve the user's theme.")
      expect(restored).toContain("// This package also supplies prompts.")
      expect(readJson(restored)).toEqual(readJson(settings))
      expect(yield* fs.exists(`${root}/pi/package-commands.jsonl`)).toBe(false)
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })

  it.each([
    ["0.82.1", false],
    ["0.83.0", true],
    ["0.84.4", true],
    ["0.85.0", true],
    ["0.83.0-beta.1", false],
    ["invalid", false],
  ] as const)("checks the minimum Pi version: %s", async (version, supported) => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-pi-version-" })
      const paths = fixturePaths(root)
      yield* writeFixtures(initialFiles(paths))
      const executable = yield* writeFakePiExecutable(paths, undefined, version)
      const service = yield* makeHarnessConnectionService({ registry: makeHarnessConnectorRegistry(paths, { piCompanionSource: PI_COMPANION_PACKAGE_SOURCE }), paths, detect: () => Effect.succeed(Option.some({ executable })), resolveModels: Effect.succeed(models), installStartup: Effect.void })
      const exit = yield* Effect.exit(service.connect(HarnessIdSchema.make("pi"), { model: Option.none() }))
      expect(exit._tag).toBe(supported ? "Success" : "Failure")
      if (!supported) {
        expect(String(exit)).toContain("requires Pi 0.83.0 or newer")
        expect(yield* fs.exists(`${root}/pi/package-commands.jsonl`)).toBe(false)
      }
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })

  it.each(["install-after", "remove-after"] as const)("compensates partial native failure: %s", async (failure) => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-pi-partial-" })
      const paths = fixturePaths(root)
      yield* writeFixtures({ ...initialFiles(paths), [paths.manifest]: stringifyJson({ connections: [] }) })
      const executable = yield* writeFakePiExecutable(paths, failure)
      const service = yield* makeHarnessConnectionService({ registry: makeHarnessConnectorRegistry(paths, { piCompanionSource: PI_COMPANION_PACKAGE_SOURCE }), paths, detect: () => Effect.succeed(Option.some({ executable })), resolveModels: Effect.succeed(models), installStartup: Effect.void })
      if (failure === "remove-after") yield* service.connect(HarnessIdSchema.make("pi"), { model: Option.none() })
      const before = yield* fs.readFileString(paths.piSettings)
      const manifest = yield* fs.readFileString(paths.manifest)
      const exit = yield* Effect.exit(failure === "install-after" ? service.connect(HarnessIdSchema.make("pi"), { model: Option.none() }) : service.disconnect(HarnessIdSchema.make("pi")))
      expect(String(exit)).toContain("failed after native mutation")
      expect(yield* fs.readFileString(paths.piSettings)).toBe(before)
      expect(yield* fs.readFileString(paths.manifest)).toBe(manifest)
      const log = (yield* fs.readFileString(`${root}/pi/package-commands.jsonl`)).trim().split("\n").map((line) => JSON.parse(line).command)
      expect(log).toEqual(failure === "install-after" ? ["install", "remove"] : ["install", "remove", "install"])
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })
  it.each(["unrelated", "filters", "removed"])("preserves subsequent borrowed-package edits: %s", async (change) => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-pi-borrowed-edit-" })
      const paths = fixturePaths(root)
      const existing = { source: PI_COMPANION_PACKAGE_SOURCE, extensions: [], prompts: ["original"], autoload: false }
      yield* writeFixtures({
        ...initialFiles(paths),
        [paths.piSettings]: stringifyJson({ theme: "original", packages: [existing] }),
        ...piPackageFiles(`${root}/pi/npm/node_modules/@magnitudedev/pi-extension`),
      })
      const executable = yield* writeFakePiExecutable(paths)
      const service = yield* makeHarnessConnectionService({ registry: makeHarnessConnectorRegistry(paths, { piCompanionSource: PI_COMPANION_PACKAGE_SOURCE }), paths, detect: () => Effect.succeed(Option.some({ executable })), resolveModels: Effect.succeed(models), installStartup: Effect.void })
      const connected = yield* service.connect(HarnessIdSchema.make("pi"), { model: Option.none() })
      expect(Option.getOrThrow(connected.companion).status).toBe("enabled")
      const settings = readJson(yield* fs.readFileString(paths.piSettings)) as { packages: Record<string, unknown>[] }
      const edited = { ...settings.packages[0], prompts: ["user changed"], ...(change === "filters" ? { extensions: ["user/*.js"] } : {}) }
      yield* fs.writeFileString(paths.piSettings, stringifyJson({ ...settings, theme: "user changed", packages: change === "removed" ? [] : [edited] }))
      yield* service.disconnect(HarnessIdSchema.make("pi"))
      expect(readJson(yield* fs.readFileString(paths.piSettings))).toMatchObject({ theme: "user changed", packages: change === "removed" ? [] : [{ ...edited, extensions: change === "filters" ? ["user/*.js"] : [] }] })
      expect(yield* fs.exists(`${root}/pi/package-commands.jsonl`)).toBe(false)
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })

  it("repairs missing physical files even when a package remains configured", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-pi-missing-files-" })
      const paths = fixturePaths(root)
      yield* writeFixtures(initialFiles(paths))
      const executable = yield* writeFakePiExecutable(paths)
      const service = yield* makeHarnessConnectionService({ registry: makeHarnessConnectorRegistry(paths, { piCompanionSource: PI_COMPANION_PACKAGE_SOURCE }), paths, detect: () => Effect.succeed(Option.some({ executable })), resolveModels: Effect.succeed(models), installStartup: Effect.void })
      yield* service.connect(HarnessIdSchema.make("pi"), { model: Option.none() })
      const entrypoint = `${root}/pi/npm/node_modules/@magnitudedev/pi-extension/dist/magnitude.js`
      yield* fs.remove(entrypoint)
      yield* service.sync(HarnessIdSchema.make("pi"))
      expect(yield* fs.exists(entrypoint)).toBe(true)
      expect((yield* fs.readFileString(`${root}/pi/package-commands.jsonl`)).trim().split("\n")).toHaveLength(2)
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })

  it.each([
    ["9.0.0", "@9.0.0"],
    ["9.0.0", ""],
    ["9.0.0-alpha.0", "@9.0.0-alpha.0"],
    ["9.0.0-alpha.0", ""],
    ["9.0.0-alpha.0", "@alpha"],
    ["9.0.0", "@latest"],
    ["9.0.0-alpha.0", "@next"],
    ["9.0.0-alpha.0", "@canary-build"],
    ["9.0.0-alpha.0", "@^9.0.0-alpha.0"],
    ["9.1.0", "@^9.0.0"],
    ["9.0.1", "@~9.0.0"],
    ["9.0.0", "@>=8 <10"],
  ])("accepts a borrowed package with matching RPC at %s (source suffix %s)", async (version, suffix) => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-pi-borrowed-" })
      const paths = fixturePaths(root)
      const packageRoot = `${root}/pi/npm/node_modules/@magnitudedev/pi-extension`
      const source = `npm:@magnitudedev/pi-extension${suffix}`
      yield* writeFixtures({ ...initialFiles(paths), ...piPackageFiles(packageRoot), [paths.piSettings]: stringifyJson({ packages: [source] }) })
      const manifest = parse(yield* fs.readFileString(`${packageRoot}/package.json`)) as Record<string, unknown>
      yield* fs.writeFileString(`${packageRoot}/package.json`, stringifyJson({ ...manifest, version }))
      const { metadata } = yield* inspectPluginContent(packageRoot, MAGNITUDE_RPC_VERSION)
      yield* fs.writeFileString(`${packageRoot}/dist/magnitude-plugin.json`, JSON.stringify(metadata))
      const executable = yield* writeFakePiExecutable(paths)
      const service = yield* makeHarnessConnectionService({ registry: makeHarnessConnectorRegistry(paths, { piCompanionSource: PI_COMPANION_PACKAGE_SOURCE }), paths, detect: () => Effect.succeed(Option.some({ executable })), resolveModels: Effect.succeed(models), installStartup: Effect.void })
      yield* service.connect(HarnessIdSchema.make("pi"), { model: Option.none() })
      yield* service.sync(HarnessIdSchema.make("pi"))
      yield* service.disconnect(HarnessIdSchema.make("pi"))
      expect(yield* fs.readFileString(paths.piSettings)).toContain(source)
      expect(yield* fs.exists(`${root}/pi/package-commands.jsonl`)).toBe(false)
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })

  it.each(["@8.0.0", "@^8.0.0", "@~8.0.0", "@>=10", "@bad tag", "@bad/tag"])("rejects a borrowed package that does not match source %s", async suffix => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-pi-source-mismatch-" })
      const paths = fixturePaths(root)
      const packageRoot = `${root}/pi/npm/node_modules/@magnitudedev/pi-extension`
      const source = `npm:@magnitudedev/pi-extension${suffix}`
      yield* writeFixtures({ ...initialFiles(paths), ...piPackageFiles(packageRoot), [paths.piSettings]: stringifyJson({ packages: [source] }) })
      const manifest = parse(yield* fs.readFileString(`${packageRoot}/package.json`)) as Record<string, unknown>
      yield* fs.writeFileString(`${packageRoot}/package.json`, stringifyJson({ ...manifest, version: "9.0.0" }))
      const { metadata } = yield* inspectPluginContent(packageRoot, MAGNITUDE_RPC_VERSION)
      yield* fs.writeFileString(`${packageRoot}/dist/magnitude-plugin.json`, JSON.stringify(metadata))
      const before = yield* fs.readFileString(paths.piSettings)
      const executable = yield* writeFakePiExecutable(paths)
      const service = yield* makeHarnessConnectionService({ registry: makeHarnessConnectorRegistry(paths, { piCompanionSource: PI_COMPANION_PACKAGE_SOURCE }), paths, detect: () => Effect.succeed(Option.some({ executable })), resolveModels: Effect.succeed(models), installStartup: Effect.void })
      expect((yield* Effect.either(service.connect(HarnessIdSchema.make("pi"), { model: Option.none() })))._tag).toBe("Left")
      expect(yield* fs.readFileString(paths.piSettings)).toBe(before)
      expect(yield* fs.exists(`${root}/pi/package-commands.jsonl`)).toBe(false)
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })

  it("matches Pi's include, exclude, and exact override precedence", () => {
    const enabled = (extensions?: readonly string[]) => piPackageExtensionEnabled(Schema.decodeUnknownSync(PiPackageEntrySchema)({
      source: PI_COMPANION_PACKAGE_SOURCE,
      ...(extensions === undefined ? {} : { extensions }),
    }))
    expect(piPackageExtensionEnabled(PI_COMPANION_PACKAGE_SOURCE)).toBe(true)
    expect(enabled()).toBe(true)
    expect(enabled(["dist/*.js"])).toBe(true)
    expect(enabled(["extensions/other.ts"])).toBe(false)
    expect(enabled(["!dist/*.js"])).toBe(false)
    expect(enabled(["!dist/*.js", "+./dist/magnitude.js"])).toBe(true)
    expect(enabled(["+dist/magnitude.js", "-./dist/magnitude.js"])).toBe(false)
  })

  it("installs, records ownership, reconciles, and removes an owned package through the shared service", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-pi-package-owned-" })
      const paths = fixturePaths(root)
      yield* writeFixtures(initialFiles(paths))
      const executable = yield* writeFakePiExecutable(paths)
      const service = yield* makeHarnessConnectionService({
        paths,
        registry: makeHarnessConnectorRegistry(paths, { piCompanionSource: PI_COMPANION_PACKAGE_SOURCE }),
        detect: () => Effect.succeed(Option.some({ executable })),
        resolveModels: Effect.succeed(models),
        installStartup: Effect.void,
      })

      const result = yield* service.connect(HarnessIdSchema.make("pi"), {
        model: Option.some(model),
        installSkill: true,
      })
      const companion = Option.getOrThrow(result.companion)
      expect(companion).toMatchObject({
        source: PI_COMPANION_PACKAGE_SOURCE,
        status: "installed",
        activationInstructions: Option.some("Restart existing Pi sessions or run /reload to activate the extension."),
      })
      expect(result.skillInstalled).toBe(true)
      expect(readJson(yield* fs.readFileString(paths.piSettings))).toMatchObject({
        packages: [PI_COMPANION_PACKAGE_SOURCE],
        defaultProvider: "magnitude",
        defaultModel: model,
      })
      expect(readJson(yield* fs.readFileString(paths.manifest))).toMatchObject({
        connections: [{
          harness: "pi",
          companion: {
            identity: PI_COMPANION_PACKAGE_IDENTITY,
            source: PI_COMPANION_PACKAGE_SOURCE,
            ownership: "magnitude",
          },
        }],
      })

      const repeated = yield* service.connect(HarnessIdSchema.make("pi"), { model: Option.some(secondModel) })
      expect(Option.getOrThrow(repeated.companion).status).toBe("already-installed")
      yield* service.disconnect(HarnessIdSchema.make("pi"))
      expect(readJson(yield* fs.readFileString(paths.piSettings))).toMatchObject({
        packages: [],
        defaultProvider: "user",
        defaultModel: "user/model",
      })
      expect(readJson(yield* fs.readFileString(paths.piModels))).toEqual({ theme: "dark", providers: {} })
      expect((yield* fs.readFileString(`${root}/pi/package-commands.jsonl`)).trim().split("\n").map((line) => JSON.parse(line)))
        .toEqual([
          { command: "install", source: PI_COMPANION_PACKAGE_SOURCE },
          { command: "remove", source: PI_COMPANION_PACKAGE_SOURCE },
        ])
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })

  it("tracks a local development package source and always installs the Pi agent skill", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-pi-package-local-" })
      const paths = fixturePaths(root)
      yield* writeFixtures(initialFiles(paths))
      const executable = yield* writeFakePiExecutable(paths)
      const localSource = `${root}/checkout/integrations/pi`
      const service = yield* makeHarnessConnectionService({
        paths,
        registry: makeHarnessConnectorRegistry(paths, { piCompanionSource: localSource }),
        detect: () => Effect.succeed(Option.some({ executable })),
        resolveModels: Effect.succeed(models),
        installStartup: Effect.void,
      })

      const result = yield* service.connect(HarnessIdSchema.make("pi"), {
        model: Option.some(model),
      })

      expect(result.skillInstalled).toBe(true)
      expect(Option.getOrThrow(result.companion)).toMatchObject({
        source: localSource,
        status: "installed",
      })
      const installedPackages = (readJson(yield* fs.readFileString(paths.piSettings)) as { packages: string[] }).packages
      expect(installedPackages).toHaveLength(1)
      expect(resolve(dirname(paths.piSettings), installedPackages[0]!)).toBe(localSource)
      expect(yield* fs.readFileString(paths.skillInstallations["shared-agents"].skillFile))
        .toContain("name: magnitude")
      expect(readJson(yield* fs.readFileString(paths.manifest))).toMatchObject({
        connections: [{
          harness: "pi",
          companion: { source: localSource, ownership: "magnitude" },
        }],
      })

      yield* fs.remove(paths.skillInstallations["shared-agents"].skillFile)
      yield* service.sync(HarnessIdSchema.make("pi"))
      expect(yield* fs.readFileString(paths.skillInstallations["shared-agents"].skillFile))
        .toContain("name: magnitude")
      yield* service.disconnect(HarnessIdSchema.make("pi"))

      expect((yield* fs.readFileString(`${root}/pi/package-commands.jsonl`)).trim().split("\n").map((line) => JSON.parse(line)))
        .toEqual([
          { command: "install", source: localSource },
          { command: "remove", source: localSource },
        ])
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })

  it("replaces a Magnitude-owned companion when the desired package source changes", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-pi-package-source-change-" })
      const paths = fixturePaths(root)
      yield* writeFixtures(initialFiles(paths))
      const executable = yield* writeFakePiExecutable(paths)
      const makeService = (source: string) => makeHarnessConnectionService({
        paths,
        registry: makeHarnessConnectorRegistry(paths, { piCompanionSource: source }),
        detect: () => Effect.succeed(Option.some({ executable })),
        resolveModels: Effect.succeed(models),
        installStartup: Effect.void,
      })
      const firstSource = `${root}/checkout/integrations/pi-a`
      const secondSource = `${root}/checkout/integrations/pi-b`

      const first = yield* makeService(firstSource)
      yield* first.connect(HarnessIdSchema.make("pi"), { model: Option.none() })
      const second = yield* makeService(secondSource)
      yield* second.sync(HarnessIdSchema.make("pi"))

      const installedPackages = (readJson(yield* fs.readFileString(paths.piSettings)) as { packages: string[] }).packages
      expect(installedPackages).toHaveLength(1)
      expect(resolve(dirname(paths.piSettings), installedPackages[0]!)).toBe(secondSource)
      expect(readJson(yield* fs.readFileString(paths.manifest))).toMatchObject({
        connections: [{ companion: { source: secondSource, ownership: "magnitude" } }],
      })
      expect((yield* fs.readFileString(`${root}/pi/package-commands.jsonl`)).trim().split("\n").map((line) => JSON.parse(line)))
        .toEqual([
          { command: "install", source: firstSource },
          { command: "remove", source: firstSource },
          { command: "install", source: secondSource },
        ])
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })

  it("minimally enables and exactly restores a pre-existing package without package-manager calls", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-pi-package-existing-" })
      const paths = fixturePaths(root)
      yield* writeFixtures({
        ...piPackageFiles(`${root}/pi/npm/node_modules/@magnitudedev/pi-extension`),
      })
      const existing = {
        source: PI_COMPANION_PACKAGE_SOURCE,
        extensions: ["extensions/other.ts", `-${PI_COMPANION_EXTENSION_PATH}`],
        custom: { preserve: true },
      }
      yield* writeFixtures({
        ...initialFiles(paths),
        [paths.piSettings]: stringifyJson({
          theme: "dark",
          defaultProvider: "user",
          defaultModel: "user/model",
          packages: [existing],
        }),
      })
      const executable = yield* writeFakePiExecutable(paths)
      const service = yield* makeHarnessConnectionService({
        paths,
        registry: makeHarnessConnectorRegistry(paths, { piCompanionSource: PI_COMPANION_PACKAGE_SOURCE }),
        detect: () => Effect.succeed(Option.some({ executable })),
        resolveModels: Effect.succeed(models),
        installStartup: Effect.void,
      })

      const result = yield* service.connect(HarnessIdSchema.make("pi"), { model: Option.none() })
      expect(Option.getOrThrow(result.companion).status).toBe("enabled")
      expect(readJson(yield* fs.readFileString(paths.piSettings))).toMatchObject({
        packages: [{
          source: existing.source,
          extensions: ["extensions/other.ts", `+${PI_COMPANION_EXTENSION_PATH}`],
          custom: { preserve: true },
        }],
      })
      expect(yield* fs.exists(`${root}/pi/package-commands.jsonl`)).toBe(false)

      yield* service.disconnect(HarnessIdSchema.make("pi"))
      expect((readJson(yield* fs.readFileString(paths.piSettings)) as { packages: unknown[] }).packages)
        .toEqual([existing])
      expect(yield* fs.exists(`${root}/pi/package-commands.jsonl`)).toBe(false)
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })

  it.each([
    ["bundle", PI_COMPANION_PACKAGE_SOURCE], ["protocol", PI_COMPANION_PACKAGE_SOURCE],
    ["bundle", "npm:@magnitudedev/pi-extension@alpha"], ["protocol", "npm:@magnitudedev/pi-extension@alpha"],
  ] as const)("preserves and rejects a pre-existing incompatible %s from %s", async (kind, source) => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-pi-incompatible-" })
      const paths = fixturePaths(root)
      const packageRoot = `${root}/pi/npm/node_modules/@magnitudedev/pi-extension`
      yield* writeFixtures({ ...initialFiles(paths), ...piPackageFiles(packageRoot), [paths.piSettings]: stringifyJson({ packages: [source] }) })
      if (kind === "bundle") yield* fs.writeFileString(`${packageRoot}/${PI_COMPANION_EXTENSION_PATH}`, "changed bundle")
      else {
        const { metadata } = yield* inspectPluginContent(packageRoot, MAGNITUDE_RPC_VERSION + 1)
        yield* fs.writeFileString(`${packageRoot}/dist/magnitude-plugin.json`, JSON.stringify(metadata))
      }
      const before = yield* fs.readFileString(paths.piSettings)
      const executable = yield* writeFakePiExecutable(paths)
      const service = yield* makeHarnessConnectionService({ registry: makeHarnessConnectorRegistry(paths, { piCompanionSource: PI_COMPANION_PACKAGE_SOURCE }), paths, detect: () => Effect.succeed(Option.some({ executable })), resolveModels: Effect.succeed(models), installStartup: Effect.void })
      const result = yield* Effect.either(service.connect(HarnessIdSchema.make("pi"), { model: Option.none() }))
      expect(result).toMatchObject({ _tag: "Left", left: { message: expect.stringContaining(kind === "bundle" ? "contents" : "targets RPC") } })
      expect(yield* fs.readFileString(paths.piSettings)).toBe(before)
      expect(yield* fs.exists(`${root}/pi/package-commands.jsonl`)).toBe(false)
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })

  it("reinstalls a missing owned package during sync", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-pi-package-sync-" })
      const paths = fixturePaths(root)
      yield* writeFixtures(initialFiles(paths))
      const executable = yield* writeFakePiExecutable(paths)
      const service = yield* makeHarnessConnectionService({
        paths,
        registry: makeHarnessConnectorRegistry(paths, { piCompanionSource: PI_COMPANION_PACKAGE_SOURCE }),
        detect: () => Effect.succeed(Option.some({ executable })),
        resolveModels: Effect.succeed(models),
        installStartup: Effect.void,
      })
      yield* service.connect(HarnessIdSchema.make("pi"), { model: Option.none() })
      const settings = readJson(yield* fs.readFileString(paths.piSettings)) as Record<string, unknown>
      yield* fs.writeFileString(paths.piSettings, stringifyJson({ ...settings, packages: [] }))

      yield* service.sync(HarnessIdSchema.make("pi"))

      expect(readJson(yield* fs.readFileString(paths.piSettings))).toMatchObject({
        packages: [PI_COMPANION_PACKAGE_SOURCE],
      })
      expect((yield* fs.readFileString(`${root}/pi/package-commands.jsonl`)).trim().split("\n").map((line) => JSON.parse(line)))
        .toEqual([
          { command: "install", source: PI_COMPANION_PACKAGE_SOURCE },
          { command: "install", source: PI_COMPANION_PACKAGE_SOURCE },
        ])
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })

  it("compensates package-manager and file effects when the enclosing connection fails", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-pi-package-rollback-" })
      const paths = fixturePaths(root)
      const initial = initialFiles(paths)
      yield* writeFixtures(initial)
      const executable = yield* writeFakePiExecutable(paths)
      const base = makeHarnessConnectorRegistry(paths, { piCompanionSource: PI_COMPANION_PACKAGE_SOURCE })
      const ordered = base.ordered.map((connector) => connector.id === "pi"
        ? { ...connector, connect: () => Effect.die("fixture connect failure") }
        : connector)
      const registry = {
        ordered,
        get: (harness: typeof ordered[number]["id"]) => ordered.find(({ id }) => id === harness)!,
      }
      const service = yield* makeHarnessConnectionService({
        paths,
        registry,
        detect: () => Effect.succeed(Option.some({ executable })),
        resolveModels: Effect.succeed(models),
        installStartup: Effect.void,
      })

      const exit = yield* Effect.exit(service.connect(HarnessIdSchema.make("pi"), {
        model: Option.some(model),
        installSkill: true,
      }))

      expect(exit._tag).toBe("Failure")
      expect(yield* fs.readFileString(paths.piSettings)).toBe(`${initial[paths.piSettings]}\n`)
      expect(yield* fs.readFileString(paths.piModels)).toBe(`${initial[paths.piModels]}\n`)
      expect(yield* fs.exists(paths.skillInstallations["shared-agents"].skillFile)).toBe(false)
      expect((yield* fs.readFileString(`${root}/pi/package-commands.jsonl`)).trim().split("\n").map((line) => JSON.parse(line)))
        .toEqual([
          { command: "install", source: PI_COMPANION_PACKAGE_SOURCE },
          { command: "remove", source: PI_COMPANION_PACKAGE_SOURCE },
        ])
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })

  it("reinstalls an owned package and restores files when disconnect fails", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-pi-package-disconnect-rollback-" })
      const paths = fixturePaths(root)
      yield* writeFixtures(initialFiles(paths))
      const executable = yield* writeFakePiExecutable(paths)
      const base = makeHarnessConnectorRegistry(paths, { piCompanionSource: PI_COMPANION_PACKAGE_SOURCE })
      const ordered = base.ordered.map((connector) => connector.id === "pi"
        ? { ...connector, disconnect: () => Effect.die("fixture disconnect failure") }
        : connector)
      const registry = {
        ordered,
        get: (harness: typeof ordered[number]["id"]) => ordered.find(({ id }) => id === harness)!,
      }
      const service = yield* makeHarnessConnectionService({
        paths,
        registry,
        detect: () => Effect.succeed(Option.some({ executable })),
        resolveModels: Effect.succeed(models),
        installStartup: Effect.void,
      })
      yield* service.connect(HarnessIdSchema.make("pi"), {
        model: Option.some(model),
        installSkill: false,
      })
      const connectedSettings = yield* fs.readFileString(paths.piSettings)
      const connectedModels = yield* fs.readFileString(paths.piModels)

      const exit = yield* Effect.exit(service.disconnect(HarnessIdSchema.make("pi")))

      expect(exit._tag).toBe("Failure")
      expect(yield* fs.readFileString(paths.piSettings)).toBe(connectedSettings)
      expect(yield* fs.readFileString(paths.piModels)).toBe(connectedModels)
      expect(readJson(yield* fs.readFileString(paths.manifest))).toMatchObject({
        connections: [{ harness: "pi", companion: { ownership: "magnitude" } }],
      })
      expect((yield* fs.readFileString(`${root}/pi/package-commands.jsonl`)).trim().split("\n").map((line) => JSON.parse(line)))
        .toEqual([
          { command: "install", source: PI_COMPANION_PACKAGE_SOURCE },
          { command: "remove", source: PI_COMPANION_PACKAGE_SOURCE },
          { command: "install", source: PI_COMPANION_PACKAGE_SOURCE },
        ])
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })

  it("leaves connection state unchanged when Pi rejects package installation", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-pi-package-install-failure-" })
      const paths = fixturePaths(root)
      const initial = initialFiles(paths)
      yield* writeFixtures(initial)
      const executable = yield* writeFakePiExecutable(paths, "install")
      const service = yield* makeHarnessConnectionService({
        paths,
        registry: makeHarnessConnectorRegistry(paths, { piCompanionSource: PI_COMPANION_PACKAGE_SOURCE }),
        detect: () => Effect.succeed(Option.some({ executable })),
        resolveModels: Effect.succeed(models),
        installStartup: Effect.void,
      })

      const exit = yield* Effect.exit(service.connect(HarnessIdSchema.make("pi"), {
        model: Option.some(model),
        installSkill: true,
      }))

      expect(exit._tag).toBe("Failure")
      expect(yield* fs.readFileString(paths.piSettings)).toBe(`${initial[paths.piSettings]}\n`)
      expect(yield* fs.readFileString(paths.piModels)).toBe(`${initial[paths.piModels]}\n`)
      expect(yield* fs.exists(paths.skillInstallations["shared-agents"].skillFile)).toBe(false)
      expect(readJson(yield* fs.readFileString(paths.manifest))).toEqual({ connections: [] })
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })

  it("retains a connected package and manifest when Pi rejects package removal", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-pi-package-remove-failure-" })
      const paths = fixturePaths(root)
      yield* writeFixtures(initialFiles(paths))
      const executable = yield* writeFakePiExecutable(paths, "remove")
      const service = yield* makeHarnessConnectionService({
        paths,
        registry: makeHarnessConnectorRegistry(paths, { piCompanionSource: PI_COMPANION_PACKAGE_SOURCE }),
        detect: () => Effect.succeed(Option.some({ executable })),
        resolveModels: Effect.succeed(models),
        installStartup: Effect.void,
      })
      yield* service.connect(HarnessIdSchema.make("pi"), { model: Option.some(model) })
      const connectedSettings = yield* fs.readFileString(paths.piSettings)
      const connectedModels = yield* fs.readFileString(paths.piModels)

      const exit = yield* Effect.exit(service.disconnect(HarnessIdSchema.make("pi")))

      expect(exit._tag).toBe("Failure")
      expect(yield* fs.readFileString(paths.piSettings)).toBe(connectedSettings)
      expect(yield* fs.readFileString(paths.piModels)).toBe(connectedModels)
      expect(readJson(yield* fs.readFileString(paths.manifest))).toMatchObject({
        connections: [{ harness: "pi", companion: { ownership: "magnitude" } }],
      })
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })
})

describe("Magnitude skill installation", () => {
  it("shares one installation and replaces it on every interoperable-harness install", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-shared-skill-" })
      const paths = fixturePaths(root)
      const service = yield* installedService(paths)

      yield* service.installSkill(HarnessIdSchema.make("pi"))
      const sharedSkill = paths.skillInstallations["shared-agents"].skillFile
      const installed = yield* fs.readFileString(sharedSkill)
      expect(installed).toContain("name: magnitude")
      expect(installed).toContain("magnitude app open")
      yield* fs.writeFileString(sharedSkill, "stale contents\n")
      yield* service.installSkill(HarnessIdSchema.make("codex"))

      expect(yield* fs.readFileString(sharedSkill)).toBe(installed)
      expect(yield* fs.exists(paths.skillInstallations["hermes-user"].skillFile)).toBe(false)
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })

  it("uses specialized installations only for harnesses that require them", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-specialized-skill-" })
      const paths = fixturePaths(root)
      const service = yield* installedService(paths)

      yield* service.installSkill(HarnessIdSchema.make("hermes"))

      expect(yield* fs.readFileString(paths.skillInstallations["hermes-user"].skillFile))
        .toContain("name: magnitude")
      expect(yield* fs.exists(paths.skillInstallations["shared-agents"].skillFile)).toBe(false)
      expect(yield* fs.exists(paths.skillInstallations["claude-user"].skillFile)).toBe(false)
      expect(yield* fs.exists(paths.skillInstallations["cline-user"].skillFile)).toBe(false)
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })

})

describe("HarnessConnection model-set behavior", () => {
  it("reads fresh manifests across independent service instances", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-manifest-concurrent-" })
      const paths = fixturePaths(root)
      yield* writeFixtures(initialFiles(paths))
      const first = yield* installedService(paths)
      const second = yield* installedService(paths)
      yield* Effect.all([
        first.connect(HarnessIdSchema.make("pi"), { model: Option.none() }),
        second.connect(HarnessIdSchema.make("opencode"), { model: Option.none() }),
      ], { concurrency: "unbounded" })
      expect((yield* first.list).filter((row) => row.connected).map((row) => row.id)).toEqual(["pi", "opencode"])
      yield* second.disconnect(HarnessIdSchema.make("pi"))
      expect((yield* first.list).filter((row) => row.connected).map((row) => row.id)).toEqual(["opencode"])
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })
  it("preserves Hermes global and explicit per-model overrides", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-hermes-reasoning-" })
      const paths = fixturePaths(root)
      yield* writeFixtures({
        ...initialFiles(paths),
        [paths.hermes]: `agent:\n  reasoning_effort: medium\n  reasoning_overrides:\n    "${hermesLocalModelId(model)}": low\n`,
      })
      const service = yield* installedService(paths)
      yield* service.connect(HarnessIdSchema.make("hermes"), { model: Option.some(model) })

      expect(readYaml(yield* fs.readFileString(paths.hermes))).toMatchObject({
        agent: {
          reasoning_effort: "medium",
          reasoning_overrides: {
            [hermesLocalModelId(model)]: "low",
            [hermesLocalModelId(secondModel)]: "none",
          },
        },
      })
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })

  it("omits Hermes reasoning_overrides for reasoning models while keeping none for non-reasoning models", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-hermes-no-pin-" })
      const paths = fixturePaths(root)
      yield* writeFixtures({
        ...initialFiles(paths),
        [paths.hermes]: "agent:\n  reasoning_effort: medium\n",
      })
      const service = yield* installedService(paths)
      yield* service.connect(HarnessIdSchema.make("hermes"), { model: Option.some(model) })

      expect(hermesReasoningOverrides(models)).toEqual({
        [hermesLocalModelId(secondModel)]: "none",
      })
      expect(readYaml(yield* fs.readFileString(paths.hermes))).toEqual({
        providers: { magnitude: hermesProviderConfig(models) },
        model: { provider: "custom:magnitude", default: hermesLocalModelId(model) },
        agent: {
          reasoning_effort: "medium",
          reasoning_overrides: {
            [hermesLocalModelId(secondModel)]: "none",
          },
        },
      })
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })

  it("preserves user-authored Hermes reasoning_overrides on reasoning models across connect, sync, and disconnect", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-hermes-user-override-" })
      const paths = fixturePaths(root)
      const hermes = HarnessIdSchema.make("hermes")
      yield* writeFixtures({
        ...initialFiles(paths),
        [paths.hermes]: `agent:\n  reasoning_effort: medium\n  reasoning_overrides:\n    "${hermesLocalModelId(model)}": high\n`,
      })
      const service = yield* installedService(paths)

      yield* service.connect(hermes, { model: Option.some(model) })
      yield* service.connect(hermes, { model: Option.some(secondModel) })
      yield* service.sync(hermes)

      expect(readYaml(yield* fs.readFileString(paths.hermes))).toMatchObject({
        agent: {
          reasoning_effort: "medium",
          reasoning_overrides: {
            [hermesLocalModelId(model)]: "high",
            [hermesLocalModelId(secondModel)]: "none",
          },
        },
      })

      yield* service.disconnect(hermes)

      expect(readYaml(yield* fs.readFileString(paths.hermes))).toEqual({
        agent: {
          reasoning_effort: "medium",
          reasoning_overrides: {
            [hermesLocalModelId(model)]: "high",
          },
        },
      })
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })

  it("leaves the user's numbers in YAML configuration as written", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-yaml-numbers-" })
      const paths = fixturePaths(root)
      const initial = initialFiles(paths)
      const files = [paths.hermes, paths.ompModels, paths.ompSettings]
      const numbers = "discord:\n  free_response_channels:\n    - 1412345678901234567\n  channel_prompts:\n    1412345678901234567: Be brief\n"
        + "umask: 0027\ntimeout: 1e3\nratio: 0.10\n"
      yield* writeFixtures({ ...initial, ...Object.fromEntries(files.map((file) => [file, `${initial[file]}${numbers}`])) })
      const service = yield* installedService(paths)
      const harnesses = [HarnessIdSchema.make("hermes"), HarnessIdSchema.make("oh-my-pi")]

      for (const harness of harnesses) yield* service.connect(harness, { model: Option.some(model) })
      for (const file of files) expect(yield* fs.readFileString(file), file).toContain(numbers)
      for (const harness of harnesses) yield* service.disconnect(harness)
      for (const file of files) expect(yield* fs.readFileString(file), file).toContain(numbers)
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })

  it("registers startup only when explicitly requested", async () => {
    let startupCalls = 0
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-harness-startup-" })
      const paths = fixturePaths(root)
      const service = yield* makeHarnessConnectionService({
        paths,
        registry: makeHarnessConnectorRegistry(paths, { piCompanion: testPiCompanion }),
        detect: (connector) => Effect.succeed(Option.some({ executable: `/installed/${connector.id}` })),
        resolveModels: Effect.succeed(models),
        installStartup: Effect.sync(() => { startupCalls += 1 }),
      })

      yield* service.connect(HarnessIdSchema.make("pi"), { model: Option.some(model) })
      expect(startupCalls).toBe(0)
      yield* service.connect(HarnessIdSchema.make("claude-code"), { model: Option.some(model) })
      expect(startupCalls).toBe(0)
      yield* service.sync(HarnessIdSchema.make("claude-code"))
      expect(startupCalls).toBe(0)
      yield* service.connect(HarnessIdSchema.make("claude-code"), { model: Option.none(), launchOnStartup: true })
      expect(startupCalls).toBe(1)
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })

  it("reconciles repeated setup and selected-model changes for every harness", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-harness-idempotent-" })
      const paths = fixturePaths(root)
      const initial = initialFiles(paths)
      yield* writeFixtures(initial)
      const service = yield* installedService(paths)
      const connectors = makeHarnessConnectorRegistry(paths).ordered
      const readConfiguration = (file: string) => fs.readFileString(file).pipe(
        Effect.map(Option.some),
        Effect.catchTag("SystemError", (error) => error.reason === "NotFound"
          ? Effect.succeed(Option.none<string>())
          : Effect.fail(error)),
      )

      for (const connector of connectors) {
        yield* service.connect(connector.id, { model: Option.some(model) })
        const first = yield* Effect.forEach(connector.configurationFiles, readConfiguration)
        yield* service.connect(connector.id, { model: Option.some(model) })
        const repeated = yield* Effect.forEach(connector.configurationFiles, readConfiguration)
        expect(repeated, connector.id).toEqual(first)
        yield* service.connect(connector.id, { model: Option.some(secondModel) })
      }

      expect(readJson(yield* fs.readFileString(paths.piSettings))).toMatchObject({
        defaultProvider: "magnitude", defaultModel: secondModel,
      })
      expect(readJson(yield* fs.readFileString(paths.opencode))).toMatchObject({ model: `magnitude/${secondModel}` })
      expect(readYaml(yield* fs.readFileString(paths.hermes))).toMatchObject({
        model: { provider: "custom:magnitude", default: hermesLocalModelId(secondModel) },
      })
      expect(readYaml(yield* fs.readFileString(paths.ompSettings))).toMatchObject({
        modelRoles: { default: `magnitude/${secondModel}` },
      })

      for (const connector of connectors) {
        yield* service.disconnect(connector.id)
        yield* service.disconnect(connector.id)
      }
      expect(readJson(yield* fs.readFileString(paths.piSettings))).toEqual(readJson(initial[paths.piSettings]!))
      expect(readJson(yield* fs.readFileString(paths.opencode))).toEqual(readJson(initial[paths.opencode]!))
      expect(readYaml(yield* fs.readFileString(paths.hermes))).toEqual(readYaml(initial[paths.hermes]!))
      expect(readJson(yield* fs.readFileString(paths.openclaw))).toEqual(readJson(initial[paths.openclaw]!))
      expect(Bun.TOML.parse(yield* fs.readFileString(paths.codexUser))).toEqual(Bun.TOML.parse(initial[paths.codexUser]!))
      expect(readJson(yield* fs.readFileString(paths.claude))).toEqual(readJson(initial[paths.claude]!))
      expect(readYaml(yield* fs.readFileString(paths.ompSettings))).toEqual(readYaml(initial[paths.ompSettings]!))
      expect(readJson(yield* fs.readFileString(paths.clineProviders))).toEqual(readJson(initial[paths.clineProviders]!))
      expect((readJson(yield* fs.readFileString(paths.manifest)) as { connections: unknown[] }).connections).toEqual([])
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })

  it("replaces arbitrary pre-existing Magnitude-owned entries", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-harness-replace-owned-" })
      const paths = fixturePaths(root)
      const initial = initialFiles(paths)
      yield* writeFixtures({
        ...initial,
        [paths.piModels]: stringifyJson({ providers: { magnitude: "old" } }),
        [paths.opencode]: stringifyJson({ provider: { magnitude: "old" }, model: "user/model" }),
        [paths.hermes]: "providers:\n  magnitude: old\n",
        [paths.openclaw]: stringifyJson({
          models: { providers: { magnitude: "old" } },
          agents: { entries: { magnitude: { model: "old" } } },
        }),
        [paths.codex]: "unrecognized old contents\n",
        [paths.codexModels]: "unrecognized old contents\n",
        [paths.ompModels]: "providers:\n  magnitude: old\n",
        [paths.clineProviders]: stringifyJson({
          version: 1, modes: {}, providers: { "openai-compatible": { old: true } },
        }),
        [paths.clineModels]: stringifyJson({
          version: 1, providers: { "openai-compatible": { old: true } },
        }),
      })
      const service = yield* installedService(paths)

      for (const connector of makeHarnessConnectorRegistry(paths).ordered) {
        yield* service.connect(connector.id, { model: Option.some(model) })
      }

      expect(readJson(yield* fs.readFileString(paths.piModels))).toMatchObject({
        providers: { magnitude: piProviderConfig(models) },
      })
      expect(readJson(yield* fs.readFileString(paths.clineProviders))).toMatchObject({
        providers: { "openai-compatible": { settings: clineProviderSettings(Option.some(model)) } },
      })
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })

  it("connects every model without changing current selections when a model is absent", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-harness-all-models-" })
      const paths = fixturePaths(root)
      const initial = initialFiles(paths)
      yield* writeFixtures(initial)
      const service = yield* installedService(paths)

      for (const connector of makeHarnessConnectorRegistry(paths).ordered) {
        yield* service.connect(connector.id, { model: Option.none() })
      }

      expect(readJson(yield* fs.readFileString(paths.piModels))).toMatchObject({
        providers: { magnitude: piProviderConfig(models) },
      })
      expect(readJson(yield* fs.readFileString(paths.piSettings))).toEqual(readJson(initial[paths.piSettings]!))
      expect(readJson(yield* fs.readFileString(paths.opencode))).toMatchObject({
        model: "user/model", provider: { magnitude: openCodeProviderConfig(models) },
      })
      expect(readYaml(yield* fs.readFileString(paths.hermes))).toEqual({
        theme: "dark",
        model: { provider: "user", default: "model" },
        providers: { magnitude: hermesProviderConfig(models) },
        agent: { reasoning_overrides: hermesReasoningOverrides(models) },
      })
      expect(readJson(yield* fs.readFileString(paths.openclaw))).toMatchObject({
        models: { providers: { magnitude: openClawProviderConfig(models) } },
        agents: { defaults: { model: { primary: "user/model" } }, entries: { main: { model: "user/model", default: true } } },
      })
      const codexSpec = {
        models,
        model: Option.none<typeof model>(),
        installation: { executable: "/installed/codex" },
      }
      expect(yield* fs.exists(paths.codex)).toBe(false)
      expect(yield* fs.readFileString(paths.codexModels)).toBe(
        codexModelCatalog(codexSpec, bundledCodexCatalog),
      )
      expect(Bun.TOML.parse(yield* fs.readFileString(paths.codexUser))).toMatchObject({
        model_provider: "magnitude", model: "user/model",
        model_catalog_json: paths.codexModels,
        model_providers: {
          magnitude: {
            name: "OpenAI",
            base_url: CODEX_PROXY_BASE_URL,
            wire_api: "responses",
            requires_openai_auth: true,
            supports_websockets: true,
          },
        },
      })
      expect(readJson(yield* fs.readFileString(paths.claude))).toEqual({
        theme: "dark",
        model: "user/model",
        env: {
          USER_KEY: "preserve",
          ANTHROPIC_BASE_URL,
          ANTHROPIC_AUTH_TOKEN: CLAUDE_AUTH_TOKEN_PLACEHOLDER,
          ANTHROPIC_API_KEY: "",
          CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY: CLAUDE_GATEWAY_DISCOVERY,
          CLAUDE_CODE_MAX_CONTEXT_TOKENS: "32768",
        },
      })
      expect(readYaml(yield* fs.readFileString(paths.ompModels))).toMatchObject({
        providers: { magnitude: ohMyPiProviderConfig(models) },
      })
      expect(readYaml(yield* fs.readFileString(paths.ompSettings))).toEqual(readYaml(initial[paths.ompSettings]!))
      expect(readJson(yield* fs.readFileString(paths.clineProviders))).toMatchObject({
        lastUsedProvider: "user-provider",
        providers: { "openai-compatible": { settings: clineProviderSettings(Option.none()) } },
      })
      expect(readJson(yield* fs.readFileString(paths.clineModels))).toMatchObject({
        providers: { "openai-compatible": clineModelRegistryEntry(models) },
      })

      const manifest = readJson(yield* fs.readFileString(paths.manifest)) as {
        connections: ReadonlyArray<Record<string, unknown>>
      }
      expect(manifest.connections).toHaveLength(8)
      for (const entry of manifest.connections) {
        expect(entry.models).toEqual(models)
        if (entry.harness === "codex") expect(entry).toHaveProperty("restore")
        else expect(entry).not.toHaveProperty("restore")
      }

      for (const connector of makeHarnessConnectorRegistry(paths).ordered) {
        yield* service.disconnect(connector.id)
      }
      expect(readJson(yield* fs.readFileString(paths.piModels))).toEqual(readJson(initial[paths.piModels]!))
      expect(readJson(yield* fs.readFileString(paths.piSettings))).toEqual(readJson(initial[paths.piSettings]!))
      expect(readJson(yield* fs.readFileString(paths.opencode))).toEqual(readJson(initial[paths.opencode]!))
      expect(readYaml(yield* fs.readFileString(paths.hermes))).toEqual(readYaml(initial[paths.hermes]!))
      expect(readJson(yield* fs.readFileString(paths.openclaw))).toEqual(readJson(initial[paths.openclaw]!))
      expect(yield* fs.exists(paths.codex)).toBe(false)
      expect(yield* fs.exists(paths.codexModels)).toBe(false)
      expect(Bun.TOML.parse(yield* fs.readFileString(paths.codexUser))).toEqual(Bun.TOML.parse(initial[paths.codexUser]!))
      expect(readJson(yield* fs.readFileString(paths.claude))).toEqual(readJson(initial[paths.claude]!))
      expect(readYaml(yield* fs.readFileString(paths.ompModels))).toEqual(readYaml(initial[paths.ompModels]!))
      expect(readYaml(yield* fs.readFileString(paths.ompSettings))).toEqual(readYaml(initial[paths.ompSettings]!))
      expect(readJson(yield* fs.readFileString(paths.clineProviders))).toEqual(readJson(initial[paths.clineProviders]!))
      expect(readJson(yield* fs.readFileString(paths.clineModels))).toEqual(readJson(initial[paths.clineModels]!))
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })

  it("observes durable connection intent independently of harness installation", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-harness-observation-" })
      const paths = fixturePaths(root)
      const service = yield* installedService(paths)
      const harness = HarnessIdSchema.make("pi")

      expect((yield* service.list).find(({ id }) => id === harness)?.connected).toBe(false)
      yield* service.connect(harness, { model: Option.none() })
      expect((yield* service.list).find(({ id }) => id === harness)?.connected).toBe(true)
      yield* service.disconnect(harness)
      yield* service.disconnect(harness)
      expect((yield* service.list).find(({ id }) => id === harness)?.connected).toBe(false)
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })

  it.each([
    ["pi", "piSettings", readJson, { theme: "dark", defaultProvider: "openrouter" }, { defaultProvider: "magnitude", defaultModel: model }],
    ["hermes", "hermes", readYaml, { theme: "dark", model: { provider: "openrouter" } }, { model: { provider: "custom:magnitude", default: hermesLocalModelId(model) } }],
  ] as const)("restores the provider without a default model on %s disconnect", async (id, configPath, readConfig, original, connected) => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-provider-only-" })
      const paths = fixturePaths(root)
      const file = paths[configPath]
      yield* writeFixtures({ [file]: stringifyJson(original) })
      const service = yield* installedService(paths)
      const harness = HarnessIdSchema.make(id)

      yield* service.connect(harness, { model: Option.some(model) })
      expect(readConfig(yield* fs.readFileString(file))).toMatchObject(connected)
      yield* service.sync(harness)
      yield* service.disconnect(harness)

      expect(readConfig(yield* fs.readFileString(file))).toEqual(original)
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })

  it.each([
    ["pi", "piSettings", readJson, "magnitude", { defaultProvider: "magnitude" }],
    ["hermes", "hermes", readYaml, "custom:magnitude", { model: { provider: "custom:magnitude" } }],
  ] as const)("does not restore Magnitude's own provider on %s disconnect", async (id, configPath, readConfig, provider, original) => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-own-provider-" })
      const paths = fixturePaths(root)
      const file = paths[configPath]
      yield* writeFixtures({ [file]: stringifyJson({ theme: "dark", ...original }) })
      const service = yield* installedService(paths)
      const harness = HarnessIdSchema.make(id)

      yield* service.connect(harness, { model: Option.some(model) })
      const manifest = readJson(yield* fs.readFileString(paths.manifest)) as {
        connections: Array<{ restore: { provider?: string } }>
      }
      expect(manifest.connections[0]?.restore).toEqual({})

      // Recreate a receipt written before the guard was added.
      manifest.connections[0]!.restore = { provider }
      yield* fs.writeFileString(paths.manifest, stringifyJson(manifest))
      yield* service.disconnect(harness)

      expect(readConfig(yield* fs.readFileString(file))).toEqual({ theme: "dark" })
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })

  it("persists model selection and restores it on disconnect", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-harness-current-" })
      const paths = fixturePaths(root)
      const initial = initialFiles(paths)
      yield* writeFixtures(initial)
      const service = yield* installedService(paths)

      for (const connector of makeHarnessConnectorRegistry(paths).ordered) {
        yield* service.connect(connector.id, { model: Option.some(model) })
      }

      expect(readJson(yield* fs.readFileString(paths.piSettings))).toMatchObject({
        defaultProvider: "magnitude", defaultModel: model,
      })
      expect(readJson(yield* fs.readFileString(paths.opencode))).toMatchObject({ model: `magnitude/${model}` })
      expect(readYaml(yield* fs.readFileString(paths.hermes))).toMatchObject({
        model: { provider: "custom:magnitude", default: hermesLocalModelId(model) },
      })
      expect(readJson(yield* fs.readFileString(paths.openclaw))).toMatchObject({
        agents: { defaults: { model: { primary: `magnitude/${model}` } } },
      })
      expect(readJson(yield* fs.readFileString(paths.openclaw))).toMatchObject({
        agents: { entries: {
          main: { model: "user/model", default: true },
          magnitude: { model: `magnitude/${model}`, thinkingDefault: "high" },
        } },
      })
      expect(Bun.TOML.parse(yield* fs.readFileString(paths.codexUser))).toMatchObject({
        model_provider: "magnitude",
        model: codexLocalModelId(model),
        model_catalog_json: paths.codexModels,
        model_providers: {
          magnitude: {
            name: "OpenAI",
            base_url: CODEX_PROXY_BASE_URL,
            supports_websockets: true,
          },
        },
      })
      expect(yield* fs.exists(paths.codex)).toBe(false)
      const codexModels = readJson(yield* fs.readFileString(paths.codexModels)) as {
        future_root_field: unknown
        models: ReadonlyArray<Record<string, unknown>>
      }
      expect(codexModels.future_root_field).toEqual({ preserved: true })
      expect(codexModels.models[0]).toEqual(bundledCodexCatalog.models[0])
      expect(codexModels.models[1]).toMatchObject({
        slug: codexLocalModelId(model),
        display_name: "Local Model (Q4)",
        context_window: 50_000,
        default_reasoning_level: "high",
        supported_reasoning_levels: [{ effort: "high" }],
        service_tiers: [],
      })
      expect(readJson(yield* fs.readFileString(paths.claude))).toMatchObject({
        model: anthropicLocalModelId(model),
      })
      expect(readYaml(yield* fs.readFileString(paths.ompSettings))).toMatchObject({
        modelRoles: { default: `magnitude/${model}` },
      })
      expect(readJson(yield* fs.readFileString(paths.clineProviders))).toMatchObject({
        lastUsedProvider: "openai-compatible",
        providers: { "openai-compatible": { settings: clineProviderSettings(Option.some(model)) } },
      })

      const manifest = readJson(yield* fs.readFileString(paths.manifest)) as {
        connections: ReadonlyArray<Record<string, unknown>>
      }
      expect(manifest.connections.every((entry) => Object.hasOwn(entry, "restore"))).toBe(true)
      expect(manifest.connections.every((entry) => {
        const restore = entry.restore
        return typeof restore === "object"
          && restore !== null
          && Object.keys(restore).every((key) => key === "model")
      })).toBe(true)

      for (const connector of makeHarnessConnectorRegistry(paths).ordered) {
        yield* service.disconnect(connector.id)
      }

      expect(readJson(yield* fs.readFileString(paths.piModels))).toEqual(readJson(initial[paths.piModels]!))
      expect(readJson(yield* fs.readFileString(paths.piSettings))).toEqual(readJson(initial[paths.piSettings]!))
      expect(readJson(yield* fs.readFileString(paths.opencode))).toEqual(readJson(initial[paths.opencode]!))
      expect(readYaml(yield* fs.readFileString(paths.hermes))).toEqual(readYaml(initial[paths.hermes]!))
      expect(readJson(yield* fs.readFileString(paths.openclaw))).toEqual(readJson(initial[paths.openclaw]!))
      expect(yield* fs.exists(paths.codex)).toBe(false)
      expect(yield* fs.exists(paths.codexModels)).toBe(false)
      expect(Bun.TOML.parse(yield* fs.readFileString(paths.codexUser))).toEqual(Bun.TOML.parse(initial[paths.codexUser]!))
      expect(readJson(yield* fs.readFileString(paths.claude))).toEqual(readJson(initial[paths.claude]!))
      expect(readYaml(yield* fs.readFileString(paths.ompModels))).toEqual(readYaml(initial[paths.ompModels]!))
      expect(readYaml(yield* fs.readFileString(paths.ompSettings))).toEqual(readYaml(initial[paths.ompSettings]!))
      expect(readJson(yield* fs.readFileString(paths.clineProviders))).toEqual(readJson(initial[paths.clineProviders]!))
      expect(readJson(yield* fs.readFileString(paths.clineModels))).toEqual(readJson(initial[paths.clineModels]!))
      expect((readJson(yield* fs.readFileString(paths.manifest)) as { connections: unknown[] }).connections).toEqual([])
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })

  it.each([
    ["with a model", Option.some(model)],
    ["without a model", Option.none()],
  ])("restores a user's own Claude Code base URL after connecting %s", async (_, selected) => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-claude-base-url-" })
      const paths = fixturePaths(root)
      const settings = {
        model: "opus",
        env: { ANTHROPIC_BASE_URL: "https://gateway.example.com", ANTHROPIC_AUTH_TOKEN: "user-token" },
      }
      yield* writeFixtures({ ...initialFiles(paths), [paths.claude]: stringifyJson(settings) })
      const service = yield* installedService(paths)
      const harness = HarnessIdSchema.make("claude-code")

      yield* service.connect(harness, { model: selected })
      // A second connect must not record Magnitude's own URL as the one to restore.
      yield* service.connect(harness, { model: selected })
      yield* service.disconnect(harness)

      expect(readJson(yield* fs.readFileString(paths.claude))).toEqual(settings)
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })

  it("does not restore Magnitude's own earlier address as a Claude Code base URL", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-claude-moved-" })
      const paths = fixturePaths(root)
      yield* writeFixtures(initialFiles(paths))
      const harness = HarnessIdSchema.make("claude-code")
      const before = yield* installedService(paths, models, "http://127.0.0.1:20200")
      yield* before.connect(harness, { model: Option.none() })

      const after = yield* installedService(paths)
      yield* after.connect(harness, { model: Option.none() })
      yield* after.disconnect(harness)

      expect(readJson(yield* fs.readFileString(paths.claude)))
        .toEqual(readJson(initialFiles(paths)[paths.claude]!))
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })

  it("leaves a Claude Code base URL the user set while connected", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-claude-changed-" })
      const paths = fixturePaths(root)
      yield* writeFixtures({
        ...initialFiles(paths),
        [paths.claude]: stringifyJson({ env: { ANTHROPIC_BASE_URL: "https://old.example.com" } }),
      })
      const service = yield* installedService(paths)
      const harness = HarnessIdSchema.make("claude-code")
      yield* service.connect(harness, { model: Option.none() })
      yield* fs.writeFileString(paths.claude, stringifyJson({ env: { ANTHROPIC_BASE_URL: "https://new.example.com" } }))
      yield* service.disconnect(harness)

      expect(readJson(yield* fs.readFileString(paths.claude)))
        .toEqual({ env: { ANTHROPIC_BASE_URL: "https://new.example.com" } })
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })

  it("restores only the prior Codex model selection and clears the owned catalog", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-codex-restore-" })
      const paths = fixturePaths(root)
      const original = [
        'model_provider = "custom"',
        'model = "user/model"',
        'openai_base_url = "https://user.example/v1"',
        'model_catalog_json = "/user/catalog.json"',
        "",
      ].join("\n")
      yield* writeFixtures({ [paths.codexUser]: original })
      const service = yield* installedService(paths)

      yield* service.connect(HarnessIdSchema.make("codex"), { model: Option.some(model) })
      yield* service.disconnect(HarnessIdSchema.make("codex"))

      expect(Bun.TOML.parse(yield* fs.readFileString(paths.codexUser))).toEqual({
        model_provider: "custom",
        model: "user/model",
        openai_base_url: "https://user.example/v1",
      })
      expect(yield* fs.exists(paths.codexModels)).toBe(false)
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })

  describe.each([
    ["without choosing a model", Option.none()],
    ["with a local model", Option.some(model)],
  ] as const)("Codex connected %s", (_, selected) => {
    it.each([
      ["a custom provider and model", ['model_provider = "azure"', 'model = "gpt-5"']],
      ["a custom provider and no model", ['model_provider = "azure"']],
    ])("restores %s on disconnect", async (_, selection) => {
      await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
        const fs = yield* FileSystem.FileSystem
        const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-codex-provider-" })
        const paths = fixturePaths(root)
        const original = [
          ...selection,
          "",
          "[model_providers.azure]",
          'name = "Azure"',
          'base_url = "https://user.example/v1"',
          "",
        ].join("\n")
        yield* writeFixtures({ [paths.codexUser]: original })
        const service = yield* installedService(paths)

        yield* service.connect(HarnessIdSchema.make("codex"), { model: selected })
        yield* service.sync(HarnessIdSchema.make("codex"))
        yield* service.disconnect(HarnessIdSchema.make("codex"))

        expect(Bun.TOML.parse(yield* fs.readFileString(paths.codexUser))).toEqual(Bun.TOML.parse(original))
      }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
    })
  })

  it("keeps an OpenAI model picked in Codex while connected instead of restoring a custom provider", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-codex-picked-" })
      const paths = fixturePaths(root)
      yield* writeFixtures({ [paths.codexUser]: 'model_provider = "azure"\nmodel = "gpt-5"\n' })
      const service = yield* installedService(paths)

      yield* service.connect(HarnessIdSchema.make("codex"), { model: Option.none() })
      const connected = yield* fs.readFileString(paths.codexUser)
      yield* fs.writeFileString(paths.codexUser, connected.replace('model = "gpt-5"', 'model = "openai-fixture"'))
      yield* service.disconnect(HarnessIdSchema.make("codex"))

      expect(Bun.TOML.parse(yield* fs.readFileString(paths.codexUser))).toEqual({
        model_provider: "openai",
        model: "openai-fixture",
      })
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })

  it.each([
    ["without choosing a model", Option.none(), { model_provider: "openai", model: "gpt-5" }],
    ["with a local model", Option.some(model), {}],
  ] as const)("does not restore the Magnitude provider after Codex reconnects %s and no saved record", async (_, selected, expected) => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-codex-lost-record-" })
      const paths = fixturePaths(root)
      yield* writeFixtures({ [paths.codexUser]: 'model = "gpt-5"\n' })
      const service = yield* installedService(paths)

      yield* service.connect(HarnessIdSchema.make("codex"), { model: selected })
      yield* fs.remove(paths.manifest)
      const reopened = yield* installedService(paths)
      yield* reopened.connect(HarnessIdSchema.make("codex"), { model: selected })
      yield* reopened.disconnect(HarnessIdSchema.make("codex"))

      expect(Bun.TOML.parse(yield* fs.readFileString(paths.codexUser))).toEqual(expected)
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })

  it("treats bracketed lines inside multi-line Codex values as content, not tables", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-codex-multiline-" })
      const paths = fixturePaths(root)
      const original = [
        'developer_instructions = """',
        "Follow the team conventions:",
        "[style guide](https://example.com/style)",
        '"""',
        'model_provider = "custom"',
        'model = "user/model"',
        "",
        "[mcp_servers.docs]",
        'command = "docs-mcp"',
        "",
      ].join("\n")
      yield* writeFixtures({ [paths.codexUser]: original })
      const service = yield* installedService(paths)

      yield* service.connect(HarnessIdSchema.make("codex"), { model: Option.some(model) })
      expect(Bun.TOML.parse(yield* fs.readFileString(paths.codexUser))).toMatchObject({
        developer_instructions: (Bun.TOML.parse(original) as Record<string, unknown>).developer_instructions,
        model_provider: "magnitude",
        model: codexLocalModelId(model),
        mcp_servers: { docs: { command: "docs-mcp" } },
      })

      yield* service.disconnect(HarnessIdSchema.make("codex"))
      expect(Bun.TOML.parse(yield* fs.readFileString(paths.codexUser))).toEqual(Bun.TOML.parse(original))
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })

  it("handles Windows CRLF line endings and multi-line values when editing Codex config.toml", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-codex-crlf-" })
      const paths = fixturePaths(root)
      const original = [
        "# Codex config",
        'developer_instructions = """',
        "Follow the team conventions:",
        "[style guide](https://example.com/style)",
        '"""',
        'model_provider = "custom"',
        'model = "user/model"',
        "",
        "[mcp_servers.docs]",
        'command = "docs-mcp"',
        "",
      ].join("\r\n")
      yield* writeFixtures({ [paths.codexUser]: original })
      const service = yield* installedService(paths)

      yield* service.connect(HarnessIdSchema.make("codex"), { model: Option.some(model) })
      const updated = yield* fs.readFileString(paths.codexUser)
      const tableIndex = updated.indexOf("[mcp_servers.docs]")
      expect(tableIndex).toBeGreaterThan(-1)
      expect(updated.slice(0, tableIndex)).toContain('model_provider = "magnitude"')
      expect(updated.slice(0, tableIndex)).toContain(`model = "${codexLocalModelId(model)}"`)
      expect(Bun.TOML.parse(updated)).toMatchObject({
        developer_instructions: (Bun.TOML.parse(original) as Record<string, unknown>).developer_instructions,
        model_provider: "magnitude",
        model: codexLocalModelId(model),
        mcp_servers: { docs: { command: "docs-mcp" } },
      })

      yield* service.disconnect(HarnessIdSchema.make("codex"))
      expect(Bun.TOML.parse(yield* fs.readFileString(paths.codexUser))).toEqual(Bun.TOML.parse(original))
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })

  it("preserves user-edited Codex endpoint and catalog while still disconnecting", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-codex-diverged-" })
      const paths = fixturePaths(root)
      yield* writeFixtures({
        ...initialFiles(paths),
        [paths.codexUser]: [
          'model_provider = "openai"',
          'model = "user/model"',
          `openai_base_url = "${CODEX_PROXY_BASE_URL}"`,
          "",
        ].join("\n"),
      })
      const service = yield* installedService(paths)

      yield* service.connect(HarnessIdSchema.make("codex"), { model: Option.some(model) })
      const connected = yield* fs.readFileString(paths.codexUser)
      yield* fs.writeFileString(paths.codexUser, connected
        .replace(`openai_base_url = "${CODEX_PROXY_BASE_URL}"`, 'openai_base_url = "https://new.example/v1"')
        .replace(`model_catalog_json = "${paths.codexModels}"`, 'model_catalog_json = "/new/catalog.json"'))
      yield* service.disconnect(HarnessIdSchema.make("codex"))

      expect(Bun.TOML.parse(yield* fs.readFileString(paths.codexUser))).toMatchObject({
        model_provider: "openai",
        model: "user/model",
        openai_base_url: "https://new.example/v1",
        model_catalog_json: "/new/catalog.json",
      })
      expect(yield* fs.exists(paths.codexModels)).toBe(false)
      expect((readJson(yield* fs.readFileString(paths.manifest)) as { connections: unknown[] }).connections)
        .toEqual([])
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })

  it("refreshes the installed Codex catalog on sync without changing selection or restoration", async () => {
    let bundled: Readonly<Record<string, unknown>> & { readonly models: ReadonlyArray<unknown> } =
      bundledCodexCatalog
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-codex-sync-" })
      const paths = fixturePaths(root)
      const initial = initialFiles(paths)
      yield* writeFixtures(initial)
      const registry = makeHarnessConnectorRegistry(paths, {
        readCodexBundledCatalog: () => Effect.sync(() => bundled),
      })
      const service = yield* makeHarnessConnectionService({
        paths,
        registry,
        detect: (connector) => Effect.succeed(Option.some({ executable: `/installed/${connector.id}` })),
        resolveModels: Effect.succeed(models),
        installStartup: Effect.void,
      })

      yield* service.connect(HarnessIdSchema.make("codex"), { model: Option.some(model) })
      const restoreBefore = (readJson(yield* fs.readFileString(paths.manifest)) as {
        connections: ReadonlyArray<{ restore?: unknown }>
      }).connections[0]?.restore
      bundled = {
        future_root_field: { refreshed: true },
        models: [{ slug: "new-openai-fixture", unknown: "preserved" }],
      }
      yield* service.sync(HarnessIdSchema.make("codex"))

      const config = Bun.TOML.parse(yield* fs.readFileString(paths.codexUser)) as Record<string, unknown>
      expect(config.model).toBe(codexLocalModelId(model))
      expect(config.model_provider).toBe("magnitude")
      const catalog = readJson(yield* fs.readFileString(paths.codexModels)) as {
        future_root_field: unknown
        models: ReadonlyArray<Record<string, unknown>>
      }
      expect(catalog.future_root_field).toEqual({ refreshed: true })
      expect(catalog.models[0]).toEqual({ slug: "new-openai-fixture", unknown: "preserved" })
      const restoreAfter = (readJson(yield* fs.readFileString(paths.manifest)) as {
        connections: ReadonlyArray<{ restore?: unknown }>
      }).connections[0]?.restore
      expect(restoreAfter).toEqual(restoreBefore)

      yield* service.disconnect(HarnessIdSchema.make("codex"))
      expect(Bun.TOML.parse(yield* fs.readFileString(paths.codexUser)))
        .toEqual(Bun.TOML.parse(initial[paths.codexUser]!))
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })

  it("leaves Codex files unchanged when bundled catalog export fails", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-codex-export-failure-" })
      const paths = fixturePaths(root)
      const initial = initialFiles(paths)
      yield* writeFixtures({
        ...initial,
        [paths.codex]: "legacy config\n",
        [paths.codexModels]: "legacy catalog\n",
      })
      const registry = makeHarnessConnectorRegistry(paths, {
        readCodexBundledCatalog: () => Effect.fail("export failed"),
      })
      const service = yield* makeHarnessConnectionService({
        paths,
        registry,
        detect: (connector) => Effect.succeed(Option.some({ executable: `/installed/${connector.id}` })),
        resolveModels: Effect.succeed(models),
        installStartup: Effect.void,
      })

      const result = yield* Effect.either(
        service.connect(HarnessIdSchema.make("codex"), { model: Option.some(model) }),
      )
      expect(result._tag).toBe("Left")
      expect(yield* fs.readFileString(paths.codexUser)).toBe(initial[paths.codexUser])
      expect(yield* fs.readFileString(paths.codex)).toBe("legacy config\n")
      expect(yield* fs.readFileString(paths.codexModels)).toBe("legacy catalog\n")
      expect((readJson(yield* fs.readFileString(paths.manifest)) as { connections: unknown[] }).connections)
        .toEqual([])
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })

  it("removes Magnitude-owned entries even after they diverge", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-harness-divergent-" })
      const paths = fixturePaths(root)
      const service = yield* installedService(paths)
      yield* service.connect(HarnessIdSchema.make("pi"), { model: Option.none() })
      const connected = readJson(yield* fs.readFileString(paths.piModels)) as Record<string, unknown>
      ;(connected.providers as Record<string, unknown>).magnitude = { userEdited: true }
      yield* fs.writeFileString(paths.piModels, stringifyJson(connected))
      yield* service.disconnect(HarnessIdSchema.make("pi"))
      expect(readJson(yield* fs.readFileString(paths.piModels))).toEqual({ providers: {} })
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })

  it("skips model restoration after a user selects a non-Magnitude model and still disconnects", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-harness-user-selection-" })
      const paths = fixturePaths(root)
      yield* writeFixtures(initialFiles(paths))
      const service = yield* installedService(paths)
      const connectors = makeHarnessConnectorRegistry(paths).ordered
      for (const connector of connectors) yield* service.connect(connector.id, { model: Option.some(model) })

      const pi = yield* fs.readFileString(paths.piSettings)
      yield* fs.writeFileString(paths.piSettings, updateJsonc(pi, [
        [["defaultProvider"], "user"], [["defaultModel"], "new/model"],
      ]))
      const opencode = yield* fs.readFileString(paths.opencode)
      yield* fs.writeFileString(paths.opencode, updateJsonc(opencode, [[["model"], "user/new-model"]]))
      const hermes = yield* fs.readFileString(paths.hermes)
      yield* fs.writeFileString(paths.hermes, updateYaml(hermes, [
        [["model", "provider"], "user"], [["model", "default"], "new-model"],
      ]))
      const openclaw = yield* fs.readFileString(paths.openclaw)
      yield* fs.writeFileString(paths.openclaw, updateJsonc(openclaw, [[
        ["agents", "defaults", "model", "primary"], "user/new-model",
      ]]))
      const codex = (yield* fs.readFileString(paths.codexUser))
        .replace(`model = "${codexLocalModelId(model)}"`, 'model = "user/new-model"')
      yield* fs.writeFileString(paths.codexUser, codex)
      const claude = yield* fs.readFileString(paths.claude)
      yield* fs.writeFileString(paths.claude, updateJsonc(claude, [[["model"], "user/new-model"]]))
      const omp = yield* fs.readFileString(paths.ompSettings)
      yield* fs.writeFileString(paths.ompSettings, updateYaml(omp, [[
        ["modelRoles", "default"], "user/new-model",
      ]]))
      const cline = yield* fs.readFileString(paths.clineProviders)
      yield* fs.writeFileString(paths.clineProviders, updateJsonc(cline, [[
        ["lastUsedProvider"], "user-provider",
      ]]))

      yield* service.sync()
      for (const connector of connectors) yield* service.disconnect(connector.id)

      expect(readJson(yield* fs.readFileString(paths.piSettings))).toMatchObject({
        defaultProvider: "user", defaultModel: "new/model",
      })
      expect(readJson(yield* fs.readFileString(paths.opencode))).toMatchObject({ model: "user/new-model" })
      expect(readYaml(yield* fs.readFileString(paths.hermes))).toMatchObject({
        model: { provider: "user", default: "new-model" },
      })
      expect(readJson(yield* fs.readFileString(paths.openclaw))).toMatchObject({
        agents: { defaults: { model: { primary: "user/new-model" } } },
      })
      expect(Bun.TOML.parse(yield* fs.readFileString(paths.codexUser))).toMatchObject({
        model_provider: "openai", model: "user/new-model",
      })
      expect(readJson(yield* fs.readFileString(paths.claude))).toMatchObject({ model: "user/new-model" })
      expect(readYaml(yield* fs.readFileString(paths.ompSettings))).toMatchObject({
        modelRoles: { default: "user/new-model" },
      })
      expect(readJson(yield* fs.readFileString(paths.clineProviders))).toMatchObject({
        lastUsedProvider: "user-provider",
      })
      expect((readJson(yield* fs.readFileString(paths.manifest)) as { connections: unknown[] }).connections).toEqual([])
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })

  it("does not recover during observation; explicit connection recovers invalid entries", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-harness-recovery-" })
      const paths = fixturePaths(root)
      yield* writeFixtures({
        [paths.manifest]: stringifyJson({
          version: 2,
          connections: [
            {
              harness: "pi",
              models: [model],
              setModel: model,
              updatedAt: "2026-08-25T00:00:00.000Z",
            },
          ],
        }),
      })

      const service = yield* installedService(paths)
      const original = yield* fs.readFileString(paths.manifest)
      expect((yield* Effect.either(service.list))._tag).toBe("Left")
      expect(yield* fs.readFileString(paths.manifest)).toBe(original)

      yield* service.connect(HarnessIdSchema.make("pi"), { model: Option.some(model) })
      expect(readJson(yield* fs.readFileString(paths.manifest))).toMatchObject({
        connections: [{ harness: "pi", models, restore: { } }],
      })
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })

  it("recovers manifest roots, entries, and fields at their nearest valid boundary", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-harness-recursive-recovery-" })
      const paths = fixturePaths(root)
      yield* writeFixtures({
        [paths.manifest]: stringifyJson({
          connections: [
            {
              harness: "pi",
              models: [models[0], { ...models[1], name: 42 }],
              restore: { model: 42 },
              updatedAt: 42,
            },
            { harness: "unknown", models, updatedAt: "2026-08-25T00:00:00.000Z" },
            {
              harness: "codex",
              models,
              updatedAt: "2026-08-25T00:00:00.000Z",
            },
          ],
        }),
      })

      const service = yield* installedService(paths)
      yield* service.disconnect(HarnessIdSchema.make("cline"))

      expect(readJson(yield* fs.readFileString(paths.manifest))).toEqual({
        connections: [
          {
            harness: "pi",
            models: [models[0]],
            restore: {},
            updatedAt: "1970-01-01T00:00:00.000Z",
          },
          {
            harness: "codex",
            models,
            updatedAt: "2026-08-25T00:00:00.000Z",
          },
        ],
      })
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })

  it("preserves malformed and invalid-root manifests before installing the root default", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-harness-root-recovery-" })
      const paths = fixturePaths(root)
      yield* writeFixtures({ [paths.manifest]: "{" })

      const service = yield* installedService(paths)
      yield* service.disconnect(HarnessIdSchema.make("cline"))

      expect(readJson(yield* fs.readFileString(paths.manifest))).toEqual({ connections: [] })
      expect((yield* fs.readDirectory(paths.manifest.slice(0, paths.manifest.lastIndexOf("/"))))
        .filter((name) => name.startsWith("harness-connections.json.corrupt-"))).toHaveLength(1)
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))

    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-harness-invalid-root-" })
      const paths = fixturePaths(root)
      yield* writeFixtures({
        [paths.manifest]: stringifyJson({ connections: "wrong", unrelated: true }),
      })

      const service = yield* installedService(paths)
      yield* service.disconnect(HarnessIdSchema.make("cline"))

      expect(readJson(yield* fs.readFileString(paths.manifest))).toEqual({ connections: [] })
      expect((yield* fs.readDirectory(paths.manifest.slice(0, paths.manifest.lastIndexOf("/"))))
        .filter((name) => name.startsWith("harness-connections.json.corrupt-"))).toHaveLength(1)
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })

  it.each([
    ["with a model", Option.some(model), "openai-compatible"],
    ["without a model", Option.none(), "openai-compatible"],
    ["with a model while another provider is in use", Option.some(model), "user-provider"],
  ])("restores a user's own Cline OpenAI-compatible provider after connecting %s", async (_, selected, lastUsedProvider) => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-harness-cline-own-provider-" })
      const paths = fixturePaths(root)
      const providers = {
        version: 1,
        modes: {},
        providers: {
          "user-provider": { settings: { provider: "user-provider" } },
          "openai-compatible": {
            settings: {
              provider: "openai-compatible",
              apiKey: "user-key",
              // Ends like Magnitude's own address, as some hosted services do.
              baseUrl: "https://llm.example.com/inference/v1",
              model: "user/model",
            },
            tokenSource: "manual",
          },
        },
        lastUsedProvider,
      }
      const catalog = { version: 1, providers: { "openai-compatible": { models: { "user/model": { id: "user/model" } } } } }
      yield* writeFixtures({
        [paths.clineProviders]: stringifyJson(providers),
        [paths.clineModels]: stringifyJson(catalog),
      })
      const service = yield* installedService(paths)
      const harness = HarnessIdSchema.make("cline")

      yield* service.connect(harness, { model: selected })
      // A second connect must not record Magnitude's own entry as the one to restore.
      yield* service.connect(harness, { model: selected })
      yield* service.disconnect(harness)

      expect(readJson(yield* fs.readFileString(paths.clineProviders))).toEqual(providers)
      expect(readJson(yield* fs.readFileString(paths.clineModels))).toEqual(catalog)
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })

  describe.each([
    ["cline", "with a model", Option.some(model)],
    ["cline", "without a model", Option.none()],
    ["claude-code", "with a model", Option.some(model)],
    ["claude-code", "without a model", Option.none()],
  ] as const)("a user's own endpoint set in %s after connecting %s", (id, _, selected) => {
    const harness = HarnessIdSchema.make(id)
    const endpoint = "https://llm.example.com/v1"
    const provider = { settings: { provider: "openai-compatible", apiKey: "user-key", baseUrl: endpoint }, tokenSource: "manual" }
    const file = (paths: HarnessConnectionPaths) => id === "cline" ? paths.clineProviders : paths.claude
    const field = id === "cline" ? ["providers", "openai-compatible"] : ["env", "ANTHROPIC_BASE_URL"]
    const value = id === "cline" ? provider : endpoint

    const connectThenEdit = Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const paths = fixturePaths(yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-harness-taken-over-" }))
      yield* (yield* installedService(paths, [models[0]])).connect(harness, { model: selected })
      const edited = updateJsonc(yield* fs.readFileString(file(paths)), [[field, value]])
      yield* fs.writeFileString(file(paths), edited)
      // Another model is installed, so the connection is stale.
      return { paths, edited, service: yield* installedService(paths, models) }
    })

    it("is left alone when the model list changes", async () => {
      await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
        const fs = yield* FileSystem.FileSystem
        const { paths, edited, service } = yield* connectThenEdit
        expect(yield* service.syncStaleConnections).toEqual([])
        expect(yield* fs.readFileString(file(paths))).toBe(edited)
      }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
    })

    it.each(["connect", "sync"] as const)("comes back on disconnect after another %s", async (operation) => {
      await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
        const fs = yield* FileSystem.FileSystem
        const { paths, service } = yield* connectThenEdit
        if (operation === "connect") yield* service.connect(harness, { model: selected })
        else yield* service.sync(harness)
        expect(jsonObject(yield* fs.readFileString(file(paths)))).not.toMatchObject({ [field[0]!]: { [field[1]!]: value } })
        yield* service.disconnect(harness)
        expect(jsonObject(yield* fs.readFileString(file(paths)))).toMatchObject({ [field[0]!]: { [field[1]!]: value } })
        if (id === "cline") {
          expect(readJson(yield* fs.readFileString(paths.clineModels))).toEqual({ version: 1, providers: {} })
        }
      }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
    })
  })

  it("preserves an original user Cline model catalog when only the provider is edited later", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const paths = fixturePaths(yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-cline-preserve-models-" }))
      const harness = HarnessIdSchema.make("cline")
      const originalProvider = {
        settings: { provider: "openai-compatible", apiKey: "user-key-1", baseUrl: "https://first.example.com/v1" },
        tokenSource: "manual",
      }
      const originalCatalog = { models: { "user/model": { id: "user/model", name: "User Model" } } }
      yield* writeFixtures({
        [paths.clineProviders]: stringifyJson({
          version: 1,
          modes: {},
          providers: { "openai-compatible": originalProvider },
        }),
        [paths.clineModels]: stringifyJson({
          version: 1,
          providers: { "openai-compatible": originalCatalog },
        }),
      })
      yield* (yield* installedService(paths, [models[0]])).connect(harness, { model: Option.some(model) })
      const updatedProvider = {
        settings: { provider: "openai-compatible", apiKey: "user-key-2", baseUrl: "https://second.example.com/v1" },
        tokenSource: "manual",
      }
      const edited = updateJsonc(yield* fs.readFileString(paths.clineProviders), [
        [["providers", "openai-compatible"], updatedProvider],
      ])
      yield* fs.writeFileString(paths.clineProviders, edited)
      const service = yield* installedService(paths, models)
      yield* service.sync(harness)
      yield* service.disconnect(harness)
      expect(jsonObject(yield* fs.readFileString(paths.clineProviders))).toMatchObject({
        providers: { "openai-compatible": updatedProvider },
      })
      expect(readJson(yield* fs.readFileString(paths.clineModels))).toEqual({
        version: 1,
        providers: { "openai-compatible": originalCatalog },
      })
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })

  it("leaves Cline alone when the user changes only baseUrl while keeping the placeholder apiKey", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const paths = fixturePaths(yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-cline-baseurl-only-" }))
      const harness = HarnessIdSchema.make("cline")
      yield* (yield* installedService(paths, [models[0]])).connect(harness, { model: Option.some(model) })
      const edited = updateJsonc(yield* fs.readFileString(paths.clineProviders), [
        [["providers", "openai-compatible", "settings", "baseUrl"], "http://localhost:11434/v1"],
      ])
      yield* fs.writeFileString(paths.clineProviders, edited)
      const service = yield* installedService(paths, models)
      expect(yield* service.syncStaleConnections).toEqual([])
      expect(yield* fs.readFileString(paths.clineProviders)).toBe(edited)
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })

  it.each([
    ["claude-code", ""],
    ["claude-code", "{not valid json"],
    ["cline", ""],
    ["cline", "{not valid json"],
  ] as const)("syncs healthy harnesses when %s has corrupt or empty JSON (%j)", async (brokenId, brokenContents) => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const paths = fixturePaths(yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-corrupt-taken-over-" }))
      yield* writeFixtures(initialFiles(paths))
      const broken = HarnessIdSchema.make(brokenId)
      const opencode = HarnessIdSchema.make("opencode")
      const before = yield* installedService(paths, [models[0]])
      yield* before.connect(broken, { model: Option.some(model) })
      yield* before.connect(opencode, { model: Option.some(model) })
      const brokenPath = brokenId === "cline" ? paths.clineProviders : paths.claude
      yield* fs.writeFileString(brokenPath, brokenContents)
      const after = yield* installedService(paths, models)
      expect(yield* after.syncStaleConnections).toEqual([opencode])
      expect(valueAt(jsonObject(yield* fs.readFileString(paths.opencode)), ["provider", "magnitude", "models", secondModel]))
        .toBeDefined()
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })

  it("still updates Claude Code and Cline on syncStaleConnections after a Magnitude port change", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const paths = fixturePaths(yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-port-change-sync-" }))
      yield* writeFixtures(initialFiles(paths))
      const claude = HarnessIdSchema.make("claude-code")
      const cline = HarnessIdSchema.make("cline")
      const before = yield* installedService(paths, [models[0]], "http://127.0.0.1:20200")
      yield* before.connect(claude, { model: Option.some(model) })
      yield* before.connect(cline, { model: Option.some(model) })

      const after = yield* installedService(paths, models)
      expect(yield* after.syncStaleConnections).toEqual([claude, cline])
      expect(valueAt(jsonObject(yield* fs.readFileString(paths.claude)), ["env", "ANTHROPIC_BASE_URL"]))
        .toBe(ANTHROPIC_BASE_URL)
      expect(valueAt(jsonObject(yield* fs.readFileString(paths.clineProviders)), ["providers", "openai-compatible", "settings", "baseUrl"]))
        .toBe(OPENAI_BASE_URL)
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })

  it("does not restore Magnitude's own earlier Cline provider", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-harness-cline-moved-" })
      const paths = fixturePaths(root)
      const harness = HarnessIdSchema.make("cline")
      const before = yield* installedService(paths, models, "http://127.0.0.1:20200")
      yield* before.connect(harness, { model: Option.none() })

      const after = yield* installedService(paths)
      yield* after.connect(harness, { model: Option.none() })
      yield* after.disconnect(harness)

      expect(readJson(yield* fs.readFileString(paths.clineProviders))).toEqual({ version: 1, modes: {}, providers: {} })
      expect(readJson(yield* fs.readFileString(paths.clineModels))).toEqual({ version: 1, providers: {} })
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })

  it("removes Cline's isolated provider and model catalog even after edits", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-harness-cline-divergent-" })
      const paths = fixturePaths(root)
      const service = yield* installedService(paths)
      yield* service.connect(HarnessIdSchema.make("cline"), { model: Option.none() })

      const providers = readJson(yield* fs.readFileString(paths.clineProviders)) as {
        providers: Record<string, unknown>
      }
      providers.providers["openai-compatible"] = { userEdited: true }
      yield* fs.writeFileString(paths.clineProviders, stringifyJson(providers))

      yield* service.disconnect(HarnessIdSchema.make("cline"))

      expect(readJson(yield* fs.readFileString(paths.clineProviders))).toEqual({
        version: 1, modes: {}, providers: {},
      })
      expect(readJson(yield* fs.readFileString(paths.clineModels))).toEqual({ version: 1, providers: {} })
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })

  it("preserves later Claude gateway edits during disconnect", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-harness-claude-edit-" })
      const paths = fixturePaths(root)
      yield* writeFixtures(initialFiles(paths))
      const service = yield* installedService(paths)
      yield* service.connect(HarnessIdSchema.make("claude-code"), { model: Option.some(model) })
      const settings = readJson(yield* fs.readFileString(paths.claude)) as { env: Record<string, string> }
      settings.env.ANTHROPIC_BASE_URL = "https://user-gateway.example"
      yield* fs.writeFileString(paths.claude, stringifyJson(settings))

      yield* service.disconnect(HarnessIdSchema.make("claude-code"))

      expect(readJson(yield* fs.readFileString(paths.claude))).toEqual({
        theme: "dark",
        model: anthropicLocalModelId(model),
        env: { USER_KEY: "preserve", ANTHROPIC_BASE_URL: "https://user-gateway.example" },
      })
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })

  const claudeInspection = (service: { readonly inspect: Effect.Effect<ReadonlyArray<{ readonly id: string; readonly inspection: { readonly _tag: string } }>, unknown> }) =>
    service.inspect.pipe(Effect.map((rows) => rows.find((row) => row.id === "claude-code")?.inspection._tag))

  it("connects Claude Code without an Anthropic login and disconnects to exactly the prior settings", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-harness-claude-login-" })
      const paths = fixturePaths(root)
      const prior = { theme: "dark", model: "user/model" }
      yield* writeFixtures({ ...initialFiles(paths), [paths.claude]: stringifyJson(prior) })
      const service = yield* installedService(paths)
      const id = HarnessIdSchema.make("claude-code")

      yield* service.connect(id, { model: Option.some(model) })
      expect(readJson(yield* fs.readFileString(paths.claude))).toEqual({
        theme: "dark",
        model: anthropicLocalModelId(model),
        env: {
          ANTHROPIC_BASE_URL,
          ANTHROPIC_AUTH_TOKEN: CLAUDE_AUTH_TOKEN_PLACEHOLDER,
          ANTHROPIC_API_KEY: "",
          CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY: CLAUDE_GATEWAY_DISCOVERY,
          CLAUDE_CODE_MAX_CONTEXT_TOKENS: "50000",
        },
      })
      expect(yield* claudeInspection(service)).toBe("Connected")

      const settings = readJson(yield* fs.readFileString(paths.claude)) as { env: Record<string, string> }
      delete settings.env.ANTHROPIC_AUTH_TOKEN
      yield* fs.writeFileString(paths.claude, stringifyJson(settings))
      expect(yield* claudeInspection(service)).toBe("Disconnected")

      yield* service.connect(id, { model: Option.none() })
      yield* service.disconnect(id)
      expect(readJson(yield* fs.readFileString(paths.claude))).toEqual(prior)
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })

  for (const [name, login] of [
    ["an OAuth login", (paths: HarnessConnectionPaths) => ({ [paths.claudeLogin.credentialFiles[0]!]: stringifyJson({ claudeAiOauth: { accessToken: "test-only" } }) })],
    ["a Console API key", (paths: HarnessConnectionPaths) => ({ [paths.claudeLogin.globalConfigFiles[0]!]: stringifyJson({ primaryApiKey: "test-only" }) })],
  ] as const) {
    it(`connects Claude Code with ${name} without a placeholder credential`, async () => {
      await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
        const fs = yield* FileSystem.FileSystem
        const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-harness-claude-signed-in-" })
        const paths = fixturePaths(root)
        const prior = { theme: "dark", model: "user/model" }
        yield* writeFixtures({ ...initialFiles(paths), [paths.claude]: stringifyJson(prior), ...login(paths) })
        const service = yield* installedService(paths)
        const id = HarnessIdSchema.make("claude-code")

        yield* service.connect(id, { model: Option.some(model) })
        expect(readJson(yield* fs.readFileString(paths.claude))).toEqual({
          theme: "dark",
          model: anthropicLocalModelId(model),
          env: { ANTHROPIC_BASE_URL, CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY: CLAUDE_GATEWAY_DISCOVERY, CLAUDE_CODE_MAX_CONTEXT_TOKENS: "50000" },
        })
        expect(yield* claudeInspection(service)).toBe("Connected")

        yield* service.disconnect(id)
        expect(readJson(yield* fs.readFileString(paths.claude))).toEqual(prior)
      }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
    })
  }

  it("treats a credential in Claude settings as a login", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-harness-claude-settings-login-" })
      const paths = fixturePaths(root)
      for (const prior of [{ apiKeyHelper: "/bin/echo" }, { env: { ANTHROPIC_API_KEY: "test-only" } }]) {
        yield* writeFixtures({ ...initialFiles(paths), [paths.claude]: stringifyJson(prior) })
        const service = yield* installedService(paths)
        yield* service.connect(HarnessIdSchema.make("claude-code"), { model: Option.some(model) })
        const { env } = readJson(yield* fs.readFileString(paths.claude)) as { env: Record<string, string> }
        expect(env.ANTHROPIC_AUTH_TOKEN).toBeUndefined()
        expect(yield* claudeInspection(service)).toBe("Connected")
        yield* service.disconnect(HarnessIdSchema.make("claude-code"))
        expect(readJson(yield* fs.readFileString(paths.claude))).toEqual(prior)
      }
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })

  it("drops the Claude placeholder credentials on sync once a login appears", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-harness-claude-later-login-" })
      const paths = fixturePaths(root)
      const prior = { theme: "dark", model: "user/model" }
      yield* writeFixtures({ ...initialFiles(paths), [paths.claude]: stringifyJson(prior) })
      const service = yield* installedService(paths)
      const id = HarnessIdSchema.make("claude-code")
      yield* service.connect(id, { model: Option.some(model) })

      yield* fs.writeFileString(paths.claudeLogin.credentialFiles[0]!, stringifyJson({ claudeAiOauth: { accessToken: "test-only" } }))
      expect(yield* claudeInspection(service)).toBe("Connected")
      yield* service.sync(id)
      expect(readJson(yield* fs.readFileString(paths.claude))).toEqual({
        theme: "dark",
        model: anthropicLocalModelId(model),
        env: { ANTHROPIC_BASE_URL, CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY: CLAUDE_GATEWAY_DISCOVERY, CLAUDE_CODE_MAX_CONTEXT_TOKENS: "50000" },
      })
      expect(yield* claudeInspection(service)).toBe("Connected")

      yield* service.disconnect(id)
      expect(readJson(yield* fs.readFileString(paths.claude))).toEqual(prior)
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })

  it("keeps a user's own Claude auth token on disconnect", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-harness-claude-token-" })
      const paths = fixturePaths(root)
      yield* writeFixtures(initialFiles(paths))
      const service = yield* installedService(paths)
      const id = HarnessIdSchema.make("claude-code")
      yield* service.connect(id, { model: Option.none() })
      const settings = readJson(yield* fs.readFileString(paths.claude)) as { env: Record<string, string> }
      settings.env.ANTHROPIC_AUTH_TOKEN = "user-token"
      yield* fs.writeFileString(paths.claude, stringifyJson(settings))

      yield* service.disconnect(id)

      expect(readJson(yield* fs.readFileString(paths.claude))).toEqual({
        theme: "dark",
        model: "user/model",
        env: { USER_KEY: "preserve", ANTHROPIC_AUTH_TOKEN: "user-token" },
      })
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })

  it("writes through a symlinked configuration file instead of replacing the link", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-harness-symlink-" })
      const paths = fixturePaths(root)
      const dotfile = resolve(root, "dotfiles", "opencode.json")
      yield* writeFixtures({ [dotfile]: initialFiles(paths)[paths.opencode]! })
      yield* fs.makeDirectory(dirname(paths.opencode), { recursive: true })
      yield* fs.symlink(dotfile, paths.opencode)
      const service = yield* installedService(paths)

      yield* service.connect(HarnessIdSchema.make("opencode"), { model: Option.some(model) })
      expect(yield* fs.readLink(paths.opencode)).toBe(dotfile)
      expect(readJson(yield* fs.readFileString(dotfile))).toMatchObject({ model: `magnitude/${model}` })

      yield* service.disconnect(HarnessIdSchema.make("opencode"))
      expect(yield* fs.readLink(paths.opencode)).toBe(dotfile)
      expect(readJson(yield* fs.readFileString(dotfile))).toEqual({ theme: "dark", provider: {}, model: "user/model" })
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })

  it("sync refreshes Cline's custom Magnitude catalog", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-harness-cline-sync-" })
      const paths = fixturePaths(root)
      const first = yield* installedService(paths, [models[0]])
      yield* first.connect(HarnessIdSchema.make("cline"), { model: Option.some(model) })
      const second = yield* installedService(paths, models)
      yield* second.sync(HarnessIdSchema.make("cline"))

      expect(readJson(yield* fs.readFileString(paths.clineModels))).toMatchObject({
        providers: { "openai-compatible": clineModelRegistryEntry(models) },
      })
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })

  it("sync refreshes the complete model set without changing model selection", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-harness-sync-" })
      const paths = fixturePaths(root)
      const first = yield* installedService(paths, [models[0]])
      yield* first.connect(HarnessIdSchema.make("pi"), { model: Option.some(model) })
      const second = yield* installedService(paths, models)
      yield* second.sync(HarnessIdSchema.make("pi"))
      expect(readJson(yield* fs.readFileString(paths.piModels))).toMatchObject({
        providers: { magnitude: piProviderConfig(models) },
      })
      expect(readJson(yield* fs.readFileString(paths.piSettings))).toMatchObject({
        defaultProvider: "magnitude", defaultModel: model,
      })
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })

  it("rejects a model when it is not in the installed Magnitude model set", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-harness-invalid-current-" })
      const paths = fixturePaths(root)
      const service = yield* installedService(paths, [models[1]])
      const exit = yield* Effect.exit(service.connect(
        HarnessIdSchema.make("pi"),
        { model: Option.some(model) },
      ))
      expect(exit._tag).toBe("Failure")
      expect(yield* fs.exists(paths.manifest)).toBe(false)
      expect(yield* fs.exists(paths.piModels)).toBe(false)
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })


})

describe("configuration observation", () => {
  for (const id of ["pi", "opencode", "hermes", "openclaw", "codex", "claude-code", "oh-my-pi", "cline"] as const) {
    it.each([undefined, "http://127.0.0.1:11101"])(`${id}: observes configuration at %s without repairing it`, async (serviceEndpoint) => {
      await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
        const fs = yield* FileSystem.FileSystem
        const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-connection-integrity-" })
        const paths = fixturePaths(root)
        const service = yield* installedService(paths, models, serviceEndpoint)
        const harness = HarnessIdSchema.make(id)
        yield* service.connect(harness, { model: Option.none() })
        expect((yield* service.list).find((row) => row.id === id)?.connected).toBe(true)
        const file = ({ pi: paths.piModels, opencode: paths.opencode, hermes: paths.hermes,
          openclaw: paths.openclaw, codex: paths.codexUser, "claude-code": paths.claude,
          "oh-my-pi": paths.ompModels, cline: paths.clineProviders })[id]
        const original = yield* fs.readFileString(file)
        expect(original).toContain(serviceEndpoint ?? "http://127.0.0.1:10100")
        yield* fs.writeFileString(file, id === "codex" ? 'theme = "light"\n' : '{}\n')
        expect((yield* service.list).find((row) => row.id === id)?.connected).toBe(false)
        expect(yield* fs.readFileString(file)).toBe(id === "codex" ? 'theme = "light"\n' : '{}\n')
        yield* fs.writeFileString(file, original)
        expect((yield* service.list).find((row) => row.id === id)?.connected).toBe(true)
      }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
    })
  }
  it("ignores unrelated edits but detects a missing required skill", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-connection-skill-" })
      const paths = fixturePaths(root)
      const service = yield* installedService(paths)
      yield* service.connect(HarnessIdSchema.make("pi"), { model: Option.none() })
      const source = yield* fs.readFileString(paths.piModels)
      yield* fs.writeFileString(paths.piModels, updateJsonc(source, [[["theme"], "light"]]))
      expect((yield* service.list).find((row) => row.id === "pi")?.connected).toBe(true)
      yield* fs.remove(paths.skillInstallations["shared-agents"].skillFile)
      expect((yield* service.list).find((row) => row.id === "pi")?.connected).toBe(false)
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })
})

describe("read-only connection inspection", () => {
  it("preserves an expected connection failure without embedding its stack in the message", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-connection-no-models-" })
      const service = yield* installedService(fixturePaths(root), [])
      const result = yield* service.connect(HarnessIdSchema.make("claude-code"), { model: Option.none() }).pipe(Effect.either)
      expect(result._tag).toBe("Left")
      if (result._tag === "Left") {
        expect(result.left.message).toBe("No installed Magnitude models are available")
        expect(result.left.operation).toBe("connect")
        expect(result.left.harness).toBe("claude-code")
      }
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })

  it("does not create configuration, receipts, or lock files when inspecting a fresh profile", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-inspection-readonly-" })
      const service = yield* installedService(fixturePaths(root))
      expect((yield* service.inspect).every((row) => row.inspection._tag === "Disconnected")).toBe(true)
      expect((yield* service.inspect).every((row) => !row.managed)).toBe(true)
      expect(yield* fs.readDirectory(root)).toEqual([])
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })
  it("lists only the configuration files a harness actually has, not every one it could write", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-inspection-files-" })
      const paths = fixturePaths(root)
      const service = yield* installedService(paths)
      const pi = () => service.inspect.pipe(Effect.map((rows) => rows.find((row) => row.id === "pi")!.configurationFiles))
      expect(yield* pi()).toEqual([])
      yield* writeFixtures({ [paths.piModels]: "{}\n" })
      expect(yield* pi()).toEqual([paths.piModels])
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })
  it("preserves an invalid receipt and recovers when the file is repaired", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-inspection-corrupt-" })
      const paths = fixturePaths(root)
      yield* writeFixtures({ [paths.manifest]: "{invalid" })
      const original = yield* fs.readFileString(paths.manifest)
      const service = yield* installedService(paths)
      const result = yield* service.inspect.pipe(Effect.either)
      expect(result._tag).toBe("Left")
      if (result._tag === "Left") expect(result.left.message).toBe(`The saved connection record is invalid. Check or restore ${paths.manifest}.`)
      expect(yield* fs.readFileString(paths.manifest)).toBe(original)
      yield* fs.writeFileString(paths.manifest, '{"connections":[]}')
      expect((yield* service.inspect).length).toBe(8)
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })
  it("observes intact external configuration without a Magnitude receipt", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-inspection-external-" })
      const paths = fixturePaths(root)
      yield* writeFixtures({ [paths.opencode]: stringifyJson({ provider: { magnitude: openCodeProviderConfig(models) } }) })
      const service = yield* installedService(paths)
      expect((yield* service.inspect).find((row) => row.id === "opencode")?.inspection._tag).toBe("Connected")
      expect(yield* fs.exists(paths.manifest)).toBe(false)
      expect((yield* service.inspect).find((row) => row.id === "opencode")?.managed).toBe(false)
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })
  it.each(HARNESS_PRIORITY)("disconnects verified %s configuration after its receipt is lost", async (id) => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-external-disconnect-" })
      const paths = fixturePaths(root)
      yield* writeFixtures(initialFiles(paths))
      const service = yield* installedService(paths)
      yield* service.connect(id, { model: Option.some(model) })
      yield* fs.remove(paths.manifest)
      const before = (yield* service.inspect).find(row => row.id === id)!
      expect(before.inspection._tag).toBe("Connected")
      expect(before.managed).toBe(false)
      yield* service.disconnect(id)
      expect((yield* service.inspect).find(row => row.id === id)?.inspection._tag).toBe("Disconnected")
      yield* service.disconnect(id)
      const settings = ({ pi: paths.piSettings, opencode: paths.opencode, hermes: paths.hermes,
        openclaw: paths.openclaw, codex: paths.codexUser, "claude-code": paths.claude,
        "oh-my-pi": paths.ompSettings, cline: paths.clineProviders })[Brand.unbranded(id)]
      const content = yield* fs.readFileString(settings)
      expect(content).not.toContain("magnitude/local/model")
      expect(content).not.toContain("magnitude-local/local/model")
      expect(content).not.toContain("custom:magnitude")
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })
  it.each(HARNESS_PRIORITY)("reports unreadable %s configuration without claiming disconnection or changing it", async id => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-unreadable-connection-" })
      const paths = fixturePaths(root)
      const registry = makeHarnessConnectorRegistry(paths)
      const primary = id === "codex" ? paths.codexUser : registry.get(id).configurationFiles[0]!
      yield* fs.makeDirectory(primary, { recursive: true })
      const service = yield* installedService(paths)
      expect((yield* service.inspect).find(row => row.id === id)?.inspection._tag).toBe("Unavailable")
      expect((yield* Effect.either(service.disconnect(id)))._tag).toBe("Left")
      expect((yield* fs.stat(primary)).type).toBe("Directory")
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })
  it("keeps a connection whose skill an earlier build wrote with CRLF line endings, and writes LF", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-inspection-crlf-skill-" })
      const paths = fixturePaths(root)
      const service = yield* installedService(paths)
      yield* service.connect(HarnessIdSchema.make("opencode"), { model: Option.none(), installSkill: true })
      const skillFile = paths.skillInstallations["shared-agents"].skillFile
      const written = yield* fs.readFileString(skillFile)
      expect(written).not.toContain("\r\n")
      yield* fs.writeFileString(skillFile, written.replace(/\n/g, "\r\n"))
      const reopened = yield* installedService(paths)
      expect((yield* reopened.inspect).find((row) => row.id === "opencode")?.inspection._tag).toBe("Connected")
      yield* fs.writeFileString(skillFile, `${written}\nchanged\n`)
      expect((yield* reopened.inspect).find((row) => row.id === "opencode")?.inspection).toEqual({ _tag: "Disconnected", reason: "Magnitude skill is missing or has changed" })
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })
  it("compares skill files by text, not line endings", () => {
    expect(skillText("---\r\nname: magnitude\r\n---\r\n")).toBe("---\nname: magnitude\n---\n")
    expect(skillText("a\nb\n")).toBe("a\nb\n")
  })
  it("remembers a chosen optional skill and detects its later removal", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-inspection-optional-skill-" })
      const paths = fixturePaths(root)
      const service = yield* installedService(paths)
      expect((yield* service.inspect).find((row) => row.id === "opencode")?.inspection).toEqual({ _tag: "Disconnected", reason: "Not connected" })
      yield* service.connect(HarnessIdSchema.make("opencode"), { model: Option.none(), installSkill: true })
      expect((yield* service.inspect).find((row) => row.id === "opencode")?.inspection._tag).toBe("Connected")
      yield* fs.remove(paths.skillInstallations["shared-agents"].skillFile)
      const reopened = yield* installedService(paths)
      expect((yield* reopened.inspect).find((row) => row.id === "opencode")?.inspection).toEqual({ _tag: "Disconnected", reason: "Magnitude skill is missing or has changed" })
      expect((yield* reopened.inspect).find((row) => row.id === "opencode")?.managed).toBe(true)
      yield* reopened.sync(HarnessIdSchema.make("opencode"))
      expect((yield* reopened.inspect).find((row) => row.id === "opencode")?.inspection._tag).toBe("Connected")
      yield* fs.remove(paths.skillInstallations["shared-agents"].skillFile)
      yield* reopened.disconnect(HarnessIdSchema.make("opencode"))
      expect((yield* reopened.inspect).find((row) => row.id === "opencode")?.managed).toBe(false)
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })
})

it("merges OpenCode files and removes lower-priority providers without changing unrelated settings", async () => {
  await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
    const fs = yield* FileSystem.FileSystem
    const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-opencode-merge-" })
    const base = fixturePaths(root)
    const paths = { ...base, opencode: `${base.opencode}c`, opencodeFiles: [base.opencode, `${base.opencode}c`] }
    yield* writeFixtures({
      [base.opencode]: stringifyJson({ provider: { magnitude: openCodeProviderConfig(models), other: { name: "Keep" } }, model: "magnitude/local/model" }),
      [paths.opencode]: '// keep this comment\n{"theme":"dark"}',
    })
    const service = yield* installedService(paths)
    const inspect = service.inspect.pipe(Effect.map(rows => rows.find(row => row.id === "opencode")!))
    expect((yield* inspect).inspection._tag).toBe("Connected")
    yield* service.disconnect(HarnessIdSchema.make("opencode"))
    expect((yield* inspect).inspection._tag).toBe("Disconnected")
    expect(readJson(yield* fs.readFileString(base.opencode))).toEqual({ provider: { other: { name: "Keep" } } })
    expect((yield* fs.readFileString(paths.opencode)).trim()).toBe('// keep this comment\n{"theme":"dark"}')
    yield* fs.writeFileString(base.opencode, stringifyJson({ model: "other/model" }))
    yield* service.connect(HarnessIdSchema.make("opencode"), { model: Option.some(model) })
    expect((yield* inspect).inspection._tag).toBe("Connected")
    yield* service.disconnect(HarnessIdSchema.make("opencode"))
    expect(readJson(yield* fs.readFileString(paths.opencode))).toEqual({ theme: "dark", provider: {}, model: "other/model" })
    expect(yield* fs.readFileString(paths.opencode)).toContain("// keep this comment")
  }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
})

it.each(HARNESS_PRIORITY)("preserves malformed %s configuration and explains why it cannot be verified", async id => {
  await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
    const fs = yield* FileSystem.FileSystem
    const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-malformed-connection-" })
    const paths = fixturePaths(root)
    const service = yield* installedService(paths)
    yield* service.connect(id, { model: Option.some(model) })
    const file = ({ pi: paths.piModels, opencode: paths.opencode, hermes: paths.hermes,
      openclaw: paths.openclaw, codex: paths.codexUser, "claude-code": paths.claude,
      "oh-my-pi": paths.ompModels, cline: paths.clineProviders })[Brand.unbranded(id)]
    const original = yield* fs.readFileString(file)
    const malformed = id === "codex" ? 'model = "unterminated' : '{ broken:'
    yield* fs.writeFileString(file, malformed)
    const row = (yield* service.inspect).find(row => row.id === id)!
    expect(row.inspection._tag).toBe("Unavailable")
    if (row.inspection._tag === "Unavailable") expect(row.inspection.reason).toContain("Fix invalid")
    expect((yield* Effect.either(service.connect(id, { model: Option.none() })))._tag).toBe("Left")
    expect((yield* Effect.either(service.disconnect(id)))._tag).toBe("Left")
    expect(yield* fs.readFileString(file)).toBe(malformed)
    yield* fs.writeFileString(file, original)
    expect((yield* service.inspect).find(row => row.id === id)?.inspection._tag).toBe("Connected")
  }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
})

it.each([
  { entries: { main: { model: "user/model" } } },
  { entries: { main: { default: true, model: "user/model" } } },
  { ownership: "explicit", entries: { first: {}, second: {} } },
])("preserves OpenClaw's existing agent roster and ownership: %j", async agents => {
  await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
    const fs = yield* FileSystem.FileSystem
    const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-openclaw-agents-" })
    const paths = fixturePaths(root)
    yield* writeFixtures({ [paths.openclaw]: stringifyJson({ agents }) })
    const service = yield* installedService(paths)
    const id = HarnessIdSchema.make("openclaw")
    yield* service.connect(id, { model: Option.some(model) })
    const connected = readJson(yield* fs.readFileString(paths.openclaw))
    expect(connected).toMatchObject({ agents: { ...agents, entries: { ...agents.entries, magnitude: { model: `magnitude/${model}` } } } })
    yield* service.disconnect(id)
    expect(readJson(yield* fs.readFileString(paths.openclaw))).toMatchObject({ agents })
  }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
})

it.each(HARNESS_PRIORITY)("disconnects %s after its provider configuration has been cleared", async id => {
  await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
    const fs = yield* FileSystem.FileSystem
    const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-cleared-connection-" })
    const paths = fixturePaths(root)
    const service = yield* installedService(paths)
    yield* service.connect(id, { model: Option.some(model) })
    const file = ({ pi: paths.piModels, opencode: paths.opencode, hermes: paths.hermes,
      openclaw: paths.openclaw, codex: paths.codexUser, "claude-code": paths.claude,
      "oh-my-pi": paths.ompModels, cline: paths.clineProviders })[Brand.unbranded(id)]
    yield* fs.writeFileString(file, id === "codex" ? "" : "{}")
    yield* service.disconnect(id)
    const row = (yield* service.inspect).find(row => row.id === id)!
    expect(row.managed).toBe(false)
    expect(row.inspection._tag).toBe("Disconnected")
  }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
})

describe("selections after an upgrade", () => {
  it.each(["opencode", "claude-code", "codex", "hermes", "openclaw", "oh-my-pi", "cline"] as const)(
    "moves a %s selection naming a renamed model to the model it now names on sync",
    async (harness) => {
      await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
        const fs = yield* FileSystem.FileSystem
        const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-renamed-selection-" })
        const paths = fixturePaths(root)
        yield* writeFixtures(initialFiles(paths))
        const registry = makeHarnessConnectorRegistry(paths, {
          readCodexBundledCatalog: () => Effect.succeed(bundledCodexCatalog),
          piCompanion: testPiCompanion,
        })
        const service = (canonicalModel: (id: typeof model) => Effect.Effect<typeof model>) => makeHarnessConnectionService({
          paths,
          registry,
          canonicalModel,
          detect: (connector) => Effect.succeed(Option.some({ executable: `/installed/${connector.id}` })),
          resolveModels: Effect.succeed(models),
          now: () => new Date("2026-08-26T00:00:00.000Z"),
          installStartup: Effect.void,
        })
        const id = HarnessIdSchema.make(harness)
        yield* (yield* service(Effect.succeed)).connect(id, { model: Option.some(secondModel) })
        expect(yield* registry.get(id).selectedModel).toEqual(Option.some(secondModel))
        yield* (yield* service((selected) => Effect.succeed(selected === secondModel ? model : selected))).sync(id)
        expect(yield* registry.get(id).selectedModel).toEqual(Option.some(model))
      }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
    },
  )
})

describe("stale context windows", () => {
  it("rewrites a connection written with a context window its model is no longer served at, once", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-context-resync-" })
      const paths = fixturePaths(root)
      yield* writeFixtures(initialFiles(paths))
      const registry = makeHarnessConnectorRegistry(paths, {
        readCodexBundledCatalog: () => Effect.succeed(bundledCodexCatalog),
        piCompanion: testPiCompanion,
      })
      const service = (served: ReadonlyArray<HarnessModel>) => makeHarnessConnectionService({
        paths,
        registry,
        canonicalModel: Effect.succeed,
        detect: (connector) => Effect.succeed(Option.some({ executable: `/installed/${connector.id}` })),
        resolveModels: Effect.succeed(served),
        now: () => new Date("2026-08-26T00:00:00.000Z"),
        installStartup: Effect.void,
      })
      const opencode = HarnessIdSchema.make("opencode")
      const before = yield* service(models)
      yield* before.connect(opencode, { model: Option.some(model) })
      expect(yield* before.syncStaleConnections).toEqual([])
      const limit = () => fs.readFileString(paths.opencode).pipe(Effect.map((text) =>
        (jsonObject(text) as { provider: { magnitude: { models: Record<string, { limit: { context: number } }> } } })
          .provider.magnitude.models[model]!.limit.context))
      expect(yield* limit()).toBe(50_000)
      const resized = yield* service([{ ...models[0], contextWindow: 131_072 }, models[1]])
      expect(yield* resized.syncStaleConnections).toEqual([opencode])
      expect(yield* limit()).toBe(131_072)
      expect(yield* resized.syncStaleConnections).toEqual([])
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })

  it("declares the selected model's served context to Claude Code, follows it, and removes it on disconnect", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-claude-window-" })
      const paths = fixturePaths(root)
      yield* writeFixtures(initialFiles(paths))
      const registry = makeHarnessConnectorRegistry(paths, {
        readCodexBundledCatalog: () => Effect.succeed(bundledCodexCatalog),
        piCompanion: testPiCompanion,
      })
      const service = (served: ReadonlyArray<HarnessModel>) => makeHarnessConnectionService({
        paths,
        registry,
        canonicalModel: Effect.succeed,
        detect: (connector) => Effect.succeed(Option.some({ executable: `/installed/${connector.id}` })),
        resolveModels: Effect.succeed(served),
        now: () => new Date("2026-08-26T00:00:00.000Z"),
        installStartup: Effect.void,
      })
      const claude = HarnessIdSchema.make("claude-code")
      const window = () => fs.readFileString(paths.claude).pipe(Effect.map((text) =>
        valueAt(jsonObject(text), ["env", "CLAUDE_CODE_MAX_CONTEXT_TOKENS"])))
      const before = yield* service(models)
      yield* before.connect(claude, { model: Option.some(secondModel) })
      expect(yield* window()).toBe("32768")
      const resized = yield* service([models[0], { ...models[1], contextWindow: 65_536 }])
      expect(yield* resized.syncStaleConnections).toEqual([claude])
      expect(yield* window()).toBe("65536")
      yield* resized.disconnect(claude)
      expect(readJson(yield* fs.readFileString(paths.claude))).toEqual(readJson(initialFiles(paths)[paths.claude]!))
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })
})

describe("Claude Code without a selected model", () => {
  it("declares the smallest served context, since --model may pick any Magnitude model", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-claude-smallest-window-" })
      const paths = fixturePaths(root)
      yield* writeFixtures(initialFiles(paths))
      const registry = makeHarnessConnectorRegistry(paths, {
        readCodexBundledCatalog: () => Effect.succeed(bundledCodexCatalog),
        piCompanion: testPiCompanion,
      })
      const service = makeHarnessConnectionService({
        paths,
        registry,
        canonicalModel: Effect.succeed,
        detect: (connector) => Effect.succeed(Option.some({ executable: `/installed/${connector.id}` })),
        resolveModels: Effect.succeed(models),
        now: () => new Date("2026-08-26T00:00:00.000Z"),
        installStartup: Effect.void,
      })
      const claude = HarnessIdSchema.make("claude-code")
      yield* (yield* service).connect(claude, { model: Option.none() })
      const settings = jsonObject(yield* fs.readFileString(paths.claude))
      expect(valueAt(settings, ["env", "CLAUDE_CODE_MAX_CONTEXT_TOKENS"])).toBe("32768")
      yield* (yield* service).disconnect(claude)
      expect(readJson(yield* fs.readFileString(paths.claude))).toEqual(readJson(initialFiles(paths)[paths.claude]!))
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })
})

describe("automatic alias reconciliation", () => {
  it("moves a Claude Code selection naming an alias in a Windows-written settings file", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-claude-alias-" })
      const paths = fixturePaths(root)
      yield* writeFixtures(initialFiles(paths))
      const registry = makeHarnessConnectorRegistry(paths, {
        readCodexBundledCatalog: () => Effect.succeed(bundledCodexCatalog),
        piCompanion: testPiCompanion,
      })
      const service = (canonicalModel: (id: typeof model) => Effect.Effect<typeof model>) => makeHarnessConnectionService({
        paths,
        registry,
        canonicalModel,
        detect: (connector) => Effect.succeed(Option.some({ executable: `/installed/${connector.id}` })),
        resolveModels: Effect.succeed(models),
        now: () => new Date("2026-08-26T00:00:00.000Z"),
        installStartup: Effect.void,
      })
      const claude = HarnessIdSchema.make("claude-code")
      yield* (yield* service(Effect.succeed)).connect(claude, { model: Option.some(secondModel) })
      const written = yield* fs.readFileString(paths.claude)
      yield* fs.writeFileString(paths.claude, `\uFEFF${written.replace(/\n/g, "\r\n")}`)
      expect(yield* registry.get(claude).selectedModel).toEqual(Option.some(secondModel))
      const upgraded = yield* service((selected) => Effect.succeed(selected === secondModel ? model : selected))
      expect(yield* upgraded.syncStaleConnections).toEqual([claude])
      expect(yield* registry.get(claude).selectedModel).toEqual(Option.some(model))
      expect(jsonObject(yield* fs.readFileString(paths.claude)).model).toBe(`anthropic-local/${model}`)
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })

  it("moves Claude Code's selection even when another connected harness can't be synced", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-claude-alias-isolated-" })
      const paths = fixturePaths(root)
      yield* writeFixtures(initialFiles(paths))
      const registry = makeHarnessConnectorRegistry(paths, {
        readCodexBundledCatalog: () => Effect.succeed(bundledCodexCatalog),
        piCompanion: testPiCompanion,
      })
      const service = (
        canonicalModel: (id: typeof model) => Effect.Effect<typeof model>,
        installed: (id: string) => boolean,
      ) => makeHarnessConnectionService({
        paths,
        registry,
        canonicalModel,
        detect: (connector) => Effect.succeed(installed(connector.id)
          ? Option.some({ executable: `/installed/${connector.id}` })
          : Option.none()),
        resolveModels: Effect.succeed(models),
        now: () => new Date("2026-08-26T00:00:00.000Z"),
        installStartup: Effect.void,
      })
      const codex = HarnessIdSchema.make("codex")
      const claude = HarnessIdSchema.make("claude-code")
      const before = yield* service(Effect.succeed, () => true)
      yield* before.connect(codex, { model: Option.some(secondModel) })
      yield* before.connect(claude, { model: Option.some(secondModel) })
      const upgraded = yield* service((selected) => Effect.succeed(selected === secondModel ? model : selected), (id) => id !== "codex")
      expect(yield* upgraded.syncStaleConnections).toEqual([claude])
      expect(yield* registry.get(claude).selectedModel).toEqual(Option.some(model))
      expect(yield* registry.get(codex).selectedModel).toEqual(Option.some(secondModel))
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })

  it("moves only connected harnesses whose selection names a renamed model, once, and leaves other configuration alone", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-alias-reconciliation-" })
      const paths = fixturePaths(root)
      yield* writeFixtures({
        ...initialFiles(paths),
        [paths.claude]: stringifyJson({ model: `anthropic-local/${secondModel}` }),
      })
      const registry = makeHarnessConnectorRegistry(paths, {
        readCodexBundledCatalog: () => Effect.succeed(bundledCodexCatalog),
        piCompanion: testPiCompanion,
      })
      const service = (canonicalModel: (id: typeof model) => Effect.Effect<typeof model>) => makeHarnessConnectionService({
        paths,
        registry,
        canonicalModel,
        detect: (connector) => Effect.succeed(Option.some({ executable: `/installed/${connector.id}` })),
        resolveModels: Effect.succeed(models),
        now: () => new Date("2026-08-26T00:00:00.000Z"),
        installStartup: Effect.void,
      })
      const opencode = HarnessIdSchema.make("opencode")
      const hermes = HarnessIdSchema.make("hermes")
      const before = yield* service(Effect.succeed)
      yield* before.connect(opencode, { model: Option.some(secondModel) })
      yield* before.connect(hermes, { model: Option.some(model) })
      const hermesBefore = yield* fs.readFileString(paths.hermes)
      const claudeBefore = yield* fs.readFileString(paths.claude)
      const upgraded = yield* service((selected) => Effect.succeed(selected === secondModel ? model : selected))
      expect(yield* upgraded.syncStaleConnections).toEqual([opencode])
      expect(yield* registry.get(opencode).selectedModel).toEqual(Option.some(model))
      expect(yield* fs.readFileString(paths.hermes)).toBe(hermesBefore)
      expect(yield* fs.readFileString(paths.claude)).toBe(claudeBefore)
      expect(yield* upgraded.syncStaleConnections).toEqual([])
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })
})

import { Effect, Option } from "effect"
import { homedir } from "node:os"
import { join } from "node:path"
import type { HarnessConnectionSpec } from "../contract"
import { isExecutableFile } from "../executable"
import type { HarnessConnectionPaths } from "../paths"
import { modelInput, modelMaxTokens } from "../model-fields"
import {
  LOCAL_TOKEN,
  OPENAI_BASE_URL,
  OPENAI_COMPATIBLE_PACKAGE,
  defineConnector,
  jsonObject,
  magnitudeSelection,
  readOr,
  removeJsoncPaths,
  updateJsonc,
  valueAt,
  writeIfChanged,
  type FallbackInstallation,
} from "../shared"

const OPENCODE_MACOS_APP_BUNDLES = [
  "OpenCode.app",
  "OpenCode Dev.app",
  "OpenCode (Rune) Beta.app",
] as const

/**
 * Well-known OpenCode Desktop (Tauri, Electron, and Rune) and standalone CLI install locations
 * when `opencode` is not on `PATH` (#312, #668).
 * CLI sidecars (`opencode-cli` / `opencode`) are checked before GUI binaries so version probing stays safe
 * and GUI desktop executables are never spawned with `--version`.
 */
export const findOpenCodeDesktopInstallation = (options?: {
  readonly platform?: NodeJS.Platform
  readonly environment?: Readonly<Record<string, string | undefined>>
  readonly home?: string
}): FallbackInstallation | undefined => {
  const platform = options?.platform ?? process.platform
  const environment = options?.environment ?? process.env
  const home = options?.home ?? homedir()
  const candidates: Array<FallbackInstallation> = []
  if (platform === "win32") {
    const localAppData = environment.LOCALAPPDATA?.trim() || join(home, "AppData", "Local")
    const programFiles = environment.ProgramFiles?.trim()
    const installRoots = [
      join(localAppData, "OpenCode"),
      join(localAppData, "Programs", "OpenCode"),
      join(localAppData, "Programs", "ai.opencode.desktop"),
      join(localAppData, "ai.opencode.desktop"),
      join(localAppData, "Programs", "@opencodedesktop"),
      join(localAppData, "Programs", "@opencode-aidesktop"),
      join(localAppData, "Programs", "ai.opencode.desktop.dev"),
      join(localAppData, "ai.opencode.desktop.dev"),
      join(localAppData, "Programs", "OpenCode Dev"),
      join(localAppData, "OpenCode Dev"),
      join(localAppData, "Programs", "OpenCode (Rune) Beta"),
      join(localAppData, "OpenCode (Rune) Beta"),
      ...(programFiles ? [
        join(programFiles, "OpenCode"),
        join(programFiles, "ai.opencode.desktop"),
      ] : []),
    ]
    for (const root of installRoots) {
      candidates.push(
        { executable: join(root, "opencode-cli.exe"), probeVersion: true },
        { executable: join(root, "resources", "opencode-cli.exe"), probeVersion: true },
      )
    }
    candidates.push({ executable: join(home, ".opencode", "bin", "opencode.exe"), probeVersion: true })
    for (const root of installRoots) {
      candidates.push(
        { executable: join(root, "opencode-desktop.exe"), probeVersion: false },
        { executable: join(root, "OpenCode.exe"), probeVersion: false },
        { executable: join(root, "OpenCode Dev.exe"), probeVersion: false },
      )
    }
  } else if (platform === "darwin") {
    const appBundles = OPENCODE_MACOS_APP_BUNDLES.flatMap((bundle) => [
      `/Applications/${bundle}`,
      join(home, "Applications", bundle),
    ])
    for (const bundle of appBundles) {
      candidates.push(
        { executable: join(bundle, "Contents", "MacOS", "opencode-cli"), probeVersion: true },
        { executable: join(bundle, "Contents", "Resources", "opencode-cli"), probeVersion: true },
      )
    }
    candidates.push({ executable: join(home, ".opencode", "bin", "opencode"), probeVersion: true })
    for (const bundle of appBundles) {
      candidates.push(
        { executable: join(bundle, "Contents", "MacOS", "OpenCode"), probeVersion: false },
        { executable: join(bundle, "Contents", "MacOS", "OpenCode Dev"), probeVersion: false },
        { executable: join(bundle, "Contents", "MacOS", "opencode-desktop"), probeVersion: false },
      )
    }
  } else if (platform === "linux") {
    candidates.push(
      { executable: join(home, ".opencode", "bin", "opencode"), probeVersion: true },
      { executable: "/usr/share/opencode/opencode-cli", probeVersion: true },
      { executable: "/usr/share/opencode-dev/opencode-cli", probeVersion: true },
      { executable: "/usr/share/opencode-rune/opencode-cli", probeVersion: true },
      { executable: "/usr/lib/OpenCode/opencode-cli", probeVersion: true },
      { executable: "/opt/OpenCode/opencode-cli", probeVersion: true },
      { executable: "/usr/bin/opencode-dev", probeVersion: false },
      { executable: "/usr/bin/opencode-rune", probeVersion: false },
      { executable: "/usr/bin/OpenCode", probeVersion: false },
      { executable: "/opt/OpenCode/OpenCode", probeVersion: false },
    )
  }
  return candidates.find((candidate) => isExecutableFile(candidate.executable, platform))
}

const reasoningVariants = (model: HarnessConnectionSpec["models"][number]) => Object.fromEntries(
  model.capabilities.reasoning.efforts.map((effort) => [
    effort === "none" ? "off" : effort,
    { reasoningEffort: effort },
  ]),
)

export const openCodeProviderConfig = (models: HarnessConnectionSpec["models"], baseUrl = OPENAI_BASE_URL) => ({
  npm: OPENAI_COMPATIBLE_PACKAGE,
  name: "Magnitude",
  options: { baseURL: baseUrl, apiKey: LOCAL_TOKEN },
  models: Object.fromEntries(models.map((model) => [model.id, {
    name: model.name,
    limit: { context: model.contextWindow, output: modelMaxTokens(model) },
    modalities: {
      input: modelInput(model),
      output: ["text"],
    },
    variants: reasoningVariants(model),
  }])),
})

const isObject = (value: unknown): value is Record<string, unknown> =>
  value !== null && typeof value === "object" && !Array.isArray(value)

// OpenCode recursively merges objects; higher-priority scalar/array values replace lower ones.
const mergeConfiguration = (left: Record<string, unknown>, right: Record<string, unknown>): Record<string, unknown> =>
  Object.fromEntries([...new Set([...Object.keys(left), ...Object.keys(right)])].map(key => {
    const previous = left[key]
    const next = right[key]
    return [key, Object.hasOwn(right, key)
      ? isObject(previous) && isObject(next) ? mergeConfiguration(previous, next) : next
      : previous]
  }))

export const openCodeConfigurationFiles = (paths: HarnessConnectionPaths) => paths.opencodeFiles ?? [paths.opencode]

export const readOpenCodeConfiguration = (paths: HarnessConnectionPaths) => Effect.gen(function* () {
  let merged: Record<string, unknown> = {}
  for (const file of openCodeConfigurationFiles(paths)) {
    const source = yield* readOr(file, "{}\n")
    const document = yield* Effect.try(() => jsonObject(source))
    merged = mergeConfiguration(merged, document)
  }
  return merged
})

export const makeOpenCodeConnector = (paths: HarnessConnectionPaths, baseUrl = OPENAI_BASE_URL) => defineConnector({
  id: "opencode",
  name: "OpenCode",
  executable: "opencode",
  versionArguments: ["--version"],
  fallbackInstallation: () => findOpenCodeDesktopInstallation(),
  skillInstallationTarget: "shared-agents",
  configurationFiles: openCodeConfigurationFiles(paths),
  selectedModel: readOpenCodeConfiguration(paths).pipe(Effect.map((configuration) =>
    magnitudeSelection(valueAt(configuration, ["model"]), "magnitude/"))),
  connect: (spec) => Effect.gen(function* () {
    const source = yield* readOr(paths.opencode, "{}\n")
    const previous = valueAt(yield* readOpenCodeConfiguration(paths), ["model"])
    const changes: Array<readonly [ReadonlyArray<string>, unknown]> = [[
      ["provider", "magnitude"], openCodeProviderConfig(spec.models, baseUrl),
    ]]
    if (Option.isSome(spec.model)) changes.push([["model"], `magnitude/${spec.model.value}`])
    yield* writeIfChanged(paths.opencode, source, updateJsonc(source, changes))
    return Option.map(spec.model, () => ({
      model: typeof previous === "string" ? Option.some(previous) : Option.none(),
    }))
  }),
  disconnect: (spec) => Effect.gen(function* () {
    const current = valueAt(yield* readOpenCodeConfiguration(paths), ["model"])
    const restore = typeof current === "string" && current.startsWith("magnitude/") && Option.isSome(spec.restore)
      ? spec.restore : Option.none()
    for (const file of openCodeConfigurationFiles(paths)) {
      const source = yield* readOr(file, "{}\n")
      const document = jsonObject(source)
      const model = valueAt(document, ["model"])
      let next = valueAt(document, ["provider", "magnitude"]) === undefined
        ? source : removeJsoncPaths(source, [["provider", "magnitude"]])
      if (typeof model === "string" && model.startsWith("magnitude/") && Option.isSome(spec.restore)) {
        next = removeJsoncPaths(next, [["model"]])
      }
      if (file === paths.opencode && Option.isSome(restore) && Option.isSome(restore.value.model)) {
        next = updateJsonc(next, [[["model"], restore.value.model.value]])
      }
      yield* writeIfChanged(file, source, next)
    }
  }),
})

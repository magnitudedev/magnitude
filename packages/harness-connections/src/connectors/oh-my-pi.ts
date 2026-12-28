import { Effect, Option } from "effect"
import { homedir } from "node:os"
import { join } from "node:path"
import { parseDocument } from "yaml"
import { findExecutable, isExecutableFile } from "../executable"
import type { HarnessConnectionPaths } from "../paths"
import { envVar } from "../shell-env"
import {
  CHAT_COMPLETIONS_API,
  OPENAI_BASE_URL,
  defineConnector,
  magnitudeSelection,
  readOr,
  removeYamlPaths,
  updateYaml,
  valueAt,
  writeIfChanged,
  type FallbackInstallation,
} from "../shared"
import type { HarnessConnectionSpec } from "../contract"
import { modelInput, modelMaxTokens, zeroCost } from "../model-fields"
import { hasReasoning, projectReasoningControls, supportsReasoningEffort } from "../reasoning"

const OMP_EFFORT_SURFACE = {
  controls: ["minimal", "low", "medium", "high", "xhigh", "max"],
  soleEnabled: "high",
  aliases: { medium: "adaptive" },
} as const

export const ohMyPiModels = (models: HarnessConnectionSpec["models"]) => models.map((model) => {
  const projection = projectReasoningControls(model, OMP_EFFORT_SURFACE)
  const effortMap = Object.fromEntries(Object.entries(projection.map).filter((entry): entry is [string, string] =>
    entry[1] !== null))
  const efforts = Object.keys(effortMap)
  return {
    id: model.id,
    name: model.name,
    reasoning: hasReasoning(model),
    ...(efforts.length === 0 ? {} : {
      thinking: {
        mode: "effort",
        efforts,
        ...(projection.defaultControl === undefined ? {} : { defaultLevel: projection.defaultControl }),
        effortMap,
        requiresEffort: !supportsReasoningEffort(model, "none"),
      },
    }),
    input: modelInput(model),
    cost: zeroCost(),
    contextWindow: model.contextWindow,
    maxTokens: modelMaxTokens(model),
  }
})

export const ohMyPiProviderConfig = (models: HarnessConnectionSpec["models"], baseUrl = OPENAI_BASE_URL) => ({
  baseUrl,
  auth: "none",
  api: CHAT_COMPLETIONS_API,
  models: ohMyPiModels(models),
})

const releaseBinaryNames = (
  platform: NodeJS.Platform,
  arch: NodeJS.Architecture,
): ReadonlyArray<string> => {
  if (platform === "win32") {
    return arch === "arm64"
      ? ["omp-windows-arm64.exe", "omp-windows-x64.exe"]
      : ["omp-windows-x64.exe", "omp-windows-arm64.exe"]
  }
  if (platform === "darwin") {
    return arch === "x64"
      ? ["omp-darwin-x64", "omp-darwin-arm64"]
      : ["omp-darwin-arm64", "omp-darwin-x64"]
  }
  if (platform === "linux") {
    return arch === "arm64"
      ? ["omp-linux-arm64", "omp-linux-musl-arm64", "omp-linux-x64", "omp-linux-musl-x64"]
      : ["omp-linux-x64", "omp-linux-musl-x64", "omp-linux-arm64", "omp-linux-musl-arm64"]
  }
  return []
}

/**
 * Fallback Oh My Pi detection when canonical `omp` is not on `PATH` (#774):
 * 1. Official GitHub Release standalone binaries placed on `PATH` without renaming
 *    (`omp-windows-x64.exe`, `omp-windows-arm64.exe`, `omp-darwin-*`, `omp-linux-*`).
 * 2. Official installer targets (`$PI_INSTALL_DIR/omp[.exe]`, Windows `%LOCALAPPDATA%\omp\omp.exe`,
 *    POSIX `~/.local/bin/omp`) when not yet present in the current process `PATH`.
 */
export const findOhMyPiInstallation = (options?: {
  readonly searchPath?: string
  readonly platform?: NodeJS.Platform
  readonly arch?: NodeJS.Architecture
  readonly environment?: Readonly<Record<string, string | undefined>>
  readonly home?: string
}): FallbackInstallation | undefined => {
  const platform = options?.platform ?? process.platform
  const arch = options?.arch ?? process.arch
  const environment = options?.environment ?? process.env
  const home = options?.home ?? homedir()
  const searchPath = options?.searchPath ?? ""

  if (searchPath !== "") {
    const pathext = envVar(environment, "PATHEXT", platform)
    for (const name of releaseBinaryNames(platform, arch)) {
      const found = findExecutable(name, searchPath, platform, pathext)
      if (found !== undefined) return { executable: found, probeVersion: true }
    }
  }

  const installDir = envVar(environment, "PI_INSTALL_DIR", platform)?.trim()
  const candidates: Array<string> = []
  if (platform === "win32") {
    const localAppData = envVar(environment, "LOCALAPPDATA", platform)?.trim() || join(home, "AppData", "Local")
    if (installDir) candidates.push(join(installDir, "omp.exe"))
    candidates.push(join(localAppData, "omp", "omp.exe"))
  } else if (platform === "darwin" || platform === "linux") {
    if (installDir) candidates.push(join(installDir, "omp"))
    candidates.push(join(home, ".local", "bin", "omp"))
  }

  const executable = candidates.find((candidate) => isExecutableFile(candidate, platform))
  return executable === undefined ? undefined : { executable, probeVersion: true }
}

export const makeOhMyPiConnector = (paths: HarnessConnectionPaths, baseUrl = OPENAI_BASE_URL) => defineConnector({
  id: "oh-my-pi",
  name: "Oh My Pi",
  executable: "omp",
  fallbackInstallation: (searchPath) => findOhMyPiInstallation({ searchPath }),
  skillInstallationTarget: "shared-agents",
  configurationFiles: [paths.ompModels, paths.ompSettings],
  selectedModel: readOr(paths.ompSettings, "{}\n").pipe(Effect.map((source) => magnitudeSelection(
    valueAt(parseDocument(source.trim() === "" ? "{}\n" : source).toJS(), ["modelRoles", "default"]), "magnitude/"))),
  connect: (spec) => Effect.gen(function* () {
    const source = yield* readOr(paths.ompModels, "{}\n")
    yield* writeIfChanged(paths.ompModels, source, updateYaml(source, [[
      ["providers", "magnitude"], ohMyPiProviderConfig(spec.models, baseUrl),
    ]]))
    if (Option.isNone(spec.model)) return Option.none()
    const settingsSource = yield* readOr(paths.ompSettings, "{}\n")
    const document = parseDocument(settingsSource.trim() === "" ? "{}\n" : settingsSource)
    if (document.errors.length > 0) throw new Error("configuration is not valid YAML")
    const previous = valueAt(document.toJS(), ["modelRoles", "default"])
    yield* writeIfChanged(paths.ompSettings, settingsSource, updateYaml(settingsSource, [[
      ["modelRoles", "default"], `magnitude/${spec.model.value}`,
    ]]))
    return Option.some({
      model: typeof previous === "string" ? Option.some(previous) : Option.none(),
    })
  }),
  disconnect: (spec) => Effect.gen(function* () {
    const settingsSource = yield* readOr(paths.ompSettings, "{}\n")
    const document = parseDocument(settingsSource.trim() === "" ? "{}\n" : settingsSource)
    if (document.errors.length > 0) throw new Error("configuration is not valid YAML")
    const current = valueAt(document.toJS(), ["modelRoles", "default"])
    if (typeof current === "string" && current.startsWith("magnitude/") && Option.isSome(spec.restore)) {
      const next = Option.match(spec.restore.value.model, {
        onNone: () => removeYamlPaths(settingsSource, [["modelRoles", "default"]]),
        onSome: (model) => updateYaml(settingsSource, [[["modelRoles", "default"], model]]),
      })
      yield* writeIfChanged(paths.ompSettings, settingsSource, next)
    }
    const source = yield* readOr(paths.ompModels, "{}\n")
    yield* writeIfChanged(paths.ompModels, source, removeYamlPaths(source, [["providers", "magnitude"]]))
  }),
})

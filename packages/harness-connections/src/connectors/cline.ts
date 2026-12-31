import { Effect, Option } from "effect"
import { homedir } from "node:os"
import { join, win32 } from "node:path"
import { isDeepStrictEqual } from "node:util"
import type { HarnessConnectionSpec } from "../contract"
import { findExecutable, isExecutableFile } from "../executable"
import type { HarnessConnectionPaths } from "../paths"
import { envVar } from "../shell-env"
import {
  findWindowsUninstallInstallations,
  type RegQueryRunner,
  type WindowsUninstallEntry,
} from "../windows-uninstall-registry"
import {
  LOCAL_TOKEN,
  OPENAI_BASE_URL,
  defineConnector,
  jsonObject,
  magnitudeSelection,
  readOr,
  qualifiedModelSelection,
  removeJsoncPaths,
  splitQualifiedModelSelection,
  updateJsonc,
  valueAt,
  writeIfChanged,
  type FallbackInstallation,
} from "../shared"
import { modelMaxTokens } from "../model-fields"
import { enabledReasoningEfforts, supportsReasoningEffort } from "../reasoning"

const CLINE_DESKTOP_PRODUCTS = [
  "Cline",
  "Cline Desktop",
  "Cline Beta",
  "Cline Nightly",
  "Cline Dev",
] as const

const CLINE_UNINSTALL_NAME_PATTERN =
  /^(?:cline(?:\s+(?:desktop|beta|nightly|dev|cli))?|bot\.cline(?:\.[\w-]+)*|ai\.cline(?:\.[\w-]+)*)(?:\s+v?\d[\w.-]*)?$/i

const isClineUninstallEntry = (entry: WindowsUninstallEntry): boolean =>
  (entry.displayName !== undefined && CLINE_UNINSTALL_NAME_PATTERN.test(entry.displayName.trim()))
  || CLINE_UNINSTALL_NAME_PATTERN.test(entry.subkeyName.trim())

const joinRoot = (root: string, ...segments: ReadonlyArray<string>): string =>
  root.includes("\\") ? win32.join(root, ...segments) : join(root, ...segments)

const clineWindowsRootCandidates = (roots: ReadonlyArray<string>): Array<FallbackInstallation> => [
  ...roots.flatMap((root) => [
    { executable: joinRoot(root, "cline-cli.exe"), probeVersion: true },
    { executable: joinRoot(root, "code-sidecar.exe"), probeVersion: true },
  ]),
  ...roots.flatMap((root) => [
    { executable: joinRoot(root, "Cline.exe"), probeVersion: false },
    { executable: joinRoot(root, "Cline Desktop.exe"), probeVersion: false },
    { executable: joinRoot(root, "cline-app.exe"), probeVersion: false },
  ]),
]

/**
 * Well-known Cline Desktop (Tauri v2) install locations when `cline` is not on `PATH` (#668).
 * Bundled `cline-cli` / `code-sidecar` sidecars are checked before GUI binaries so version probing
 * stays safe and GUI desktop executables are never spawned with `--version`.
 */
export const findClineDesktopInstallation = (options?: {
  readonly searchPath?: string
  readonly platform?: NodeJS.Platform
  readonly environment?: Readonly<Record<string, string | undefined>>
  readonly home?: string
  readonly runRegQuery?: RegQueryRunner
}): FallbackInstallation | undefined => {
  const platform = options?.platform ?? process.platform
  const environment = options?.environment ?? process.env
  const home = options?.home ?? homedir()
  const searchPath = options?.searchPath ?? ""

  for (const overrideName of ["CLINE_DESKTOP_CLI_BIN", "CLINE_BIN_PATH"] as const) {
    const override = envVar(environment, overrideName, platform)?.trim()
    if (override && isExecutableFile(override, platform)) {
      return { executable: override, probeVersion: true }
    }
  }

  if (searchPath !== "") {
    const pathext = envVar(environment, "PATHEXT", platform)
    const cliNames = platform === "win32" ? ["cline-cli.exe", "cline-cli"] : ["cline-cli"]
    for (const name of cliNames) {
      const found = findExecutable(name, searchPath, platform, pathext)
      if (found !== undefined) return { executable: found, probeVersion: true }
    }
  }

  const candidates: Array<FallbackInstallation> = []
  if (platform === "win32") {
    const localAppData = envVar(environment, "LOCALAPPDATA", platform)?.trim() || join(home, "AppData", "Local")
    const programFiles = envVar(environment, "ProgramFiles", platform)?.trim()
    const programFilesX86 = envVar(environment, "ProgramFiles(x86)", platform)?.trim()
    const installRoots = CLINE_DESKTOP_PRODUCTS.flatMap((product) => [
      joinRoot(localAppData, product),
      joinRoot(localAppData, "Programs", product),
      ...(programFiles ? [joinRoot(programFiles, product)] : []),
      ...(programFilesX86 ? [joinRoot(programFilesX86, product)] : []),
    ])
    candidates.push(...clineWindowsRootCandidates(installRoots))
  } else if (platform === "darwin") {
    const appRoots = CLINE_DESKTOP_PRODUCTS.flatMap((product) => [
      `/Applications/${product}.app/Contents/MacOS`,
      join(home, "Applications", `${product}.app`, "Contents", "MacOS"),
    ])
    for (const root of appRoots) {
      candidates.push(
        { executable: join(root, "cline-cli"), probeVersion: true },
        { executable: join(root, "code-sidecar"), probeVersion: true },
      )
    }
    for (const root of appRoots) {
      candidates.push(
        { executable: join(root, "cline-app"), probeVersion: false },
        { executable: join(root, "Cline"), probeVersion: false },
        { executable: join(root, "Cline Desktop"), probeVersion: false },
      )
    }
  } else if (platform === "linux") {
    candidates.push(
      { executable: "/usr/bin/cline-cli", probeVersion: true },
      { executable: "/opt/Cline/cline-cli", probeVersion: true },
      { executable: "/usr/bin/cline-app", probeVersion: false },
      { executable: "/opt/Cline/cline-app", probeVersion: false },
      { executable: "/opt/Cline/Cline", probeVersion: false },
    )
  }

  const staticHit = candidates.find((candidate) => isExecutableFile(candidate.executable, platform))
  if (staticHit !== undefined || platform !== "win32") return staticHit

  const { installRoots, displayIconExecutables } = findWindowsUninstallInstallations(isClineUninstallEntry, {
    platform,
    environment,
    ...(options?.runRegQuery === undefined ? {} : { runRegQuery: options.runRegQuery }),
  })
  const registryCandidates: Array<FallbackInstallation> = [
    ...clineWindowsRootCandidates(installRoots),
    ...displayIconExecutables.map((executable) => ({ executable, probeVersion: false })),
  ]
  return registryCandidates.find((candidate) => isExecutableFile(candidate.executable, platform))
}

const CLINE_EFFORTS = new Set(["minimal", "low", "medium", "high", "xhigh", "max"])

const clineReasoningOptions = (model: HarnessConnectionSpec["models"][number]): ReadonlyArray<Record<string, unknown>> => {
  if (!model.capabilities.reasoning.supported) return []
  const efforts = enabledReasoningEfforts(model).filter((effort) => CLINE_EFFORTS.has(effort))
  return [
    ...(supportsReasoningEffort(model, "none") ? [{ type: "toggle" }] : []),
    ...(efforts.length === 0 ? [] : [{ type: "effort", values: ["default", ...efforts] }]),
  ]
}

export const clineProviderSettings = (current: Option.Option<string>, baseUrl = OPENAI_BASE_URL) => ({
  provider: "openai-compatible",
  apiKey: LOCAL_TOKEN,
  baseUrl,
  protocol: "openai-chat",
  client: "openai-compatible",
  ...Option.match(current, { onNone: () => ({}), onSome: (model) => ({ model }) }),
})

export const clineModelCatalog = (models: HarnessConnectionSpec["models"]) => Object.fromEntries(
  models.map((model) => [model.id, {
    id: model.id,
    name: model.name,
    contextWindow: model.contextWindow,
    maxTokens: modelMaxTokens(model),
    supportsVision: model.capabilities.vision,
    supportsReasoning: model.capabilities.reasoning.supported,
    capabilities: [
      ...(model.capabilities.tools ? ["tools"] : []),
      ...(model.capabilities.vision ? ["images"] : []),
      ...(model.capabilities.reasoning.supported ? ["reasoning"] : []),
      ...(enabledReasoningEfforts(model).some((effort) => CLINE_EFFORTS.has(effort))
        ? ["reasoning-effort"]
        : []),
    ],
    ...(model.capabilities.reasoning.supported
      ? { reasoningOptions: clineReasoningOptions(model) }
      : {}),
  }]),
)

export const clineModelRegistryEntry = (models: HarnessConnectionSpec["models"]) => ({
  models: clineModelCatalog(models),
})

/**
 * Whether an `openai-compatible` entry was written by Magnitude. When Magnitude's address changes,
 * both the placeholder key and Magnitude's path must match so editing only `baseUrl` counts as the
 * user's own endpoint, and another service serving `/inference/v1` is not mistaken for Magnitude.
 */
const isMagnitudeProvider = (entry: unknown, baseUrl: string): boolean => {
  const currentBaseUrl = valueAt(entry, ["settings", "baseUrl"])
  return currentBaseUrl === baseUrl || (
    valueAt(entry, ["settings", "apiKey"]) === LOCAL_TOKEN
    && typeof currentBaseUrl === "string"
    && currentBaseUrl.replace(/\/+$/, "").endsWith(new URL(baseUrl).pathname)
  )
}

const isUserProvider = (entry: unknown, baseUrl: string): boolean =>
  entry !== undefined && !isMagnitudeProvider(entry, baseUrl)

export const makeClineConnector = (paths: HarnessConnectionPaths, baseUrl = OPENAI_BASE_URL) => defineConnector({
  id: "cline",
  name: "Cline",
  executable: "cline",
  fallbackInstallation: (searchPath) => findClineDesktopInstallation({ searchPath }),
  skillInstallationTarget: "cline-user",
  configurationFiles: [paths.clineProviders, paths.clineModels],
  selectedModel: readOr(paths.clineProviders, "{}\n").pipe(Effect.flatMap((source) =>
    Effect.try(() => magnitudeSelection(valueAt(jsonObject(source), ["providers", "openai-compatible", "settings", "model"]), "")))),
  takenOver: readOr(paths.clineProviders, "{}\n").pipe(Effect.flatMap((source) =>
    Effect.try(() => isUserProvider(valueAt(jsonObject(source), ["providers", "openai-compatible"]), baseUrl)))),
  connect: (spec) => Effect.gen(function* () {
    const source = yield* readOr(paths.clineProviders, "{}\n")
    const value = jsonObject(source)
    const existing = valueAt(value, ["providers", "openai-compatible"])
    const updatedAt = valueAt(existing, ["updatedAt"])
    const existingModel = valueAt(existing, ["settings", "model"])
    const configuredModel = Option.isSome(spec.model)
      ? spec.model
      : typeof existingModel === "string"
        ? Option.some(existingModel)
        : Option.none()
    const previousProvider = valueAt(value, ["lastUsedProvider"])
    const previousModel = typeof previousProvider === "string"
      ? valueAt(value, ["providers", previousProvider, "settings", "model"])
      : undefined
    const changes: Array<readonly [ReadonlyArray<string>, unknown]> = [
      [["version"], 1],
      [["modes"], valueAt(value, ["modes"]) ?? {}],
      [["providers", "openai-compatible"], {
        settings: clineProviderSettings(configuredModel, baseUrl),
        updatedAt: typeof updatedAt === "string" ? updatedAt : new Date().toISOString(),
        tokenSource: "manual",
      }],
    ]
    if (Option.isSome(spec.model)) changes.push([["lastUsedProvider"], "openai-compatible"])
    yield* writeIfChanged(paths.clineProviders, source, updateJsonc(source, changes))
    const modelsSource = yield* readOr(paths.clineModels, "{}\n")
    const existingModels = valueAt(jsonObject(modelsSource), ["providers", "openai-compatible"])
    const userModels = spec.previousModels !== undefined
      && isDeepStrictEqual(existingModels, clineModelRegistryEntry(spec.previousModels))
      ? undefined
      : existingModels
    yield* writeIfChanged(paths.clineModels, modelsSource, updateJsonc(modelsSource, [
      [["version"], 1],
      [["providers", "openai-compatible"], clineModelRegistryEntry(spec.models)],
    ]))
    const replaced = isUserProvider(existing, baseUrl)
    if (Option.isNone(spec.model) && !replaced) return Option.none()
    const model = qualifiedModelSelection(previousProvider, previousModel)
    return Option.some({
      model,
      ...(Option.isNone(model) && typeof previousProvider === "string" ? { provider: previousProvider } : {}),
      ...(replaced
        ? { cline: { provider: existing, ...(userModels === undefined ? {} : { models: userModels }) } }
        : {}),
    })
  }),
  disconnect: (spec) => Effect.gen(function* () {
    const source = yield* readOr(paths.clineProviders, "{}\n")
    const value = jsonObject(source)
    const currentProvider = valueAt(value, ["lastUsedProvider"])
    const currentBaseUrl = valueAt(value, ["providers", "openai-compatible", "settings", "baseUrl"])
    const replaced = Option.flatMap(spec.restore, ({ cline }) => Option.fromNullable(cline))
    const restoreEntry = (contents: string, entry: unknown) => entry === undefined
      ? removeJsoncPaths(contents, [["providers", "openai-compatible"]])
      : updateJsonc(contents, [[["providers", "openai-compatible"], entry]])
    const withoutProvider = restoreEntry(source, Option.getOrUndefined(replaced)?.provider)
    const previousProvider = Option.flatMap(spec.restore, ({ model, provider }) => Option.orElse(
      Option.flatMap(model, (selection) => Option.fromNullable(splitQualifiedModelSelection(selection)?.provider)),
      () => Option.fromNullable(provider),
    ))
    const next = currentProvider === "openai-compatible" && currentBaseUrl === baseUrl && Option.isSome(spec.restore)
      ? updateJsonc(withoutProvider, [[
          ["lastUsedProvider"], Option.getOrUndefined(previousProvider),
        ]])
      : withoutProvider
    yield* writeIfChanged(paths.clineProviders, source, next)
    const modelsSource = yield* readOr(paths.clineModels, "{}\n")
    yield* writeIfChanged(paths.clineModels, modelsSource, restoreEntry(modelsSource, Option.getOrUndefined(replaced)?.models))
  }),
})

import { Effect, Option } from "effect"
import { readdirSync } from "node:fs"
import { homedir } from "node:os"
import { dirname, isAbsolute, join } from "node:path"
import { isExecutableFile } from "../executable"
import type { HarnessConnectionPaths } from "../paths"
import { envVar } from "../shell-env"
import {
  HERMES_PROXY_BASE_URL,
  LOCAL_HERMES_MODEL_PREFIX,
  LOCAL_TOKEN,
  defineConnector,
  hermesLocalModelId,
  magnitudeSelection,
  readOr,
  qualifiedModelSelection,
  removeOwnedYaml,
  removeYamlPaths,
  splitQualifiedModelSelection,
  updateYaml,
  valueAt,
  writeIfChanged,
  type FallbackInstallation,
} from "../shared"
import { parseDocument } from "yaml"
import type { HarnessConnectionSpec } from "../contract"

const HERMES_PROVIDER_ID = "custom:magnitude"

// Local Hermes Desktop product display names from NousResearch/hermes-agent `apps/desktop/product-identity.cjs`
// (excluding remote-only "Hermes Light", which carries no local agent or config).
const HERMES_DESKTOP_PRODUCTS = [
  "Hermes Agent",
  "Hermes",
  "Hermes Agent Canary",
  "Hermes Canary",
] as const

const HERMES_WINDOWS_APP_PACKAGE_PATTERN = /^NousResearch(?:Inc)?\.Hermes(?:Agent|Bundled)?(?:Canary)?_/i
const HERMES_WINDOWS_UNPACKED_DIRS = ["win-unpacked", "win-arm64-unpacked", "win-ia32-unpacked"] as const

const readDirectoryNames = (directory: string): ReadonlyArray<string> => {
  try {
    return readdirSync(directory)
  } catch {
    return []
  }
}

const uniqueStrings = (values: ReadonlyArray<string | undefined>): ReadonlyArray<string> => {
  const seen = new Set<string>()
  const result: Array<string> = []
  for (const value of values) {
    const trimmed = value?.trim()
    if (!trimmed || seen.has(trimmed)) continue
    seen.add(trimmed)
    result.push(trimmed)
  }
  return result
}

/**
 * Well-known Hermes Desktop (Electron macOS `.app`, Windows MSIX / unpacked, Linux AppImage payload)
 * and standalone Hermes CLI install locations when `hermes` is not on `PATH` (#762).
 * Bundled and published CLI launchers are checked before GUI binaries so version probing stays safe
 * and GUI desktop executables are never spawned with `--version`.
 */
export const findHermesDesktopInstallation = (options?: {
  readonly platform?: NodeJS.Platform
  readonly environment?: Readonly<Record<string, string | undefined>>
  readonly home?: string
  readonly hermesHome?: string
}): FallbackInstallation | undefined => {
  const platform = options?.platform ?? process.platform
  const environment = options?.environment ?? process.env
  const home = options?.home ?? homedir()
  const candidates: Array<FallbackInstallation> = []

  if (platform === "win32") {
    const localAppData = envVar(environment, "LOCALAPPDATA", platform)?.trim() || join(home, "AppData", "Local")
    const programFiles = envVar(environment, "ProgramFiles", platform)?.trim()
    const hermesRoots = uniqueStrings([
      options?.hermesHome,
      envVar(environment, "HERMES_HOME", platform),
      join(localAppData, "hermes"),
      join(home, ".hermes"),
    ])
    const windowsApps = join(localAppData, "Microsoft", "WindowsApps")
    const packageAliasDirs = readDirectoryNames(windowsApps)
      .filter((entry) => HERMES_WINDOWS_APP_PACKAGE_PATTERN.test(entry))
      .sort()
    const installRoots = HERMES_DESKTOP_PRODUCTS.flatMap((product) => [
      join(localAppData, product),
      join(localAppData, "Programs", product),
      ...(programFiles ? [join(programFiles, product)] : []),
    ])

    for (const root of hermesRoots) {
      candidates.push(
        { executable: join(root, "bin", "hermes.exe"), probeVersion: true },
        { executable: join(root, "bin", "hermes.cmd"), probeVersion: true },
        { executable: join(root, "hermes-agent", "venv", "Scripts", "hermes.exe"), probeVersion: true },
      )
    }
    candidates.push(
      { executable: join(windowsApps, "hermes.exe"), probeVersion: true },
      { executable: join(windowsApps, "hermes-canary.exe"), probeVersion: true },
    )
    for (const dir of packageAliasDirs) {
      candidates.push(
        { executable: join(windowsApps, dir, "hermes.exe"), probeVersion: true },
        { executable: join(windowsApps, dir, "hermes-canary.exe"), probeVersion: true },
      )
    }
    for (const root of installRoots) {
      candidates.push(
        { executable: join(root, "resources", "agent-payload", "bin", "hermes.exe"), probeVersion: true },
      )
    }
    for (const root of hermesRoots) {
      for (const unpacked of HERMES_WINDOWS_UNPACKED_DIRS) {
        const releaseDir = join(root, "hermes-agent", "apps", "desktop", "release", unpacked)
        candidates.push(
          { executable: join(releaseDir, "Hermes Agent.exe"), probeVersion: false },
          { executable: join(releaseDir, "Hermes.exe"), probeVersion: false },
        )
      }
    }
    for (const product of HERMES_DESKTOP_PRODUCTS) {
      for (const root of [
        join(localAppData, product),
        join(localAppData, "Programs", product),
        ...(programFiles ? [join(programFiles, product)] : []),
      ]) {
        candidates.push({ executable: join(root, `${product}.exe`), probeVersion: false })
        if (product !== "Hermes") {
          candidates.push({ executable: join(root, "Hermes.exe"), probeVersion: false })
        }
      }
    }
  } else if (platform === "darwin") {
    const hermesRoots = uniqueStrings([
      options?.hermesHome,
      envVar(environment, "HERMES_HOME", platform),
      join(home, ".hermes"),
    ])
    const appBundles = HERMES_DESKTOP_PRODUCTS.flatMap((product) => [
      { product, bundle: `/Applications/${product}.app` },
      { product, bundle: join(home, "Applications", `${product}.app`) },
    ])

    for (const { bundle } of appBundles) {
      candidates.push(
        { executable: join(bundle, "Contents", "Resources", "agent-payload", "bin", "hermes"), probeVersion: true },
        { executable: join(bundle, "Contents", "Resources", "agent-payload", "bin", "hermes-canary"), probeVersion: true },
      )
    }
    candidates.push({ executable: join(home, ".local", "bin", "hermes"), probeVersion: true })
    for (const root of hermesRoots) {
      candidates.push(
        { executable: join(root, "bin", "hermes"), probeVersion: true },
        { executable: join(root, "hermes-agent", "venv", "bin", "hermes"), probeVersion: true },
      )
    }
    for (const { product, bundle } of appBundles) {
      candidates.push({ executable: join(bundle, "Contents", "MacOS", product), probeVersion: false })
    }
  } else if (platform === "linux") {
    const hermesRoots = uniqueStrings([
      options?.hermesHome,
      envVar(environment, "HERMES_HOME", platform),
      join(home, ".hermes"),
    ])
    const xdgDataHome = envVar(environment, "XDG_DATA_HOME", platform)?.trim()
    const bundlesRoot = join(
      xdgDataHome && isAbsolute(xdgDataHome) ? xdgDataHome : join(home, ".local", "share"),
      "hermes",
      "bundles",
    )
    const bundleDirs = readDirectoryNames(bundlesRoot)
      .filter((entry) => !entry.startsWith(".partial-"))
      .sort()
      .reverse()

    candidates.push({ executable: join(home, ".local", "bin", "hermes"), probeVersion: true })
    for (const root of hermesRoots) {
      candidates.push(
        { executable: join(root, "bin", "hermes"), probeVersion: true },
        { executable: join(root, "hermes-agent", "venv", "bin", "hermes"), probeVersion: true },
      )
    }
    for (const dir of bundleDirs) {
      candidates.push(
        { executable: join(bundlesRoot, dir, "agent-payload", "bin", "hermes"), probeVersion: true },
      )
    }
    for (const product of HERMES_DESKTOP_PRODUCTS) {
      candidates.push(
        { executable: `/opt/${product}/resources/agent-payload/bin/hermes`, probeVersion: true },
      )
    }
    candidates.push({ executable: "/usr/bin/hermes-agent", probeVersion: false })
    for (const product of HERMES_DESKTOP_PRODUCTS) {
      candidates.push({ executable: `/opt/${product}/${product}`, probeVersion: false })
    }
  }

  return candidates.find((candidate) => isExecutableFile(candidate.executable, platform))
}

export const hermesProviderConfig = (
  models: HarnessConnectionSpec["models"] = [],
  baseUrl = HERMES_PROXY_BASE_URL,
) => ({
  name: "Magnitude",
  base_url: baseUrl,
  api_key: LOCAL_TOKEN,
  transport: "chat_completions",
  ...(models.length > 0
    ? {
        models: Object.fromEntries(models.map((model) => [
          hermesLocalModelId(model.id),
          { context_length: model.contextWindow },
        ])),
      }
    : {}),
})

export const hermesReasoningOverrides = (models: HarnessConnectionSpec["models"]) => Object.fromEntries(
  models.map((model) => [
    hermesLocalModelId(model.id),
    model.capabilities.reasoning.supported ? model.capabilities.reasoning.defaultEffort : "none",
  ]),
)

const ownedReasoningOverrides = (models: HarnessConnectionSpec["models"]) => models.flatMap((model) => {
  const effort = model.capabilities.reasoning.supported ? model.capabilities.reasoning.defaultEffort : "none"
  return [
    [["agent", "reasoning_overrides", hermesLocalModelId(model.id)], effort] as const,
    [["agent", "reasoning_overrides", model.id], effort] as const,
  ]
})

export const makeHermesConnector = (paths: HarnessConnectionPaths, baseUrl = HERMES_PROXY_BASE_URL) => defineConnector({
  id: "hermes",
  name: "Hermes",
  executable: "hermes",
  fallbackInstallation: () => findHermesDesktopInstallation({ hermesHome: dirname(paths.hermes) }),
  skillInstallationTarget: "hermes-user",
  configurationFiles: [paths.hermes],
  selectedModel: readOr(paths.hermes, "{}\n").pipe(Effect.map((source) => {
    const document = parseDocument(source.trim() === "" ? "{}\n" : source).toJS()
    if (valueAt(document, ["model", "provider"]) !== HERMES_PROVIDER_ID) return Option.none()
    const raw = valueAt(document, ["model", "default"])
    return Option.orElse(
      magnitudeSelection(raw, LOCAL_HERMES_MODEL_PREFIX),
      () => magnitudeSelection(raw, ""),
    )
  })),
  connect: (spec) => Effect.gen(function* () {
    const original = yield* readOr(paths.hermes, "{}\n")
    const source = removeOwnedYaml(original, ownedReasoningOverrides(spec.previousModels ?? []))
    const existing = parseDocument(source.trim() === "" ? "{}\n" : source).toJS()
    const changes: Array<readonly [ReadonlyArray<string>, unknown]> = [[
      ["providers", "magnitude"], hermesProviderConfig(spec.models, baseUrl),
    ]]
    const restore = Option.map(spec.model, () => {
      const provider = valueAt(existing, ["model", "provider"])
      if (provider === HERMES_PROVIDER_ID) return { model: Option.none() }
      const model = qualifiedModelSelection(provider, valueAt(existing, ["model", "default"]))
      return {
        model,
        ...(Option.isNone(model) && typeof provider === "string" && provider.length > 0 ? { provider } : {}),
      }
    })
    if (Option.isSome(spec.model)) {
      changes.push(
        [["model", "provider"], HERMES_PROVIDER_ID],
        [["model", "default"], hermesLocalModelId(spec.model.value)],
      )
    }
    for (const [modelId, effort] of Object.entries(hermesReasoningOverrides(spec.models))) {
      const current = valueAt(existing, ["agent", "reasoning_overrides", modelId])
      if (current === undefined) {
        changes.push([["agent", "reasoning_overrides", modelId], effort])
      }
    }
    yield* writeIfChanged(paths.hermes, original, updateYaml(source, changes))
    return restore
  }),
  disconnect: (spec) => readOr(paths.hermes, "{}\n").pipe(Effect.flatMap((source) => {
    const current = parseDocument(source.trim() === "" ? "{}\n" : source).toJS()
    let withoutOverrides = removeOwnedYaml(source, ownedReasoningOverrides(spec.models))
    if (spec.models.length === 0) {
      const existingOverrides = valueAt(current, ["agent", "reasoning_overrides"])
      if (existingOverrides !== null && typeof existingOverrides === "object" && !Array.isArray(existingOverrides)) {
        const managedKeys = Object.keys(existingOverrides as Record<string, unknown>)
          .filter((key) => key.startsWith(LOCAL_HERMES_MODEL_PREFIX))
          .map((key) => ["agent", "reasoning_overrides", key] as const)
        if (managedKeys.length > 0) {
          withoutOverrides = removeYamlPaths(withoutOverrides, managedKeys)
        }
      }
    }
    const withoutProvider = removeYamlPaths(withoutOverrides, [["providers", "magnitude"]])
    if (valueAt(current, ["model", "provider"]) !== HERMES_PROVIDER_ID || Option.isNone(spec.restore)) {
      return writeIfChanged(paths.hermes, source, withoutProvider)
    }
    const { model, provider } = spec.restore.value
    const previous = Option.match(model, { onNone: () => undefined, onSome: splitQualifiedModelSelection })
    const previousProvider = previous?.provider ?? provider
    const restored = previousProvider === undefined || previousProvider === HERMES_PROVIDER_ID
      ? removeYamlPaths(withoutProvider, [["model", "provider"], ["model", "default"]])
      : previous === undefined
        ? updateYaml(removeYamlPaths(withoutProvider, [["model", "default"]]), [[["model", "provider"], previousProvider]])
        : updateYaml(withoutProvider, [
            [["model", "provider"], previous.provider],
            [["model", "default"], previous.model],
          ])
    return writeIfChanged(
      paths.hermes,
      source,
      restored,
    )
  })),
})

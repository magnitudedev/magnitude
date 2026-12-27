import { Effect, Option } from "effect"
import { isExecutableFile } from "../executable"
import type { HarnessConnectionPaths } from "../paths"
import { CHAT_COMPLETIONS_API, LOCAL_TOKEN, OPENAI_BASE_URL, defineConnector, magnitudeSelection, readOr, qualifiedModelSelection, removeJsoncPaths, splitQualifiedModelSelection, updateJsonc, writeIfChanged } from "../shared"
import type { HarnessCompanionPackage, HarnessConnectionSpec } from "../contract"
import { modelInput, modelMaxTokens, zeroCost } from "../model-fields"
import { hasReasoning, projectReasoningControls } from "../reasoning"
import { makePiCompanion } from "./pi-package"
import { readPiSettings } from "./pi-settings"
export { PI_COMPANION_EXTENSION_PATH, PI_COMPANION_PACKAGE_IDENTITY, makePiCompanion, piPackageExtensionEnabled } from "./pi-package"

const PI_PROVIDER_ID = "magnitude"

const PI_THINKING_SURFACE = {
  controls: ["off", "minimal", "low", "medium", "high", "xhigh", "max"],
  off: "off",
  soleEnabled: "high",
  aliases: { medium: "adaptive" },
} as const

export const piModels = (models: HarnessConnectionSpec["models"]) => models.map((model) => {
  const reasoning = hasReasoning(model)
  return {
    id: model.id,
    name: model.name,
    reasoning,
    thinkingLevelMap: projectReasoningControls(model, PI_THINKING_SURFACE).map,
    input: modelInput(model),
    cost: zeroCost(),
    contextWindow: model.contextWindow,
    maxTokens: modelMaxTokens(model),
    compat: { supportsReasoningEffort: reasoning },
  }
})

export const piProviderConfig = (models: HarnessConnectionSpec["models"], baseUrl = OPENAI_BASE_URL) => ({
  baseUrl,
  api: CHAT_COMPLETIONS_API,
  apiKey: LOCAL_TOKEN,
  models: piModels(models),
})

export interface PiConnectorOptions {
  readonly baseUrl?: string
  readonly companion?: HarnessCompanionPackage
  readonly packageSource?: string
}

export const makePiConnector = (
  paths: HarnessConnectionPaths,
  options: PiConnectorOptions = {},
) => defineConnector({
  id: "pi",
  name: "Pi",
  executable: "pi",
  fallbackInstallation: () => {
    const executable = paths.piExecutables.find(candidate => isExecutableFile(candidate))
    return executable === undefined ? undefined : { executable, probeVersion: true }
  },
  skillInstallationTarget: "shared-agents",
  skillRequired: true,
  ...(options.companion ? { companion: options.companion } : options.packageSource ? { companion: makePiCompanion(paths, options.packageSource) } : {}),
  configurationFiles: [paths.piModels, paths.piSettings],
  selectedModel: readPiSettings(paths.piSettings).pipe(Effect.map(({ settings }) =>
    Option.contains(settings.defaultProvider, PI_PROVIDER_ID)
      ? magnitudeSelection(Option.getOrUndefined(settings.defaultModel), "")
      : Option.none())),
  connect: (spec) => Effect.gen(function* () {
    const source = yield* readOr(paths.piModels, "{}\n")
    yield* writeIfChanged(paths.piModels, source, updateJsonc(source, [[
      ["providers", PI_PROVIDER_ID], piProviderConfig(spec.models, options.baseUrl),
    ]]))
    if (Option.isNone(spec.model)) return Option.none()
    const { text: settingsSource, settings } = yield* readPiSettings(paths.piSettings)
    const provider = Option.getOrUndefined(settings.defaultProvider)
    const model = provider === PI_PROVIDER_ID
      ? Option.none()
      : qualifiedModelSelection(provider, Option.getOrUndefined(settings.defaultModel))
    const restore = provider !== PI_PROVIDER_ID && Option.isNone(model) && provider ? { model, provider } : { model }
    yield* writeIfChanged(paths.piSettings, settingsSource, updateJsonc(settingsSource, [
      [["defaultProvider"], PI_PROVIDER_ID],
      [["defaultModel"], spec.model.value],
    ]))
    return Option.some(restore)
  }),
  disconnect: (spec) => Effect.gen(function* () {
    const { text: settingsSource, settings } = yield* readPiSettings(paths.piSettings)
    if (Option.contains(settings.defaultProvider, PI_PROVIDER_ID) && Option.isSome(spec.restore)) {
      const { model, provider } = spec.restore.value
      const previous = Option.match(model, { onNone: () => undefined, onSome: splitQualifiedModelSelection })
      const previousProvider = previous?.provider ?? provider
      yield* writeIfChanged(paths.piSettings, settingsSource, updateJsonc(settingsSource, [
        [["defaultProvider"], previousProvider === PI_PROVIDER_ID ? undefined : previousProvider],
        [["defaultModel"], previousProvider === PI_PROVIDER_ID ? undefined : previous?.model],
      ]))
    }
    const source = yield* readOr(paths.piModels, "{}\n")
    yield* writeIfChanged(paths.piModels, source, removeJsoncPaths(source, [["providers", PI_PROVIDER_ID]]))
  }),
})

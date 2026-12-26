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
    Option.contains(settings.defaultProvider, "magnitude")
      ? magnitudeSelection(Option.getOrUndefined(settings.defaultModel), "")
      : Option.none())),
  connect: (spec) => Effect.gen(function* () {
    const source = yield* readOr(paths.piModels, "{}\n")
    yield* writeIfChanged(paths.piModels, source, updateJsonc(source, [[
      ["providers", "magnitude"], piProviderConfig(spec.models, options.baseUrl),
    ]]))
    if (Option.isNone(spec.model)) return Option.none()
    const { text: settingsSource, settings } = yield* readPiSettings(paths.piSettings)
    const restore = {
      model: qualifiedModelSelection(
        Option.getOrUndefined(settings.defaultProvider),
        Option.getOrUndefined(settings.defaultModel),
      ),
    }
    yield* writeIfChanged(paths.piSettings, settingsSource, updateJsonc(settingsSource, [
      [["defaultProvider"], "magnitude"],
      [["defaultModel"], spec.model.value],
    ]))
    return Option.some(restore)
  }),
  disconnect: (spec) => Effect.gen(function* () {
    const { text: settingsSource, settings } = yield* readPiSettings(paths.piSettings)
    if (Option.contains(settings.defaultProvider, "magnitude") && Option.isSome(spec.restore)) {
      const previous = Option.flatMap(spec.restore.value.model, (selection) =>
        Option.fromNullable(splitQualifiedModelSelection(selection)))
      yield* writeIfChanged(paths.piSettings, settingsSource, updateJsonc(settingsSource, [
        [["defaultProvider"], Option.match(previous, { onNone: () => undefined, onSome: ({ provider }) => provider })],
        [["defaultModel"], Option.match(previous, { onNone: () => undefined, onSome: ({ model }) => model })],
      ]))
    }
    const source = yield* readOr(paths.piModels, "{}\n")
    yield* writeIfChanged(paths.piModels, source, removeJsoncPaths(source, [["providers", "magnitude"]]))
  }),
})

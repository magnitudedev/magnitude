import { Effect, Option } from "effect"
import type { HarnessConnectionPaths } from "../paths"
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
} from "../shared"
import { parseDocument } from "yaml"
import type { HarnessConnectionSpec } from "../contract"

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
  skillInstallationTarget: "hermes-user",
  configurationFiles: [paths.hermes],
  selectedModel: readOr(paths.hermes, "{}\n").pipe(Effect.map((source) => {
    const document = parseDocument(source.trim() === "" ? "{}\n" : source).toJS()
    if (valueAt(document, ["model", "provider"]) !== "custom:magnitude") return Option.none()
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
    const restore = Option.map(spec.model, () => ({
      model: qualifiedModelSelection(
        valueAt(existing, ["model", "provider"]),
        valueAt(existing, ["model", "default"]),
      ),
    }))
    if (Option.isSome(spec.model)) {
      changes.push(
        [["model", "provider"], "custom:magnitude"],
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
    if (valueAt(current, ["model", "provider"]) !== "custom:magnitude" || Option.isNone(spec.restore)) {
      return writeIfChanged(paths.hermes, source, withoutProvider)
    }
    const previous = Option.flatMap(spec.restore.value.model, (selection) =>
      Option.fromNullable(splitQualifiedModelSelection(selection)))
    const restored = Option.match(previous, {
      onNone: () => removeYamlPaths(withoutProvider, [["model", "provider"], ["model", "default"]]),
      onSome: ({ provider, model }) => updateYaml(withoutProvider, [
        [["model", "provider"], provider],
        [["model", "default"], model],
      ]),
    })
    return writeIfChanged(
      paths.hermes,
      source,
      restored,
    )
  })),
})

import { Equal, Option } from "effect"
import {
  EMPTY_SAMPLING_DEFAULTS,
  type InferenceModel,
  type ModelDefaults,
  type RequestedTurnSettings,
  type SavedModelDefaults,
  ServingModelId,
} from "@magnitudedev/sdk"
import { defaultTurnSettings, type SessionRequestSettings } from "./draft"
import { reasoningEffortFor } from "./models"

/** A setting a model's defaults hold: every requested setting and the reasoning level. */
export type ChatDefaultsKey = keyof RequestedTurnSettings | "reasoningEffort"

const settingKeys = Object.keys(defaultTurnSettings) as ReadonlyArray<keyof RequestedTurnSettings>

/** The settings every chat with this model uses: the ones saved for it in Settings, else its standard settings. */
export const chatStartingSettings = (
  model: InferenceModel,
  saved: SavedModelDefaults
): SessionRequestSettings => {
  const defaults = saved[ServingModelId.make(model.id)]
  return {
    ...(defaults?.settings ?? defaultTurnSettings),
    model: Option.some(ServingModelId.make(model.id)),
    reasoningEffort: reasoningEffortFor(model, defaults?.reasoningEffort ?? Option.none()),
  }
}

/**
 * The per-turn settings Chat sends on the wire for this model: Chat-only fields (`maxOutputTokens`,
 * `seed`, `stop`) come from saved defaults, while the 7 shared sampling parameters are left unset
 * (`Option.none()`) so the inference engine applies the single-owner per-model `models.sampling`
 * defaults directly without duplicating them on the wire.
 */
export const chatSendSettings = (
  model: InferenceModel,
  saved: SavedModelDefaults,
): RequestedTurnSettings => {
  const defaults = saved[ServingModelId.make(model.id)]
  const settings = defaults?.settings ?? defaultTurnSettings
  return {
    ...EMPTY_SAMPLING_DEFAULTS,
    maxOutputTokens: settings.maxOutputTokens,
    seed: settings.seed,
    stop: settings.stop,
  }
}

/** These settings as the defaults to save for this model. */
export const chatModelDefaults = (settings: SessionRequestSettings, model: InferenceModel): ModelDefaults => ({
  reasoningEffort: reasoningEffortFor(model, settings.reasoningEffort),
  settings: Object.fromEntries(settingKeys.map((key) => [key, settings[key]])) as RequestedTurnSettings,
})

const same = (a: unknown, b: unknown): boolean =>
  Array.isArray(a) && Array.isArray(b)
    ? a.length === b.length && a.every((value, index) => Equal.equals(value, b[index]))
    : Equal.equals(a, b)

/** The settings in which `settings` differ from the model's settings as `saved` gives them. */
export const changedChatDefaults = (
  settings: SessionRequestSettings,
  model: InferenceModel,
  saved: SavedModelDefaults
): ReadonlySet<ChatDefaultsKey> => {
  const start = chatStartingSettings(model, saved)
  const changed = new Set<ChatDefaultsKey>(settingKeys.filter((key) => !same(settings[key], start[key])))
  if (!Equal.equals(reasoningEffortFor(model, settings.reasoningEffort), start.reasoningEffort)) {
    changed.add("reasoningEffort")
  }
  return changed
}


import { FileSystem } from "@effect/platform"
import { Context, Effect, Layer, Option, Schema, Stream } from "effect"
import {
  canonicalLocalModelId,
  EMPTY_SAMPLING_DEFAULTS,
  isEmptySamplingDefaults,
  ModelDefaults,
  ModelDefaultsFailed,
  SAMPLING_DEFAULT_KEYS,
  sameModelId,
  Session,
  type LocalModel,
  type ModelId,
  type SamplingDefaults,
  type SavedModelDefaults,
  type ServingModelId,
} from "@magnitudedev/acn-protocol"
import {
  EMPTY_CUSTOM_MODELS_CONFIG,
  GlobalStorage,
  MagnitudeConfigSchema,
  makeConfigStorage,
  makeGlobalStorage,
  readStructuredFile,
  type CustomModelsConfig,
} from "@magnitudedev/storage"
import { AcnChanges } from "./changes"
import { CustomModels, withSamplingDefaults } from "./custom-models"
import { CustomModelReconciler } from "./custom-model-reconciler"
import { LocalModels } from "./local-models"
import { AcnHost } from "./server-settings"

export interface ModelDefaultsStoreApi {
  readonly list: Effect.Effect<SavedModelDefaults, ModelDefaultsFailed>
  readonly save: (model: ServingModelId, defaults: ModelDefaults) => Effect.Effect<void, ModelDefaultsFailed>
  readonly clear: (model: ServingModelId) => Effect.Effect<void, ModelDefaultsFailed>
}
export class ModelDefaultsStore extends Context.Tag("ModelDefaultsStore")<
  ModelDefaultsStore,
  ModelDefaultsStoreApi
>() {}

const decodeDefaults = Schema.decodeUnknownOption(ModelDefaults)
const encodeDefaults = Schema.encodeSync(ModelDefaults)

const emptyChatSettings: ModelDefaults["settings"] = {
  ...EMPTY_SAMPLING_DEFAULTS,
  maxOutputTokens: Option.none(),
  seed: Option.none(),
  stop: [],
}

/** Extracts the shared per-model sampling parameters from a `ModelDefaults` value. */
export const extractSamplingDefaults = (defaults: ModelDefaults): SamplingDefaults => ({
  temperature: defaults.settings.temperature,
  topP: defaults.settings.topP,
  topK: defaults.settings.topK,
  minP: defaults.settings.minP,
  repetitionPenalty: defaults.settings.repetitionPenalty,
  presencePenalty: defaults.settings.presencePenalty,
  frequencyPenalty: defaults.settings.frequencyPenalty,
})

/**
 * Strips shared sampling fields, returning only Chat-scoped defaults (`reasoningEffort`,
 * `maxOutputTokens`, `seed`, `stop`), or `Option.none()` when none are customized.
 */
export const chatOnlyModelDefaults = (defaults: ModelDefaults): Option.Option<ModelDefaults> => {
  const hasChatOnly = Option.isSome(defaults.reasoningEffort)
    || Option.isSome(defaults.settings.maxOutputTokens)
    || Option.isSome(defaults.settings.seed)
    || defaults.settings.stop.length > 0
  if (!hasChatOnly) return Option.none()
  return Option.some({
    reasoningEffort: defaults.reasoningEffort,
    settings: {
      ...EMPTY_SAMPLING_DEFAULTS,
      maxOutputTokens: defaults.settings.maxOutputTokens,
      seed: defaults.settings.seed,
      stop: defaults.settings.stop,
    },
  })
}

const mergeSamplingField = (
  existing: SamplingDefaults,
  fallback: SamplingDefaults,
): SamplingDefaults => ({
  temperature: Option.orElse(existing.temperature, () => fallback.temperature),
  topP: Option.orElse(existing.topP, () => fallback.topP),
  topK: Option.orElse(existing.topK, () => fallback.topK),
  minP: Option.orElse(existing.minP, () => fallback.minP),
  repetitionPenalty: Option.orElse(existing.repetitionPenalty, () => fallback.repetitionPenalty),
  presencePenalty: Option.orElse(existing.presencePenalty, () => fallback.presencePenalty),
  frequencyPenalty: Option.orElse(existing.frequencyPenalty, () => fallback.frequencyPenalty),
})

/** The saved entries this version can read; an entry it can't is left in the file and skipped. */
export const readableModelDefaults = (entries: Readonly<Record<string, unknown>>): SavedModelDefaults =>
  Object.fromEntries(
    Object.entries(entries).flatMap(([model, value]) =>
      Option.match(decodeDefaults(value), {
        onNone: () => [],
        onSome: (defaults) => [[model, defaults] as const],
      })
    )
  )

/**
 * Moves any saved chat-model default whose key is an alias (such as a legacy `<base>:<variant>` ID)
 * to the model's canonical ID, keeping an existing canonical entry if both are already present.
 */
export const canonicalizeModelDefaults = (
  entries: Readonly<Record<string, unknown>>,
  models: readonly LocalModel[],
): { readonly entries: Readonly<Record<string, unknown>>; readonly changed: boolean } => {
  let changed = false
  const next: Record<string, unknown> = {}
  for (const [model, value] of Object.entries(entries)) {
    const canonical = canonicalLocalModelId(models, model as ModelId)
    if (canonical !== model) {
      changed = true
      if (!(canonical in entries) && !(canonical in next)) next[canonical] = value
    } else {
      next[model] = value
    }
  }
  return { entries: changed ? next : entries, changed }
}

/**
 * Promotes any legacy per-model sampling fields stored in `chatModelDefaults` into `models.sampling`
 * (without clobbering fields already set in `models.sampling`), strips them from `chatModelDefaults`,
 * and drops `chatModelDefaults` entries that have no remaining chat-only fields. Unreadable entries
 * in `chatModelDefaults` are left untouched.
 */
export const migrateSamplingFromChatModelDefaults = (
  chatEntries: Readonly<Record<string, unknown>>,
  samplingEntries: Readonly<Partial<Record<string, SamplingDefaults>>>,
  models: readonly LocalModel[] = [],
): {
  readonly chatEntries: Readonly<Record<string, unknown>>
  readonly samplingEntries: Readonly<Partial<Record<string, SamplingDefaults>>>
  readonly changed: boolean
} => {
  let changed = false
  const nextChat: Record<string, unknown> = {}
  const nextSampling: Record<string, SamplingDefaults> = {}
  for (const [key, value] of Object.entries(samplingEntries)) {
    if (value !== undefined && !isEmptySamplingDefaults(value)) {
      const canonical = models.length > 0 ? canonicalLocalModelId(models, key as ModelId) : key
      if (canonical !== key) changed = true
      const existing = nextSampling[canonical]
      nextSampling[canonical] = existing ? mergeSamplingField(existing, value) : value
    }
  }

  for (const [rawKey, rawValue] of Object.entries(chatEntries)) {
    const decoded = decodeDefaults(rawValue)
    if (Option.isNone(decoded)) {
      nextChat[rawKey] = rawValue
      continue
    }
    const sampling = extractSamplingDefaults(decoded.value)
    if (isEmptySamplingDefaults(sampling)) {
      nextChat[rawKey] = rawValue
      continue
    }
    changed = true
    const canonical = models.length > 0 ? canonicalLocalModelId(models, rawKey as ModelId) : rawKey
    const existingEntry = Object.entries(nextSampling).find(([id]) => sameModelId(id, canonical))
    if (existingEntry !== undefined) {
      nextSampling[existingEntry[0]] = mergeSamplingField(existingEntry[1], sampling)
    } else {
      nextSampling[canonical] = sampling
    }
    const chatOnly = chatOnlyModelDefaults(decoded.value)
    if (Option.isSome(chatOnly)) {
      nextChat[rawKey] = encodeDefaults(chatOnly.value)
    }
  }

  return {
    chatEntries: changed ? nextChat : chatEntries,
    samplingEntries: changed ? nextSampling : samplingEntries,
    changed,
  }
}

/** Merges Chat-only defaults and shared `models.sampling` into the unified `SavedModelDefaults` view. */
export const combineModelDefaults = (
  chatEntries: Readonly<Record<string, unknown>>,
  samplingEntries: Readonly<Partial<Record<string, SamplingDefaults>>>,
): SavedModelDefaults => {
  const readableChat = readableModelDefaults(chatEntries)
  const merged: Record<string, ModelDefaults> = {}

  for (const [model, defaults] of Object.entries(readableChat)) {
    const sampling = Object.entries(samplingEntries).find(([id]) => sameModelId(id, model))?.[1]
    merged[model] = sampling === undefined
      ? defaults
      : {
          reasoningEffort: defaults.reasoningEffort,
          settings: {
            ...defaults.settings,
            ...sampling,
          },
        }
  }

  for (const [model, sampling] of Object.entries(samplingEntries)) {
    if (sampling === undefined || isEmptySamplingDefaults(sampling)) continue
    const alreadyPresent = Object.keys(merged).some((existing) => sameModelId(existing, model))
    if (alreadyPresent) continue
    merged[model] = {
      reasoningEffort: Option.none(),
      settings: {
        ...emptyChatSettings,
        ...sampling,
      },
    }
  }

  return merged as SavedModelDefaults
}

/**
 * Saved model defaults live in config.json beside the other server settings:
 * - Shared sampling defaults live under `models.sampling` (single owner shared with ICN).
 * - Chat-only defaults (`reasoningEffort`, `maxOutputTokens`, `seed`, `stop`) live under `chatModelDefaults`.
 */
export const ModelDefaultsStoreLive = Layer.scoped(
  ModelDefaultsStore,
  Effect.gen(function* () {
    const fs = yield* FileSystem.FileSystem
    const host = yield* AcnHost
    const changes = yield* AcnChanges
    const localModels = yield* Effect.serviceOption(LocalModels)
    const customModels = yield* Effect.serviceOption(CustomModels)
    const reconciler = yield* Effect.serviceOption(CustomModelReconciler)
    const storage = makeGlobalStorage({ root: host.dataDir })
    const config = yield* makeConfigStorage().pipe(Effect.provideService(GlobalStorage, storage))
    const unwritable = () => new ModelDefaultsFailed({ reason: "unwritable" })

    const readSamplingFromDisk = readStructuredFile(
      storage.paths.configFile,
      MagnitudeConfigSchema.pick("models"),
    ).pipe(
      Effect.provideService(FileSystem.FileSystem, fs),
      Effect.map((result): CustomModelsConfig["sampling"] =>
        result._tag === "Present" && Option.isSome(result.value.models)
          ? result.value.models.value.sampling
          : {},
      ),
      Effect.catchAll(() => Effect.succeed({} as CustomModelsConfig["sampling"])),
    )

    const currentSampling = Option.match(customModels, {
      onNone: () => readSamplingFromDisk,
      onSome: (service) => service.get.pipe(Effect.map((current) => current.sampling)),
    })

    const updateChatEntries = (
      f: (saved: Readonly<Record<string, unknown>>) => Readonly<Record<string, unknown>>,
    ) =>
      config
        .update((current) => ({
          ...current,
          chatModelDefaults: Option.some(f(Option.getOrElse(current.chatModelDefaults, () => ({})))),
        }))
        .pipe(Effect.mapError(unwritable))

    const updateSamplingEntries = (
      f: (current: CustomModelsConfig) => CustomModelsConfig,
    ) =>
      Option.match(customModels, {
        onNone: () =>
          config
            .update((current) => ({
              ...current,
              models: Option.some(f(Option.getOrElse(current.models, () => EMPTY_CUSTOM_MODELS_CONFIG))),
            }))
            .pipe(Effect.mapError(unwritable)),
        onSome: (service) =>
          service.modify((current) => Effect.succeed([undefined, f(current)] as const)).pipe(
            Effect.mapError(unwritable),
            Effect.zipRight(
              Option.match(reconciler, {
                onNone: () => Effect.void,
                onSome: (rec) => rec.push.pipe(Effect.mapError(unwritable)),
              }),
            ),
          ),
      })

    const publishChanged = changes.publish({ operation: Session.listModelDefaults._tag })

    const migrate = (models: readonly LocalModel[]) =>
      readStructuredFile(storage.paths.configFile, MagnitudeConfigSchema.pick("chatModelDefaults")).pipe(
        Effect.provideService(FileSystem.FileSystem, fs),
        Effect.flatMap((result) => {
          if (result._tag !== "Present" || Option.isNone(result.value.chatModelDefaults)) {
            return Effect.void
          }
          const rawChat = result.value.chatModelDefaults.value
          const canonicalized = models.length > 0
            ? canonicalizeModelDefaults(rawChat, models)
            : { entries: rawChat, changed: false }
          return Effect.gen(function* () {
            const sampling = yield* currentSampling
            const migrated = migrateSamplingFromChatModelDefaults(canonicalized.entries, sampling, models)
            if (!canonicalized.changed && !migrated.changed) return
            if (migrated.changed) {
              yield* updateSamplingEntries((current) => ({
                ...current,
                sampling: migrated.samplingEntries,
              }))
            }
            yield* updateChatEntries((saved) => {
              const step1 = models.length > 0 ? canonicalizeModelDefaults(saved, models).entries : saved
              return migrateSamplingFromChatModelDefaults(step1, migrated.samplingEntries, models).chatEntries
            })
            yield* publishChanged
          })
        }),
        Effect.catchAll(() => Effect.void),
      )

    // One-time startup migration for any sampling fields still stored in chatModelDefaults.
    yield* migrate([])

    if (Option.isSome(localModels)) {
      yield* localModels.value.states.pipe(
        Stream.runForEach(({ models }) => migrate(models)),
        Effect.forkScoped,
      )
    }

    return ModelDefaultsStore.of({
      list: readStructuredFile(storage.paths.configFile, MagnitudeConfigSchema.pick("chatModelDefaults")).pipe(
        Effect.provideService(FileSystem.FileSystem, fs),
        Effect.mapError(() => new ModelDefaultsFailed({ reason: "unreadable" })),
        Effect.flatMap((result) =>
          result._tag === "Invalid"
            ? Effect.fail(new ModelDefaultsFailed({ reason: "unreadable" }))
            : Effect.gen(function* () {
                const chatEntries = result._tag === "Missing"
                  ? {}
                  : Option.getOrElse(result.value.chatModelDefaults, () => ({}))
                const samplingEntries = yield* currentSampling
                return combineModelDefaults(chatEntries, samplingEntries)
              })
        ),
      ),

      save: (model, defaults) => Effect.gen(function* () {
        const sampling = extractSamplingDefaults(defaults)
        const chatOnly = chatOnlyModelDefaults(defaults)
        yield* updateSamplingEntries((current) => withSamplingDefaults(current, model, sampling))
        yield* updateChatEntries((saved) => {
          const rest = Object.fromEntries(Object.entries(saved).filter(([id]) => !sameModelId(id, model)))
          return Option.match(chatOnly, {
            onNone: () => rest,
            onSome: (only) => ({ ...rest, [model]: encodeDefaults(only) }),
          })
        })
        yield* publishChanged
      }),

      clear: (model) => Effect.gen(function* () {
        yield* updateSamplingEntries((current) => withSamplingDefaults(current, model, EMPTY_SAMPLING_DEFAULTS))
        yield* updateChatEntries((saved) =>
          Object.fromEntries(Object.entries(saved).filter(([id]) => !sameModelId(id, model)))
        )
        yield* publishChanged
      }),
    })
  })
)

// Keep SAMPLING_DEFAULT_KEYS referenced for callers inspecting shared keys.
export { SAMPLING_DEFAULT_KEYS }

import * as FileSystem from "@effect/platform/FileSystem"
import {
  Context,
  Duration,
  Effect,
  Layer,
  Option,
  Schedule,
  Schema,
  Stream,
  SubscriptionRef,
} from "effect"
import {
  EMPTY_SAMPLING_DEFAULTS,
  isEmptySamplingDefaults,
  LocalModelMutationFailed,
  ModelIdSchema,
  parseModelId,
  sameModelId,
  type AutomaticModelLocationKind,
  type ContextChoice,
  type DrafterChoice,
  type HuggingFaceFormModelId,
  type DrafterReference,
  type ModelId,
  type SamplingDefaults,
  type VisionChoice,
} from "@magnitudedev/acn-protocol"
import {
  CustomModelsConfigSchema,
  EMPTY_CUSTOM_MODELS_CONFIG,
  GlobalStorage,
  MagnitudeConfigSchema,
  MagnitudeStorage,
  type AddedModelSetting,
  type CustomModelsConfig,
  type DrafterSetting,
  type ModelLocationName,
} from "@magnitudedev/storage"
import type * as Native from "@magnitudedev/icn-protocol/schemas"
import { nativeDrafterReference } from "./drafter-references"
import type { ResolvedAutomaticLocation } from "./icn/discovery-roots"

/**
 * Every user choice about local models, persisted under `models` in config.json. `modify` is a
 * serialized read-modify-write: `f` sees the latest saved choices and returns its result with the next ones.
 */
export interface CustomModelsApi {
  readonly get: Effect.Effect<CustomModelsConfig>
  readonly changes: Stream.Stream<CustomModelsConfig>
  readonly modify: <A, E>(
    f: (current: CustomModelsConfig) => Effect.Effect<readonly [A, CustomModelsConfig], E>,
  ) => Effect.Effect<A, E | LocalModelMutationFailed>
}
export class CustomModels extends Context.Tag("CustomModels")<CustomModels, CustomModelsApi>() {}

const fromConfig = (models: Option.Option<CustomModelsConfig>) => Option.getOrElse(models, () => EMPTY_CUSTOM_MODELS_CONFIG)

const saveFailed = new LocalModelMutationFailed({
  code: "custom_models_save_failed",
  message: "Your model choices could not be saved. Check access to the Magnitude configuration and try again.",
  retryable: true,
})

export const CustomModelsLive: Layer.Layer<
  CustomModels,
  never,
  MagnitudeStorage | GlobalStorage | FileSystem.FileSystem
> = Layer.scoped(CustomModels, Effect.gen(function* () {
  const storage = yield* MagnitudeStorage
  const globalStorage = yield* GlobalStorage
  const fs = yield* FileSystem.FileSystem
  const initial = yield* storage.config.load().pipe(
    Effect.map((config) => fromConfig(config.models)),
    Effect.catchAll((error) => Effect.logWarning("Unable to load local model choices").pipe(
      Effect.annotateLogs({ error: String(error).slice(0, 1_000) }),
      Effect.as(EMPTY_CUSTOM_MODELS_CONFIG),
    )),
  )
  const state = yield* SubscriptionRef.make(initial)
  const writes = yield* Effect.makeSemaphore(1)
  const equivalent = Schema.equivalence(CustomModelsConfigSchema)
  const publish = (next: CustomModelsConfig) => SubscriptionRef.get(state).pipe(
    Effect.flatMap((current) => equivalent(current, next) ? Effect.void : SubscriptionRef.set(state, next)),
  )

  // A hand edit of config.json applies without a restart; an invalid edit keeps the last good choices.
  const observe = fs.readFileString(globalStorage.paths.configFile).pipe(
    Effect.flatMap((text) => Schema.decodeUnknown(Schema.parseJson(MagnitudeConfigSchema), { onExcessProperty: "preserve" })(text)),
    Effect.map((config) => Option.some(fromConfig(config.models))),
    Effect.catchAll((error) => Effect.succeed(
      error._tag === "SystemError" && error.reason === "NotFound" ? Option.some(EMPTY_CUSTOM_MODELS_CONFIG) : Option.none(),
    )),
    Effect.flatMap(Option.match({ onNone: () => Effect.void, onSome: publish })),
  )
  yield* writes.withPermits(1)(observe).pipe(
    Effect.repeat(Schedule.spaced(Duration.seconds(1))),
    Effect.catchAllCause((cause) => Effect.logError("Local model configuration observer stopped").pipe(
      Effect.annotateLogs({ cause: String(cause).slice(0, 1_000) }),
    )),
    Effect.forkScoped,
  )

  return CustomModels.of({
    get: SubscriptionRef.get(state),
    changes: state.changes,
    modify: (f) => writes.withPermits(1)(Effect.gen(function* () {
      const current = yield* SubscriptionRef.get(state)
      const [result, next] = yield* f(current)
      if (!equivalent(current, next)) {
        yield* storage.config.update((config) => ({ ...config, models: Option.some(next) })).pipe(
          Effect.mapError(() => saveFailed),
        )
        yield* SubscriptionRef.set(state, next)
      }
      return result
    })),
  })
}))

const locationNames: Readonly<Record<AutomaticModelLocationKind, ModelLocationName>> = {
  HuggingFaceCache: "huggingface",
  LmStudio: "lmstudio",
  LlamaCpp: "llamacpp",
  Ollama: "ollama",
}

/** Whether an automatic location is scanned; one config.json doesn't mention is. */
export const locationEnabled = (config: CustomModelsConfig, kind: AutomaticModelLocationKind): boolean =>
  config.locations[locationNames[kind]] !== false

/** Turns an automatic location on or off; on is written by leaving it out. */
export const withLocationEnabled = (
  config: CustomModelsConfig,
  kind: AutomaticModelLocationKind,
  enabled: boolean,
): CustomModelsConfig => {
  const { [locationNames[kind]]: _, ...others } = config.locations
  return { ...config, locations: enabled ? others : { ...others, [locationNames[kind]]: false } }
}

/** The added model with this ID, and the key it is stored under. */
export const addedModel = (
  config: CustomModelsConfig,
  modelId: ModelId,
): Option.Option<readonly [HuggingFaceFormModelId, AddedModelSetting]> => Option.fromNullable(
  Object.entries(config.added).find(([id]) => id === modelId) as readonly [HuggingFaceFormModelId, AddedModelSetting] | undefined,
)

/** The drafter choice stored for a model, under its ID with any `local:` label. */
export const configuredDrafter = (config: CustomModelsConfig, modelId: ModelId): Option.Option<DrafterSetting> =>
  Option.fromNullable(Object.entries(config.drafters).find(([id]) => sameModelId(id, modelId))?.[1])

/** The reference a drafter setting names; `"none"` or an unmigrated legacy alias names none. */
export const drafterSettingReference = (setting: DrafterSetting): Option.Option<DrafterReference> => {
  switch (setting._tag) {
    case "None":
    case "LegacyAlias":
      return Option.none()
    case "BuiltIn": return Option.some({ _tag: "Embedded" })
    case "HuggingFace": return Option.some({
      _tag: "HuggingFace",
      repository: setting.repository,
      commit: setting.revision,
      path: setting.path,
    })
    case "Local": return Option.some({ _tag: "Local", path: setting.path })
  }
}

/** How config.json spells the choice of a drafter reference, or of none. */
export const drafterSetting = (reference: Option.Option<DrafterReference>): DrafterSetting => Option.match(reference, {
  onNone: (): DrafterSetting => ({ _tag: "None" }),
  onSome: (value): DrafterSetting => {
    switch (value._tag) {
      case "Embedded": return { _tag: "BuiltIn" }
      case "HuggingFace": return {
        _tag: "HuggingFace",
        repository: value.repository,
        path: value.path,
        revision: value.commit,
      }
      case "Local": return { _tag: "Local", path: value.path }
    }
  },
})

/** A model's drafter choice as clients see it: automatic when config.json names none (or an unresolved legacy alias). */
export const configuredDrafterChoice = (config: CustomModelsConfig, modelId: ModelId): DrafterChoice => Option.match(
  configuredDrafter(config, modelId),
  {
    onNone: (): DrafterChoice => ({ _tag: "Auto" }),
    onSome: (setting): DrafterChoice => setting._tag === "LegacyAlias"
      ? { _tag: "Auto" }
      : Option.match(drafterSettingReference(setting), {
          onNone: (): DrafterChoice => ({ _tag: "None" }),
          onSome: (reference): DrafterChoice => ({ _tag: "Reference", reference }),
        }),
  },
)

/** Stores a model's drafter choice; automatic is stored by leaving it out. */
export const withDrafterChoice = (
  config: CustomModelsConfig,
  modelId: ModelId,
  choice: DrafterChoice,
): CustomModelsConfig => {
  const drafters = Object.fromEntries(Object.entries(config.drafters).filter(([id]) => !sameModelId(id, modelId)))
  return {
    ...config,
    drafters: choice._tag === "Auto" ? drafters : {
      ...drafters,
      [modelId]: drafterSetting(choice._tag === "None" ? Option.none() : Option.some(choice.reference)),
    },
  }
}

/** A model's context choice as clients see it: automatic when config.json names none. */
export const configuredContextChoice = (config: CustomModelsConfig, modelId: ModelId): ContextChoice => {
  const tokens = Object.entries(config.contexts).find(([id]) => sameModelId(id, modelId))?.[1]
  return tokens === undefined ? { _tag: "Auto" } : { _tag: "Fixed", tokens }
}

/** Stores a model's context choice; automatic is stored by leaving it out. */
export const withContextChoice = (
  config: CustomModelsConfig,
  modelId: ModelId,
  choice: ContextChoice,
): CustomModelsConfig => {
  const contexts = Object.fromEntries(Object.entries(config.contexts).filter(([id]) => !sameModelId(id, modelId)))
  return {
    ...config,
    contexts: choice._tag === "Auto" ? contexts : { ...contexts, [modelId]: choice.tokens },
  }
}

/** A model's vision choice as clients see it: automatic when config.json omits it or sets true. */
export const configuredVisionChoice = (config: CustomModelsConfig, modelId: ModelId): VisionChoice => {
  const enabled = Object.entries(config.vision).find(([id]) => sameModelId(id, modelId))?.[1]
  return enabled === false ? { _tag: "Disabled" } : { _tag: "Auto" }
}

/** Stores a model's vision choice; automatic (enabled) is stored by leaving it out. */
export const withVisionChoice = (
  config: CustomModelsConfig,
  modelId: ModelId,
  choice: VisionChoice,
): CustomModelsConfig => {
  const vision = Object.fromEntries(Object.entries(config.vision).filter(([id]) => !sameModelId(id, modelId)))
  return {
    ...config,
    vision: choice._tag === "Auto" ? vision : { ...vision, [modelId]: false },
  }
}

/** A model's configured per-model sampling defaults, or all-empty when unset. */
export const configuredSamplingDefaults = (
  config: CustomModelsConfig,
  modelId: string,
): SamplingDefaults => {
  const found = Object.entries(config.sampling).find(([id]) => sameModelId(id, modelId))?.[1]
  return found ?? EMPTY_SAMPLING_DEFAULTS
}

/** Stores a model's shared sampling defaults; all-default is stored by leaving the model out. */
export const withSamplingDefaults = (
  config: CustomModelsConfig,
  modelId: string,
  sampling: SamplingDefaults,
): CustomModelsConfig => {
  const entries = Object.fromEntries(Object.entries(config.sampling).filter(([id]) => !sameModelId(id, modelId)))
  return {
    ...config,
    sampling: isEmptySamplingDefaults(sampling) ? entries : { ...entries, [modelId]: sampling },
  }
}

export const withImageTokens = (
  config: CustomModelsConfig,
  modelId: ModelId,
  tokens: Option.Option<number>,
): CustomModelsConfig => {
  const imageTokens = Object.fromEntries(Object.entries(config.imageTokens).filter(([id]) => !sameModelId(id, modelId)))
  return {
    ...config,
    imageTokens: Option.match(tokens, {
      onNone: () => imageTokens,
      onSome: (bound) => ({ ...imageTokens, [modelId]: bound }),
    }),
  }
}

/** Whether a model is hidden, by its ID with any `local:` label. */
export const isHidden = (config: CustomModelsConfig, modelId: ModelId): boolean =>
  config.hidden.some((hidden) => sameModelId(hidden, modelId))

/**
 * One-time boundary migration of stored references in `config.json`:
 * - Legacy `<base>:<variant>` IDs in `hidden` and `drafters` keys become canonical `hf:`/`local:` IDs.
 * - Legacy `DrafterSetting::LegacyAlias` entries become direct `HuggingFace` drafter references via
 *   `canonicalDrafter` (populated from `ExploreResponse.legacyDrafterAliases`).
 * - Drafter choices on recommended models are preserved (every model can customize its drafter).
 */
export const withCanonicalReferences = (
  config: CustomModelsConfig,
  canonical: (modelId: string) => Option.Option<ModelId>,
  canonicalDrafter: (alias: string) => Option.Option<DrafterReference> = () => Option.none(),
): CustomModelsConfig => {
  const hidden = [...new Set(config.hidden.flatMap((id) => Option.toArray(canonical(id))))]
  const drafters = Object.entries(config.drafters).flatMap(([id, setting]) => {
    if (setting === undefined) return []
    const renamed = canonical(id)
    if (Option.isNone(renamed)) return []
    if (setting._tag === "LegacyAlias") {
      const migrated = canonicalDrafter(setting.alias)
      return Option.isSome(migrated)
        ? [[renamed.value, drafterSetting(Option.some(migrated.value))] as const]
        : []
    }
    return [[renamed.value, setting] as const]
  })
  const renamedTokens = (entries: Readonly<Record<string, number | undefined>>) =>
    Object.fromEntries(Object.entries(entries).flatMap(([id, tokens]) => {
      if (tokens === undefined) return []
      const renamed = canonical(id)
      return Option.isSome(renamed) ? [[renamed.value, tokens] as const] : []
    }))
  const sampling = Object.entries(config.sampling).flatMap(([id, defaults]) => {
    if (defaults === undefined || isEmptySamplingDefaults(defaults)) return []
    const renamed = canonical(id)
    return Option.isSome(renamed) ? [[renamed.value, defaults] as const] : []
  })
  const vision = Object.entries(config.vision).flatMap(([id, enabled]) => {
    if (enabled !== false) return []
    const renamed = canonical(id)
    return Option.isSome(renamed) ? [[renamed.value, false] as const] : []
  })
  return {
    ...config,
    hidden,
    drafters: Object.fromEntries(drafters),
    contexts: renamedTokens(config.contexts),
    sampling: Object.fromEntries(sampling),
    vision: Object.fromEntries(vision),
    imageTokens: renamedTokens(config.imageTokens),
  }
}

const isCanonicalModelId = Schema.is(ModelIdSchema)

/**
 * The whole snapshot ICN receives, converted from config.json's choices. Unmigrated legacy entries
 * are filtered out here until startup migration rewrites `config.json` to canonical IDs.
 */
export const localModelsConfiguration = (
  config: CustomModelsConfig,
  locations: readonly ResolvedAutomaticLocation[],
): Native.LocalModelsConfiguration => ({
  roots: [
    ...locations.flatMap((location) => location.paths.map(({ path }): Native.ModelRoot => ({
      kind: location.kind,
      path,
      enabled: locationEnabled(config, location.kind),
    }))),
    ...config.paths.map((path): Native.ModelRoot => ({ kind: "Folder", path, enabled: true })),
  ],
  added: Object.entries(config.added).flatMap(([modelId, added]): readonly Native.AddedModel[] => {
    if (!isCanonicalModelId(modelId)) return []
    const identity = parseModelId(modelId)
    return identity._tag === "HuggingFace" && added !== undefined ? [{
      repository: identity.repositoryId,
      path: identity.artifactSelector,
      revision: added.revision,
      projector: added.projector,
    }] : []
  }),
  hidden: config.hidden.filter(isCanonicalModelId),
  drafters: Object.entries(config.drafters).flatMap(([modelId, setting]): readonly Native.DrafterAttachment[] => {
    if (setting === undefined || setting._tag === "LegacyAlias" || !isCanonicalModelId(modelId)) return []
    return [{
      modelId,
      drafter: Option.match(drafterSettingReference(setting), {
        onNone: (): Native.DrafterChoice => ({ _tag: "None" }),
        onSome: (reference): Native.DrafterChoice => ({ _tag: "Reference", reference: nativeDrafterReference(reference) }),
      }),
    }]
  }),
  contexts: Option.some(Object.entries(config.contexts).flatMap(([modelId, tokens]): readonly Native.ContextAttachment[] =>
    tokens !== undefined && isCanonicalModelId(modelId)
      ? [{ modelId, context: { _tag: "Fixed", tokens } }]
      : [],
  )),
  vision: Option.some(Object.entries(config.vision).flatMap(([modelId, enabled]): readonly Native.VisionAttachment[] =>
    enabled === false && isCanonicalModelId(modelId)
      ? [{ modelId, vision: { _tag: "Disabled" } }]
      : [],
  )),
  sampling: Option.some(Object.entries(config.sampling).flatMap(([modelId, sampling]): readonly Native.SamplingAttachment[] =>
    sampling !== undefined && !isEmptySamplingDefaults(sampling) && isCanonicalModelId(modelId)
      ? [{
          modelId,
          sampling: {
            temperature: sampling.temperature,
            topP: sampling.topP,
            topK: sampling.topK,
            minP: sampling.minP,
            repetitionPenalty: sampling.repetitionPenalty,
            presencePenalty: sampling.presencePenalty,
            frequencyPenalty: sampling.frequencyPenalty,
          },
        }]
      : [],
  )),
  imageTokens: Option.some(Object.entries(config.imageTokens).flatMap(([modelId, tokens]): readonly Native.ImageTokensAttachment[] =>
    tokens !== undefined && isCanonicalModelId(modelId) ? [{ modelId, tokens }] : [],
  )),
})

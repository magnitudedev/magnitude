import { FileSystem } from "@effect/platform"
import { Context, Effect, Layer, Option, Schema, Stream } from "effect"
import {
  canonicalLocalModelId,
  ModelDefaults,
  ModelDefaultsFailed,
  Session,
  type LocalModel,
  type ModelId,
  type SavedModelDefaults,
  type ServingModelId,
} from "@magnitudedev/acn-protocol"
import {
  GlobalStorage,
  MagnitudeConfigSchema,
  makeConfigStorage,
  makeGlobalStorage,
  readStructuredFile,
} from "@magnitudedev/storage"
import { AcnChanges } from "./changes"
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

/** Saved model defaults live in config.json beside the other server settings. */
export const ModelDefaultsStoreLive = Layer.scoped(
  ModelDefaultsStore,
  Effect.gen(function* () {
    const fs = yield* FileSystem.FileSystem
    const host = yield* AcnHost
    const changes = yield* AcnChanges
    const localModels = yield* Effect.serviceOption(LocalModels)
    const storage = makeGlobalStorage({ root: host.dataDir })
    const config = yield* makeConfigStorage().pipe(Effect.provideService(GlobalStorage, storage))
    const unwritable = () => new ModelDefaultsFailed({ reason: "unwritable" })
    const update = (f: (saved: Readonly<Record<string, unknown>>) => Readonly<Record<string, unknown>>) =>
      config
        .update((current) => ({
          ...current,
          chatModelDefaults: Option.some(f(Option.getOrElse(current.chatModelDefaults, () => ({})))),
        }))
        .pipe(
          Effect.mapError(unwritable),
          Effect.zipRight(changes.publish({ operation: Session.listModelDefaults._tag }))
        )

    if (Option.isSome(localModels)) {
      const migrate = (models: readonly LocalModel[]) =>
        readStructuredFile(storage.paths.configFile, MagnitudeConfigSchema.pick("chatModelDefaults")).pipe(
          Effect.provideService(FileSystem.FileSystem, fs),
          Effect.flatMap((result) => {
            if (result._tag !== "Present" || Option.isNone(result.value.chatModelDefaults)) return Effect.void
            const { changed } = canonicalizeModelDefaults(result.value.chatModelDefaults.value, models)
            if (!changed) return Effect.void
            return update((saved) => canonicalizeModelDefaults(saved, models).entries)
          }),
          Effect.catchAll(() => Effect.void),
        )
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
            : Effect.succeed(
                result._tag === "Missing"
                  ? {}
                  : Option.match(result.value.chatModelDefaults, {
                      onNone: () => ({}),
                      onSome: readableModelDefaults,
                    })
              )
        )
      ),
      save: (model, defaults) => update((saved) => ({ ...saved, [model]: encodeDefaults(defaults) })),
      clear: (model) =>
        update(({ [model]: _, ...rest }) => rest),
    })
  })
)

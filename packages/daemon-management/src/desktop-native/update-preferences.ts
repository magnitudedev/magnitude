import { FileSystem } from "@effect/platform"
import { GlobalStorage, makeGlobalStorage, makeConfigStorage, MagnitudeConfigSchema, readStructuredFile } from "@magnitudedev/storage"
import { Context, Effect, Option, Schema } from "effect"

export class UpdatePreferencesFailed extends Schema.TaggedError<UpdatePreferencesFailed>()("UpdatePreferencesFailed", {
  message: Schema.String,
}) {}

export interface UpdatePreference {
  readonly autoDownload: boolean
  readonly pinnedVersion: Option.Option<string>
}

export interface UpdatePreferences {
  readonly read: Effect.Effect<UpdatePreference, UpdatePreferencesFailed>
  readonly write: (autoDownload: boolean) => Effect.Effect<void, UpdatePreferencesFailed>
  readonly writePinnedVersion: (version: Option.Option<string>, options?: { readonly disableAutoDownload?: boolean }) => Effect.Effect<void, UpdatePreferencesFailed>
}
export const UpdatePreferences = Context.GenericTag<UpdatePreferences>("@magnitudedev/daemon-management/UpdatePreferences")

/** The application owns the preference, using the same canonical config schema and atomic writer as other settings. */
export const makeUpdatePreferences = (clientDataDirectory: string) => Effect.gen(function* () {
  const fs = yield* FileSystem.FileSystem
  const storage = makeGlobalStorage({ root: clientDataDirectory })
  const config = yield* makeConfigStorage().pipe(Effect.provideService(GlobalStorage, storage))
  return UpdatePreferences.of({
    read: readStructuredFile(storage.paths.configFile, MagnitudeConfigSchema.pick("autoDownloadUpdates", "pinnedVersion")).pipe(
      Effect.provideService(FileSystem.FileSystem, fs),
      Effect.flatMap(result => result._tag === "Invalid" ? Effect.fail(result.error)
        : Effect.succeed<UpdatePreference>(result._tag === "Missing"
          ? { autoDownload: true, pinnedVersion: Option.none() }
          : {
              autoDownload: Option.getOrElse(result.value.autoDownloadUpdates, () => true),
              pinnedVersion: result.value.pinnedVersion,
            })),
      Effect.mapError(() => new UpdatePreferencesFailed({ message: "Update preferences could not be read. Automatic downloads are paused." })),
    ),
    write: enabled => config.update(current => ({ ...current, autoDownloadUpdates: Option.some(enabled) })).pipe(
      Effect.asVoid,
      Effect.mapError(() => new UpdatePreferencesFailed({ message: "Update preferences could not be saved." })),
    ),
    writePinnedVersion: (version, options) => config.update(current => ({
      ...current,
      pinnedVersion: version,
      ...(options?.disableAutoDownload ? { autoDownloadUpdates: Option.some(false) } : {}),
    })).pipe(
      Effect.asVoid,
      Effect.mapError(() => new UpdatePreferencesFailed({ message: "Update version pin could not be saved." })),
    ),
  })
})

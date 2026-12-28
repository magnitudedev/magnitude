import { FileSystem } from "@effect/platform"
import { GlobalStorage, makeGlobalStorage, makeConfigStorage, MagnitudeConfigSchema, readStructuredFile } from "@magnitudedev/storage"
import { DEFAULT_UI_ZOOM, snapUiZoom, type UiZoom } from "@magnitudedev/sdk/desktop-host"
import { Context, Effect, Option, Schema } from "effect"

export class UiZoomPreferencesFailed extends Schema.TaggedError<UiZoomPreferencesFailed>()("UiZoomPreferencesFailed", {
  message: Schema.String,
}) {}

export interface UiZoomPreferences {
  readonly read: Effect.Effect<UiZoom, UiZoomPreferencesFailed>
  readonly write: (zoom: UiZoom) => Effect.Effect<void, UiZoomPreferencesFailed>
}
export const UiZoomPreferences = Context.GenericTag<UiZoomPreferences>("desktop/UiZoomPreferences")

export const makeUiZoomPreferences = (clientDataDirectory: string) => Effect.gen(function* () {
  const fs = yield* FileSystem.FileSystem
  const storage = makeGlobalStorage({ root: clientDataDirectory })
  const config = yield* makeConfigStorage().pipe(Effect.provideService(GlobalStorage, storage))
  return UiZoomPreferences.of({
    read: readStructuredFile(storage.paths.configFile, MagnitudeConfigSchema.pick("uiZoom")).pipe(
      Effect.provideService(FileSystem.FileSystem, fs),
      Effect.flatMap(result => result._tag === "Invalid" ? Effect.fail(result.error)
        : Effect.succeed(result._tag === "Missing" ? DEFAULT_UI_ZOOM : Option.getOrElse(result.value.uiZoom, () => DEFAULT_UI_ZOOM))),
      Effect.mapError(() => new UiZoomPreferencesFailed({ message: "The saved interface zoom could not be read. Using 100%." })),
    ),
    write: zoom => config.update(current => ({ ...current, uiZoom: Option.some(snapUiZoom(zoom)) })).pipe(
      Effect.asVoid,
      Effect.mapError(() => new UiZoomPreferencesFailed({ message: "Interface zoom could not be saved. Check access to the Magnitude configuration and try again." })),
    ),
  })
})

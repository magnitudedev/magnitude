import { createRequire } from "node:module"
import { Data, Effect, Option } from "effect"
import { MODEL_TRAY_PHASES, type ModelTrayStatus } from "@magnitudedev/client-common"

class MacTrayUnavailable extends Data.TaggedError("MacTrayUnavailable")<{ readonly message: string }> {}

/**
 * AppKit owns both native panels that can outlive the main window and the live tray status row.
 */
export interface MacTray {
  readonly setMainWindowOpen: (open: boolean) => void
  /** The next menu built carries the row at `index`. */
  readonly expect: (index: number) => void
  readonly present: (status: typeof ModelTrayStatus.Type) => void
}

interface MacTrayBindings {
  readonly setMainWindowOpen: (open: boolean) => void
  readonly configureTrayStatus: (phases: ReadonlyArray<string>) => void
  readonly expectTrayStatus: (index: number) => void
  readonly updateTrayStatus: (model: string, phase: string, fraction: number | null, text: string | null) => void
}

/** Without the native addon the tray still has its ordinary Electron menu. */
export const loadMacTray = (addonPath: string): Effect.Effect<Option.Option<MacTray>> =>
  process.platform !== "darwin" ? Effect.succeed(Option.none()) : Effect.try({
    try: () => {
      const bindings = createRequire(import.meta.url)(addonPath) as MacTrayBindings
      bindings.configureTrayStatus(MODEL_TRAY_PHASES)
      return Option.some<MacTray>({
        setMainWindowOpen: bindings.setMainWindowOpen,
        expect: index => bindings.expectTrayStatus(index),
        present: ({ model, phase, detail }) => {
          switch (detail._tag) {
            case "Working": return bindings.updateTrayStatus(model, phase, null, null)
            case "Progress": return bindings.updateTrayStatus(model, phase, detail.fraction, null)
            case "Memory": return bindings.updateTrayStatus(model, phase, null, detail.text)
          }
        },
      })
    },
    catch: error => new MacTrayUnavailable({ message: String(error) }),
  }).pipe(Effect.catchTag("MacTrayUnavailable", error =>
    Effect.logWarning(`The native macOS tray addon is unavailable: ${error.message}`).pipe(Effect.as(Option.none()))))

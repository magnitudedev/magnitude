import { Context, Schema, type Effect, type Option, type Stream } from "effect"
import type { AccentPreference, AppearancePreference, ApplicationSnapshot, UiZoom } from "@magnitudedev/sdk/desktop-host"
import type { HostAction, HostNotification, ModelTrayPresentation, QuitFailureDecision } from "./contracts"

export class ApplicationHostFailed extends Schema.TaggedError<ApplicationHostFailed>()("ApplicationHostFailed", {
  message: Schema.String,
}) {}

/** Window chrome of a native application window. */
export interface HostWindow {
  readonly platform: string
}

/** Where the viewer's theme and accent color are kept: Electron main, or the browser. */
export interface HostAppearance {
  readonly read: Effect.Effect<AppearancePreference, ApplicationHostFailed>
  readonly save: (preference: AppearancePreference) => Effect.Effect<void, ApplicationHostFailed>
  readonly readAccent: Effect.Effect<AccentPreference, ApplicationHostFailed>
  readonly saveAccent: (accent: AccentPreference) => Effect.Effect<void, ApplicationHostFailed>
}

/** Desktop interface zoom factor, owned by Electron main and kept in sync with menu shortcuts. */
export interface HostZoom {
  readonly read: Effect.Effect<UiZoom, ApplicationHostFailed>
  readonly save: (zoom: UiZoom) => Effect.Effect<UiZoom, ApplicationHostFailed>
  readonly changes: Stream.Stream<UiZoom, ApplicationHostFailed>
}

/** What the native open dialog chooses: one folder. */
export interface HostOpenPathRequest {
  readonly title: string
  readonly defaultPath: Option.Option<string>
}

/** The native shell around the window: tray, menus, the native open dialog, and requests raised by Electron main. */
export interface HostShell {
  readonly actions: Stream.Stream<HostAction, ApplicationHostFailed>
  readonly presentModel: (value: typeof ModelTrayPresentation.Type) => Effect.Effect<void, ApplicationHostFailed>
  readonly resolveQuitFailure: (decision: QuitFailureDecision) => Effect.Effect<void, ApplicationHostFailed>
  readonly retryService: Effect.Effect<void, ApplicationHostFailed>
  readonly chooseOpenPath: (request: HostOpenPathRequest) => Effect.Effect<Option.Option<string>, ApplicationHostFailed>
  readonly showNotification: (notification: HostNotification) => Effect.Effect<void, ApplicationHostFailed>
  /** The desktop owner's own view of the service and tray, available even when ACN is down. */
  readonly application: Stream.Stream<ApplicationSnapshot, ApplicationHostFailed>
}

/**
 * What the machine showing the UI provides. Electron provides every group; a browser provides only
 * viewer preferences. Pages show a control when its capability is present. Everything about the machine
 * running Magnitude, including its owner, comes from ACN instead.
 */
export interface ApplicationHost {
  readonly window: Option.Option<HostWindow>
  readonly appearance: HostAppearance
  readonly zoom: Option.Option<HostZoom>
  readonly shell: Option.Option<HostShell>
}
export const ApplicationHost = Context.GenericTag<ApplicationHost>("client/ApplicationHost")

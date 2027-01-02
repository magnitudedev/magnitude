import { Option } from "effect"
import type { UiLocale } from "@magnitudedev/client-common/application/contracts"
import { nativeText, knownNativeText } from "./native-i18n"
import type { OwnedServiceState } from "@magnitudedev/sdk/desktop-host"
import { formatModelLoadPercentage, type ApplicationPage, type ModelTrayPresentation } from "@magnitudedev/client-common"

/** The id of the model line when it shows an active model: the item a native row replaces. */
export const MODEL_STATUS_ITEM = "model-status"

interface TrayActions {
  readonly open: (page?: ApplicationPage) => void
  readonly stopModel: () => void
  readonly quit: () => void
  readonly restartUpdate: () => void
}
export const buildTrayMenu = (state: {
  readonly service: OwnedServiceState["_tag"] | "Unknown"
  readonly model: typeof ModelTrayPresentation.Type
  readonly updateReady: boolean
}, actions: TrayActions, locale: UiLocale = "en") => [
  { label: nativeText(locale, state.service === "Ready" ? "Service running" : state.service === "Failed" || state.service === "CleanupFailed" ? "Service needs attention" : (state.service === "Stopping" || state.service === "Stopped") ? "Stopping Magnitude…" : "Service starting…"), enabled: false },
  state.service === "Ready"
    ? { ...(state.model.status._tag === "Some" ? { id: MODEL_STATUS_ITEM } : {}), label: locale === "ko" && Option.isSome(state.model.status) ? [state.model.status.value.model, knownNativeText(locale, state.model.status.value.phase), ...(state.model.status.value.detail._tag === "Memory" ? [state.model.status.value.detail.text] : state.model.status.value.detail._tag === "Progress" ? [formatModelLoadPercentage(state.model.status.value.detail.fraction)] : [])].join(" · ") : knownNativeText(locale, state.model.label), enabled: false }
    : { label: nativeText(locale, "Model status unavailable"), enabled: false },
  { type: "separator" as const },
  { label: nativeText(locale, "Open Magnitude"), click: () => actions.open() },
  { label: nativeText(locale, "Models"), click: () => actions.open("models") },
  { label: nativeText(locale, "Settings"), click: () => actions.open("settings") },
  ...(state.service === "Ready" && state.model.canStop ? [{ label: nativeText(locale, "Stop Model"), click: actions.stopModel }] : []),
  { type: "separator" as const },
  ...(state.updateReady ? [{ label: nativeText(locale, "Restart to Update"), click: actions.restartUpdate }] : []),
  { label: nativeText(locale, "Quit Magnitude"), click: actions.quit },
]

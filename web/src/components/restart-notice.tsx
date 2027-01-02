import { useUiText, translateUi, type UiTranslator } from "../i18n/draft"
import type { ReactNode } from "react"
import { Array, Option } from "effect"
import type { NetworkAccessSettings } from "@magnitudedev/sdk"
import { ErrorNotice, NoticeAction } from "./error-notice"

type NetworkReach = Pick<NetworkAccessSettings, "enabled" | "bind" | "reachableAddresses">

/** The address to give other devices: one the running service listens on, never one only saved for the next start. */
export const reachableAt = (settings: NetworkReach): Option.Option<string> => !settings.enabled ? Option.none()
  : Option.orElse(Option.filter(settings.bind, bind => settings.reachableAddresses.includes(bind)), () => Array.head(settings.reachableAddresses))

/** Heading for a network-access warning banner, matching whether the problem is TLS or the bound address. */
export const networkWarningTitle = (warning: string, trUi: UiTranslator = (source, params) => translateUi("en", source, params)): string =>
  warning.includes("network.tls")
    ? trUi("Network TLS couldn’t be used")
    : trUi("The saved network address couldn’t be used")

/** Why a restart is needed, from what the service serves now against what is saved. */
export const restartReason = (pending: { readonly storage: boolean; readonly network: Option.Option<NetworkReach> }, trUi: UiTranslator = (source, params) => translateUi("en", source, params)): string => {
  if (pending.storage) return Option.isSome(pending.network) ? trUi("Magnitude is still using the previous model folder and network settings.") : trUi("Magnitude is still using the previous model folder.")
  const network = Option.getOrUndefined(pending.network)
  if (network?.enabled && network.reachableAddresses.length === 0) return trUi("Network access starts when Magnitude restarts. Until then, only this computer can connect.")
  if (network && !network.enabled && network.reachableAddresses.length > 0) return trUi("Other devices can still connect until Magnitude restarts.")
  return trUi("Magnitude is still using the previous network settings.")
}

/** Presentation only, and placed in the flow of whatever shows it, so it never covers other content. */
export function RestartNotice({ reason, canRestart, failed, restarting, onRestart, children }: {
  readonly reason: string
  readonly canRestart: boolean
  readonly failed: boolean
  readonly restarting: boolean
  readonly onRestart: () => void
  readonly children?: ReactNode
}) {
  const trUi = useUiText()
  return <ErrorNotice severity={failed ? "error" : "info"}
    title={failed ? trUi("Magnitude couldn’t restart") : trUi("Restart to apply your changes")}
    description={canRestart ? reason : trUi("{reason} Restart the Magnitude server to apply them.", { reason })}
    actions={canRestart ? <NoticeAction disabled={restarting} onClick={onRestart}>{trUi("Restart Magnitude")}</NoticeAction> : undefined}>
    {children}
  </ErrorNotice>
}

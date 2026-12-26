import { Effect } from "effect"
import { HostError, type HostNotification } from "./desktop-rpc"

export interface NativeNotificationLike {
  readonly on: (event: "click", listener: () => void) => unknown
  readonly show: () => void
}

export interface DesktopNotificationDriver {
  readonly isSupported: () => boolean
  readonly create: (options: { readonly title: string; readonly body: string }) => NativeNotificationLike
  readonly onClick: () => void
}

/** ShowNotification for Electron main: posts a native OS notification and raises Magnitude on click. */
export const showDesktopNotification = (driver: DesktopNotificationDriver) =>
  (request: HostNotification): Effect.Effect<Record<string, never>, HostError> =>
    Effect.try({
      try: () => {
        if (!driver.isSupported()) return {}
        const notification = driver.create({ title: request.title, body: request.body })
        notification.on("click", driver.onClick)
        notification.show()
        return {}
      },
      catch: () => new HostError({ message: "Magnitude could not display a desktop notification." }),
    })

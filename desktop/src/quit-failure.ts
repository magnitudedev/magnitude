import type { MessageBoxOptions, MessageBoxReturnValue } from "electron"
import { Effect, Queue } from "effect"
import type { QuitFailureDecision } from "@magnitudedev/client-common/application/contracts"

/** The native fallback, used only when no window exists to show the app's own dialog. */
export const nativeQuitFailureDecision = (showDialog: (options: MessageBoxOptions) => Promise<MessageBoxReturnValue>) =>
  Effect.tryPromise(() => showDialog({
    type: "warning",
    title: "Magnitude could not finish quitting",
    message: "Background processes could not be confirmed stopped.",
    detail: "Retry Quit tries to stop background work again. Force Quit closes Magnitude even though some background processes may still be running.",
    buttons: ["Keep Magnitude Open", "Retry Quit", "Force Quit"],
    defaultId: 1,
    cancelId: 0,
    noLink: true,
  })).pipe(Effect.map(({ response }): QuitFailureDecision => response === 2 ? "ForceQuit" : response === 1 ? "RetryQuit" : "KeepOpen"))

/** A failed cleanup keeps ownership unless the user explicitly accepts an unproven exit. */
export const resolveQuitFailure = (message: string, host: {
  readonly decide: Effect.Effect<QuitFailureDecision, unknown>
  readonly forceQuit: () => void
}) => Effect.logError(message).pipe(Effect.zipRight(host.decide),
  Effect.flatMap(decision => decision === "ForceQuit"
    ? Effect.sync(() => { host.forceQuit(); return false })
    : Effect.succeed(decision === "RetryQuit")),
  Effect.catchAll(error => Effect.logError(error).pipe(Effect.as(false))),
)

export type DesktopQuitIntent = "Quit" | "RestartUpdate" | "Relaunch"

export const waitForDesktopQuit = (requests: Queue.Queue<DesktopQuitIntent>, host: {
  readonly beforeShutdown: (intent: DesktopQuitIntent) => Effect.Effect<void>
  readonly shutdown: Effect.Effect<void, { readonly message: string }>
  readonly closeUpdates: Effect.Effect<void>
  readonly isSystemShutdown: () => boolean
  readonly decide: Effect.Effect<QuitFailureDecision, unknown>
  readonly forceQuit: () => void
}) => Effect.gen(function* () {
  for (;;) {
    const intent = yield* Queue.take(requests)
    yield* host.beforeShutdown(intent)
    const stopped = yield* host.shutdown.pipe(Effect.either)
    if (stopped._tag === "Right") {
      yield* host.closeUpdates
      return intent
    }
    if (host.isSystemShutdown()) yield* Effect.logError(stopped.left.message)
    else if (yield* resolveQuitFailure(stopped.left.message, host)) yield* Queue.offer(requests, intent)
  }
})

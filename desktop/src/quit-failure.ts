import { nativeText } from "./native-i18n"
import type { MessageBoxOptions, MessageBoxReturnValue } from "electron"
import { Deferred, Effect, Option, Queue, Ref } from "effect"
import type { QuitFailureDecision, UiLocale } from "@magnitudedev/client-common/application/contracts"

/** The native fallback, used only when no responsive window can show the app's own dialog. */
export const nativeQuitFailureDecision = (showDialog: (options: MessageBoxOptions) => Promise<MessageBoxReturnValue>, locale: () => UiLocale = () => "en") =>
  Effect.tryPromise(() => showDialog({
    type: "warning",
    title: nativeText(locale(), "Magnitude could not finish quitting"),
    message: nativeText(locale(), "Background processes could not be confirmed stopped."),
    detail: nativeText(locale(), "Retry Quit tries to stop background work again. Force Quit closes Magnitude even though some background processes may still be running."),
    buttons: [nativeText(locale(), "Keep Magnitude Open"), nativeText(locale(), "Retry Quit"), nativeText(locale(), "Force Quit")],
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

export interface QuitFailureDeciderHost {
  /** Whether the in-app modal can be shown right now (visible window, live Actions subscriber, responsive renderer). */
  readonly canUseInApp: Effect.Effect<boolean>
  /** Captures the current renderer-loss state and returns an effect that resolves as soon as the renderer becomes unavailable. */
  readonly armRendererUnavailable: Effect.Effect<Effect.Effect<void>>
  /** Publishes `{ _tag: "QuitFailed" }` to the renderer. */
  readonly showInApp: Effect.Effect<void>
  /** Raises/focuses the window when a repeated interactive Quit arrives while the in-app modal is open. */
  readonly raiseWindow: Effect.Effect<void>
  /** Native OS fallback dialog (`withStandaloneDialog(nativeQuitFailureDecision(...))`). */
  readonly showNativeDialog: Effect.Effect<QuitFailureDecision, unknown>
}

/**
 * Coordinates interactive quit-failure decisions between the in-app modal and the native fallback:
 * - Uses the in-app modal only when the renderer is visible, subscribed, and responsive; otherwise
 *   falls back to the native dialog immediately.
 * - Races the in-app decision against renderer loss (close/hide/crash/load-fail/unresponsive/unsubscribe)
 *   so closing or crashing the window mid-modal immediately falls back to the native dialog.
 * - Always clears `pending` on exit (decision, fallback, or interruption).
 * - Handles repeated interactive Quit intents by focusing the window and re-publishing `{ _tag: "QuitFailed" }`
 *   when the renderer is alive, or triggering the native fallback if the renderer is gone.
 */
export const makeQuitFailureDecider = (host: QuitFailureDeciderHost) => Effect.gen(function* () {
  const pending = yield* Ref.make(Option.none<Deferred.Deferred<QuitFailureDecision>>())
  const activePhase = yield* Ref.make<"idle" | "in_app" | "native">("idle")
  const fallbackRequested = yield* Ref.make(Option.none<Deferred.Deferred<void>>())

  const resolve = (decision: QuitFailureDecision) =>
    Ref.getAndSet(pending, Option.none()).pipe(
      Effect.flatMap(Option.match({
        onNone: () => Effect.void,
        onSome: deferred => Deferred.succeed(deferred, decision).pipe(Effect.asVoid),
      })),
    )

  const onRepeatQuit = Effect.gen(function* () {
    if ((yield* Ref.get(activePhase)) !== "in_app") return
    if (yield* host.canUseInApp) {
      yield* host.raiseWindow
      yield* host.showInApp
    } else {
      const trigger = yield* Ref.get(fallbackRequested)
      if (Option.isSome(trigger)) yield* Deferred.succeed(trigger.value, undefined)
    }
  })

  const decide: Effect.Effect<QuitFailureDecision, unknown> = Effect.gen(function* () {
    const awaitRendererLoss = yield* host.armRendererUnavailable
    if (yield* host.canUseInApp) {
      const decision = yield* Deferred.make<QuitFailureDecision>()
      const triggerFallback = yield* Deferred.make<void>()
      yield* Ref.set(pending, Option.some(decision))
      yield* Ref.set(fallbackRequested, Option.some(triggerFallback))
      yield* Ref.set(activePhase, "in_app")

      const inAppOutcome = yield* Effect.gen(function* () {
        yield* host.showInApp
        if (!(yield* host.canUseInApp)) return { _tag: "Fallback" as const }
        return yield* Effect.raceFirst(
          Deferred.await(decision).pipe(Effect.map(value => ({ _tag: "Decided" as const, value }))),
          Effect.raceFirst(awaitRendererLoss, Deferred.await(triggerFallback)).pipe(
            Effect.as({ _tag: "Fallback" as const }),
          ),
        )
      }).pipe(
        Effect.ensuring(
          Ref.set(pending, Option.none()).pipe(
            Effect.zipRight(Ref.set(fallbackRequested, Option.none())),
            Effect.zipRight(Ref.set(activePhase, "idle")),
          ),
        ),
      )

      if (inAppOutcome._tag === "Decided") return inAppOutcome.value
    }

    yield* Ref.set(activePhase, "native")
    return yield* host.showNativeDialog.pipe(
      Effect.ensuring(Ref.set(activePhase, "idle")),
    )
  })

  return { decide, resolve, onRepeatQuit } as const
})

export type DesktopQuitIntent = "Quit" | "RestartUpdate" | "Relaunch" | "Terminate"

export const waitForDesktopQuit = (requests: Queue.Queue<DesktopQuitIntent>, host: {
  readonly beforeShutdown: (intent: DesktopQuitIntent) => Effect.Effect<void>
  readonly shutdown: Effect.Effect<void, { readonly message: string }>
  readonly closeUpdates: Effect.Effect<void>
  readonly isSystemShutdown: () => boolean
  readonly decide: Effect.Effect<QuitFailureDecision, unknown>
  readonly onRepeatQuit?: Effect.Effect<void>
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
    const pendingDuringShutdown = yield* Queue.poll(requests)
    const terminatePending = Option.isSome(pendingDuringShutdown) && pendingDuringShutdown.value === "Terminate"
    if (intent === "Terminate" || terminatePending || host.isSystemShutdown()) {
      yield* Effect.logError(stopped.left.message)
      yield* Effect.sync(host.forceQuit)
      return "Terminate" as const
    }
    const watchRequests: Effect.Effect<"Terminate", never> = Effect.gen(function* () {
      for (;;) {
        const next = yield* Queue.take(requests)
        if (next === "Terminate" || host.isSystemShutdown()) return "Terminate" as const
        if (host.onRepeatQuit !== undefined) yield* host.onRepeatQuit
      }
    })
    const outcome = yield* Effect.raceFirst(
      Effect.logError(stopped.left.message).pipe(
        Effect.zipRight(host.decide),
        Effect.catchAll(error => Effect.logError(error).pipe(Effect.as("KeepOpen" as const))),
      ),
      watchRequests,
    )
    if (outcome === "Terminate" || outcome === "ForceQuit") {
      yield* Effect.sync(host.forceQuit)
      return outcome === "Terminate" ? ("Terminate" as const) : intent
    }
    if (outcome === "RetryQuit") {
      yield* Queue.offer(requests, intent)
    }
  }
})

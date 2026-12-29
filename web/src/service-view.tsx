import { translateUi, type UiTranslator } from "./i18n/draft"
import { createContext, useContext, useEffect, useMemo, useState, type ReactNode } from "react"
import { Atom, Result, useAtomValue } from "@effect-atom/atom-react"
import { Duration, Effect, Option, Schedule, Stream, SubscriptionRef } from "effect"
import type { MagnitudeConnection } from "@magnitudedev/sdk"
import type { TrayRegistration } from "@magnitudedev/sdk/desktop-host"
import { useSession } from "./session"
import { useSignInRecheck } from "./remote-access"

export interface StartupRetry {
  readonly message: string
  readonly retryAtMillis: number
}

export const formatStartupRetryDescription = (retry: StartupRetry, nowMillis: number = Date.now(), trUi: UiTranslator = (source, params) => translateUi("en", source, params)): string => {
  const seconds = Math.max(0, Math.ceil((retry.retryAtMillis - nowMillis) / 1000))
  const timing = seconds === 0 ? trUi("Retrying now…") : trUi("Retrying in {seconds} s.", { seconds })
  return `${retry.message} ${timing}`
}

export const useRetryNowMillis = (active: boolean): number => {
  const [now, setNow] = useState(() => Date.now())
  useEffect(() => {
    if (!active) return
    setNow(Date.now())
    const timer = window.setInterval(() => setNow(Date.now()), 1_000)
    return () => window.clearInterval(timer)
  }, [active])
  return now
}

/**
 * The service as this window can know it. A desktop window asks its owner, which still knows the
 * service when ACN is down; a browser only knows whether it can reach ACN.
 */
export type ServiceView =
  | { readonly _tag: "Ready" }
  | { readonly _tag: "Starting"; readonly retry?: StartupRetry }
  | { readonly _tag: "Stopping" }
  | { readonly _tag: "Failed"; readonly message: string }
  | { readonly _tag: "CleanupFailed"; readonly message: string }
  | { readonly _tag: "Reconnecting" }
  | { readonly _tag: "Unreachable" }

export interface ServiceObservation {
  readonly service: Result.Result<ServiceView, unknown>
  readonly tray: Option.Option<TrayRegistration>
  /** Whether this window can restart a failed service; only its owner can. */
  readonly canRetry: boolean
}

const ConnectionContext = createContext<MagnitudeConnection | null>(null)

export function ServiceConnectionProvider({ connection, children }: { connection: MagnitudeConnection; children: ReactNode }) {
  return <ConnectionContext.Provider value={connection}>{children}</ConnectionContext.Provider>
}

export const useServiceConnection = (): MagnitudeConnection => {
  const connection = useContext(ConnectionContext)
  if (connection === null) throw new Error("useServiceConnection is used outside ServiceConnectionProvider")
  return connection
}

type Reachability = "Connected" | "Reconnecting" | "Unreachable"

/** Moments worth trying again at once: the device is back online, or someone is looking at the page. */
const wakeUps = () => Stream.merge(
  Stream.merge(Stream.fromEventListener(window, "online"), Stream.fromEventListener(window, "focus")),
  Stream.fromEventListener(document, "visibilitychange").pipe(Stream.filter(() => document.visibilityState === "visible")),
)

/**
 * A browser loses its connection whenever the service restarts. It retries every 2 seconds for 30
 * seconds, which covers a restart, then reports the service unreachable and keeps trying with
 * backoff up to once a minute, and at once when the device comes back online or the page regains
 * focus, so it recovers from a reboot, a failed update or a laptop sleep by itself. Each attempt
 * first asks whether the service now wants this browser to sign in.
 */
const browserReachability = (connection: MagnitudeConnection, attempt: Effect.Effect<void, unknown>) => Stream.unwrapScoped(Effect.gen(function* () {
  const reachability = yield* SubscriptionRef.make<Reachability>("Connected")
  const keepTrying = (delay: Duration.Duration): Effect.Effect<void> => attempt.pipe(Effect.catchAll(() =>
    Effect.raceFirst(Effect.sleep(delay), Stream.runHead(wakeUps())).pipe(
      Effect.zipRight(Effect.suspend(() => keepTrying(Duration.min(Duration.times(delay, 2), Duration.minutes(1))))),
    )))
  yield* connection.changes.pipe(Stream.runForEach(state => Effect.gen(function* () {
    if (state._tag === "Ready") return yield* SubscriptionRef.set(reachability, "Connected")
    if (state._tag !== "Failed" && state._tag !== "Closed") return
    if ((yield* SubscriptionRef.get(reachability)) !== "Connected") return
    yield* SubscriptionRef.set(reachability, "Reconnecting")
    yield* attempt.pipe(
      Effect.retry(Schedule.spaced("2 seconds").pipe(Schedule.upTo("30 seconds"))),
      Effect.catchAll(() => SubscriptionRef.update(reachability, current => current === "Reconnecting" ? "Unreachable" : current).pipe(
        Effect.zipRight(keepTrying(Duration.seconds(5))),
      )),
      Effect.forkScoped,
    )
  })), Effect.forkScoped)
  return reachability.changes
}))

/** One attempt to reach the service again, after checking whether it now asks for sign-in. */
export const useReconnectAttempt = (): Effect.Effect<void, unknown> => {
  const connection = useServiceConnection()
  const recheck = useSignInRecheck()
  return useMemo(() => recheck.pipe(Effect.flatMap(required => required ? Effect.void : connection.connect)), [connection, recheck])
}

export const useServiceObservation = (): ServiceObservation => {
  const session = useSession()
  const connection = useServiceConnection()
  const owned = Option.isSome(session.clientWindow)
  const snapshot = useAtomValue(session.application)
  const state = useAtomValue(useMemo(() => Atom.make(connection.changes), [connection]))
  const attempt = useReconnectAttempt()
  // A desktop window learns about the service from its owner, so only a browser retries on its own.
  const reachability = useAtomValue(useMemo(() => Atom.make(owned ? Stream.succeed<Reachability>("Connected") : browserReachability(connection, attempt)), [owned, connection, attempt]))
  if (owned) {
    return {
      service: Result.map(snapshot, value => {
        const service = value.service
        switch (service._tag) {
          case "Ready": return { _tag: "Ready" as const }
          case "Failed": return { _tag: "Failed" as const, message: service.message }
          case "CleanupFailed": return { _tag: "CleanupFailed" as const, message: service.message }
          case "Stopping":
          case "Stopped":
            return { _tag: "Stopping" as const }
          case "Starting": {
            const retry = Option.getOrUndefined(
              Option.flatMap(service.health, health => health.state._tag === "Starting" ? health.state.retry : Option.none()),
            )
            return retry ? { _tag: "Starting" as const, retry } : { _tag: "Starting" as const }
          }
        }
      }),
      tray: Result.isSuccess(snapshot) && snapshot.value.owner._tag === "Desktop" ? Option.some(snapshot.value.owner.tray) : Option.none(),
      canRetry: true,
    }
  }
  return {
    service: Result.isSuccess(reachability) && reachability.value !== "Connected" ? Result.success<ServiceView>({ _tag: reachability.value })
      : Result.map(state, value => {
          if (value._tag === "Ready") return { _tag: "Ready" as const }
          const retry = value._tag === "Connecting" && Option.isSome(value.activity) ? value.activity.value.retry : undefined
          return retry ? { _tag: "Starting" as const, retry } : { _tag: "Starting" as const }
        }),
    tray: Option.none(),
    canRetry: false,
  }
}

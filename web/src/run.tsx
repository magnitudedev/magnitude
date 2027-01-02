import { useUiText, type Locale, getUiLocale, subscribeUiLocale } from "./i18n/draft"
import "./styles/tailwind.css"
import { createRoot } from "react-dom/client"
import { useMemo, type ReactNode } from "react"
import { RegistryProvider, Result, useAtomValue } from "@effect-atom/atom-react"
import { Deferred, Effect, Either, Exit, Layer, Option, Runtime, Scope, Stream } from "effect"
import { FetchHttpClient } from "@effect/platform"
import { readRemoteAccess } from "@magnitudedev/sdk"
import { DEFAULT_UI_ZOOM } from "@magnitudedev/sdk/desktop-host"
import {
  AgentClientProvider, ApplicationSession, applicationClientLayer, createAgentClient, makeFirstPartyConnection, useAgentClient,
  type ApplicationHost,
} from "@magnitudedev/client-common"
import { initializeAppearance } from "./stores/appearance-store"
import { initializeUiZoom, setUiZoom } from "./stores/ui-zoom-store"
import { appearanceReadError, uiZoomReadError } from "./appearance"
import { SessionProvider } from "./session"
import { ServiceConnectionProvider } from "./service-view"
import { App, AppShell } from "./app"
import { ChatSkeleton } from "./components/chat/skeletons"
import { OnboardingStarting } from "./components/models/onboarding"
import { onboardingCompletedHere } from "./components/models/onboarding-record"
import { ErrorBoundary } from "./components/error-boundary"
import { ErrorNotice } from "./components/error-notice"
import { RemoteAccessProvider, SignIn } from "./remote-access"

export interface ApplicationEntry<E> {
  readonly host: ApplicationHost
  /** The Magnitude service this window manages. */
  readonly origin: Effect.Effect<string, E>
  readonly navigation: "memory" | "location"
  /** Whether this window may be on another device and so may need to sign in; a browser may. */
  readonly canSignIn: boolean
  /** A desktop window reconnects whenever its owner restarts the service; a browser retries on its own schedule. */
  readonly reconnect: "Automatic" | "OnConnect"
  /** Desktop may mirror presentation language in its native UI; browser has no native host. */
  readonly onLocaleChange?: (locale: Locale) => void
}

/** The app before it has reached the service: a non-interactive Chat skeleton for returning users, or onboarding when this window hasn’t finished it. */
function BootShell({ platform }: { platform: string | undefined }) {
  const onboarded = onboardingCompletedHere()
  return <>
    <AppShell page="chat" platform={platform} serviceState={onboarded ? "starting" : "unavailable"}>
      {onboarded ? <ChatSkeleton startingService /> : null}
    </AppShell>
    {!onboarded && <OnboardingStarting />}
  </>
}

function SessionGate({ platform }: { platform: string | undefined }) {
  const trUi = useUiText()
  const client = useAgentClient()
  const session = useAtomValue(useMemo(() => client.runtime.atom(ApplicationSession), [client]))
  if (Result.isSuccess(session)) return <SessionProvider session={session.value}><App /></SessionProvider>
  if (Result.isFailure(session)) return <div className="p-6"><ErrorNotice title={trUi("Magnitude couldn’t open")} description={trUi("Reload this window. If it still won’t open, restart Magnitude.")} /></div>
  return <BootShell platform={platform} />
}

function ApplicationErrorBoundary({ children }: { children: ReactNode }) {
  const trUi = useUiText()
  return <ErrorBoundary className="p-6" title={trUi("Magnitude ran into an unexpected error")} description={trUi("Reload this window to continue.")} actionLabel={trUi("Reload")} onReset={() => window.location.reload()}>{children}</ErrorBoundary>
}

function BootFailure() {
  const trUi = useUiText()
  return <div className="p-6"><ErrorNotice title={trUi("Magnitude couldn’t open")} description={trUi("Quit Magnitude and open it again.")} /></div>
}

/** Renders the app into `#root` for one host; this is the entry's single Effect boundary. */
export const renderApplication = <E,>(entry: ApplicationEntry<E>) => {
  const root = createRoot(document.getElementById("root")!)
  if (entry.onLocaleChange) {
    let last: Locale | undefined
    const sync = () => {
      const locale = getUiLocale()
      if (locale !== last) { last = locale; entry.onLocaleChange?.(locale) }
    }
    sync()
    const unsubscribe = subscribeUiLocale(sync)
    window.addEventListener("pagehide", event => { if (!event.persisted) unsubscribe() })
  }
  const renderWithBoundary = (content: ReactNode) => root.render(<ApplicationErrorBoundary>{content}</ApplicationErrorBoundary>)
  const platform = Option.getOrUndefined(Option.map(entry.host.window, window => window.platform))
  if (platform !== undefined) document.documentElement.dataset.desktopPlatform = platform
  const boot = Effect.gen(function* () {
    const appearance = yield* entry.host.appearance.read.pipe(Effect.either)
    initializeAppearance(Either.isRight(appearance) ? appearance.right : "system")
    const zoom = Option.isSome(entry.host.zoom)
      ? yield* entry.host.zoom.value.read.pipe(Effect.either)
      : Either.right(DEFAULT_UI_ZOOM)
    initializeUiZoom(Either.isRight(zoom) ? zoom.right : DEFAULT_UI_ZOOM)
    renderWithBoundary(<BootShell platform={platform} />)
    const origin = yield* entry.origin
    // A browser on another device signs in before it connects. If the service can't be reached yet,
    // the app shows that, and asks for the key once the service answers again.
    const status = entry.canSignIn ? yield* readRemoteAccess(origin).pipe(Effect.provide(FetchHttpClient.layer), Effect.option) : Option.none()
    if (Option.isSome(status) && status.value._tag === "SignInRequired") {
      const signedIn = yield* Deferred.make<void>()
      const runtime = yield* Effect.runtime<never>()
      renderWithBoundary(<SignIn origin={origin} keyConfigured={status.value.keyConfigured} onSignedIn={() => { Runtime.runFork(runtime)(Deferred.succeed(signedIn, undefined)) }} />)
      yield* Deferred.await(signedIn)
    }
    const remote = Option.isSome(status) && status.value._tag !== "Local"
    const scope = yield* Scope.make()
    const runtime = yield* Effect.runtime<never>()
    // A blocked navigation still fires beforeunload. Close only when the page actually leaves.
    window.addEventListener("pagehide", event => { if (!event.persisted) Runtime.runFork(runtime)(Scope.close(scope, Exit.void)) })
    if (Option.isSome(entry.host.zoom)) {
      yield* entry.host.zoom.value.changes.pipe(
        Stream.runForEach(next => Effect.sync(() => setUiZoom(next))),
        Effect.catchAll(() => Effect.void),
        Effect.forkIn(scope),
      )
    }
    const connection = yield* makeFirstPartyConnection(applicationClientLayer({ origin, host: entry.host, reconnect: entry.reconnect }).pipe(Layer.provide(FetchHttpClient.layer))).pipe(Effect.provideService(Scope.Scope, scope))
    const client = createAgentClient(connection.client, { host: entry.host, navigation: entry.navigation })
    const readError = Either.isLeft(appearance) ? "The saved appearance could not be read. Using System appearance." : null
    const zoomError = Option.isSome(entry.host.zoom) && Either.isLeft(zoom) ? "The saved interface zoom could not be read. Using 100%." : null
    renderWithBoundary(<RegistryProvider initialValues={[[appearanceReadError, readError], [uiZoomReadError, zoomError]]}><AgentClientProvider tag={client}><ServiceConnectionProvider connection={connection.client.connection}><RemoteAccessProvider access={{ origin, canSignIn: entry.canSignIn, remote }}><SessionGate platform={platform} /></RemoteAccessProvider></ServiceConnectionProvider></AgentClientProvider></RegistryProvider>)
  })
  Effect.runPromise(boot).catch(error => {
    console.error(error)
    root.render(<BootFailure />)
  })
}

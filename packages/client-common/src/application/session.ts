import { Atom, Registry, Result } from "@effect-atom/atom-react"
import { Context, Effect, Layer, Option, Stream } from "effect"
import { Mutation } from "@magnitudedev/effect-query"
import { localModelResidency, ModelLoadStageSchema, type LocalModelsState, type ModelId, type ModelResidency } from "@magnitudedev/sdk"
import type { AccentPreference, AppearancePreference } from "@magnitudedev/sdk/desktop-host"
import { LocalModels } from "../local-models/service"
import { ClientEffectQuery } from "../state/client-effect-query"
import { formatLocalModelDisplayName } from "../utils/model-presentation"
import { formatModelLoadPercentage, formatModelLoadStage, formatModelMemory, isMeasuredModelLoadStage } from "../utils/model-load"
import { ApplicationHost, ApplicationHostFailed } from "./host"
import { ApplicationRouter } from "./router"
import { landingPage, readyToChat } from "./landing"
import type { AddModelRequest, HostNotice, HostNotification, QuitFailureDecision } from "./contracts"
import { ModelTrayPresentation, ModelTrayStatus } from "./contracts"

export { AddModelRequest, ApplicationPage, type MainPage, HostAction, HostNotice, HostNotification, QuitFailureDecision, ModelTrayPresentation, ModelTrayStatus } from "./contracts"

export const activeLocalModel = (models: LocalModelsState) => {
  for (const model of models.models) {
    const residency = Option.getOrUndefined(localModelResidency(model))
    if (residency && residency._tag !== "Unloaded" && residency._tag !== "Stopped" && residency._tag !== "Failed") {
      return Option.some({ model, residency })
    }
  }
  return Option.none()
}
/** Every phase word the tray's model row shows, so it can hold room for the widest. */
export const MODEL_TRAY_PHASES: ReadonlyArray<string> = [
  ...ModelLoadStageSchema.literals.map(formatModelLoadStage),
  "Loaded",
  "Stopping",
]
const modelTrayStatus = (
  model: string,
  residency: Exclude<ModelResidency, { readonly _tag: "Unloaded" | "Stopped" | "Failed" }>,
): typeof ModelTrayStatus.Type => {
  switch (residency._tag) {
    case "Requested": return { model, phase: formatModelLoadStage("preparing"), detail: { _tag: "Working" } }
    case "Loading": return {
      model,
      phase: formatModelLoadStage(residency.stage),
      detail: isMeasuredModelLoadStage(residency.stage)
        ? { _tag: "Progress", fraction: residency.fraction }
        : { _tag: "Working" },
    }
    case "Ready": return { model, phase: "Loaded", detail: { _tag: "Memory", text: formatModelMemory(residency.allocation) } }
    case "Stopping": return { model, phase: "Stopping", detail: { _tag: "Working" } }
  }
}
const modelTrayLabel = (status: typeof ModelTrayStatus.Type): string => {
  switch (status.detail._tag) {
    case "Working": return `${status.model} · ${status.phase}`
    case "Progress": return `${status.model} · ${status.phase} ${formatModelLoadPercentage(status.detail.fraction)}`
    case "Memory": return `${status.model} · ${status.phase} · ${status.detail.text}`
  }
}
export const modelTrayPresentation = (models: LocalModelsState): typeof ModelTrayPresentation.Type => {
  const active = activeLocalModel(models)
  if (Option.isSome(active)) {
    const status = modelTrayStatus(formatLocalModelDisplayName(active.value.model), active.value.residency)
    return { label: modelTrayLabel(status), status: Option.some(status), canStop: true }
  }
  return {
    label: models.models.length === 0 && !models.preparation.assessment.complete ? "Reading model status…" : "No model loaded",
    status: Option.none(),
    canStop: false,
  }
}

const unavailable = new ApplicationHostFailed({ message: "This action isn't available here." })

const makeApplicationSession = Effect.gen(function* () {
  const registry = yield* Registry.AtomRegistry
  const host = yield* ApplicationHost
  const router = yield* ApplicationRouter
  const models = yield* LocalModels
  const effectQuery = yield* ClientEffectQuery
  const provideRegistry = Effect.provideService(Registry.AtomRegistry, registry)
  const onboarding = effectQuery.Configuration.GetOnboarding({})
  // Once the service reports Pending, keep onboarding visible for this session until the user
  // finishes or skips it, while persisting Completed immediately so future launches don't reopen it.
  const onboardingDismissed = Atom.keepAlive(Atom.make(false))
  const onboardingShown = Atom.keepAlive(Atom.make(false))
  const onboardingPending = Atom.keepAlive(Atom.make((get): Option.Option<boolean> => {
    if (get(onboardingDismissed)) return Option.some(false)
    if (get(onboardingShown)) return Option.some(true)
    const state = get(onboarding).result
    if (Result.isInitial(state)) return Option.none()
    if (!Result.isSuccess(state) || state.value.onboarding !== "Pending") return Option.some(false)
    return Option.some(true)
  }))
  yield* Registry.toStream(registry, onboarding).pipe(
    Stream.filter((entry) => Result.isSuccess(entry.result) && entry.result.value.onboarding === "Pending"),
    Stream.take(1),
    Stream.runForEach(() => Effect.sync(() => registry.set(onboardingShown, true)).pipe(
      Effect.zipRight(Mutation.execute(effectQuery.Configuration.CompleteOnboarding, {}).pipe(provideRegistry, Effect.ignore)),
    )),
    Effect.forkScoped,
  )
  const navigate = router.navigate
  const landing = (result: Result.Result<LocalModelsState, unknown>) => Result.isSuccess(result) ? landingPage(result.value) : Option.none()
  // The app opens on the page the first full answer about this computer's models calls for, unless it has moved on.
  yield* Registry.toStream(registry, models.state).pipe(
    Stream.filterMap(landing),
    Stream.take(1),
    Stream.runForEach(router.land),
    Effect.forkScoped,
  )
  const notices = Atom.keepAlive(Atom.make<ReadonlyArray<HostNotice>>([]))
  const dismissNotice = (notice: HostNotice) => Effect.sync(() => registry.set(notices, registry.get(notices).filter(entry => entry !== notice)))
  const quitFailed = Atom.keepAlive(Atom.make(false))
  // A request to add a model belongs to the visit to Models it opened, so opening Models again drops it.
  const addModelRequested = Atom.keepAlive(Atom.make(Option.none<{ readonly visit: number; readonly request: AddModelRequest }>()))
  const addModelRequest = Atom.keepAlive(Atom.make(get => Option.flatMap(get(addModelRequested),
    entry => entry.visit === get(router.visit) ? Option.some(entry.request) : Option.none())))
  const requestAddModel = (request: AddModelRequest) => navigate("models").pipe(
    Effect.zipRight(Effect.sync(() => registry.set(addModelRequested, Option.some({ visit: registry.get(router.visit), request })))))
  const clearAddModelRequest = Effect.sync(() => registry.set(addModelRequested, Option.none()))

  // Finishing onboarding and opening the app use the same definition of a usable model.
  // A download may not appear in the catalog until after the dialog unmounts.
  const scope = yield* Effect.scope
  const onboardingDownload = Atom.keepAlive(Atom.make(Option.none<ModelId>()))
  const completeOnboarding = Atom.keepAlive(Atom.fn((choice: Option.Option<ModelId> | "explore") => Effect.gen(function* () {
    const inventory = registry.get(models.state)
    const hasModel = Result.isSuccess(inventory) && inventory.value.models.some(readyToChat)
    const chat = choice !== "explore" && hasModel
    const downloading = choice !== "explore" && Option.isSome(choice) && !hasModel
    registry.set(onboardingDownload, downloading ? choice : Option.none())
    yield* chat
      ? navigate("chat")
      : downloading
        ? navigate("models").pipe(Effect.zipRight(clearAddModelRequest))
        : requestAddModel({ _tag: "Search", query: "" })
    registry.set(onboardingDismissed, true)
    const visit = registry.get(router.visit)
    const stillHere = () => registry.get(router.visit) === visit && registry.get(router.page) === (chat ? "chat" : "models")
    if (choice !== "explore" && Option.isSome(choice)) {
      const modelId = choice.value
      yield* Registry.toStream(registry, models.state).pipe(
        Stream.filterMap(result => Result.isSuccess(result) ? Option.some(result.value.models.find(m => m.modelId === modelId)) : Option.none()),
        Stream.dropWhile(model => !model || model.acquisitionState._tag === "NotInstalled"),
        Stream.filter(model => !model || model.acquisitionState._tag !== "Installing"),
        Stream.take(1),
        Stream.runForEach(model => Effect.gen(function* () {
          if (!model || !readyToChat(model) || !stillHere()) return
          yield* models.load(modelId).pipe(Effect.catchAll(Effect.logError))
          if (!chat && stillHere()) yield* navigate("chat")
        })),
        Effect.ensuring(Effect.sync(() => {
          if (downloading) registry.set(onboardingDownload, Option.none())
        })),
        Effect.forkIn(scope),
      )
    } else if (choice !== "explore" && !hasModel && Option.isNone(landing(inventory))) {
      // Skip can be pressed before discovery has reported the first local model.
      yield* Registry.toStream(registry, models.state).pipe(
        Stream.filterMap(landing),
        Stream.take(1),
        Stream.runForEach(page => page === "chat" && stillHere() ? navigate("chat") : Effect.void),
        Effect.forkIn(scope),
      )
    }
    yield* Mutation.execute(effectQuery.Configuration.CompleteOnboarding, {}).pipe(provideRegistry, Effect.ignore)
  })))

  if (Option.isSome(host.shell)) {
    const shell = host.shell.value
    yield* shell.actions.pipe(
      Stream.runForEach(action => {
        switch (action._tag) {
          case "Navigate": return navigate(action.page)
          case "StopModel": return models.stop.pipe(Effect.asVoid, Effect.catchAll(Effect.logError))
          case "ShowNotice": return Effect.sync(() => registry.set(notices, [...registry.get(notices), action.notice]))
          case "QuitFailed": return Effect.sync(() => registry.set(quitFailed, true))
        }
      }),
      Effect.catchAll(Effect.logError),
      Effect.forkScoped,
    )
    yield* Registry.toStream(registry, models.state).pipe(
      Stream.map(result => Result.isSuccess(result) ? modelTrayPresentation(result.value) : { label: "Model status unavailable", status: Option.none(), canStop: false }),
      Stream.changesWith((a, b) => a.label === b.label && a.canStop === b.canStop),
      Stream.runForEach(value => shell.presentModel(value).pipe(Effect.catchAll(Effect.logError))), Effect.forkScoped,
    )
  }
  const resolveQuitFailure = Atom.fn((decision: QuitFailureDecision) => Option.match(host.shell, {
    onNone: () => Effect.fail(unavailable),
    onSome: shell => shell.resolveQuitFailure(decision).pipe(Effect.ensuring(Effect.sync(() => registry.set(quitFailed, false)))),
  }))
  const retryService = Atom.fn((_: void) => Option.match(host.shell, { onNone: () => Effect.fail(unavailable), onSome: shell => shell.retryService }))


  const notifyDesktop = (notification: HostNotification): Effect.Effect<void> =>
    Option.match(host.shell, {
      onSome: shell => shell.showNotification(notification).pipe(
        Effect.catchAll(error => Effect.logWarning("Desktop notification could not be shown", error.message)),
      ),
      onNone: () => Effect.sync(() => {
        try {
          if (typeof Notification !== "undefined" && Notification.permission === "granted") {
            new Notification(notification.title, { body: notification.body })
          }
        } catch { /* Notifications are best-effort in browsers. */ }
      }),
    })

  const application = Atom.keepAlive(Atom.make(Option.match(host.shell, { onNone: () => Stream.fail(unavailable), onSome: shell => shell.application })))

  return {
    page: router.page,
    mainPage: router.mainPage,
    visit: router.visit,
    onboardingPending: onboardingPending as Atom.Atom<Option.Option<boolean>>,
    onboardingDownload: onboardingDownload as Atom.Atom<Option.Option<ModelId>>,
    navigate,
    completeOnboarding,
    notices: notices as Atom.Atom<ReadonlyArray<HostNotice>>,
    dismissNotice,
    quitFailed: quitFailed as Atom.Atom<boolean>,
    addModelRequest: addModelRequest as Atom.Atom<Option.Option<AddModelRequest>>,
    requestAddModel,
    clearAddModelRequest,
    resolveQuitFailure,
    retryService,
    readAppearance: host.appearance.read,
    saveAppearance: (preference: AppearancePreference) => host.appearance.save(preference),
    saveAccent: (accent: AccentPreference) => host.appearance.saveAccent(accent),
    zoom: host.zoom,
    clientWindow: host.window,
    openPathDialog: Option.map(host.shell, shell => shell.chooseOpenPath),
    notifyDesktop,
    application,
  }
})
export interface ApplicationSession extends Effect.Effect.Success<typeof makeApplicationSession> {}
export const ApplicationSession = Context.GenericTag<ApplicationSession>("client/ApplicationSession")
export const ApplicationSessionLive = Layer.scoped(ApplicationSession, makeApplicationSession)

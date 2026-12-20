import { homedir } from "node:os"
import type { CommandExecutor } from "@effect/platform/CommandExecutor"
import { FileSystem } from "@effect/platform/FileSystem"
import { Path } from "@effect/platform/Path"
import {
  Cause,
  Clock,
  Context,
  Data,
  DateTime,
  Deferred,
  Duration,
  Effect,
  Either,
  Exit,
  Fiber,
  HashMap,
  Layer,
  Option,
  Queue,
  Ref,
  Stream,
  SubscriptionRef,
} from "effect"
import type { Closure, EngineClosed, EventSettlementError } from "@magnitudedev/event-engine"
import { ServableModelsUnavailable } from "@magnitudedev/acn-protocol"
import type { RawMentionOccurrence, RawMessageUpload } from "@magnitudedev/acn-protocol/schemas/attachments"
import type { AgentMode, GenerationParams } from "@magnitudedev/acn-protocol/schemas/agent-event"
import type { BlobId, MessageId, SessionId, TurnId } from "@magnitudedev/acn-protocol/schemas/identifier"
import type { RequestedTurnSettings } from "@magnitudedev/acn-protocol/boundary/session"
import type { ServingModelId } from "@magnitudedev/acn-protocol/schemas/serving-usage"
import {
  type BlobBytes,
  InvalidSessionRequest,
  type InvalidSessionReason,
  SessionNotFound,
  SessionStorageFailed,
  type SessionWatchEvent,
  type ToolOutputPage,
  type WithdrawnMessage,
} from "@magnitudedev/acn-protocol/schemas/session"
import { emptySessionConfig, type SessionConfig, SessionView, type SessionPage, type SessionSummary } from "@magnitudedev/acn-protocol/schemas/transcript"
import { committedSessionRecord, isSessionStoreError, SessionStore, type SessionRecord, type SessionStoreError } from "@magnitudedev/storage"
import { compilePatchMap, patchStream } from "@magnitudedev/utils/patch"
import { AttachmentRejected, materializeMessage } from "./attachments"
import { blobFilePath, cleanOrphanBlobTemps, removeBlobs } from "./blobs"
import { capabilitiesOf as servedCapabilities, observedCapabilities } from "./capabilities"
import * as Commands from "./commands"
import { AgentEngine, settled } from "./engine"
import { AgentInference } from "./inference"
import { makeInstances } from "./instances"
import { tokensOfChars } from "./policy"
import { SYSTEM_PROMPT } from "./prompt"
import { Live } from "./projections/live"
import { Seen } from "./projections/seen"
import { exists, Session } from "./projections/session"
import { Step } from "./projections/step"
import { runningTurn, Turn, type TurnState } from "./projections/turn"
import { Transcript } from "./projections/transcript"
import { estimatedPromptTokens, Window } from "./projections/window"
import { AgentSkills, type BackoffWake, CurrentSession, InferenceObserver, type StepConfig } from "./services"
import { machineShell, renderToolDefinitions } from "./tools"
import { TurnWorker } from "./worker"

export interface SendRequest {
  readonly sessionId: SessionId
  readonly messageId: MessageId
  readonly text: string
  readonly uploads: ReadonlyArray<RawMessageUpload>
  readonly savedBlobs: ReadonlyArray<BlobId>
  readonly mentions: ReadonlyArray<RawMentionOccurrence>
  readonly model: ServingModelId
  readonly reasoningEffort: Option.Option<string>
  readonly mode: AgentMode
  readonly settings: RequestedTurnSettings
}

type Failures = SessionNotFound | InvalidSessionRequest | SessionStorageFailed

export interface Sessions {
  readonly list: (offset: number, limit: number) => Effect.Effect<SessionPage, SessionStorageFailed>
  readonly send: (request: SendRequest) => Effect.Effect<void, InvalidSessionRequest | ServableModelsUnavailable | SessionStorageFailed>
  readonly sendNow: (sessionId: SessionId, messageId: MessageId) => Effect.Effect<void, Failures>
  readonly withdraw: (sessionId: SessionId, messageId: MessageId) => Effect.Effect<WithdrawnMessage, Failures>
  readonly stop: (sessionId: SessionId, turnId: TurnId) => Effect.Effect<ReadonlyArray<WithdrawnMessage>, Failures>
  readonly setConfig: (sessionId: SessionId, config: SessionConfig) => Effect.Effect<void, Failures>
  readonly rename: (sessionId: SessionId, from: string, title: string) => Effect.Effect<void, Failures>
  readonly remove: (sessionId: SessionId) => Effect.Effect<void, SessionStorageFailed>
  readonly watch: (sessionId: SessionId) => Stream.Stream<SessionWatchEvent, SessionNotFound | SessionStorageFailed>
  readonly readToolOutput: (sessionId: SessionId, blobId: BlobId, offset: number, limit: number) => Effect.Effect<ToolOutputPage, Failures>
  readonly readBlob: (sessionId: SessionId, blobId: BlobId) => Effect.Effect<BlobBytes, Failures>
}
export const Sessions = Context.GenericTag<Sessions>("@magnitudedev/agent/Sessions")

/** Told whenever the session list may have changed: a session created, renamed, removed, or its turn starting or ending. */
export interface SessionListObserver {
  readonly changed: Effect.Effect<void>
}
export const SessionListObserver = Context.GenericTag<SessionListObserver>("@magnitudedev/agent/SessionListObserver")

export const AgentEngineDefinition = AgentEngine.make({
  name: "agent",
  projections: [Seen, Session, Window, Turn, Step, Transcript, Live],
  workers: [TurnWorker],
})

const storageFailed = (error: SessionStoreError): SessionStorageFailed => {
  switch (error._tag) {
    case "SessionStoreUnavailable":
      return new SessionStorageFailed({ reason: "unavailable" })
    case "SessionStoreCorrupt":
      return new SessionStorageFailed({ reason: "unreadable" })
    case "SessionStoreIncompatible":
      return new SessionStorageFailed({ reason: error.newer ? "newer_version" : "unrecognized_format" })
    case "SessionStoreRejected":
      return new SessionStorageFailed({ reason: "unwritable" })
  }
}

const invalid = (reason: InvalidSessionReason, detail?: string) => new InvalidSessionRequest({ reason, detail: Option.fromNullable(detail) })

const failedWith = (closure: Extract<Closure<SessionStoreError>, { _tag: "Failed" }>): Effect.Effect<never, SessionStorageFailed> =>
  Option.match(Cause.failureOption(closure.cause), {
    onSome: (error) => isSessionStoreError(error) ? Effect.fail(storageFailed(error)) : Effect.die(error),
    onNone: () => Effect.failCause(closure.cause as Cause.Cause<never>),
  })

const AgentFacade = AgentEngine.Facade.define({
  name: "Agent",
  mutations: ({ transact }) => ({
    run: <J, A>(command: Commands.Command<J, A>) => transact(({ read }) => command(read)),
  }),
  queries: ({ read }) => ({
    states: () => settled(Commands.states(read)),
    running: () => settled(Effect.map(read.get(Turn), (turn) => Option.isSome(runningTurn(turn)))),
    durable: () => settled(Effect.all({
      session: read.get(Session),
      turn: read.get(Turn),
      window: read.get(Window),
      transcript: read.get(Transcript),
    })),
    live: () => settled(read.get(Live)),
    view: () => settled(Effect.all({
      session: read.get(Session),
      turn: read.get(Turn),
      window: read.get(Window),
      transcript: read.get(Transcript),
      live: read.get(Live),
    })),
  }),
})

type Parts = Effect.Effect.Success<ReturnType<ReturnType<typeof AgentFacade.make>["queries"]["view"]["get"]>>

const ms = (time: DateTime.Utc) => DateTime.toEpochMillis(time)

const defaultPrefixTokens = (() => {
  const shell = machineShell()
  return tokensOfChars(SYSTEM_PROMPT.length + renderToolDefinitions(shell).length + 180)
})()

const toGenerationParams = (
  reasoningEffort: Option.Option<string>,
  settings: RequestedTurnSettings,
): GenerationParams => ({
  reasoningEffort,
  temperature: settings.temperature,
  maxOutputTokens: settings.maxOutputTokens,
  topP: settings.topP,
  topK: settings.topK,
  minP: settings.minP,
  repetitionPenalty: settings.repetitionPenalty,
  presencePenalty: settings.presencePenalty,
  frequencyPenalty: settings.frequencyPenalty,
  seed: settings.seed,
  stop: settings.stop.length > 0 ? Option.some(settings.stop) : Option.none(),
})

const summaryOf = (record: SessionRecord, turn: TurnState): SessionSummary => ({
  id: record.id,
  title: record.title,
  time: { created: ms(record.time.created), updated: ms(record.time.updated) },
  messageCount: record.messageCount,
  running: Option.isSome(runningTurn(turn)),
})

const viewOf = (record: SessionRecord, parts: Parts, contextLimit: Option.Option<number>, config: SessionConfig): SessionView => ({
  // Older chats have no saved picks. Their last step supplies the thinking level
  // until a specific model is selected, at which point its own defaults apply.
  config: Option.isNone(config.model) && Option.isNone(config.reasoningEffort)
    ? { ...config, reasoningEffort: Option.flatMap(parts.session.params, params => params.reasoningEffort) }
    : config,
  session: summaryOf(record, parts.turn),
  activeTurnId: Option.map(runningTurn(parts.turn), (turn) => turn.turnId),
  model: parts.session.model,
  context: {
    used: estimatedPromptTokens(parts.window, defaultPrefixTokens),
    limit: contextLimit,
  },
  transcript: parts.transcript,
  live: parts.live,
})

const viewPatches = compilePatchMap(SessionView)

/**
 * Display-rate throttle (~50ms / 20Hz) for WatchSession triggers:
 * - `"immediate"` (durable event / record / context-limit change) emits right away, cancelling any pending trailing timer.
 * - `"throttled"` (live ActivityAmbient delta) emits at most once per `intervalMs` with a guaranteed trailing flush.
 */
const WATCH_THROTTLE_MS = 50

const rateLimitTriggers = (
  source: Stream.Stream<"immediate" | "throttled", never, never>,
  intervalMs: number,
): Stream.Stream<void, never, never> =>
  Stream.unwrapScoped(Effect.gen(function* () {
    const out = yield* Queue.unbounded<Option.Option<void>>()
    let lastEmit = 0
    let pendingTimer: Option.Option<Fiber.RuntimeFiber<void, never>> = Option.none()

    const emitNow = Effect.gen(function* () {
      if (Option.isSome(pendingTimer)) {
        yield* Fiber.interruptFork(pendingTimer.value)
        pendingTimer = Option.none()
      }
      lastEmit = yield* Clock.currentTimeMillis
      yield* Queue.offer(out, Option.some(undefined))
    })

    const scheduleTrailing = Effect.gen(function* () {
      if (Option.isSome(pendingTimer)) return
      const now = yield* Clock.currentTimeMillis
      const wait = Math.max(0, intervalMs - (now - lastEmit))
      if (wait === 0) {
        yield* emitNow
        return
      }
      const timer = yield* Effect.forkScoped(
        Effect.sleep(Duration.millis(wait)).pipe(
          Effect.andThen(Effect.gen(function* () {
            pendingTimer = Option.none()
            lastEmit = yield* Clock.currentTimeMillis
            yield* Queue.offer(out, Option.some(undefined))
          })),
        ),
      )
      pendingTimer = Option.some(timer)
    })

    yield* Effect.forkScoped(
      source.pipe(
        Stream.runForEach((kind) => (kind === "immediate" ? emitNow : scheduleTrailing)),
        Effect.ensuring(
          Effect.gen(function* () {
            if (Option.isSome(pendingTimer)) {
              yield* Fiber.interruptFork(pendingTimer.value)
              pendingTimer = Option.none()
              yield* Queue.offer(out, Option.some(undefined))
            }
            yield* Queue.offer(out, Option.none())
          }),
        ),
      ),
    )

    return Stream.fromQueue(out).pipe(
      Stream.takeWhile(Option.isSome),
      Stream.map(() => undefined),
    )
  }))

interface Instance {
  readonly record: SubscriptionRef.SubscriptionRef<Option.Option<SessionRecord>>
  readonly preferences: SubscriptionRef.SubscriptionRef<SessionConfig>
  readonly pendingSend: Ref.Ref<Option.Option<SessionConfig>>
  readonly config: Ref.Ref<Option.Option<StepConfig>>
  readonly contextLimit: SubscriptionRef.SubscriptionRef<Option.Option<number>>
  readonly backoff: BackoffWake
  readonly closed: Effect.Effect<Closure<SessionStoreError>>
  readonly removed: Effect.Effect<void, SessionStorageFailed>
  readonly facade: ReturnType<typeof AgentFacade.make>
  readonly awaitIdle: Effect.Effect<void>
  readonly close: (reason: "closed" | "removed") => Effect.Effect<void>
  readonly failed: Effect.Effect<boolean>
}

class ModelRejected extends Data.TaggedError("ModelRejected")<{ readonly reason: InvalidSessionReason }> {}

const makeBackoffWake = (): Effect.Effect<BackoffWake> =>
  Effect.gen(function* () {
    const state = yield* Ref.make<{ readonly pendingWake: boolean; readonly waiter: Option.Option<Deferred.Deferred<void>> }>({
      pendingWake: false,
      waiter: Option.none(),
    })
    return {
      wake: Effect.gen(function* () {
        const waiter = yield* Ref.modify(state, (current) =>
          Option.match(current.waiter, {
            onSome: (deferred) => [Option.some(deferred), { pendingWake: false, waiter: Option.none() }] as const,
            onNone: () => [Option.none<Deferred.Deferred<void>>(), { pendingWake: true, waiter: Option.none() }] as const,
          }),
        )
        if (Option.isSome(waiter)) yield* Deferred.succeed(waiter.value, undefined)
      }),
      wait: (delayMs) =>
        Effect.gen(function* () {
          const deferred = yield* Deferred.make<void>()
          const alreadyWoken = yield* Ref.modify(state, (current) =>
            current.pendingWake
              ? [true, { pendingWake: false, waiter: Option.none() }] as const
              : [false, { pendingWake: false, waiter: Option.some(deferred) }] as const,
          )
          if (alreadyWoken) return
          yield* Effect.raceFirst(
            Effect.sleep(Duration.millis(delayMs)),
            Deferred.await(deferred),
          ).pipe(
            Effect.ensuring(
              Ref.update(state, (current) =>
                Option.exists(current.waiter, (w) => w === deferred)
                  ? { ...current, waiter: Option.none() }
                  : current,
              ),
            ),
          )
        }),
    }
  })

export const SessionsLive = Layer.scoped(
  Sessions,
  Effect.gen(function* () {
    const store = yield* SessionStore
    const inference = yield* AgentInference
    const observer = yield* InferenceObserver
    const skills = yield* AgentSkills
    const listObserver = yield* SessionListObserver
    const fs = yield* FileSystem
    const path = yield* Path
    const platform = yield* Effect.context<FileSystem | Path | CommandExecutor>()
    const listChanged = listObserver.changed

    const instances = yield* makeInstances({
      open: (sessionId: SessionId, removed: Effect.Effect<void, SessionStoreError>) => Effect.gen(function* () {
        const initial = yield* store.record(sessionId)
        const record = yield* SubscriptionRef.make(initial)
        const preferences = yield* SubscriptionRef.make(Option.isSome(initial) ? yield* store.getConfig(sessionId) : emptySessionConfig)
        const pendingSend = yield* Ref.make(Option.none<SessionConfig>())
        const config = yield* Ref.make(Option.none<StepConfig>())
        const ephemeralSkills = yield* Ref.make(Option.none<import("./services").EphemeralSkillsState>())
        const stepReport = yield* Ref.make(Option.none<import("./services").StepReportRef>())
        const contextLimit = yield* SubscriptionRef.make(Option.none<number>())
        const backoff = yield* makeBackoffWake()
        const directory = store.directory(sessionId)
        const log = store.session(sessionId)

        const runtime = yield* settled(AgentEngineDefinition.open({
          store: {
            read: log.read,
            // onAccept and commit run under the same engine lock. Publish preferences only
            // after the message and its config have committed together, before workers run.
            commit: (events) => Effect.gen(function* () {
              if (events.some(event => event._tag === "message_sent")) {
                const next = Option.getOrThrow(yield* Ref.getAndSet(pendingSend, Option.none()))
                yield* SubscriptionRef.updateEffect(preferences, () => Effect.as(log.commit(events, next), next))
              } else {
                yield* log.commit(events)
              }
              yield* SubscriptionRef.update(record, current => committedSessionRecord(sessionId, current, events))
            }),
          },
          recover: (context) =>
            Effect.zipRight(
              cleanOrphanBlobTemps(directory).pipe(Effect.provide(platform)),
              Effect.tap(Commands.recover(context), (ended) => (ended ? listChanged : Effect.void)),
            ),
        })).pipe(
          Effect.provideService(CurrentSession, {
            id: sessionId,
            directory,
            preferences,
            config,
            skills: ephemeralSkills,
            stepReport,
            contextLimit,
            backoff,
          }),
          Effect.provideService(AgentInference, inference),
          Effect.provideService(InferenceObserver, observer),
          Effect.provideService(AgentSkills, skills),
          Effect.provide(platform),
        )

        const facade = AgentFacade.make({ runtime })

        // Dedicated Turn-only running subscription for list updates (never reads all projections on token deltas).
        yield* Effect.forkScoped(facade.queries.running.changes().pipe(
          Stream.changes,
          Stream.drop(1),
          Stream.runForEach(() => listChanged),
        ))

        // Populate live contextLimit non-blockingly for reopened sessions with an existing model.
        yield* Effect.forkScoped(Effect.gen(function* () {
          const current = yield* facade.queries.states.get()
          if (Option.isNone(current.session.model)) return
          const caps = yield* observedCapabilities(current.session.model.value).pipe(
            Effect.provideService(AgentInference, inference),
          )
          if (Option.isSome(caps)) {
            yield* SubscriptionRef.set(contextLimit, caps.value.contextLength)
          }
        }).pipe(Effect.ignore))

        return {
          record,
          preferences,
          pendingSend,
          config,
          contextLimit,
          backoff,
          closed: runtime.closed,
          removed: Effect.mapError(removed, storageFailed),
          facade,
          awaitIdle: runtime.awaitIdle,
          close: runtime.close,
          failed: Effect.map(runtime.closed, (closure) => closure._tag === "Failed"),
        } satisfies Instance
      }),
      remove: (sessionId: SessionId) => store.delete(sessionId),
      failed: () => listChanged,
      idleTimeToLive: "30 seconds",
    })

    const withSession = <A, E>(sessionId: SessionId, use: (instance: Instance) => Effect.Effect<A, E>) =>
      Effect.scoped(Effect.flatMap(Effect.mapError(instances.get(sessionId), storageFailed), use))

    const decide = <J, A>(
      instance: Instance,
      sessionId: SessionId,
      command: Effect.Effect<Either.Either<A, J>, EventSettlementError | SessionStoreError | EngineClosed>,
    ): Effect.Effect<A, J | SessionNotFound | SessionStorageFailed> =>
      settled(command).pipe(
        Effect.catchAll((error): Effect.Effect<never, SessionNotFound | SessionStorageFailed> => error._tag === "EngineClosed"
          ? Effect.flatMap(instance.closed, (closure): Effect.Effect<never, SessionNotFound | SessionStorageFailed> => {
              switch (closure._tag) {
                case "Failed":
                  return failedWith(closure)
                case "Removed":
                  return Effect.zipRight(instance.removed, Effect.fail(new SessionNotFound({ sessionId })))
                case "Closed":
                  return Effect.interrupt
              }
            })
          : Effect.fail(storageFailed(error))),
        Effect.flatMap(Either.match({ onLeft: (rejection) => Effect.fail(rejection), onRight: Effect.succeed })),
      )

    const existing = (instance: Instance, sessionId: SessionId) => Effect.flatMap(instance.facade.queries.states.get(), (current) =>
      exists(current.session) ? Effect.succeed(current) : Effect.fail(new SessionNotFound({ sessionId })))

    const rejected = (rejection: Commands.Rejection) => invalid(rejection)

    /** The model's live capabilities, from what inference serves now. */
    const capabilitiesOf = (model: ServingModelId, reasoningEffort: Option.Option<string>) => Effect.gen(function* () {
      const served = yield* inference.models
      const found = served.data.find((candidate) => candidate.id === model)
      if (found === undefined || !found.architecture.input_modalities.includes("text") || !found.architecture.output_modalities.includes("text")) {
        return yield* new ModelRejected({ reason: "model_unavailable" })
      }
      const reasoning = Option.getOrNull(Option.flatMap(found.reasoning, Option.fromNullable))
      if (Option.isSome(reasoningEffort)) {
        if (reasoning === null || !reasoning.supported_efforts.includes(reasoningEffort.value) || (reasoning.mandatory && ["none", "off"].includes(reasoningEffort.value))) {
          return yield* new ModelRejected({ reason: "reasoning_unsupported" })
        }
      }
      return servedCapabilities(found)
    }).pipe(Effect.catchTag("ModelRejected", (error) => Effect.fail(invalid(error.reason))))

    const listed = (record: SessionRecord): Effect.Effect<SessionPage["sessions"][number]> =>
      Effect.flatMap(instances.current(record.id), Option.match({
        onNone: () => Effect.succeed(summaryOf(record, { turn: { _tag: "idle" }, pending: [] })),
        onSome: (instance) => Effect.map(instance.facade.queries.durable.get(), ({ turn, transcript }) => {
          const summary = summaryOf(record, turn)
          const last = transcript.entries.at(-1)
          // Interrupted and failed turns end in a notice, even when they produced partial text.
          return !summary.running && last?._tag === "step" && Option.exists(last.end, end => end.outcome._tag === "completed")
            && last.parts.some(part => part._tag === "text" && part.text.trim().length > 0)
            ? { ...summary, replyId: last.turnId }
            : summary
        }),
      }))

    return Sessions.of({
      list: (offset, limit) => Effect.mapError(store.page({ offset, limit: limit + 1 }), storageFailed).pipe(
        Effect.flatMap((records) => Effect.map(Effect.forEach(records.slice(0, limit), listed), (sessions): SessionPage => ({ sessions, hasMore: records.length > limit }))),
      ),

      send: (request) => withSession(request.sessionId, (instance) => Effect.gen(function* () {
        const current = yield* instance.facade.queries.states.get()
        if (Commands.sent(current, request.messageId)) return
        const capabilities = yield* capabilitiesOf(request.model, request.reasoningEffort)
        const directory = store.directory(request.sessionId)
        const reusedFiles = yield* Effect.forEach(request.savedBlobs, (id) =>
          Option.match(HashMap.get(current.session.blobs, id), {
            onNone: () => Effect.fail(new AttachmentRejected({ detail: "An attachment is no longer saved in this conversation." })),
            onSome: Effect.succeed,
          }),
        )
        const materialized = yield* materializeMessage({
          sessionDirectory: directory,
          homeDirectory: homedir(),
          text: request.text,
          uploads: request.uploads,
          mentions: request.mentions,
          reusedFiles,
        }).pipe(Effect.provide(platform))

        const params = toGenerationParams(request.reasoningEffort, request.settings)
        const wasNew = !exists(current.session)
        let priorConfig: Option.Option<StepConfig> | undefined
        let priorLimit: Option.Option<number> | undefined
        // Give only the accepted send ownership of its blobs and live model settings:
        // - If committing fails or is interrupted, remove newly written blobs and restore prior live settings.
        // - If a concurrent retry already committed `messageId`, `accepted` is `false`, live config
        //   is untouched, and the losing retry's unreferenced blobs are removed immediately.
        const accepted = yield* decide(
          instance,
          request.sessionId,
          instance.facade.mutations.run(Commands.send({
            messageId: request.messageId,
            parts: materialized.parts,
            onAccept: Effect.gen(function* () {
              yield* Ref.set(instance.pendingSend, Option.some({
                model: Option.some(request.model), reasoningEffort: request.reasoningEffort, mode: Option.some(request.mode),
              }))
              priorConfig = yield* Ref.getAndSet(instance.config, Option.some({ model: request.model, params, capabilities }))
              priorLimit = yield* SubscriptionRef.getAndSet(instance.contextLimit, capabilities.contextLength)
            }),
          })),
        ).pipe(
          Effect.onExit((exit) =>
            Exit.isFailure(exit)
              ? Effect.all([
                  removeBlobs(directory, materialized.createdBlobIds).pipe(Effect.provide(platform)),
                  priorConfig !== undefined ? Ref.set(instance.config, priorConfig) : Effect.void,
                  priorLimit !== undefined ? SubscriptionRef.set(instance.contextLimit, priorLimit) : Effect.void,
                ], { discard: true })
              : Effect.void,
          ),
          Effect.catchTag("SessionNotFound", () => Effect.fail(new SessionStorageFailed({ reason: "unavailable" }))),
        )
        if (!accepted) {
          yield* removeBlobs(directory, materialized.createdBlobIds).pipe(Effect.provide(platform))
          return
        }
        if (wasNew) yield* listChanged
      }).pipe(
        Effect.catchTag("AttachmentRejected", (error) => Effect.fail(invalid("blob_rejected", error.detail))),
      )),

      sendNow: (sessionId, messageId) => withSession(sessionId, (instance) => Effect.gen(function* () {
        yield* existing(instance, sessionId)
        const outcome = yield* decide(instance, sessionId, instance.facade.mutations.run(Commands.sendNow(messageId))).pipe(
          Effect.mapError((error) => typeof error === "string" ? rejected(error) : error),
        )
        if (outcome === "wake_backoff") yield* instance.backoff.wake
      })),

      withdraw: (sessionId, messageId) => withSession(sessionId, (instance) => Effect.zipRight(
        existing(instance, sessionId),
        decide(instance, sessionId, instance.facade.mutations.run(Commands.withdraw(messageId))).pipe(
          Effect.mapError((error) => typeof error === "string" ? rejected(error) : error),
        ),
      )),

      stop: (sessionId, turnId) => withSession(sessionId, (instance) => Effect.zipRight(
        existing(instance, sessionId),
        decide(instance, sessionId, instance.facade.mutations.run(Commands.stop(turnId))),
      )),

      setConfig: (sessionId, config) => withSession(sessionId, instance => Effect.gen(function* () {
        yield* existing(instance, sessionId)
        yield* SubscriptionRef.updateEffect(instance.preferences, () =>
          Effect.as(store.setConfig(sessionId, config), config)).pipe(Effect.mapError(storageFailed), Effect.uninterruptible)
      })),

      rename: (sessionId, from, title) => withSession(sessionId, (instance) => Effect.gen(function* () {
        yield* existing(instance, sessionId)
        yield* decide(instance, sessionId, instance.facade.mutations.run(Commands.rename({ from, title }))).pipe(
          Effect.mapError((error) => typeof error === "string" ? rejected(error) : error),
        )
        yield* listChanged
      })),

      remove: (sessionId) => instances.remove(sessionId).pipe(Effect.mapError(storageFailed), Effect.ensuring(listChanged)),

      watch: (sessionId) => Stream.unwrapScoped(Effect.gen(function* () {
        const instance = yield* Effect.mapError(instances.get(sessionId), storageFailed)
        const immediate = Stream.merge(
          Stream.map(instance.facade.queries.durable.changes(), () => "immediate" as const),
          Stream.merge(
            Stream.map(Stream.merge(instance.record.changes, instance.preferences.changes), () => "immediate" as const),
            Stream.map(instance.contextLimit.changes, () => "immediate" as const),
          ),
          { haltStrategy: "left" },
        )
        const throttled = Stream.map(instance.facade.queries.live.changes(), () => "throttled" as const)
        const triggers = rateLimitTriggers(
          Stream.merge(immediate, throttled, { haltStrategy: "left" }),
          WATCH_THROTTLE_MS,
        )
        const views = triggers.pipe(
          Stream.mapEffect(() =>
            Effect.all([
              SubscriptionRef.get(instance.record),
              instance.facade.queries.view.get(),
              SubscriptionRef.get(instance.contextLimit),
              SubscriptionRef.get(instance.preferences),
            ]),
          ),
          Stream.mapEffect(([record, parts, limit, config]) => Option.match(record, {
            onNone: () => Effect.fail(new SessionNotFound({ sessionId })),
            onSome: (found) => Effect.succeed(viewOf(found, parts, limit, config)),
          })),
        )
        const events = patchStream(views as Stream.Stream<never, SessionNotFound>, viewPatches as never).pipe(
          Stream.map((event): SessionWatchEvent => event._tag === "state" ? { _tag: "state", view: event.value as SessionView } : { _tag: "patch", ops: event.ops as never }),
          Stream.catchTags({
            PatchEncodeError: (error) => Stream.die(error),
            PatchDecodeError: (error) => Stream.die(error),
            PatchNavigationError: (error) => Stream.die(error),
            PatchSchemaError: (error) => Stream.die(new Error(`patch schema path ${JSON.stringify(error.path)}`)),
          }),
        )
        const ending = Stream.unwrap(Effect.map(instance.closed, (closure): Stream.Stream<SessionWatchEvent, SessionStorageFailed> => {
          switch (closure._tag) {
            case "Removed":
              return Stream.concat(Stream.as(Stream.fromEffect(instance.removed), { _tag: "removed" } as SessionWatchEvent), Stream.never)
            case "Failed":
              return Stream.fromEffect(failedWith(closure))
            case "Closed":
              return Stream.never
          }
        }))
        return Stream.concat(events, ending)
      })),

      readToolOutput: (sessionId, blobId, offset, limit) => withSession(sessionId, (instance) => Effect.gen(function* () {
        const current = yield* existing(instance, sessionId)
        const blob = HashMap.get(current.session.blobs, blobId)
        if (Option.isNone(blob)) return yield* Effect.fail(invalid("no_such_output"))
        const file = blobFilePath(path, store.directory(sessionId), blobId)
        const text = yield* fs.readFileString(file).pipe(Effect.mapError(() => invalid("no_such_output", "The saved output file is missing.")))
        const lines = text.split("\n")
        return { text: lines.slice(offset, offset + limit).join("\n"), offset, totalLines: lines.length } satisfies ToolOutputPage
      })),

      readBlob: (sessionId, blobId) => withSession(sessionId, (instance) => Effect.gen(function* () {
        const current = yield* existing(instance, sessionId)
        const blob = HashMap.get(current.session.blobs, blobId)
        if (Option.isNone(blob)) return yield* Effect.fail(invalid("blob_rejected", "No such file in this conversation."))
        const file = blobFilePath(path, store.directory(sessionId), blobId)
        const bytes = yield* fs.readFile(file).pipe(Effect.mapError(() => invalid("blob_rejected", "The saved file is missing.")))
        return { mediaType: blob.value.mediaType, data: Buffer.from(bytes).toString("base64") } satisfies BlobBytes
      })),
    })
  }),
)

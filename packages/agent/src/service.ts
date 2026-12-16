import { homedir, release } from "node:os"
import { capabilitiesOf as servedCapabilities } from "./capabilities"
import type { CommandExecutor } from "@effect/platform/CommandExecutor"
import { FileSystem } from "@effect/platform/FileSystem"
import { Path } from "@effect/platform/Path"
import { Cause, Context, Data, DateTime, Effect, Either, HashMap, Layer, Option, Stream, SubscriptionRef } from "effect"
import type { Closure, EngineClosed, EventSettlementError } from "@magnitudedev/event-engine"
import { ServableModelsUnavailable } from "@magnitudedev/acn-protocol"
import type { RawMentionOccurrence, RawMessageUpload } from "@magnitudedev/acn-protocol/schemas/attachments"
import { canonicalExtensionForImageMediaType } from "@magnitudedev/acn-protocol/schemas/attachments"
import type { Attachment, AgentModelCapabilities, SessionContext, TurnSettings } from "@magnitudedev/acn-protocol/schemas/agent-event"
import type { AttachmentId, MessageId, SessionId, StopId, ToolCallId } from "@magnitudedev/acn-protocol/schemas/identifier"
import type { ServingModelId } from "@magnitudedev/acn-protocol/schemas/serving-usage"
import {
  type AttachmentBytes,
  InvalidSessionRequest,
  type InvalidSessionReason,
  SessionNotFound,
  SessionStorageFailed,
  type SessionWatchEvent,
  type ToolOutputPage,
  type WithdrawnMessage,
} from "@magnitudedev/acn-protocol/schemas/session"
import { SessionView, type SessionPage, type SessionSummary } from "@magnitudedev/acn-protocol/schemas/transcript"
import { committedSessionRecord, isSessionStoreError, SessionStore, type SessionRecord, type SessionStoreError } from "@magnitudedev/storage"
import { compilePatchMap, patchStream } from "@magnitudedev/utils/patch"
import { AttachmentRejected, materializeMentions, materializeUploads } from "./attachments"
import * as Commands from "./commands"
import { AgentEngine, settled } from "./engine"
import { AgentInference } from "./inference"
import { makeInstances } from "./instances"

import { SYSTEM_PROMPT } from "./prompt"
import { Live } from "./projections/live"
import { Seen } from "./projections/seen"
import { Session, type SessionState } from "./projections/session"
import { Step } from "./projections/step"
import { runningTurn, Turn, type TurnState } from "./projections/turn"
import { Transcript } from "./projections/transcript"
import { estimatedPromptTokens, Window, type WindowState } from "./projections/window"
import { AgentSkills, CurrentSession, InferenceObserver } from "./services"
import { machineShell, renderToolDefinitions } from "./tools"
import { TurnWorker } from "./worker"

export interface SendRequest {
  readonly sessionId: SessionId
  readonly messageId: MessageId
  readonly text: string
  readonly uploads: ReadonlyArray<RawMessageUpload>
  readonly savedAttachments: ReadonlyArray<AttachmentId>
  readonly mentions: ReadonlyArray<RawMentionOccurrence>
  readonly model: ServingModelId
  readonly reasoningEffort: Option.Option<string>
  readonly settings: TurnSettings
}

type Failures = SessionNotFound | InvalidSessionRequest | SessionStorageFailed

export interface Sessions {
  readonly list: (offset: number, limit: number) => Effect.Effect<SessionPage, SessionStorageFailed>
  readonly send: (request: SendRequest) => Effect.Effect<void, InvalidSessionRequest | ServableModelsUnavailable | SessionStorageFailed>
  readonly sendNow: (sessionId: SessionId, messageId: MessageId) => Effect.Effect<void, Failures>
  readonly withdraw: (sessionId: SessionId, messageId: MessageId) => Effect.Effect<WithdrawnMessage, Failures>
  readonly stop: (sessionId: SessionId, stopId: StopId) => Effect.Effect<ReadonlyArray<WithdrawnMessage>, Failures>
  readonly selectModel: (sessionId: SessionId, model: ServingModelId) => Effect.Effect<void, Failures | ServableModelsUnavailable>
  readonly rename: (sessionId: SessionId, from: string, title: string) => Effect.Effect<void, Failures>
  readonly remove: (sessionId: SessionId) => Effect.Effect<void, SessionStorageFailed>
  readonly watch: (sessionId: SessionId) => Stream.Stream<SessionWatchEvent, SessionNotFound | SessionStorageFailed>
  readonly readToolOutput: (sessionId: SessionId, callId: ToolCallId, offset: number, limit: number) => Effect.Effect<ToolOutputPage, Failures>
  readonly readAttachment: (sessionId: SessionId, attachmentId: AttachmentId) => Effect.Effect<AttachmentBytes, Failures>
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


const summaryOf = (record: SessionRecord, turn: TurnState): SessionSummary => ({
  id: record.id,
  title: record.title,
  time: { created: ms(record.time.created), updated: ms(record.time.updated) },
  messageCount: record.messageCount,
  running: Option.isSome(runningTurn(turn)),
})

const viewOf = (record: SessionRecord, parts: Parts): SessionView => ({
  session: summaryOf(record, parts.turn),
  model: parts.session.model,
  context: {
    used: estimatedPromptTokens(parts.window),
    limit: Option.flatMap(parts.session.capabilities, (capabilities) => capabilities.contextLength),
  },
  transcript: parts.transcript,
  live: parts.live,
})

const viewPatches = compilePatchMap(SessionView)

interface Instance {
  readonly record: SubscriptionRef.SubscriptionRef<Option.Option<SessionRecord>>
  readonly closed: Effect.Effect<Closure<SessionStoreError>>
  readonly removed: Effect.Effect<void, SessionStorageFailed>
  readonly facade: ReturnType<typeof AgentFacade.make>
  readonly awaitIdle: Effect.Effect<void>
  readonly close: (reason: "closed" | "removed") => Effect.Effect<void>
  readonly failed: Effect.Effect<boolean>
}

class ModelRejected extends Data.TaggedError("ModelRejected")<{ readonly reason: InvalidSessionReason }> {}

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
        const record = yield* SubscriptionRef.make(yield* store.record(sessionId))
        const log = store.session(sessionId)
        const runtime = yield* settled(AgentEngineDefinition.open({
          store: {
            read: log.read,
            commit: (events) => Effect.zipRight(log.commit(events), SubscriptionRef.update(record, (current) => committedSessionRecord(sessionId, current, events))),
          },
          recover: (context) => Effect.tap(Commands.recover(context), (ended) => ended ? listChanged : Effect.void),
        })).pipe(
          Effect.provideService(CurrentSession, { id: sessionId, directory: store.directory(sessionId) }),
          Effect.provideService(AgentInference, inference),
          Effect.provideService(InferenceObserver, observer),
          Effect.provideService(AgentSkills, skills),
          Effect.provide(platform),
        )
        const facade = AgentFacade.make({ runtime })
        // The list follows each turn starting or ending and each change to the record.
        yield* Effect.forkScoped(facade.queries.view.changes().pipe(
          Stream.map((parts) => Option.isSome(runningTurn(parts.turn))),
          Stream.changes,
          Stream.drop(1),
          Stream.runForEach(() => listChanged),
        ))
        return {
          record,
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
      Option.isSome(current.session.context) ? Effect.succeed(current) : Effect.fail(new SessionNotFound({ sessionId })))

    const rejected = (rejection: Commands.Rejection) => invalid(rejection)

    /** The model's capabilities, from what inference serves. */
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

    const sessionContext = Effect.sync((): SessionContext => {
      const shell = machineShell()
      return {
        homeDirectory: homedir(),
        os: `${process.platform === "darwin" ? "macOS" : process.platform === "win32" ? "Windows" : "Linux"} (${release()})`,
        shell: shell.name,
        date: new Date().toISOString().slice(0, 10),
        systemPrompt: SYSTEM_PROMPT,
        tools: renderToolDefinitions(shell),
      }
    })

    const attachmentFile = (sessionId: SessionId, attachment: Attachment) => {
      const folder = path.join(store.directory(sessionId), "attachments")
      switch (attachment._tag) {
        case "image":
        case "mentioned_image":
          return Option.some({ file: path.join(folder, `${attachment.image.id}.${canonicalExtensionForImageMediaType(attachment.image.mediaType)}`), mediaType: attachment.image.mediaType as string })
        case "file":
          return Option.some({ file: path.join(folder, attachment.id + path.extname(attachment.name)), mediaType: attachment.mediaType })
        default:
          return Option.none()
      }
    }

    const listed = (record: SessionRecord): Effect.Effect<SessionSummary> =>
      Effect.flatMap(instances.current(record.id), Option.match({
        onNone: () => Effect.succeed(summaryOf(record, { turn: { _tag: "idle" }, pending: [] })),
        onSome: (instance) => Effect.map(instance.facade.queries.states.get(), (current) => summaryOf(record, current.turn)),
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
        const context = yield* Option.match(current.session.context, { onSome: Effect.succeed, onNone: () => sessionContext })
        const uploaded = yield* materializeUploads(directory, request.uploads).pipe(Effect.provide(platform))
        const saved = yield* Effect.forEach(request.savedAttachments, (id) => Option.match(HashMap.get(current.session.attachments, id), {
          onNone: () => Effect.fail(new AttachmentRejected({ detail: "An attachment is no longer saved in this conversation." })),
          onSome: Effect.succeed,
        }))
        const mentioned = yield* materializeMentions(directory, context.homeDirectory, request.mentions).pipe(Effect.provide(platform))
        const wasNew = Option.isNone(current.session.context)
        yield* decide(instance, request.sessionId, instance.facade.mutations.run(Commands.send({
          messageId: request.messageId,
          text: request.text,
          attachments: [...saved, ...uploaded, ...mentioned],
          model: request.model,
          capabilities,
          reasoningEffort: request.reasoningEffort,
          settings: request.settings,
          context,
          skills: yield* skills.offered,
        }))).pipe(Effect.catchTag("SessionNotFound", () => Effect.fail(new SessionStorageFailed({ reason: "unavailable" }))))
        if (wasNew) yield* listChanged
      }).pipe(
        Effect.catchTag("AttachmentRejected", (error) => Effect.fail(invalid("attachment_rejected", error.detail))),
      )),
      sendNow: (sessionId, messageId) => withSession(sessionId, (instance) => Effect.zipRight(existing(instance, sessionId),
        decide(instance, sessionId, instance.facade.mutations.run(Commands.sendNow(messageId))).pipe(Effect.mapError((error) => typeof error === "string" ? rejected(error) : error)))),
      withdraw: (sessionId, messageId) => withSession(sessionId, (instance) => Effect.zipRight(existing(instance, sessionId),
        decide(instance, sessionId, instance.facade.mutations.run(Commands.withdraw(messageId))).pipe(Effect.mapError((error) => typeof error === "string" ? rejected(error) : error)))),
      stop: (sessionId, stopId) => withSession(sessionId, (instance) => Effect.zipRight(existing(instance, sessionId),
        decide(instance, sessionId, instance.facade.mutations.run(Commands.stop(stopId))))),
      selectModel: (sessionId, model) => withSession(sessionId, (instance) => Effect.gen(function* () {
        yield* existing(instance, sessionId)
        const capabilities = yield* capabilitiesOf(model, Option.none())
        yield* decide(instance, sessionId, instance.facade.mutations.run(Commands.selectModel(model, capabilities)))
      })),
      rename: (sessionId, from, title) => withSession(sessionId, (instance) => Effect.gen(function* () {
        yield* existing(instance, sessionId)
        const record = yield* SubscriptionRef.get(instance.record)
        const current = Option.match(record, { onNone: () => "", onSome: (found) => found.title })
        yield* decide(instance, sessionId, instance.facade.mutations.run(Commands.rename({ from, title, current }))).pipe(
          Effect.mapError((error) => typeof error === "string" ? rejected(error) : error),
        )
        yield* listChanged
      })),
      remove: (sessionId) => instances.remove(sessionId).pipe(Effect.mapError(storageFailed), Effect.ensuring(listChanged)),
      watch: (sessionId) => Stream.unwrapScoped(Effect.gen(function* () {
        const instance = yield* Effect.mapError(instances.get(sessionId), storageFailed)
        const triggers = Stream.merge(
          Stream.map(instance.facade.queries.view.changes(), () => undefined),
          Stream.map(instance.record.changes, () => undefined),
          { haltStrategy: "left" },
        )
        const views = triggers.pipe(
          Stream.mapEffect(() => Effect.all([SubscriptionRef.get(instance.record), instance.facade.queries.view.get()])),
          Stream.mapEffect(([record, parts]) => Option.match(record, {
            onNone: () => Effect.fail(new SessionNotFound({ sessionId })),
            onSome: (found) => Effect.succeed(viewOf(found, parts)),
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
      readToolOutput: (sessionId, callId, offset, limit) => withSession(sessionId, (instance) => Effect.gen(function* () {
        const current = yield* existing(instance, sessionId)
        const entry = current.window.entries.find((candidate) => candidate._tag === "tool" && candidate.callId === callId)
        if (entry === undefined || entry._tag !== "tool") return yield* Effect.fail(invalid("no_such_output"))
        const saved = path.join(store.directory(sessionId), "outputs", `${callId}.txt`)
        const text = yield* fs.readFileString(saved).pipe(Effect.orElseSucceed(() => entry.modelText))
        const lines = text.split("\n")
        return { text: lines.slice(offset, offset + limit).join("\n"), offset, totalLines: lines.length } satisfies ToolOutputPage
      })),
      readAttachment: (sessionId, attachmentId) => withSession(sessionId, (instance) => Effect.gen(function* () {
        const current = yield* existing(instance, sessionId)
        const attachment = HashMap.get(current.session.attachments, attachmentId)
        if (Option.isNone(attachment)) return yield* Effect.fail(invalid("attachment_rejected", "No such attachment."))
        if (attachment.value._tag === "text_file") {
          return { mediaType: "text/plain", data: Buffer.from(attachment.value.content).toString("base64") } satisfies AttachmentBytes
        }
        const located = attachmentFile(sessionId, attachment.value)
        if (Option.isNone(located)) return yield* Effect.fail(invalid("attachment_rejected", "This attachment has no saved file."))
        const bytes = yield* fs.readFile(located.value.file).pipe(Effect.mapError(() => invalid("attachment_rejected", "The attachment's file is missing.")))
        return { mediaType: located.value.mediaType, data: Buffer.from(bytes).toString("base64") } satisfies AttachmentBytes
      })),
    })
  }),
)


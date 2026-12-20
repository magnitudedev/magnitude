import { useCallback, useContext, useEffect, useRef, useState, type MouseEvent } from "react"
import { Atom, RegistryContext, Result, useAtomSet, useAtomValue } from "@effect-atom/atom-react"
import { Cause, Effect, Option, Schema } from "effect"
import {
  generateSessionId,
  RequestedTurnSettings,
  ServingModelId,
  type PendingMessage,
  type SessionConfig,
  type SessionId,
  type StoredFile,
  type UserEntry,
  type UserPart,
  type WithdrawnMessage,
} from "@magnitudedev/sdk"
import {
  chatStartingSettings,
  draftSendable,
  emptyDraft,
  hasPendingImageUpload,
  idleLive,
  localModelResidency,
  reasoningEffortFor,
  mergeDrafts,
  restoreToDraft,
  selectedSession,
  sessionDraft,
  sessionRequestSettings,
  sessionSend,
  type SessionRequestSettings,
  type WatchedSession,
  useAgentClient,
} from "@magnitudedev/client-common"
import { PlusIcon, XIcon } from "@phosphor-icons/react"
import { Button } from "./ui/button"
import { MagnitudeMark } from "./magnitude-mark"
import { ErrorNotice } from "./error-notice"
import { SkeletonLine } from "./page-skeletons"
import { errorText, none, number, value } from "./chat/shared"
import { TurnStatus } from "./chat/activity"
import { ChatTitle } from "./chat/chat-title"
import { PermissionsPicker } from "./chat/permissions-picker"
import { Composer } from "./chat/composer"
import { ModelPicker, type PickerModel } from "./chat/model-picker"
import { chatModelsPending, useChatModels } from "./chat/served-models"
import { ChatSkeleton, ChatTranscriptSkeleton } from "./chat/skeletons"
import { Transcript } from "./chat/transcript"
import { closeAttachmentsOf, useOpenInPanel, usePanel } from "./panel/state"
import { useNavigate } from "../session"
import type { ServiceObservation } from "../service-view"

/** A new conversation's opening message, shown while its watch opens so the user's message never flashes away. */
const openingMessage = Atom.keepAlive(Atom.make<{ readonly sessionId: SessionId; readonly entry: UserEntry } | null>(null))

export function ChatPage({ observation }: { observation?: ServiceObservation }) {
  const id = useAtomValue(selectedSession)
  const select = useAtomSet(selectedSession)
  const [, updatePanel] = usePanel()
  const modelsSettled = useRef(false)
  useEffect(() => { updatePanel((state) => closeAttachmentsOf(state, id)) }, [id, updatePanel])
  if (observation !== undefined) {
    const service = Result.isSuccess(observation.service) ? observation.service.value : null
    if (service?._tag !== "Ready") {
      modelsSettled.current = false
      if (Result.isFailure(observation.service)) {
        return <ErrorNotice title="Magnitude needs your attention" description="The inference service is unavailable." />
      }
      return <ChatSkeleton startingService />
    }
  }
  return <ChatView key={id ?? "new"} id={id} select={select} modelsSettled={modelsSettled} />
}

function ChatView({
  id,
  select,
  modelsSettled,
}: {
  id: SessionId | null
  select: (id: SessionId | null) => void
  modelsSettled: { current: boolean }
}) {
  const client = useAgentClient()
  const registry = useContext(RegistryContext)
  const navigate = useNavigate()
  const draftAtom = sessionDraft(id)
  const draft = useAtomValue(draftAtom)
  const setDraft = useAtomSet(draftAtom)
  const watched = useAtomValue(id ? client.Session.WatchSession({ sessionId: id }) : unwatched).result
  const state = Result.isSuccess(watched) ? watched.value : null
  const view = state?._tag === "open" ? state.view : null
  const removed = (state?._tag === "removed")
    || (Result.isFailure(watched) && Option.exists(Cause.failureOption(watched.cause), (error) => error._tag === "SessionNotFound"))
  const running = view?.session.running ?? false

  const { result: modelResult, local, models, preferred, resolveModelId, localFor, nameOf, contextFor } = useChatModels()
  const savedResult = useAtomValue(client.Session.ListModelDefaults({})).result
  const saved = Result.isSuccess(savedResult) ? savedResult.value : {}

  const config = view?.config ?? draft.settings
  const mode = value(config.mode ?? none()) ?? "full"
  const rawModelId = value(config.model ?? none()) ?? (view && value(view.model)) ?? preferred
  const modelId = rawModelId ? resolveModelId(rawModelId) : undefined
  const model = models.find((m) => m.id === modelId)

  // A chat chooses its model and thinking level; every other setting is its model's, set in Settings → Chat.
  const base: SessionRequestSettings = model ? chatStartingSettings(model, saved) : sessionRequestSettings(none())
  const settings: SessionRequestSettings = { ...base, reasoningEffort: Option.orElse(config.reasoningEffort ?? none(), () => base.reasoningEffort) }
  const effort = reasoningEffortFor(model, settings.reasoningEffort)
  const effective: SessionRequestSettings = { ...settings, model: modelId ? Option.some(ServingModelId.make(modelId)) : none(), reasoningEffort: effort }
  const settingsValid = Schema.is(Schema.typeSchema(RequestedTurnSettings))(effective)
  const saveConfig = useAtomSet(client.Session.SetSessionConfig, { mode: "promise" })
  const savingConfig = useAtomValue(client.Session.SetSessionConfig).waiting

  const modelLabel = (servedId: string) => {
    const found = models.find((m) => m.id === servedId)
    return found ? nameOf(found) : servedId
  }

  const send = useAtomSet(client.Session.SendMessage, { mode: "promise" })
  const sendState = useAtomValue(client.Session.SendMessage)
  const stop = useAtomSet(client.Session.StopTurn, { mode: "promise" })
  const stopState = useAtomValue(client.Session.StopTurn)
  const sendNow = useAtomSet(client.Session.SendNow, { mode: "promise" })
  const withdraw = useAtomSet(client.Session.WithdrawMessage, { mode: "promise" })
  const input = useRef<HTMLTextAreaElement>(null)
  const scroller = useRef<HTMLDivElement>(null)
  const [notice, setNotice] = useState<string | null>(null)
  const failed = (result: Result.Result<unknown, unknown>) => setNotice(errorText(result) ?? "This action could not be completed. Please try again.")
  const changing = savingConfig || sendState.waiting || (id !== null && !view)
  const patch = (change: Partial<SessionConfig>) => {
    if (changing) return
    if (id === null) {
      setDraft({ ...draft, settings: { ...draft.settings, ...change } })
    } else if (view) {
      void saveConfig({ sessionId: id, config: { ...view.config, ...change } })
        .catch(() => failed(registry.get(client.Session.SetSessionConfig)))
    }
  }
  const opening = useAtomValue(openingMessage)
  const setOpening = useAtomSet(openingMessage)
  useEffect(() => { if (opening && !Result.isInitial(watched)) setOpening(null) }, [opening, watched, setOpening])

  const follow = useRef(true)
  const lastScrollTop = useRef(0)
  const followScroll = useCallback(() => {
    const node = scroller.current
    if (!node) return
    const distance = node.scrollHeight - node.clientHeight - node.scrollTop
    if (node.scrollTop < lastScrollTop.current && distance > 2) follow.current = false
    else if (distance < 32) follow.current = true
    lastScrollTop.current = node.scrollTop
  }, [])
  // Opening or closing a row means the user is reading there, so the transcript stops following its end:
  // the row stays where it was clicked and opens below it, until the user scrolls back to the bottom.
  const holdPlace = useCallback((event: MouseEvent) => {
    if (event.target instanceof Element && event.target.closest(".workspace-activity button[aria-expanded]")) {
      follow.current = false
    }
  }, [])
  const pinTranscript = useCallback((content: HTMLDivElement) => {
    const observer = new ResizeObserver(() => {
      const node = scroller.current
      if (node && follow.current) {
        node.scrollTop = node.scrollHeight
        lastScrollTop.current = node.scrollTop
      }
    })
    observer.observe(content)
    return () => observer.disconnect()
  }, [])

  const visionBlocked = model !== undefined && !model.architecture.input_modalities.includes("image") && hasPendingImageUpload(draft.uploads)
  const canSend = draftSendable(draft) && model !== undefined && !visionBlocked && settingsValid && !changing
  const submit = async () => {
    if (visionBlocked) {
      setNotice("This model cannot view images. Choose a vision model or remove the attached image.")
      return
    }
    if (!canSend || !modelId) return
    const sessionId = id ?? Effect.runSync(generateSessionId)
    const current = registry.get(draftAtom)
    const payload = Effect.runSync(sessionSend(sessionId, current, {
      model: ServingModelId.make(modelId),
      mode,
      reasoningEffort: effort,
      settings: Object.fromEntries(Object.entries(effective).filter(([key]) => key !== "model" && key !== "reasoningEffort")) as never,
    }))
    follow.current = true
    if (scroller.current) {
      scroller.current.scrollTop = scroller.current.scrollHeight
      lastScrollTop.current = scroller.current.scrollTop
    }
    // The draft empties as the message leaves, so what is typed while it is sent stays; a failed send puts it back.
    setDraft({ ...emptyDraft, settings: current.settings })
    try {
      await send(payload)
      if (!id) {
        setDraft(latest => ({ ...latest, settings: {} }))
        // A new conversation opens only while the new-chat view is still the one shown.
        if (registry.get(selectedSession) === null) {
          setOpening({
            sessionId,
            entry: {
              _tag: "user",
              id: payload.messageId,
              time: Date.now(),
              parts: payload.text.length > 0 ? [{ _tag: "text", text: payload.text }] : [],
            },
          })
          select(sessionId)
        }
      }
      input.current?.focus()
    } catch {
      failed(registry.get(client.Session.SendMessage))
      const typed = registry.get(draftAtom)
      setDraft(mergeDrafts(current, typed))
    }
  }
  const returnToComposer = (messages: ReadonlyArray<WithdrawnMessage>) => {
    if (messages.length === 0) return
    setDraft(restoreToDraft(registry.get(draftAtom), messages))
    input.current?.focus()
  }
  const onStop = async () => {
    if (!id || !view || Option.isNone(view.activeTurnId)) return
    try {
      returnToComposer(await stop({ sessionId: id, turnId: view.activeTurnId.value }))
    } catch {
      failed(registry.get(client.Session.StopTurn))
    }
  }
  const onEditPending = async (message: PendingMessage) => {
    if (!id) return
    try {
      returnToComposer([await withdraw({ sessionId: id, messageId: message.id })])
    } catch {
      failed(registry.get(client.Session.WithdrawMessage))
    }
  }
  const onSendNow = (message: PendingMessage) => {
    if (!id) return
    sendNow({ sessionId: id, messageId: message.id }).catch(() => failed(registry.get(client.Session.SendNow)))
  }
  const openInPanel = useOpenInPanel()
  const openFile = useCallback((path: string) => openInPanel({ _tag: "path", path }), [openInPanel])
  const openBlob = useCallback((file: StoredFile) => {
    if (!id) return
    openInPanel({ _tag: "blob", sessionId: id, file })
  }, [id, openInPanel])
  const openPart = useCallback((part: Exclude<UserPart, { _tag: "text" }>) => {
    if (!id) return
    switch (part._tag) {
      case "file_mention":
      case "directory_mention":
        return openInPanel({ _tag: "path", path: part.path })
      case "skill":
        return openInPanel({ _tag: "path", path: `${part.path}/SKILL.md` })
      case "file":
        return openInPanel({ _tag: "blob", sessionId: id, file: part.file })
    }
  }, [id, openInPanel])

  const switchingLater = running && view !== null && Option.isSome(view.model) && modelId !== undefined && view.model.value !== modelId
  const lastEntry = view?.transcript.entries.at(-1)
  const terminalUnfit = lastEntry?._tag === "notice" && (lastEntry.kind === "failed" || lastEntry.kind === "compaction_failed")
  const overflows = model !== undefined
    && view !== null
    && !running
    && !view.live.compacting
    && !terminalUnfit
    && view.transcript.entries.length > 2
    && view.context.used > (model.context_length || Infinity) * 0.85
  const error = errorText(savedResult) ?? errorText(modelResult)

  const pickerModels: readonly PickerModel[] = models.map((m) => {
    const found = localFor(m.id)
    const note = [
      view && Option.isSome(view.model) && view.model.value !== m.id && view.transcript.entries.length > 0 ? `Re-reads ${number(view.context.used)} tokens` : null,
      view !== null && m.context_length > 0 && view.context.used > m.context_length * 0.85 ? "will compact" : null,
      m.id in saved ? "Custom settings" : null,
    ].filter(Boolean).join(" · ") || null
    return {
      model: m,
      name: nameOf(m),
      context: contextFor(m),
      loaded: found !== undefined && Option.exists(localModelResidency(found), (r) => r._tag === "Ready"),
      note,
    }
  })

  if (chatModelsPending({ servable: modelResult, local, defaults: savedResult, models, settled: modelsSettled.current })) {
    return <ChatSkeleton />
  }
  modelsSettled.current = true
  const loadingConversation = id !== null && Result.isInitial(watched) && opening?.sessionId !== id

  return (
    <section aria-label="Chat" className="flex min-h-0 flex-1 flex-col">
      <div className="mb-4 flex shrink-0 items-center justify-between gap-3">
        {loadingConversation ? (
          <SkeletonLine className="h-7 text-[17px]" width="12rem" />
        ) : (
          <ChatTitle session={view?.session ?? null} />
        )}
        <Button variant="ghost" className="shrink-0" disabled={sendState.waiting} onClick={() => select(null)}>
          <PlusIcon />
          New chat
        </Button>
      </div>
      <div className="relative flex min-h-0 flex-1">
        <div className="flex min-w-0 flex-1 flex-col">
          <div ref={scroller} onScroll={followScroll} onClickCapture={holdPlace} className="chat-scroll relative min-h-0 flex-1 overflow-y-auto">
            {id && Result.isInitial(watched) && opening?.sessionId === id ? (
              <div className="mx-auto max-w-[760px] space-y-5 pb-8 pt-7 pr-1">
                <Transcript entries={[opening.entry]} live={idleLive} running actions={{ sessionId: id, notify: setNotice, openFile, openBlob, openPart, modelName: modelLabel }} />
              </div>
            ) : loadingConversation ? (
              <ChatTranscriptSkeleton />
            ) : id && removed ? (
              <p className="py-10 text-sm text-slate-500">This conversation was deleted.</p>
            ) : Result.isFailure(watched) ? (
              <ErrorNotice title="Couldn’t open this chat" description={errorText(watched) ?? "Please try again."} />
            ) : !view || view.transcript.entries.length === 0 ? (
              <div className="flex h-full min-h-40 items-center justify-center">
                <MagnitudeMark className="chat-mark" />
                <h2 className="workspace-welcome">What do you want to work on today?</h2>
              </div>
            ) : (
              <div ref={pinTranscript} className="mx-auto max-w-[760px] space-y-5 pb-8 pt-7 pr-1">
                <Transcript
                  entries={view.transcript.entries}
                  live={view.live}
                  running={running}
                  actions={{ sessionId: view.session.id, notify: setNotice, openFile, openBlob, openPart, modelName: modelLabel }}
                />
              </div>
            )}
          </div>
          <div className="mx-auto w-full max-w-[760px] shrink-0 pb-4 pt-3">
            {running && view && <TurnStatus live={view.live} />}
            {(notice || error) && (
              <div role="alert" className="mb-3 flex items-start justify-between gap-3 text-xs leading-5 text-red-600 dark:text-red-400">
                <span>{notice ?? error}</span>
                <button type="button" aria-label="Dismiss notice" onClick={() => setNotice(null)}><XIcon /></button>
              </div>
            )}
            {visionBlocked && (
              <p role="alert" className="mb-3 text-xs text-orange-700 dark:text-orange-400">This model cannot view images. Choose a vision model or remove the attached image.</p>
            )}
            {!settingsValid && <p role="alert" className="mb-3 text-xs text-red-600 dark:text-red-400">Check this model’s values in Settings → Chat before sending.</p>}
            {switchingLater && <p className="mb-2 text-xs text-slate-500">The new model takes over when this turn ends.</p>}
            {!switchingLater && overflows && <p className="mb-2 text-xs text-slate-500">The conversation will be compacted to fit this model.</p>}
            <Composer
              draft={draft}
              setDraft={setDraft}
              pending={view?.transcript.pending ?? []}
              running={running}
              canSend={canSend}
              sending={sendState.waiting}
              stopping={stopState.waiting}
              onSubmit={() => void submit()}
              onStop={() => void onStop()}
              onSendNow={onSendNow}
              onEditPending={(message) => void onEditPending(message)}
              context={view?.context}
              compacting={view?.live.compacting ?? false}
              inputRef={input}
              notify={setNotice}
              permissions={id && !view ? null :
                <PermissionsPicker mode={mode} disabled={changing} onChange={next => patch({ mode: Option.some(next) })} />}
              controls={
                <ModelPicker
                  disabled={changing}
                  models={pickerModels}
                  model={model}
                  name={model ? nameOf(model) : modelId ? "Model unavailable" : "Select model"}
                  selected={settings.reasoningEffort}
                  onModel={(m) => patch({ model: Option.some(ServingModelId.make(m.id)), reasoningEffort: chatStartingSettings(m, saved).reasoningEffort })}
                  onEffort={(next) => patch({ reasoningEffort: Option.some(next) })}
                  onManage={() => navigate("models")}
                />
              }
            />
          </div>
        </div>
      </div>
    </section>
  )
}

const unwatched = Atom.make({
  result: Result.initial<WatchedSession, never>(),
  fetchStatus: "idle" as const,
  isStale: false,
  dataUpdatedAt: Option.none<number>(),
  failureCount: 0,
})

import { translateUi, useUiText, type UiTranslator } from "../i18n/draft"
import { useCallback, useContext, useEffect, useLayoutEffect, useRef, useState, type MouseEvent } from "react"
import { Atom, RegistryContext, Result, useAtomSet, useAtomValue } from "@effect-atom/atom-react"
import { Cause, Effect, Option, Schema } from "effect"
import {
  generateSessionId,
  InvalidSessionRequest,
  RequestedTurnSettings,
  ServingModelId,
  type NoticeEntry,
  type PendingMessage,
  configPatch,
  type SessionConfig,
  type SessionConfigChange,
  type SessionId,
  type StoredFile,
  type TranscriptEntry,
  type UserEntry,
  type UserPart,
  type WithdrawnMessage,
} from "@magnitudedev/sdk"
import {
  chatSendSettings,
  chatStartingSettings,
  draftSendable,
  emptyDraft,
  hasPendingImageUpload,
  idleLive,
  localModelResidency,
  reasoningEffortFor,
  mergeDrafts,
  preparingUploads,
  restoreToDraft,
  selectedSession,
  sessionDraft,
  sessionRequestSettings,
  type SessionDraft,
  sessionSend,
  type WatchedSession,
  useAgentClient,
} from "@magnitudedev/client-common"
import { PlusIcon, XIcon } from "@phosphor-icons/react"
import { Button } from "./ui/button"
import { MagnitudeMark } from "./magnitude-mark"
import { ErrorNotice } from "./error-notice"
import { SkeletonLine } from "./page-skeletons"
import { errorText, none, number, value } from "./chat/shared"
import { ChatTitle } from "./chat/chat-title"
import { PermissionsPicker } from "./chat/permissions-picker"
import { attachFiles, Composer, draftToSend, removePreparing } from "./chat/composer"
import { clearLastFolder, readLastFolder, saveLastFolder } from "./chat/folder"
import { ModelPicker, type PickerModel } from "./chat/model-picker"
import { SessionFolderPicker } from "./chat/session-folder-picker"
import { chatModelsPending, useChatModels } from "./chat/served-models"
import { ChatSkeleton, ChatTranscriptSkeleton } from "./chat/skeletons"
import { noticeText, Transcript } from "./chat/transcript"
import { activeSessionCwd, closeAttachmentsOf, HOME, skillFile, syncBlankTabsRoot, useOpenInPanel, usePanel } from "./panel/state"
import { useNavigate, useServerHomeDirectory, useServerPlatform, useSession } from "../session"
import type { ServiceObservation } from "../service-view"

/** A new conversation's opening message, shown while its watch opens so the user's message never flashes away. */
const openingMessage = Atom.keepAlive(Atom.make<{ readonly sessionId: SessionId; readonly entry: UserEntry } | null>(null))

/** Formats the desktop notification shown when an agent turn pauses at the configured tool-call cap. */
export const toolLimitPauseNotification = (sessionTitle: string, entry: NoticeEntry, trUi: UiTranslator = (source, params) => translateUi("en", source, params)) => {
  const summary = noticeText(entry, trUi)
  const title = sessionTitle.trim()
  return {
    title: trUi("Agent paused"),
    body: title.length > 0 ? `${title}: ${summary}` : summary,
  }
}

/** Returns any newly observed `tool_limit` notice entries not present in `seenTurnIds`. */
export const newToolLimitNotices = (
  seenTurnIds: ReadonlySet<string>,
  entries: ReadonlyArray<TranscriptEntry>,
): ReadonlyArray<NoticeEntry> =>
  entries.filter((entry): entry is NoticeEntry =>
    entry._tag === "notice" && entry.kind === "tool_limit" && !seenTurnIds.has(entry.turnId),
  )

export function ChatPage({ observation }: { observation?: ServiceObservation }) {
  const trUi = useUiText()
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
        return <ErrorNotice title={trUi("Magnitude needs your attention")} description={trUi("The inference service is unavailable.")} />
      }
      const stopping = service?._tag === "Stopping"
      return <ChatSkeleton startingService={!stopping} stoppingService={stopping} existing={id !== null} />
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
  const trUi = useUiText()
  const [welcomeBefore, welcomeAfter] = trUi("What would you like to work on in {folder}?", { folder: "\u0000" }).split("\u0000")
  const client = useAgentClient()
  const session = useSession()
  const registry = useContext(RegistryContext)
  const navigate = useNavigate()
  const homeDirectory = useServerHomeDirectory()
  const platform = useServerPlatform()
  const setActiveCwd = useAtomSet(activeSessionCwd)
  const [, updatePanel] = usePanel()
  const draftAtom = sessionDraft(id)
  const draft = useAtomValue(draftAtom)
  const setDraft = useAtomSet(draftAtom)
  const preparing = useAtomValue(preparingUploads(id))
  const watch = id ? client.Session.WatchSession({ sessionId: id }) : unwatched
  const watched = useAtomValue(watch).result
  const state = Result.isSuccess(watched) ? watched.value : null
  const view = state?._tag === "open" ? state.view : null
  const recentListed = useAtomValue(
    id === null && client.Session?.ListSessions
      ? client.Session.ListSessions({ offset: 0, limit: 30 })
      : noSessions,
  ).result
  const recentSessions = Result.isSuccess(recentListed) ? recentListed.value.sessions : []
  const savedLastFolder = id === null && draft.cwd === undefined ? readLastFolder() : undefined
  const lastFolderCheck = useAtomValue(
    savedLastFolder !== undefined && client.Files?.ResolvePath
      ? client.Files.ResolvePath({ cwd: "~", path: savedLastFolder, checkExists: true })
      : noPathCheck,
  ).result
  const lastFolderInvalid = savedLastFolder !== undefined
    && Result.isSuccess(lastFolderCheck)
    && (!lastFolderCheck.value.exists || !lastFolderCheck.value.isDirectory)
  useEffect(() => {
    if (lastFolderInvalid) clearLastFolder()
  }, [lastFolderInvalid])
  const validLastFolder = lastFolderInvalid ? undefined : savedLastFolder
  const cwd = view?.session.cwd ?? draft.cwd ?? validLastFolder ?? homeDirectory ?? HOME
  useEffect(() => {
    if (id !== null && !view) return
    setActiveCwd(cwd)
    updatePanel((panel) => syncBlankTabsRoot(panel, cwd))
  }, [id, view, cwd, setActiveCwd, updatePanel])
  const chooseFolder = (folder: string) => {
    saveLastFolder(folder)
    setDraft(current => ({ ...current, cwd: folder }))
  }
  const removed = (state?._tag === "removed")
    || (Result.isFailure(watched) && Option.exists(Cause.failureOption(watched.cause), (error) => error._tag === "SessionNotFound"))
  const running = view?.session.running ?? false
  const seenToolLimits = useRef<Set<string> | null>(null)
  useEffect(() => {
    if (!view) return
    if (seenToolLimits.current === null) {
      seenToolLimits.current = new Set(
        view.transcript.entries
          .filter((entry): entry is NoticeEntry => entry._tag === "notice" && entry.kind === "tool_limit")
          .map((entry) => entry.turnId),
      )
      return
    }
    const fresh = newToolLimitNotices(seenToolLimits.current, view.transcript.entries)
    if (fresh.length === 0) return
    for (const entry of fresh) seenToolLimits.current.add(entry.turnId)
    const latest = fresh.at(-1)!
    Effect.runFork(session.notifyDesktop(toolLimitPauseNotification(view.session.title, latest, trUi)))
  }, [session, view, trUi])

  const { result: modelResult, local, models, preferred, resolveModelId, localFor, nameOf, contextFor } = useChatModels()
  const savedResult = useAtomValue(client.Session.ListModelDefaults({})).result
  const saved = Result.isSuccess(savedResult) ? savedResult.value : {}

  const defaultMode = useAtomValue(client.Configuration.GetDefaultChatMode({})).result
  const inheritsMode = id === null && draft.settings.mode === undefined
  // Only a new, unmodified draft follows the global preference. Never infer full access
  // from a failed settings read.
  const config: SessionConfig = view?.config ?? {
    ...draft.settings,
    cwd: Option.none(),
    mode: draft.settings.mode ?? (Result.isSuccess(defaultMode) ? defaultMode.value : "read_only"),
  }
  const mode = config.mode
  // Recompute model defaults from the same watched preferences for rendering and sending.
  const selection = (prefs: SessionConfig) => {
    const rawModelId = value(prefs.model) ?? (view && value(view.model)) ?? preferred
    const modelId = rawModelId ? resolveModelId(rawModelId) : undefined
    const model = models.find((m) => m.id === modelId)
    const base = model ? chatStartingSettings(model, saved) : sessionRequestSettings(none())
    const defaultEffort = base.reasoningEffort
    const settings = model ? chatSendSettings(model, saved) : (() => { const { model: _, reasoningEffort: __, ...rest } = base; return rest })()
    const selected = Option.orElse(prefs.reasoningEffort, () => defaultEffort)
    const reasoningEffort = reasoningEffortFor(model, selected)
    const settingsValid = Schema.is(Schema.typeSchema(RequestedTurnSettings))(settings)
    const request = modelId && model && settingsValid
      ? { model: ServingModelId.make(modelId), reasoningEffort, settings }
      : null
    return { model, modelId, selected, settingsValid, request }
  }
  const { model, modelId, selected, settingsValid, request } = selection(config)
  const saveConfig = useAtomSet(client.Session.SetSessionConfig, { mode: "promiseExit" })
  const saveState = useAtomValue(client.Session.SetSessionConfig)

  const modelLabel = (servedId: string) => {
    const found = models.find((m) => m.id === servedId)
    return found ? nameOf(found) : servedId
  }

  const send = useAtomSet(client.Session.SendMessage, { mode: "promiseExit" })
  const sendState = useAtomValue(client.Session.SendMessage)
  const stop = useAtomSet(client.Session.StopTurn, { mode: "promise" })
  const stopState = useAtomValue(client.Session.StopTurn)
  const sendNow = useAtomSet(client.Session.SendNow, { mode: "promise" })
  const withdraw = useAtomSet(client.Session.WithdrawMessage, { mode: "promise" })
  const input = useRef<HTMLTextAreaElement>(null)
  const scroller = useRef<HTMLDivElement>(null)
  const [notice, setNotice] = useState<string | null>(null)
  const failed = (result: Result.Result<unknown, unknown>) => {
    setNotice(errorText(result) ?? trUi("This action could not be completed. Please try again."))
  }
  const [submitting, setSubmitting] = useState(false)
  const [composerExpanded, setComposerExpanded] = useState(false)
  const savedScrollTop = useRef<number | null>(null)
  const toggleComposerExpanded = useCallback((next?: boolean) => {
    setComposerExpanded((current) => {
      const expanded = next ?? !current
      if (expanded && !current && scroller.current) {
        savedScrollTop.current = scroller.current.scrollTop
      }
      return expanded
    })
  }, [])
  useLayoutEffect(() => {
    if (composerExpanded) return
    const node = scroller.current
    if (!node || savedScrollTop.current === null) return
    node.scrollTop = follow.current ? node.scrollHeight : savedScrollTop.current
    lastScrollTop.current = node.scrollTop
    savedScrollTop.current = null
  }, [composerExpanded])
  const changing = submitting || (id !== null && !view) || saveState.waiting || sendState.waiting
  const patch = (change: SessionConfigChange) => {
    if (changing) return
    if (id === null) {
      setDraft(current => ({ ...current, settings: { ...current.settings, ...configPatch(change) } }))
    } else if (view) {
      void saveConfig({ sessionId: id, change })
        .then(exit => { if (exit._tag === "Failure") failed(Result.fromExit(exit)) })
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

  const activeLocal = model ? localFor(model.id) : undefined
  const visionDisabledForModel = activeLocal?.visionChoice._tag === "Disabled"
  const visionBlocks = (candidate: SessionDraft) => model !== undefined && !model.architecture.input_modalities.includes("image") && hasPendingImageUpload(candidate.uploads)
  const visionBlocked = visionBlocks(draft)
  const visionBlockedMessage = visionDisabledForModel
    ? trUi("Vision is turned off for this model. Turn vision on in Models, choose another vision model, or remove the attached image.")
    : trUi("This model cannot view images. Choose a vision model or remove the attached image.")
  const ready = request !== null && !submitting && !sendState.waiting && (!id || !!view)
  const canSend = ready && draftSendable(draft, preparing) && !visionBlocked
  const submit = async () => {
    // Files join the draft on their own, so what is checked and sent is the draft as it is now, not as last rendered.
    if (visionBlocks(registry.get(draftAtom))) {
      setNotice(visionBlockedMessage)
      return
    }
    const current = draftToSend(registry, id)
    if (!ready || current === undefined) return
    const sessionId = id ?? Effect.runSync(generateSessionId)
    const payload = Effect.runSync(sessionSend(sessionId, current, { ...request, mode, cwd }))
    if (id === null) saveLastFolder(cwd)
    follow.current = true
    if (scroller.current) {
      scroller.current.scrollTop = scroller.current.scrollHeight
      lastScrollTop.current = scroller.current.scrollTop
    }
    // The draft empties as the message leaves, so what is typed while it is sent stays; a failed send puts it back.
    setComposerExpanded(false)
    setDraft({ ...emptyDraft, settings: current.settings, ...(current.cwd !== undefined ? { cwd: current.cwd } : {}) })
    setSubmitting(true)
    let invalidFolder = false
    try {
      const exit = await send(payload)
      if (exit._tag === "Failure") {
        const failure = Option.getOrUndefined(Cause.failureOption(exit.cause))
        if (id === null && failure instanceof InvalidSessionRequest && failure.reason === "invalid_working_directory") {
          clearLastFolder()
          invalidFolder = true
        }
        throw new Error(errorText(Result.fromExit(exit)) ?? trUi("Could not send message."))
      }
      if (!id) {
        setDraft(latest => ({ ...latest, settings: emptyDraft.settings }))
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
    } catch (error) {
      setNotice(error instanceof Error ? error.message : trUi("Could not send message."))
      const typed = registry.get(draftAtom)
      const restored = mergeDrafts(current, typed)
      setDraft(invalidFolder ? { ...restored, cwd: undefined } : restored)
    } finally {
      setSubmitting(false)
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
  const onEditPending = async (message: PendingMessage): Promise<boolean> => {
    if (!id) return false
    try {
      returnToComposer([await withdraw({ sessionId: id, messageId: message.id })])
      return true
    } catch {
      failed(registry.get(client.Session.WithdrawMessage))
      return false
    }
  }
  const onSendNow = async (message: PendingMessage): Promise<boolean> => {
    if (!id) return false
    try {
      await sendNow({ sessionId: id, messageId: message.id })
      return true
    } catch {
      failed(registry.get(client.Session.SendNow))
      return false
    }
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
        return openInPanel(skillFile(part))
      case "file":
        return openInPanel({ _tag: "blob", sessionId: id, file: part.file })
    }
  }, [id, openInPanel])

  const lastEntry = view?.transcript.entries.at(-1)
  const terminalUnfit = lastEntry?._tag === "notice" && (lastEntry.kind === "failed" || lastEntry.kind === "compaction_failed")
  const overflows = model !== undefined
    && view !== null
    && !running
    && !view.live.compacting
    && !terminalUnfit
    && view.transcript.entries.length > 2
    && view.context.used > (model.context_length || Infinity) * 0.85
  const error = errorText(savedResult) ?? errorText(modelResult) ?? (inheritsMode ? errorText(defaultMode) : null)

  const pickerModels: readonly PickerModel[] = models.map((m) => {
    const found = localFor(m.id)
    const note = [
      view && Option.isSome(view.model) && view.model.value !== m.id && view.transcript.entries.length > 0 ? `Re-reads ${number(view.context.used)} tokens` : null,
      view !== null && m.context_length > 0 && view.context.used > m.context_length * 0.85 ? "will compact" : null,
      m.id in saved ? trUi("Custom settings") : null,
    ].filter(Boolean).join(" · ") || null
    return {
      model: m,
      name: nameOf(m),
      context: contextFor(m),
      loaded: found !== undefined && Option.exists(localModelResidency(found), (r) => r._tag === "Ready"),
      note,
    }
  })

  if ((inheritsMode && Result.isInitial(defaultMode)) || chatModelsPending({ servable: modelResult, local, defaults: savedResult, models, settled: modelsSettled.current })) {
    return <ChatSkeleton existing={id !== null} />
  }
  modelsSettled.current = true
  const loadingConversation = id !== null && Result.isInitial(watched) && opening?.sessionId !== id

  return (
    <section data-ui-region="chat" aria-label={trUi("Chat")} className="flex min-h-0 flex-1 flex-col">
      <div className="mb-4 flex shrink-0 items-center justify-between gap-3">
        {loadingConversation ? (
          <SkeletonLine className="h-7 text-[17px]" width="12rem" />
        ) : (
          <ChatTitle session={view?.session ?? null} homeDirectory={homeDirectory} platform={platform} />
        )}
        <Button variant="ghost" className="shrink-0" disabled={sendState.waiting} onClick={() => select(null)}>
          <PlusIcon />
          {trUi("New chat")}
        </Button>
      </div>
      <div className="relative flex min-h-0 flex-1">
        <div className="flex min-w-0 flex-1 flex-col">
          <div ref={scroller} onScroll={followScroll} onClickCapture={holdPlace} className={composerExpanded ? "chat-scroll relative hidden min-h-0 flex-1 overflow-y-auto" : "chat-scroll relative min-h-0 flex-1 overflow-y-auto"}>
            {id && Result.isInitial(watched) && opening?.sessionId === id ? (
              <div className="chat-column mx-auto space-y-5 pb-8 pt-7 pr-1">
                <Transcript entries={[opening.entry]} live={idleLive} running actions={{ sessionId: id, notify: setNotice, openFile, openBlob, openPart, modelName: modelLabel }} />
              </div>
            ) : loadingConversation ? (
              <ChatTranscriptSkeleton />
            ) : id && removed ? (
              <p className="py-10 text-sm text-slate-500">{trUi("This conversation was deleted.")}</p>
            ) : Result.isFailure(watched) ? (
              <ErrorNotice title={trUi("Couldn’t open this chat")} description={errorText(watched) ?? trUi("Please try again.")} />
            ) : !view || view.transcript.entries.length === 0 ? (
              <div className="flex h-full min-h-40 items-center justify-center">
                <MagnitudeMark className="chat-mark" />
                <h2 className="workspace-welcome">
                  {welcomeBefore}
                  <SessionFolderPicker
                    cwd={cwd}
                    homeDirectory={homeDirectory}
                    platform={platform}
                    recentSessions={recentSessions}
                    onChoose={chooseFolder}
                  />
                  {welcomeAfter}
                </h2>
              </div>
            ) : (
              <div ref={pinTranscript} className="chat-column mx-auto space-y-5 pb-8 pt-7 pr-1">
                <Transcript
                  entries={view.transcript.entries}
                  live={view.live}
                  running={running}
                  actions={{ sessionId: view.session.id, notify: setNotice, openFile, openBlob, openPart, modelName: modelLabel }}
                />
              </div>
            )}
          </div>
          <div className={composerExpanded ? "chat-column-expanded mx-auto flex min-h-0 w-full flex-1 flex-col pb-4 pt-2" : "chat-column mx-auto w-full shrink-0 pb-4 pt-3"}>
            {(notice || error) && (
              <div role="alert" className="mb-3 flex items-start justify-between gap-3 text-xs leading-5 text-red-600 dark:text-red-400">
                <span>{notice ?? error}</span>
                <button type="button" aria-label={trUi("Dismiss notice")} onClick={() => setNotice(null)}><XIcon /></button>
              </div>
            )}
            {visionBlocked && (
              <p role="alert" className="mb-3 text-xs text-orange-700 dark:text-orange-400">{visionBlockedMessage}</p>
            )}
            {!settingsValid && <p role="alert" className="mb-3 text-xs text-red-600 dark:text-red-400">{trUi("Check this model’s values in Settings → Chat before sending.")}</p>}
            {overflows && <p className="mb-2 text-xs text-slate-500">{trUi("The conversation will be compacted to fit this model.")}</p>}
            <Composer
              cwd={cwd}
              draft={draft}
              setDraft={setDraft}
              preparing={preparing}
              onRemovePreparing={(item) => removePreparing(registry, id, item)}
              onAttach={(files, pasted) => void attachFiles(registry, id, files, pasted, setNotice, trUi)}
              pending={view?.transcript.pending ?? []}
              running={running}
              canSend={canSend}
              sending={submitting || sendState.waiting}
              stopping={stopState.waiting}
              onSubmit={() => void submit()}
              onStop={() => void onStop()}
              onSendNow={onSendNow}
              onEditPending={onEditPending}
              context={view?.context}
              compacting={view?.live.compacting ?? false}
              inputRef={input}
              notify={setNotice}
              expanded={composerExpanded}
              onToggleExpanded={() => {
                toggleComposerExpanded()
                requestAnimationFrame(() => input.current?.focus())
              }}
              permissions={id && !view ? null :
                <PermissionsPicker mode={mode} disabled={changing} onChange={next => patch({ field: "mode", mode: next })} />}
              controls={
                <ModelPicker
                  disabled={changing}
                  models={pickerModels}
                  model={model}
                  name={model ? nameOf(model) : modelId ? trUi("Model unavailable") : trUi("Select model")}
                  selected={selected}
                  onModel={(m) => patch({ field: "model", model: ServingModelId.make(m.id), reasoningEffort: chatStartingSettings(m, saved).reasoningEffort })}
                  onEffort={(next) => patch({ field: "reasoningEffort", reasoningEffort: next })}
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

const noSessions: Atom.Atom<{ readonly result: Result.Result<{ readonly sessions: ReadonlyArray<{ readonly cwd: string }> }, unknown> }> = Atom.make({
  result: Result.initial<{ readonly sessions: ReadonlyArray<{ readonly cwd: string }> }, unknown>(),
})

const noPathCheck: Atom.Atom<{ readonly result: Result.Result<{ readonly exists: boolean; readonly isDirectory: boolean }, unknown> }> = Atom.make({
  result: Result.initial<{ readonly exists: boolean; readonly isDirectory: boolean }, unknown>(),
})

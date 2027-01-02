import { useUiText } from "../../i18n/draft"
import { type ReactNode, useEffect, useRef, useState, useSyncExternalStore } from "react"
import { Result, useAtomSet, useAtomValue } from "@effect-atom/atom-react"
import { Popover } from "@base-ui/react/popover"
import { Option } from "effect"
import type { ApplicationPage, MainPage } from "@magnitudedev/client-common"
import { selectedSession, sessionDraft, useAgentClient } from "@magnitudedev/client-common"
import { SESSION_TITLE_MAX_LENGTH, type SessionPage } from "@magnitudedev/sdk"
import { CircleNotchIcon, DotsThreeIcon, FolderIcon, FolderOpenIcon, MagnifyingGlassIcon, PencilSimpleIcon, PlusIcon, TrashIcon, XIcon } from "@phosphor-icons/react"
import { useServerHomeDirectory, useServerPlatform } from "../../session"
import { ActionTooltip } from "../ui/tooltip"
import { ConfirmDialog } from "../confirm-dialog"
import {
  displayFolderPath,
  groupSessionsByFolder,
  readCollapsedFolders,
  saveCollapsedFolders,
  saveLastFolder,
} from "./folder"
import { composingKey, renameKey } from "./keyboard"
import { renameOf } from "./rename"
import { ChatListSkeleton } from "./skeletons"

const PAGE = 30

export type SidebarServiceState = "starting" | "ready" | "unavailable"

type RecentChat = SessionPage["sessions"][number]
type ChatStatus = "working" | "unread" | null

/** Only a reply to an observed running turn can become unread. Listing old chats or renaming one is inert. */
export function chatStatus(previous: ChatStatus, session: Pick<RecentChat, "running" | "replyId">, reading: boolean): ChatStatus {
  if (session.running) return "working"
  if (reading) return null
  if (previous === "working") return session.replyId ? "unread" : null
  return previous
}

function useChatStatus(session: RecentChat, reading: boolean) {
  const key = `magnitude.chat.status.${session.id}`
  const [previous, setPrevious] = useState<ChatStatus>(() => {
    try {
      const saved = localStorage.getItem(key)
      return saved === "unread" || saved === "working" ? saved : null
    } catch { return null }
  })
  const status = chatStatus(previous, session, reading)
  useEffect(() => {
    if (previous === status) return
    setPrevious(status)
    try {
      if (status) localStorage.setItem(key, status)
      else localStorage.removeItem(key)
    } catch { /* Private windows can still track unread replies in memory. */ }
  }, [key, previous, status])
  return status
}

function subscribeFocus(notify: () => void) {
  window.addEventListener("focus", notify)
  window.addEventListener("blur", notify)
  document.addEventListener("visibilitychange", notify)
  return () => {
    window.removeEventListener("focus", notify)
    window.removeEventListener("blur", notify)
    document.removeEventListener("visibilitychange", notify)
  }
}

function Row({ session, hidden, current, reading, open }: { session: RecentChat; hidden: boolean; current: boolean; reading: boolean; open: () => void }) {
  const trUi = useUiText()
  const status = useChatStatus(session, reading)
  const client = useAgentClient()
  const rename = useAtomSet(client.Session.RenameSession)
  const remove = useAtomSet(client.Session.RemoveSession)
  const select = useAtomSet(selectedSession)
  const selected = useAtomValue(selectedSession)
  const [menu, setMenu] = useState(false)
  const [editing, setEditing] = useState<string | null>(null)
  const [confirming, setConfirming] = useState(false)
  // Keep tracking running turns even when a search or collapsed group hides this row.
  if (hidden) return null
  const save = (title: string) => {
    Option.map(renameOf({ sessionId: session.id, from: session.title }, title), rename)
    setEditing(null)
  }
  return (
    <div className="chat-list-row" data-current={current} data-menu={menu}>
      {editing !== null ? (
        <input
          autoFocus
          aria-label={trUi("Chat name")}
          maxLength={SESSION_TITLE_MAX_LENGTH}
          className="chat-list-rename"
          value={editing}
          onChange={(event) => setEditing(event.target.value)}
          onBlur={() => save(editing)}
          onKeyDown={(event) => {
            const action = renameKey(event.key, event.nativeEvent.isComposing, event.keyCode)
            if (action === "save") save(editing)
            if (action === "cancel") setEditing(null)
          }}
        />
      ) : (
        <button type="button" className="chat-list-title" title={session.title} onClick={open} aria-current={current ? "page" : undefined}>
          <span className="min-w-0 flex-1 truncate">{session.title}</span>
          <span className="chat-list-status">
            {status === "working" && <CircleNotchIcon role="img" aria-label={trUi("In progress")} size={15} weight="bold" className="motion-safe:animate-spin" />}
            {status === "unread" && <span role="img" aria-label={trUi("Unread reply")} className="size-1.5 rounded-full bg-[var(--signal)]" />}
          </span>
        </button>
      )}
      {editing === null && (
        <Popover.Root open={menu} onOpenChange={setMenu}>
          <Popover.Trigger aria-label={trUi("Options for {title}", { title: session.title })} className="chat-list-more">
            <DotsThreeIcon weight="bold" />
          </Popover.Trigger>
          <Popover.Portal>
            <Popover.Positioner side="bottom" align="end" sideOffset={4} className="isolate z-50">
              <Popover.Popup role="menu" className="chat-list-menu">
                <button type="button" role="menuitem" onClick={() => { setMenu(false); setEditing(session.title) }}>
                  <PencilSimpleIcon />{" "}{trUi("Rename")}
                </button>
                <button type="button" role="menuitem" className="chat-list-danger" onClick={() => { setMenu(false); setConfirming(true) }}>
                  <TrashIcon />{" "}{trUi("Delete")}
                </button>
              </Popover.Popup>
            </Popover.Positioner>
          </Popover.Portal>
        </Popover.Root>
      )}
      <ConfirmDialog
        open={confirming}
        onOpenChange={setConfirming}
        title={trUi("Delete this chat?")}
        description={trUi("“{title}” and its messages will be deleted. Files the agent changed stay as they are.", { title: session.title })}
        confirmLabel={trUi("Delete")}
        destructive
        onConfirm={() => {
          remove({ sessionId: session.id })
          if (selected === session.id) select(null)
          setConfirming(false)
        }}
      />
    </div>
  )
}

export function SidebarChats({ page, navigate, onNavigate, serviceState = "ready", covered = false }: {
  covered?: boolean
  page: MainPage
  navigate?: (page: ApplicationPage) => void
  onNavigate?: () => void
  serviceState?: SidebarServiceState
}) {
  if (serviceState === "starting") return <ChatListSkeleton />
  if (serviceState !== "ready" || !navigate) return null
  return <ChatList page={page} navigate={navigate} onNavigate={onNavigate} covered={covered} />
}

/** The recent chats, grouped by folder and ordered newest-first; the open chat is marked. */
function ChatList({ page, navigate, onNavigate, covered }: { page: MainPage; covered: boolean; navigate: (page: ApplicationPage) => void; onNavigate?: () => void }) {
  const trUi = useUiText()
  const [pages, setPages] = useState(1)
  const [search, setSearch] = useState<string | null>(null)
  const list = useRef<HTMLDivElement>(null)
  const toggle = useRef<HTMLButtonElement>(null)
  const focused = useSyncExternalStore(subscribeFocus, () => !document.hidden && document.hasFocus(), () => false)
  const query = search?.trim().toLowerCase() ?? ""
  const updateSearch = (value: string | null) => {
    setSearch(value)
    if (query || value?.trim()) list.current?.scrollTo(0, 0)
  }
  const searching = search !== null
  const label = searching ? trUi("Close search") : trUi("Search recent chats")
  const header = (
    <div className="workspace-caption">
      {searching ? (
        <input autoFocus type="search" aria-label={trUi("Search recent chats")} placeholder={trUi("Search chats")} value={search}
          onChange={event => updateSearch(event.target.value)}
          onKeyDown={event => {
            if (composingKey(event.nativeEvent.isComposing, event.keyCode)) return
            if (event.key === "Escape") {
              event.preventDefault()
              event.stopPropagation()
              updateSearch(null)
              toggle.current?.focus()
            }
            if (event.key === "Enter" && query) list.current?.querySelector<HTMLButtonElement>(".chat-list-title")?.click()
          }} />
      ) : <span>{trUi("Recent chats")}</span>}
      <ActionTooltip label={label} side="right" trigger={
        <button ref={toggle} type="button" className="workspace-icon" aria-label={label}
          onClick={() => updateSearch(searching ? null : "")}>
          {searching ? <XIcon size={14} /> : <MagnifyingGlassIcon size={15} />}
        </button>
      } />
    </div>
  )
  return (
    <div className="chat-list" ref={list}>
      <ChatListPages
        header={header}
        query={query}
        focused={focused && !covered}
        active={page === "chat"}
        offset={0}
        remainingPages={pages}
        accumulated={[]}
        more={() => setPages((current) => current + 1)}
        navigate={navigate}
        onNavigate={() => { if (searching) updateSearch(null); onNavigate?.() }}
      />
      {query && <p role="status" className="chat-search-empty">{trUi("No matching chats")}</p>}
    </div>
  )
}

/** Synchronously accumulates paginated `ListSessions` slices so folder groups never split across page boundaries. */
function ChatListPages({ header, query, active, focused, offset, remainingPages, accumulated, more, navigate, onNavigate }: {
  header: ReactNode
  query: string
  active: boolean
  focused: boolean
  offset: number
  remainingPages: number
  accumulated: ReadonlyArray<RecentChat>
  more: () => void
  navigate: (page: ApplicationPage) => void
  onNavigate: (() => void) | undefined
}) {
  const trUi = useUiText()
  const client = useAgentClient()
  const listed = useAtomValue(client.Session.ListSessions({ offset, limit: PAGE })).result
  if (offset === 0) {
    if (Result.isInitial(listed)) return <ChatListSkeleton />
    if (Result.isFailure(listed)) return <p className="chat-list-empty">{trUi("Couldn’t load chats.")}</p>
    if (!Result.isSuccess(listed) || listed.value.sessions.length === 0) return null
  }
  const seen = new Set(accumulated.map((item) => item.id))
  const nextSessions = Result.isSuccess(listed)
    ? [...accumulated, ...listed.value.sessions.filter((item) => !seen.has(item.id))]
    : accumulated
  const hasMore = Result.isSuccess(listed) && listed.value.hasMore
  const loadingMore = offset > 0 && Result.isInitial(listed)
  if (remainingPages > 1 && hasMore) {
    return (
      <ChatListPages
        header={header}
        query={query}
        active={active}
        focused={focused}
        offset={offset + PAGE}
        remainingPages={remainingPages - 1}
        accumulated={nextSessions}
        more={more}
        navigate={navigate}
        onNavigate={onNavigate}
      />
    )
  }
  return (
    <GroupedChatList
      header={header}
      sessions={nextSessions}
      query={query}
      active={active}
      focused={focused}
      hasMore={hasMore}
      loadingMore={loadingMore}
      more={more}
      navigate={navigate}
      onNavigate={onNavigate}
    />
  )
}

function GroupedChatList({ header, sessions, query, active, focused, hasMore, loadingMore, more, navigate, onNavigate }: {
  header: ReactNode
  sessions: ReadonlyArray<RecentChat>
  query: string
  active: boolean
  focused: boolean
  hasMore: boolean
  loadingMore: boolean
  more: () => void
  navigate: (page: ApplicationPage) => void
  onNavigate: (() => void) | undefined
}) {
  const trUi = useUiText()
  const homeDirectory = useServerHomeDirectory()
  const platform = useServerPlatform()
  const selected = useAtomValue(selectedSession)
  const select = useAtomSet(selectedSession)
  const setNewDraft = useAtomSet(sessionDraft(null))
  const [collapsed, setCollapsed] = useState<ReadonlySet<string>>(() => readCollapsedFolders())
  const end = useRef<HTMLDivElement>(null)
  useEffect(() => {
    const node = end.current
    if (!hasMore || loadingMore || node === null) return
    const observer = new IntersectionObserver((entries) => { if (entries.some((entry) => entry.isIntersecting)) more() })
    observer.observe(node)
    return () => observer.disconnect()
  }, [hasMore, loadingMore, more])

  const toggleGroup = (key: string) => {
    setCollapsed((current) => {
      const next = new Set(current)
      if (next.has(key)) next.delete(key)
      else next.add(key)
      saveCollapsedFolders(next)
      return next
    })
  }

  const startInFolder = (cwd: string) => {
    saveLastFolder(cwd)
    setNewDraft((current) => ({ ...current, cwd }))
    select(null)
    navigate("chat")
    onNavigate?.()
  }

  const groups = groupSessionsByFolder(sessions, homeDirectory, platform)

  return <>
    {header}
    {groups.map((group) => {
      const folderMatches = query.length > 0 && (
        group.label.toLowerCase().includes(query)
        || group.cwd.toLowerCase().includes(query)
      )
      const matchingSessions = query.length === 0 || folderMatches
        ? group.sessions
        : group.sessions.filter((session) => session.title.toLowerCase().includes(query))
      const hideGroup = query.length > 0 && matchingSessions.length === 0
      const isCollapsed = query.length === 0 && collapsed.has(group.key)
      const anyWorking = group.sessions.some((session) => session.running)
      const tooltipPath = displayFolderPath(group.cwd, homeDirectory, platform)

      return (
        <div key={group.key} className="chat-folder-group" hidden={hideGroup}>
          {!hideGroup && (
            <div className="chat-folder-head" data-collapsed={isCollapsed}>
              <button
                type="button"
                className="chat-folder-toggle"
                aria-expanded={!isCollapsed}
                title={tooltipPath}
                onClick={() => toggleGroup(group.key)}
              >
                {isCollapsed
                  ? <FolderIcon size={13} className="shrink-0" aria-hidden="true" />
                  : <FolderOpenIcon size={13} className="shrink-0" aria-hidden="true" />}
                <span className="min-w-0 flex-1 truncate">{group.label}</span>
                {isCollapsed && anyWorking && (
                  <CircleNotchIcon role="img" aria-label={trUi("In progress")} size={13} weight="bold" className="shrink-0 text-[var(--quiet)] motion-safe:animate-spin" />
                )}
              </button>
              <ActionTooltip label={trUi("New chat in {group}", { group: group.label })} side="right" trigger={
                <button
                  type="button"
                  className="chat-folder-new"
                  aria-label={trUi("New chat in {group}", { group: group.label })}
                  onClick={() => startInFolder(group.cwd)}
                >
                  <PlusIcon size={13} weight="bold" />
                </button>
              } />
            </div>
          )}
          <div className="chat-folder-rows">
            {group.sessions.map((session) => {
              const matches = query.length === 0 || folderMatches || session.title.toLowerCase().includes(query)
              return (
                <Row
                  key={session.id}
                  hidden={isCollapsed || !matches}
                  session={session}
                  current={active && selected === session.id}
                  reading={active && focused && selected === session.id}
                  open={() => {
                    select(session.id)
                    navigate("chat")
                    onNavigate?.()
                  }}
                />
              )
            })}
          </div>
        </div>
      )
    })}
    {loadingMore && <ChatListSkeleton rows={2} />}
    {hasMore && !loadingMore && <div ref={end} aria-hidden="true" className="h-px shrink-0" />}
  </>
}

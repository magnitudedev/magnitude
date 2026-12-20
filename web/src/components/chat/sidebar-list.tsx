import { type ReactNode, useEffect, useRef, useState, useSyncExternalStore } from "react"
import { Result, useAtomSet, useAtomValue } from "@effect-atom/atom-react"
import { Popover } from "@base-ui/react/popover"
import { Option } from "effect"
import type { ApplicationPage, MainPage } from "@magnitudedev/client-common"
import { selectedSession, useAgentClient } from "@magnitudedev/client-common"
import { SESSION_TITLE_MAX_LENGTH, type SessionPage } from "@magnitudedev/sdk"
import { CircleNotchIcon, DotsThreeIcon, MagnifyingGlassIcon, PencilSimpleIcon, TrashIcon, XIcon } from "@phosphor-icons/react"
import { ActionTooltip } from "../ui/tooltip"
import { ConfirmDialog } from "../confirm-dialog"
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

function Row({ session, query, current, reading, open }: { session: RecentChat; query: string; current: boolean; reading: boolean; open: () => void }) {
  const status = useChatStatus(session, reading)
  const client = useAgentClient()
  const rename = useAtomSet(client.Session.RenameSession)
  const remove = useAtomSet(client.Session.RemoveSession)
  const select = useAtomSet(selectedSession)
  const selected = useAtomValue(selectedSession)
  const [menu, setMenu] = useState(false)
  const [editing, setEditing] = useState<string | null>(null)
  const [confirming, setConfirming] = useState(false)
  // Keep tracking running turns even when a search hides this row.
  if (!session.title.toLowerCase().includes(query)) return null
  const save = (title: string) => {
    Option.map(renameOf({ sessionId: session.id, from: session.title }, title), rename)
    setEditing(null)
  }
  return (
    <div className="chat-list-row" data-current={current} data-menu={menu}>
      {editing !== null ? (
        <input
          autoFocus
          aria-label="Chat name"
          maxLength={SESSION_TITLE_MAX_LENGTH}
          className="chat-list-rename"
          value={editing}
          onChange={(event) => setEditing(event.target.value)}
          onBlur={() => save(editing)}
          onKeyDown={(event) => {
            if (event.key === "Enter") save(editing)
            if (event.key === "Escape") setEditing(null)
          }}
        />
      ) : (
        <button type="button" className="chat-list-title" title={session.title} onClick={open} aria-current={current ? "page" : undefined}>
          <span className="min-w-0 flex-1 truncate">{session.title}</span>
          <span className="chat-list-status">
            {status === "working" && <CircleNotchIcon role="img" aria-label="In progress" size={15} weight="bold" className="motion-safe:animate-spin" />}
            {status === "unread" && <span role="img" aria-label="Unread reply" className="size-1.5 rounded-full bg-[var(--signal)]" />}
          </span>
        </button>
      )}
      {editing === null && (
        <Popover.Root open={menu} onOpenChange={setMenu}>
          <Popover.Trigger aria-label={`Options for ${session.title}`} className="chat-list-more">
            <DotsThreeIcon weight="bold" />
          </Popover.Trigger>
          <Popover.Portal>
            <Popover.Positioner side="bottom" align="end" sideOffset={4} className="isolate z-50">
              <Popover.Popup role="menu" className="chat-list-menu">
                <button type="button" role="menuitem" onClick={() => { setMenu(false); setEditing(session.title) }}>
                  <PencilSimpleIcon /> Rename
                </button>
                <button type="button" role="menuitem" className="chat-list-danger" onClick={() => { setMenu(false); setConfirming(true) }}>
                  <TrashIcon /> Delete
                </button>
              </Popover.Popup>
            </Popover.Positioner>
          </Popover.Portal>
        </Popover.Root>
      )}
      <ConfirmDialog
        open={confirming}
        onOpenChange={setConfirming}
        title="Delete this chat?"
        description={`“${session.title}” and its messages will be deleted. Files the agent changed stay as they are.`}
        confirmLabel="Delete"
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

/** The recent chats, newest first, a page at a time, loading the next page as the list's end comes into view; the open chat is marked. */
function ChatList({ page, navigate, onNavigate, covered }: { page: MainPage; covered: boolean; navigate: (page: ApplicationPage) => void; onNavigate?: () => void }) {
  const [pages, setPages] = useState(1)
  const [search, setSearch] = useState<string | null>(null)
  const list = useRef<HTMLDivElement>(null)
  const toggle = useRef<HTMLButtonElement>(null)
  const focused = useSyncExternalStore(subscribeFocus, () => !document.hidden && document.hasFocus(), () => false)
  const query = search?.trim().toLowerCase() ?? ""
  const updateSearch = (value: string | null) => {
    setSearch(value)
    list.current?.scrollTo(0, 0)
  }
  const searching = search !== null
  const label = searching ? "Close search" : "Search recent chats"
  const header = (
    <div className={searching ? "workspace-caption workspace-search" : "workspace-caption"}>
      {searching ? <>
        <MagnifyingGlassIcon aria-hidden="true" size={15} />
        <input autoFocus type="search" aria-label="Search recent chats" placeholder="Search chats" value={search}
          onChange={event => updateSearch(event.target.value)}
          onKeyDown={event => {
            if (event.nativeEvent.isComposing) return
            if (event.key === "Escape") {
              event.preventDefault()
              event.stopPropagation()
              updateSearch(null)
              toggle.current?.focus()
            }
            if (event.key === "Enter" && query) list.current?.querySelector<HTMLButtonElement>(".chat-list-title")?.click()
          }} />
      </> : "Recent chats"}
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
      {Array.from({ length: pages }, (_, index) => (
        <ChatListPage header={index === 0 ? header : null} query={query} focused={focused && !covered}
          active={page === "chat"} key={index} offset={index * PAGE} last={index === pages - 1}
          more={() => setPages(pages + 1)} navigate={navigate}
          onNavigate={() => { if (searching) updateSearch(null); onNavigate?.() }} />
      ))}
      {query && <p role="status" className="chat-search-empty">No matching chats</p>}
    </div>
  )
}

function ChatListPage({ header, query, active, focused, offset, last, more, navigate, onNavigate }: {
  header: ReactNode
  query: string
  active: boolean
  focused: boolean
  offset: number
  last: boolean
  more: () => void
  navigate: (page: ApplicationPage) => void
  onNavigate: (() => void) | undefined
}) {
  const client = useAgentClient()
  const listed = useAtomValue(client.Session.ListSessions({ offset, limit: PAGE })).result
  const selected = useAtomValue(selectedSession)
  const select = useAtomSet(selectedSession)
  const end = useRef<HTMLDivElement>(null)
  const hasMore = Result.isSuccess(listed) && listed.value.hasMore
  useEffect(() => {
    const node = end.current
    if (!last || !hasMore || node === null) return
    const observer = new IntersectionObserver((entries) => { if (entries.some((entry) => entry.isIntersecting)) more() })
    observer.observe(node)
    return () => observer.disconnect()
  }, [last, hasMore])
  if (Result.isInitial(listed)) return offset === 0 ? <ChatListSkeleton /> : <ChatListSkeleton rows={2} />
  if (Result.isFailure(listed)) return <p className="chat-list-empty">Couldn’t load chats.</p>
  if (!Result.isSuccess(listed)) return null
  if (offset === 0 && listed.value.sessions.length === 0) return null
  return <>
    {header}
    {listed.value.sessions.map((session) => (
      <Row
        key={session.id}
        query={query}
        session={session}
        current={active && selected === session.id}
        reading={active && focused && selected === session.id}
        open={() => {
          select(session.id)
          navigate("chat")
          onNavigate?.()
        }}
      />
    ))}
    {last && hasMore && <div ref={end} aria-hidden="true" className="h-px shrink-0" />}
  </>
}

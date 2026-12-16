import { useEffect, useRef, useState } from "react"
import { Result, useAtomSet, useAtomValue } from "@effect-atom/atom-react"
import { Popover } from "@base-ui/react/popover"
import { Option } from "effect"
import type { ApplicationPage, MainPage } from "@magnitudedev/client-common"
import { selectedSession, useAgentClient } from "@magnitudedev/client-common"
import { SESSION_TITLE_MAX_LENGTH, type SessionSummary } from "@magnitudedev/sdk"
import { CircleNotchIcon, DotsThreeIcon, PencilSimpleIcon, TrashIcon } from "@phosphor-icons/react"
import { ConfirmDialog } from "../confirm-dialog"
import { renameOf } from "./rename"
import { ChatListSkeleton } from "./skeletons"

const PAGE = 30

export type SidebarServiceState = "starting" | "ready" | "unavailable"

function Row({ session, current, open }: { session: SessionSummary; current: boolean; open: () => void }) {
  const client = useAgentClient()
  const rename = useAtomSet(client.Session.RenameSession)
  const remove = useAtomSet(client.Session.RemoveSession)
  const select = useAtomSet(selectedSession)
  const selected = useAtomValue(selectedSession)
  const [menu, setMenu] = useState(false)
  const [editing, setEditing] = useState<string | null>(null)
  const [confirming, setConfirming] = useState(false)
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
          <span className="chat-list-status">{session.running && <ChatInProgress />}</span>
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

/** A chat's response in progress, from its start to its end: a spinner, named for assistive technology. */
function ChatInProgress() {
  return <CircleNotchIcon role="img" aria-label="In progress" className="size-3 motion-safe:animate-spin" />
}

/**
 * The Chat tab's status: while another page shows, and with it no list of chats, a spinner while any recent chat has a
 * response in progress; on Chat, each chat's row shows its own.
 */
export function ChatTabStatus({ page }: { page: MainPage }) {
  const client = useAgentClient()
  const listed = useAtomValue(client.Session.ListSessions({ offset: 0, limit: PAGE })).result
  return page !== "chat" && Result.isSuccess(listed) && listed.value.sessions.some((session) => session.running) ? <ChatInProgress /> : null
}

/**
 * What the sidebar shows under its Chat tab: the recent chats while Chat is the page in the main area, Settings open
 * over it or not, and nothing while Models or Connections is.
 */
export function SidebarChats({ page, navigate, onNavigate, serviceState = "ready" }: {
  page: MainPage
  navigate?: (page: ApplicationPage) => void
  onNavigate?: () => void
  serviceState?: SidebarServiceState
}) {
  if (page !== "chat") return null
  if (serviceState === "starting") return <ChatListSkeleton />
  if (serviceState !== "ready" || !navigate) return null
  return <ChatList navigate={navigate} onNavigate={onNavigate} />
}

/** The recent chats, newest first, a page at a time, loading the next page as the list's end comes into view; the open chat is marked. */
export function ChatList({ navigate, onNavigate }: { navigate: (page: ApplicationPage) => void; onNavigate?: () => void }) {
  const [pages, setPages] = useState(1)
  return (
    <div className="chat-list">
      {Array.from({ length: pages }, (_, index) => (
        <ChatListPage key={index} offset={index * PAGE} last={index === pages - 1} more={() => setPages(pages + 1)} navigate={navigate} onNavigate={onNavigate} />
      ))}
    </div>
  )
}

function ChatListPage({ offset, last, more, navigate, onNavigate }: {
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
  if (Result.isFailure(listed)) return offset === 0 ? <p className="chat-list-empty">Couldn’t load chats.</p> : null
  if (!Result.isSuccess(listed)) return null
  if (offset === 0 && listed.value.sessions.length === 0) return <p className="chat-list-empty">No chats yet.</p>
  return <>
    {listed.value.sessions.map((session) => (
      <Row
        key={session.id}
        session={session}
        current={selected === session.id}
        open={() => {
          select(session.id)
          navigate("chat")
          onNavigate?.()
        }}
      />
    ))}
    {last && hasMore && <div ref={end} aria-hidden="true" className="h-px" />}
  </>
}

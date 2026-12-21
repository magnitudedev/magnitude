import { useState } from "react"
import { useAtomSet } from "@effect-atom/atom-react"
import { Option } from "effect"
import { useAgentClient } from "@magnitudedev/client-common"
import { SESSION_TITLE_MAX_LENGTH, type SessionId } from "@magnitudedev/sdk"
import { renameOf } from "./rename"

const TITLE_CLASS = "min-w-0 font-heading text-[17px] font-semibold leading-7 tracking-tight"

/** The open conversation's title above its transcript; double-clicking it renames it in place. */
export function ChatTitle({ session }: { session: { readonly id: SessionId; readonly title: string } | null }) {
  const client = useAgentClient()
  const rename = useAtomSet(client.Session.RenameSession)
  const [editing, setEditing] = useState<{ readonly sessionId: SessionId; readonly from: string; readonly title: string } | null>(null)
  const current = editing !== null && session !== null && editing.sessionId === session.id ? editing : null
  const save = () => {
    if (current !== null) Option.map(renameOf({ sessionId: current.sessionId, from: current.from }, current.title), rename)
    setEditing(null)
  }
  if (current !== null) return <input
    autoFocus
    aria-label="Chat name"
    maxLength={SESSION_TITLE_MAX_LENGTH}
    value={current.title}
    onFocus={(event) => event.currentTarget.select()}
    onChange={(event) => setEditing({ ...current, title: event.target.value })}
    onBlur={save}
    onKeyDown={(event) => {
      if (event.key === "Enter") save()
      if (event.key === "Escape") setEditing(null)
    }}
    className={`${TITLE_CLASS} -mx-1.5 min-w-16 max-w-full rounded-md [field-sizing:content] border border-blue-500 bg-transparent px-1.5 outline-none`}
  />
  return <h1
    title={session ? "Double-click to rename" : undefined}
    onDoubleClick={() => { if (session) setEditing({ sessionId: session.id, from: session.title, title: session.title }) }}
    className={`${TITLE_CLASS} truncate border border-transparent ${session ? "cursor-default select-none" : ""}`}
  >
    {session?.title ?? "Chat"}
  </h1>
}

import { useUiText } from "../../i18n/draft"
import { useState } from "react"
import { useAtomSet } from "@effect-atom/atom-react"
import { Option } from "effect"
import { useAgentClient } from "@magnitudedev/client-common"
import { SESSION_TITLE_MAX_LENGTH, type SessionId } from "@magnitudedev/sdk"
import { displayFolderPath, folderLabel } from "./folder"
import { renameKey } from "./keyboard"
import { renameOf } from "./rename"

const TITLE_CLASS = "min-w-0 font-heading text-[13.5px] font-medium leading-6 tracking-tight"

/** The open conversation's folder and title above its transcript; double-clicking the chat title renames it in place. */
export function ChatTitle({
  session,
  homeDirectory,
  platform,
}: {
  session: { readonly id: SessionId; readonly title: string; readonly cwd: string } | null
  homeDirectory?: string
  platform?: string
}) {
  const trUi = useUiText()
  const client = useAgentClient()
  const rename = useAtomSet(client.Session.RenameSession)
  const [editing, setEditing] = useState<{ readonly sessionId: SessionId; readonly from: string; readonly title: string } | null>(null)
  const current = editing !== null && session !== null && editing.sessionId === session.id ? editing : null
  const save = () => {
    if (current !== null) Option.map(renameOf({ sessionId: current.sessionId, from: current.from }, current.title), rename)
    setEditing(null)
  }
  return (
    <div className="chat-title-bar">
      {session && (
        <>
          <span className="chat-title-folder" title={displayFolderPath(session.cwd, homeDirectory, platform)}>
            {folderLabel(session.cwd, homeDirectory, platform)}
          </span>
          <span className="chat-title-sep" aria-hidden="true">/</span>
        </>
      )}
      {current !== null ? (
        <input
          autoFocus
          aria-label={trUi("Chat name")}
          maxLength={SESSION_TITLE_MAX_LENGTH}
          value={current.title}
          onFocus={(event) => event.currentTarget.select()}
          onChange={(event) => setEditing({ ...current, title: event.target.value })}
          onBlur={save}
          onKeyDown={(event) => {
            const action = renameKey(event.key, event.nativeEvent.isComposing, event.keyCode)
            if (action === "save") save()
            if (action === "cancel") setEditing(null)
          }}
          className={`${TITLE_CLASS} chat-title-input min-w-12 max-w-full [field-sizing:content]`}
        />
      ) : (
        <h1
          title={session ? trUi("Double-click to rename") : undefined}
          onDoubleClick={() => { if (session) setEditing({ sessionId: session.id, from: session.title, title: session.title }) }}
          className={`${TITLE_CLASS} truncate border border-transparent ${session ? "cursor-default select-none" : ""}`}
        >
          {session?.title ?? trUi("Chat")}
        </h1>
      )}
    </div>
  )
}

import { homedir } from "node:os"
import { Array, DateTime, Option } from "effect"
import type { AgentEvent, MessageSent, UserPart } from "@magnitudedev/acn-protocol/schemas/agent-event"
import type { SessionId } from "@magnitudedev/acn-protocol/schemas/identifier"
import { DirectoryPathSchema, type DirectoryPath } from "@magnitudedev/acn-protocol/schemas/paths"
import type { SessionRecord } from "./store"

// The rules of a session's record: its creation and default title, the two fields it caches of its
// log, and its title as renames set it. The store applies them to its `meta` row in the transaction
// of each commit.

const titleLength = 80

/** A message's text as a title: whitespace collapsed, at most 80 code points, a longer one cut at a word with an ellipsis. */
export const titleOf = (text: string) => {
  const characters = [...text.replace(/\s+/g, " ").trim()]
  if (characters.length <= titleLength) return characters.join("")
  const head = Array.take(characters, titleLength - 1).join("")
  const word = head.lastIndexOf(" ")
  return `${(word > titleLength / 2 ? head.slice(0, word) : head).replace(/[\s,.;:–—-]+$/, "")}…`
}

const basenameOf = (filePath: string): string => {
  const trimmed = filePath.replace(/[\\/]+$/, "")
  const slash = Math.max(trimmed.lastIndexOf("/"), trimmed.lastIndexOf("\\"))
  return slash >= 0 ? trimmed.slice(slash + 1) : trimmed
}

/** Readable text extracted from ordered `UserPart[]` for deriving a default session title. */
export const titleFromParts = (parts: ReadonlyArray<UserPart>): string => {
  const primary = parts
    .map((part) => {
      switch (part._tag) {
        case "text":
          return part.text
        case "file_mention":
        case "directory_mention":
          return `@${basenameOf(part.path)}`
        case "skill":
          return `$${part.name}`
        case "file":
          return ""
      }
    })
    .join(" ")
    .replace(/\s+/g, " ")
    .trim()
  if (primary.length > 0) return titleOf(primary)
  const fileNames = parts
    .flatMap((part) => (part._tag === "file" ? [Option.getOrElse(part.file.name, () => part.file.mediaType)] : []))
    .join(", ")
  return titleOf(fileNames)
}

const isMessage = (event: AgentEvent): event is MessageSent => event._tag === "message_sent"

/** The record a commit leaves: the session's own, or the one its first commit creates, with the commit applied. */
export const committedRecord = (
  id: SessionId,
  current: Option.Option<SessionRecord>,
  events: ReadonlyArray<AgentEvent>,
  cwd: DirectoryPath = DirectoryPathSchema.make(homedir()),
): Option.Option<SessionRecord> => {
  const base = Option.orElse(current, () => Option.map(Array.head(events), (first): SessionRecord => ({
    id,
    title: Option.match(Array.findFirst(events, isMessage), {
      onNone: () => "New conversation",
      onSome: (message) => titleFromParts(message.parts) || "New conversation",
    }),
    cwd,
    time: { created: first.time, updated: first.time },
    messageCount: 0,
  })))
  return Option.map(base, (record) => {
    const renamed = Array.findLast(events, (event) => event._tag === "session_renamed")
    const latest = Array.findLast(events, (event) => event._tag !== "step_output")
    return {
      ...record,
      title: Option.match(renamed, { onNone: () => record.title, onSome: (event) => event._tag === "session_renamed" ? event.title : record.title }),
      messageCount: record.messageCount + events.filter(isMessage).length,
      time: {
        ...record.time,
        updated: Option.match(latest, { onNone: () => record.time.updated, onSome: (event) => DateTime.max(record.time.updated, event.time) }),
      },
    }
  })
}

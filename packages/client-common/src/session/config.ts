import { Atom } from "@effect-atom/atom-react"
import { Mutation } from "@magnitudedev/effect-query"
import type { SessionId, SetSessionConfigPayload } from "@magnitudedev/sdk"
import { Effect } from "effect"
import type { AgentClient } from "../state/agent-client"

type Save = Omit<SetSessionConfigPayload, "sessionId"> & {
  readonly mutation: AgentClient["Session"]["SetSessionConfig"]
}

// Scope orders writes, but the shared mutation presents its latest invocation across all chats.
// Await this invocation by ID and retain its result while the user visits another chat.
export const sessionConfigSave = Atom.family((sessionId: SessionId | null) =>
  Atom.keepAlive(Atom.fn<Save>()(({ mutation, ...change }) =>
    sessionId === null
      ? Effect.dieMessage("New chat preferences belong to the draft")
      : Mutation.execute(mutation, { sessionId, ...change })
  ))
)

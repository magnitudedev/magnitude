import { renderToStaticMarkup } from "react-dom/server"
import { Atom, RegistryProvider, Result } from "@effect-atom/atom-react"
import { describe, expect, it } from "vitest"
import { AgentClientProvider, selectedSession, type AgentClient } from "@magnitudedev/client-common"
import { SessionId, type SessionPage } from "@magnitudedev/sdk"
import type { MainPage } from "@magnitudedev/client-common"
import { SidebarChats, type SidebarServiceState } from "./sidebar-list"

const time = { created: 0, updated: 0 }
const session = (id: string, title: string, running = false) => ({ id: SessionId.make(id), title, time, messageCount: 2, running })

const renderResult = (
  listed: Result.Result<SessionPage, unknown>,
  selected: string | null = null,
  shown: MainPage = "chat",
  serviceState: SidebarServiceState = "ready",
) => {
  const client = {
    Session: {
      ListSessions: () => Atom.make({ result: listed }),
      RenameSession: Atom.make(Result.initial()),
      RemoveSession: Atom.make(Result.initial()),
    },
  } as unknown as AgentClient
  return renderToStaticMarkup(
    <RegistryProvider initialValues={[[selectedSession, selected === null ? null : SessionId.make(selected)]]}>
      <AgentClientProvider tag={client}>
        <SidebarChats page={shown} navigate={() => {}} serviceState={serviceState} />
      </AgentClientProvider>
    </RegistryProvider>
  )
}
const render = (page: SessionPage, selected: string | null = null, shown: MainPage = "chat") =>
  renderResult(Result.success(page), selected, shown)

describe("sidebar chat list", () => {
  it("lists the recent chats and marks the open one", () => {
    const html = render({ sessions: [session("a", "Plan the trip", true), session("b", "Summarize notes")], hasMore: false }, "b")
    expect(html).toContain("Plan the trip")
    expect(html).toContain("Summarize notes")
    expect(html).toContain('aria-label="Options for Plan the trip"')
    expect(html.match(/aria-current="page"/g)).toHaveLength(1)
    expect(html).toMatch(/data-current="true"[^>]*>.*Summarize notes/)
  })

  it("puts an indicator in each chat's status slot while its response is in progress, and leaves the slot empty otherwise", () => {
    const html = render({ sessions: [session("a", "Plan the trip", true), session("b", "Summarize notes")], hasMore: false })
    expect(html.match(/aria-label="In progress"/g)).toHaveLength(1)
    expect(html).toMatch(/Plan the trip<\/span><span class="chat-list-status"><i[^>]*aria-label="In progress"/)
    expect(html).toContain('Summarize notes</span><span class="chat-list-status"></span>')
  })

  it("keeps recents on every page, marking a selection only on Chat", () => {
    for (const shown of ["models", "connections"] as const) {
      const html = render({ sessions: [session("b", "Summarize notes")], hasMore: false }, "b", shown)
      expect(html).toContain("Recent chats")
      expect(html).toContain("Summarize notes")
      expect(html).not.toContain('aria-current="page"')
      expect(render({ sessions: [], hasMore: false }, null, shown)).not.toContain("Recent chats")
    }
  })

  it("shows a non-interactive loading skeleton while the service starts or the chat list is initially loading", () => {
    for (const html of [
      renderResult(Result.initial(), null, "chat", "starting"),
      renderResult(Result.initial(), null, "chat", "ready"),
    ]) {
      expect(html).toContain('aria-busy="true"')
      expect(html).toContain('data-slot="skeleton"')
      expect(html).toContain("Loading chats")
      expect(html).not.toMatch(/<(button|input|a)\b/)
    }
  })

  it("never leaves a skeleton when the service is unavailable or loading chats fails", () => {
    expect(renderResult(Result.initial(), null, "chat", "unavailable")).toBe("")
    const failed = renderResult(Result.fail("offline"), null, "chat", "ready")
    expect(failed).toContain("Couldn’t load chats.")
    expect(failed).not.toContain('data-slot="skeleton"')
  })
})

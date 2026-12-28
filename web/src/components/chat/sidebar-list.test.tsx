import { renderToStaticMarkup } from "react-dom/server"
import { Atom, RegistryProvider, Result } from "@effect-atom/atom-react"
import { describe, expect, it } from "vitest"
import { AgentClientProvider, selectedSession, type AgentClient } from "@magnitudedev/client-common"
import { DirectoryPathSchema, SessionId, TurnId, type SessionPage } from "@magnitudedev/sdk"
import type { MainPage } from "@magnitudedev/client-common"
import { chatStatus, SidebarChats, type SidebarServiceState } from "./sidebar-list"

const time = { created: 0, updated: 0 }
const session = (id: string, title: string, running = false, cwd = "/Users/sam/project") => ({
  id: SessionId.make(id),
  title,
  cwd: DirectoryPathSchema.make(cwd),
  time,
  messageCount: 2,
  running,
})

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
    expect(html).toContain('aria-label="Search recent chats"')
    expect(html).not.toContain('type="search"')
    expect(html).toContain("Plan the trip")
    expect(html).toContain("Summarize notes")
    expect(html).toContain('aria-label="Options for Plan the trip"')
    expect(html.match(/aria-current="page"/g)).toHaveLength(1)
    expect(html).toMatch(/data-current="true"[^>]*>.*Summarize notes/)
  })

  it("reserves the same space for every chat and spins only for running chats", () => {
    const html = render({ sessions: [session("a", "Plan the trip", true), session("b", "Summarize notes")], hasMore: false })
    expect(html.match(/aria-label="In progress"/g)).toHaveLength(1)
    expect(html).toMatch(/Plan the trip<\/span><span class="chat-list-status"><svg[^>]*aria-label="In progress"/)
    expect(html.match(/motion-safe:animate-spin/g)).toHaveLength(1)
    expect(html).toContain('Summarize notes</span><span class="chat-list-status"></span>')
  })

  it("marks a background reply unread until opened, including after its session goes idle", () => {
    const reply = { running: false, replyId: TurnId.make("reply") }
    const working = chatStatus(null, { running: true }, true)
    expect(working).toBe("working")
    const unread = chatStatus(working, reply, false)
    expect(unread).toBe("unread")
    expect(chatStatus(unread, { running: false }, false)).toBe("unread")
    expect(chatStatus(unread, reply, true)).toBeNull()
    expect(chatStatus(null, reply, false)).toBeNull()
  })

  it("keeps viewed, stopped and failed turns clear and lets the spinner take priority", () => {
    expect(chatStatus("working", { running: false, replyId: TurnId.make("reply") }, true)).toBeNull()
    expect(chatStatus("working", { running: false }, false)).toBeNull()
    expect(chatStatus("unread", { running: true }, false)).toBe("working")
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

  it("groups chats by folder in newest-first folder order with per-folder new-chat triggers", () => {
    const html = render({
      sessions: [
        session("a", "Fix TCC prompts", false, "/Users/sam/magnitude"),
        session("b", "Tax notes", false, "/Users/sam/Documents"),
        session("c", "Refactor store", false, "/Users/sam/magnitude"),
      ],
      hasMore: false,
    })
    const magIdx = html.indexOf('aria-label="New chat in magnitude"')
    const docsIdx = html.indexOf('aria-label="New chat in Documents"')
    expect(magIdx).toBeGreaterThan(-1)
    expect(docsIdx).toBeGreaterThan(magIdx)
    expect(html.indexOf("Fix TCC prompts")).toBeLessThan(html.indexOf("Refactor store"))
    expect(html.indexOf("Refactor store")).toBeLessThan(docsIdx)
  })

  it("never leaves a skeleton when the service is unavailable or loading chats fails", () => {
    expect(renderResult(Result.initial(), null, "chat", "unavailable")).toBe("")
    const failed = renderResult(Result.fail("offline"), null, "chat", "ready")
    expect(failed).toContain("Couldn’t load chats.")
    expect(failed).not.toContain('data-slot="skeleton"')
  })
})

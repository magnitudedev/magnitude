import { describe, expect, it } from "vitest"
import { Option } from "effect"
import { SessionId } from "@magnitudedev/sdk"
import { activate, activeTab, addTab, closeAttachmentsOf, closePanel, closeTab, emptyPanel, goBack, goForward, navigate, openFile, openPanel, setExpanded, skillFile, TabId } from "./state"

const id = (value: string) => TabId(value)

describe("side panel state", () => {
  it("opens with a Files tab, reopens existing tabs, and closes when the last tab closes", () => {
    const opened = openPanel(emptyPanel, id("t1"))
    expect(opened.open).toBe(true)
    expect(opened.tabs).toHaveLength(1)
    expect(opened.tabs[0]?.tree).toBe(true)

    const closed = closePanel(opened)
    expect(closed.open).toBe(false)
    expect(closed.tabs).toHaveLength(1)

    const reopened = openPanel(closed, id("t2"))
    expect(reopened.open).toBe(true)
    expect(reopened.tabs).toHaveLength(1)

    const empty = closeTab(reopened, id("t1"))
    expect(empty.open).toBe(false)
    expect(empty.tabs).toEqual([])
  })

  it("reuses an existing tab for the same file and tracks per-tab back/forward history", () => {
    let state = openFile(emptyPanel, { _tag: "path", path: "/a.ts" }, id("t1"))
    state = openFile(state, { _tag: "path", path: "/a.ts" }, id("t2"))
    expect(state.tabs).toHaveLength(1)

    state = navigate(state, id("t1"), { _tag: "path", path: "/b.ts" })
    expect(Option.getOrUndefined(activeTab(state))?.target).toEqual(Option.some({ _tag: "path", path: "/b.ts" }))

    state = goBack(state, id("t1"))
    expect(Option.getOrUndefined(activeTab(state))?.target).toEqual(Option.some({ _tag: "path", path: "/a.ts" }))

    state = goForward(state, id("t1"))
    expect(Option.getOrUndefined(activeTab(state))?.target).toEqual(Option.some({ _tag: "path", path: "/b.ts" }))

    state = addTab(state, id("t3"))
    state = activate(state, id("t1"))
    state = setExpanded(state, true)
    expect(state.expanded).toBe(true)
    expect(closePanel(state).expanded).toBe(false)
  })

  it("labels a skill by name while reusing the same file tab and its history", () => {
    const file = { _tag: "path" as const, path: "/skills/poems/SKILL.md" }
    const skill = skillFile({ path: "/skills/poems", name: "haiku" })
    let state = openFile(emptyPanel, file, id("t1"))
    state = openFile(state, skill, id("t2"))
    state = openFile(state, file, id("t3"))
    expect(state.tabs).toHaveLength(1)
    expect(state.tabs[0]?.id).toBe(id("t1"))
    expect(state.tabs[0]?.target).toEqual(Option.some({ ...file, tabLabel: "haiku.md" }))
    expect(skillFile({ path: "/skills/poems", name: "haiku.md" })).toEqual(skill)
    state = navigate(state, id("t1"), { _tag: "path", path: "/notes.md" })
    expect(goBack(state, id("t1")).tabs[0]?.target).toEqual(Option.some(skill))
  })

  it("closes attachment tabs belonging to another session while keeping disk files", () => {
    let state = openFile(emptyPanel, { _tag: "path", path: "/a.ts" }, id("t1"))
    state = openFile(state, {
      _tag: "blob",
      sessionId: SessionId.make("s1"),
      file: {
        id: "b1" as never,
        mediaType: "text/plain",
        bytes: 4,
        name: Option.some("note.txt"),
        width: Option.none(),
        height: Option.none(),
        durationMs: Option.none(),
        truncated: Option.none(),
      },
    }, id("t2"))
    const cleaned = closeAttachmentsOf(state, SessionId.make("s2"))
    expect(cleaned.tabs).toHaveLength(1)
    expect(cleaned.tabs[0]?.id).toBe(id("t1"))
  })
})

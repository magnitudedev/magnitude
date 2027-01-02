import { describe, expect, it, vi } from "vitest"
import { buildApplicationMenu, buildContextMenu, type ContextMenuInput } from "./application-menu"

describe("application menu", () => {
  it.each(["darwin", "linux", "win32"] as const)("keeps owner Quit distinct from window close on %s", platform => {
    const actions = { open: vi.fn(), quit: vi.fn() }
    const menu = buildApplicationMenu(platform, actions)
    const items = menu.flatMap(item => Array.isArray(item.submenu) ? item.submenu : [])
    const quit = items.filter(item => item.label === "Quit Magnitude")
    expect(quit).toHaveLength(1)
    expect(quit[0]?.accelerator).toBe("CmdOrCtrl+Q")
    expect(quit[0]?.click).toBe(actions.quit)
    if (!quit[0]?.click) throw new Error("Quit action missing")
    Reflect.apply(quit[0].click, undefined, [])
    expect(actions.quit).toHaveBeenCalledOnce()
    expect(actions.open).not.toHaveBeenCalled()
    const close = items.find(item => item.role === "close")
    expect(close).toBeDefined()
    expect(close?.label).toBe("Close")
    expect(close?.click).toBeUndefined()
    expect(menu[0]?.label).toBe(platform === "darwin" ? "Magnitude" : "File")
  })
  it.each(["darwin", "linux", "win32"] as const)("routes all View destinations on %s without quitting", platform => {
    const actions = { open: vi.fn(), quit: vi.fn() }
    const view = buildApplicationMenu(platform, actions).find(item => item.label === "View")
    if (!Array.isArray(view?.submenu)) throw new Error("View menu missing")
    for (const item of view.submenu) {
      if (!item.click) throw new Error("Navigation action missing")
      Reflect.apply(item.click, undefined, [])
    }
    expect(actions.open.mock.calls).toEqual([["models"], ["chat"], ["connections"], ["usage"], ["settings"]])
    expect(actions.quit).not.toHaveBeenCalled()
  })
  it("offers Mac command registration separately from application Quit", () => {
    const commandLine = { install: vi.fn(), remove: vi.fn() }
    const actions = { open: vi.fn(), quit: vi.fn(), commandLine }
    const menu = buildApplicationMenu("darwin", actions)
    const app = menu[0]?.submenu
    if (!Array.isArray(app)) throw new Error("Application menu missing")
    const commands = app.find(item => item.label === "Command-line Tool")?.submenu
    if (!Array.isArray(commands)) throw new Error("Command menu missing")
    for (const item of commands) {
      if (!item.click) throw new Error("Command action missing")
      Reflect.apply(item.click, undefined, [])
    }
    expect(commandLine.install).toHaveBeenCalledOnce()
    expect(commandLine.remove).toHaveBeenCalledOnce()
    expect(actions.quit).not.toHaveBeenCalled()
  })

  it.each(["darwin", "linux", "win32"] as const)("wires Zoom In, Zoom Out, and Actual Size shortcuts in View menu on %s", platform => {
    const zoom = { in: vi.fn(), out: vi.fn(), reset: vi.fn() }
    const actions = { open: vi.fn(), quit: vi.fn(), zoom }
    const view = buildApplicationMenu(platform, actions).find(item => item.label === "View")
    if (!Array.isArray(view?.submenu)) throw new Error("View menu missing")
    const zoomItems = view.submenu.filter(item =>
      item.label === "Zoom In" || item.label === "Zoom Out" || item.label === "Actual Size",
    )
    expect(zoomItems.map(item => [item.label, item.accelerator, item.visible ?? true, item.acceleratorWorksWhenHidden ?? false])).toEqual([
      ["Actual Size", "CmdOrCtrl+0", true, false],
      ["Zoom In", "CmdOrCtrl+Plus", true, false],
      ["Zoom In", "CmdOrCtrl+=", false, true],
      ["Zoom In", "CmdOrCtrl+numadd", false, true],
      ["Zoom Out", "CmdOrCtrl+-", true, false],
      ["Zoom Out", "CmdOrCtrl+numsub", false, true],
      ["Actual Size", "CmdOrCtrl+num0", false, true],
    ])
    for (const item of zoomItems) {
      if (!item.click) throw new Error(`Zoom action missing for ${item.label}`)
      Reflect.apply(item.click, undefined, [])
    }
    expect(zoom.in).toHaveBeenCalledTimes(3)
    expect(zoom.out).toHaveBeenCalledTimes(2)
    expect(zoom.reset).toHaveBeenCalledTimes(2)
    expect(actions.open).not.toHaveBeenCalled()
    expect(actions.quit).not.toHaveBeenCalled()
  })

})

describe("context menu", () => {
  const baseParams: ContextMenuInput = {
    isEditable: false,
    selectionText: "",
    linkURL: "",
    misspelledWord: "",
    dictionarySuggestions: [],
    editFlags: {
      canUndo: false,
      canRedo: false,
      canCut: false,
      canCopy: false,
      canPaste: false,
      canSelectAll: false,
    },
  }

  it("offers native edit actions in editable fields and enables paste for clipboard images", () => {
    const actions = { replaceMisspelling: vi.fn(), addToDictionary: vi.fn(), copyText: vi.fn() }
    const menu = buildContextMenu({
      ...baseParams,
      isEditable: true,
      editFlags: { ...baseParams.editFlags, canCopy: true, canSelectAll: true },
      hasClipboardImage: true,
    }, actions)
    expect(menu.find(item => item.role === "cut")?.enabled).toBe(false)
    expect(menu.find(item => item.role === "copy")?.enabled).toBe(true)
    expect(menu.find(item => item.role === "paste")?.enabled).toBe(true)
    expect(menu.find(item => item.role === "selectAll")?.enabled).toBe(true)
    expect(menu.find(item => item.role === "undo")?.label).toBe("Undo")
    expect(menu.find(item => item.role === "copy")?.label).toBe("Copy")
    expect(menu.find(item => item.role === "selectAll")?.label).toBe("Select All")
  })

  it("includes spelling suggestions and Add to Dictionary for misspelled words", () => {
    const actions = { replaceMisspelling: vi.fn(), addToDictionary: vi.fn(), copyText: vi.fn() }
    const menu = buildContextMenu({
      ...baseParams,
      isEditable: true,
      misspelledWord: "teh",
      dictionarySuggestions: ["the", "ten"],
    }, actions)
    const first = menu[0]
    expect(first?.label).toBe("the")
    if (!first?.click) throw new Error("Suggestion action missing")
    Reflect.apply(first.click, undefined, [])
    expect(actions.replaceMisspelling).toHaveBeenCalledWith("the")
    const add = menu.find(item => item.label === "Add to Dictionary")
    if (!add?.click) throw new Error("Add to Dictionary action missing")
    Reflect.apply(add.click, undefined, [])
    expect(actions.addToDictionary).toHaveBeenCalledWith("teh")
  })

  it("offers Copy for selected text and Copy Link for safe URLs, and nothing on empty chrome", () => {
    const actions = { replaceMisspelling: vi.fn(), addToDictionary: vi.fn(), copyText: vi.fn() }
    expect(buildContextMenu(baseParams, actions)).toEqual([])

    const selected = buildContextMenu({
      ...baseParams,
      selectionText: "hello",
      editFlags: { ...baseParams.editFlags, canCopy: true },
    }, actions)
    expect(selected.map(item => item.role)).toEqual(["copy"])

    const linked = buildContextMenu({
      ...baseParams,
      linkURL: "https://magnitude.run",
    }, actions)
    expect(linked.map(item => item.label)).toEqual(["Copy Link"])
    if (!linked[0]?.click) throw new Error("Copy Link action missing")
    Reflect.apply(linked[0].click, undefined, [])
    expect(actions.copyText).toHaveBeenCalledWith("https://magnitude.run")

    expect(buildContextMenu({ ...baseParams, linkURL: "file:///etc/passwd" }, actions)).toEqual([])
  })
})


it("localizes the Korean application and context menu without changing routed actions or native roles", () => {
  const actions = { open: vi.fn(), quit: vi.fn(), zoom: { in: vi.fn(), out: vi.fn(), reset: vi.fn() } }
  const menu = buildApplicationMenu("win32", actions, "ko")
  const view = menu.find(item => item.label === "보기")
  if (!Array.isArray(view?.submenu)) throw new Error("Korean View menu missing")
  expect(view.submenu.slice(0, 5).map(item => item.label)).toEqual(["모델", "채팅", "연결", "사용량", "설정"])
  for (const item of view.submenu.slice(0, 5)) Reflect.apply(item.click!, undefined, [])
  expect(actions.open.mock.calls).toEqual([["models"], ["chat"], ["connections"], ["usage"], ["settings"]])
  expect(view.submenu.some(item => item.label === "확대" && item.accelerator === "CmdOrCtrl+Plus")).toBe(true)
  const quit = menu.flatMap(item => Array.isArray(item.submenu) ? item.submenu : []).find(item => item.label === "Magnitude 종료")
  expect(quit?.accelerator).toBe("CmdOrCtrl+Q")
  expect(quit?.click).toBe(actions.quit)
  const input = { isEditable: false, selectionText: "raw", linkURL: "https://example.test", misspelledWord: "", dictionarySuggestions: [], editFlags: { canUndo: false, canRedo: false, canCut: false, canCopy: true, canPaste: false, canSelectAll: false } }
  const copyText = vi.fn()
  const context = buildContextMenu(input, { replaceMisspelling: vi.fn(), addToDictionary: vi.fn(), copyText }, "ko")
  expect(context.find(item => item.role === "copy")?.label).toBe("복사")
  Reflect.apply(context.find(item => item.label === "링크 복사")!.click!, undefined, [])
  expect(copyText).toHaveBeenCalledWith("https://example.test")
})

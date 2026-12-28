import type { MenuItemConstructorOptions } from "electron"
import type { Page } from "./desktop-rpc"

export const buildApplicationMenu = (platform: NodeJS.Platform, actions: {
  readonly open: (page: Page) => void
  readonly quit: () => void
  readonly commandLine?: { readonly install: () => void; readonly remove: () => void }
  readonly zoom?: { readonly in: () => void; readonly out: () => void; readonly reset: () => void }
}): MenuItemConstructorOptions[] => {
  const quit = { label: "Quit Magnitude", accelerator: "CmdOrCtrl+Q", click: actions.quit }
  return [
    platform === "darwin"
      ? { label: "Magnitude", submenu: [
        { label: "About Magnitude", role: "about" }, { type: "separator" },
        { label: "Settings…", accelerator: "CmdOrCtrl+,", click: () => actions.open("settings") },
        ...(actions.commandLine ? [{ label: "Command-line Tool", submenu: [
          { label: "Install magnitude Command…", click: actions.commandLine.install },
          { label: "Remove magnitude Command…", click: actions.commandLine.remove },
        ] }] : []),
        { type: "separator" }, quit,
      ] }
      : { label: "File", submenu: [quit] },
    { label: "Edit", submenu: [{ role: "undo" }, { role: "redo" }, { type: "separator" }, { role: "cut" }, { role: "copy" }, { role: "paste" }, { role: "selectAll" }] },
    { label: "View", submenu: [
      { label: "Models", click: () => actions.open("models") },
      { label: "Chat", click: () => actions.open("chat") },
      { label: "Connections", click: () => actions.open("connections") },
      { label: "Usage", click: () => actions.open("usage") },
      { label: "Settings", click: () => actions.open("settings") },
      ...(actions.zoom ? [
        { type: "separator" as const },
        { label: "Actual Size", accelerator: "CmdOrCtrl+0", click: actions.zoom.reset },
        // Electron treats `Plus` (shifted `=` on US layouts) and `=` as distinct accelerators;
        // keeping `=` and numpad variants as hidden accelerators makes both Cmd/Ctrl+= and Cmd/Ctrl++ work.
        { label: "Zoom In", accelerator: "CmdOrCtrl+Plus", click: actions.zoom.in },
        { label: "Zoom In", accelerator: "CmdOrCtrl+=", visible: false, acceleratorWorksWhenHidden: true, click: actions.zoom.in },
        { label: "Zoom In", accelerator: "CmdOrCtrl+numadd", visible: false, acceleratorWorksWhenHidden: true, click: actions.zoom.in },
        { label: "Zoom Out", accelerator: "CmdOrCtrl+-", click: actions.zoom.out },
        { label: "Zoom Out", accelerator: "CmdOrCtrl+numsub", visible: false, acceleratorWorksWhenHidden: true, click: actions.zoom.out },
        { label: "Actual Size", accelerator: "CmdOrCtrl+num0", visible: false, acceleratorWorksWhenHidden: true, click: actions.zoom.reset },
      ] : []),
    ] },
    { label: "Window", submenu: [{ role: "minimize" }, { role: "close" }] },
  ]
}

export interface ContextMenuInput {
  readonly isEditable: boolean
  readonly selectionText: string
  readonly linkURL: string
  readonly misspelledWord: string
  readonly dictionarySuggestions: ReadonlyArray<string>
  readonly editFlags: {
    readonly canUndo: boolean
    readonly canRedo: boolean
    readonly canCut: boolean
    readonly canCopy: boolean
    readonly canPaste: boolean
    readonly canSelectAll: boolean
  }
  readonly hasClipboardImage?: boolean
}

export const buildContextMenu = (params: ContextMenuInput, actions: {
  readonly replaceMisspelling: (word: string) => void
  readonly addToDictionary: (word: string) => void
  readonly copyText: (text: string) => void
}): MenuItemConstructorOptions[] => {
  const items: MenuItemConstructorOptions[] = []
  if (params.isEditable) {
    if (params.misspelledWord) {
      for (const suggestion of params.dictionarySuggestions) {
        items.push({ label: suggestion, click: () => actions.replaceMisspelling(suggestion) })
      }
      if (params.dictionarySuggestions.length > 0) items.push({ type: "separator" })
      items.push({ label: "Add to Dictionary", click: () => actions.addToDictionary(params.misspelledWord) })
      items.push({ type: "separator" })
    }
    items.push(
      { role: "undo", enabled: params.editFlags.canUndo },
      { role: "redo", enabled: params.editFlags.canRedo },
      { type: "separator" },
      { role: "cut", enabled: params.editFlags.canCut },
      { role: "copy", enabled: params.editFlags.canCopy },
      { role: "paste", enabled: params.editFlags.canPaste || Boolean(params.hasClipboardImage) },
      { type: "separator" },
      { role: "selectAll", enabled: params.editFlags.canSelectAll },
    )
    return items
  }
  if (params.selectionText.length > 0 && params.editFlags.canCopy) {
    items.push({ role: "copy" })
  }
  if (/^(https?:\/\/|mailto:)/i.test(params.linkURL)) {
    items.push({ label: "Copy Link", click: () => actions.copyText(params.linkURL) })
  }
  return items
}

import type { UiLocale } from "@magnitudedev/client-common/application/contracts"
import { nativeText } from "./native-i18n"
import type { MenuItemConstructorOptions } from "electron"
import type { Page } from "./desktop-rpc"

export const buildApplicationMenu = (platform: NodeJS.Platform, actions: {
  readonly open: (page: Page) => void
  readonly quit: () => void
  readonly commandLine?: { readonly install: () => void; readonly remove: () => void }
  readonly zoom?: { readonly in: () => void; readonly out: () => void; readonly reset: () => void }
}, locale: UiLocale = "en"): MenuItemConstructorOptions[] => {
  const quit = { label: nativeText(locale, "Quit Magnitude"), accelerator: "CmdOrCtrl+Q", click: actions.quit }
  return [
    platform === "darwin"
      ? { label: nativeText(locale, "Magnitude"), submenu: [
        { label: nativeText(locale, "About Magnitude"), role: "about" }, { type: "separator" },
        { label: nativeText(locale, "Settings…"), accelerator: "CmdOrCtrl+,", click: () => actions.open("settings") },
        ...(actions.commandLine ? [{ label: nativeText(locale, "Command-line Tool"), submenu: [
          { label: nativeText(locale, "Install magnitude Command…"), click: actions.commandLine.install },
          { label: nativeText(locale, "Remove magnitude Command…"), click: actions.commandLine.remove },
        ] }] : []),
        { type: "separator" }, quit,
      ] }
      : { label: nativeText(locale, "File"), submenu: [quit] },
    { label: nativeText(locale, "Edit"), submenu: [{ role: "undo", ...(locale === "ko" ? { label: nativeText(locale, "Undo") } : {}) }, { role: "redo", ...(locale === "ko" ? { label: nativeText(locale, "Redo") } : {}) }, { type: "separator" }, { role: "cut", ...(locale === "ko" ? { label: nativeText(locale, "Cut") } : {}) }, { role: "copy", ...(locale === "ko" ? { label: nativeText(locale, "Copy") } : {}) }, { role: "paste", ...(locale === "ko" ? { label: nativeText(locale, "Paste") } : {}) }, { role: "selectAll", ...(locale === "ko" ? { label: nativeText(locale, "Select All") } : {}) }] },
    { label: nativeText(locale, "View"), submenu: [
      { label: nativeText(locale, "Models"), click: () => actions.open("models") },
      { label: nativeText(locale, "Chat"), click: () => actions.open("chat") },
      { label: nativeText(locale, "Connections"), click: () => actions.open("connections") },
      { label: nativeText(locale, "Usage"), click: () => actions.open("usage") },
      { label: nativeText(locale, "Settings"), click: () => actions.open("settings") },
      ...(actions.zoom ? [
        { type: "separator" as const },
        { label: nativeText(locale, "Actual Size"), accelerator: "CmdOrCtrl+0", click: actions.zoom.reset },
        // Electron treats `Plus` (shifted `=` on US layouts) and `=` as distinct accelerators;
        // keeping `=` and numpad variants as hidden accelerators makes both Cmd/Ctrl+= and Cmd/Ctrl++ work.
        { label: nativeText(locale, "Zoom In"), accelerator: "CmdOrCtrl+Plus", click: actions.zoom.in },
        { label: nativeText(locale, "Zoom In"), accelerator: "CmdOrCtrl+=", visible: false, acceleratorWorksWhenHidden: true, click: actions.zoom.in },
        { label: nativeText(locale, "Zoom In"), accelerator: "CmdOrCtrl+numadd", visible: false, acceleratorWorksWhenHidden: true, click: actions.zoom.in },
        { label: nativeText(locale, "Zoom Out"), accelerator: "CmdOrCtrl+-", click: actions.zoom.out },
        { label: nativeText(locale, "Zoom Out"), accelerator: "CmdOrCtrl+numsub", visible: false, acceleratorWorksWhenHidden: true, click: actions.zoom.out },
        { label: nativeText(locale, "Actual Size"), accelerator: "CmdOrCtrl+num0", visible: false, acceleratorWorksWhenHidden: true, click: actions.zoom.reset },
      ] : []),
    ] },
    { label: nativeText(locale, "Window"), submenu: [{ role: "minimize", ...(locale === "ko" ? { label: nativeText(locale, "Minimize") } : {}) }, { role: "close", ...(locale === "ko" ? { label: nativeText(locale, "Close") } : {}) }] },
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
}, locale: UiLocale = "en"): MenuItemConstructorOptions[] => {
  const items: MenuItemConstructorOptions[] = []
  if (params.isEditable) {
    if (params.misspelledWord) {
      for (const suggestion of params.dictionarySuggestions) {
        items.push({ label: suggestion, click: () => actions.replaceMisspelling(suggestion) })
      }
      if (params.dictionarySuggestions.length > 0) items.push({ type: "separator" })
      items.push({ label: nativeText(locale, "Add to Dictionary"), click: () => actions.addToDictionary(params.misspelledWord) })
      items.push({ type: "separator" })
    }
    items.push(
      { role: "undo", ...(locale === "ko" ? { label: nativeText(locale, "Undo") } : {}), enabled: params.editFlags.canUndo },
      { role: "redo", ...(locale === "ko" ? { label: nativeText(locale, "Redo") } : {}), enabled: params.editFlags.canRedo },
      { type: "separator" },
      { role: "cut", ...(locale === "ko" ? { label: nativeText(locale, "Cut") } : {}), enabled: params.editFlags.canCut },
      { role: "copy", ...(locale === "ko" ? { label: nativeText(locale, "Copy") } : {}), enabled: params.editFlags.canCopy },
      { role: "paste", ...(locale === "ko" ? { label: nativeText(locale, "Paste") } : {}), enabled: params.editFlags.canPaste || Boolean(params.hasClipboardImage) },
      { type: "separator" },
      { role: "selectAll", ...(locale === "ko" ? { label: nativeText(locale, "Select All") } : {}), enabled: params.editFlags.canSelectAll },
    )
    return items
  }
  if (params.selectionText.length > 0 && params.editFlags.canCopy) {
    items.push({ role: "copy", ...(locale === "ko" ? { label: nativeText(locale, "Copy") } : {}) })
  }
  if (/^(https?:\/\/|mailto:)/i.test(params.linkURL)) {
    items.push({ label: nativeText(locale, "Copy Link"), click: () => actions.copyText(params.linkURL) })
  }
  return items
}

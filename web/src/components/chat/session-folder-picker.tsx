import { useUiText } from "../../i18n/draft"
import { useState } from "react"
import { Option } from "effect"
import { Popover } from "@base-ui/react/popover"
import { CheckIcon, FolderOpenIcon } from "@phosphor-icons/react"
import { FolderPicker, choosePath, useNativeOpenPath } from "../folder-picker"
import { displayFolderPath, folderLabel, recentFoldersOf, sameFolder } from "./folder"

/**
 * Inline dotted-underline folder name in the empty-chat prompt ("What would you like to work on in <folder>?").
 * Clicking opens a dropdown of recent folders plus the native/in-app folder chooser.
 */
export function SessionFolderPicker({
  cwd,
  homeDirectory,
  platform,
  recentSessions,
  onChoose,
}: {
  cwd: string
  homeDirectory: string | undefined
  platform: string
  recentSessions: ReadonlyArray<{ readonly cwd: string }>
  onChoose: (folder: string) => void
}) {
  const trUi = useUiText()
  const native = useNativeOpenPath()
  const [open, setOpen] = useState(false)
  const [browsing, setBrowsing] = useState(false)
  const label = folderLabel(cwd, homeDirectory, platform)
  const fullPath = displayFolderPath(cwd, homeDirectory, platform)
  const folders = recentFoldersOf(recentSessions, cwd, homeDirectory, platform)
  const browse = choosePath(
    native,
    { title: trUi("Choose working folder"), defaultPath: Option.some(cwd) },
    onChoose,
    () => setBrowsing(true),
  )

  return (
    <>
      <Popover.Root open={open} onOpenChange={setOpen}>
        <Popover.Trigger
          type="button"
          className="workspace-welcome-folder"
          title={fullPath}
          aria-label={trUi("Working folder: {label}", { label })}
        >
          {label}
        </Popover.Trigger>
        <Popover.Portal>
          <Popover.Positioner side="bottom" align="center" sideOffset={8} className="isolate z-50">
            <Popover.Popup className="chat-popover w-64">
              <div className="chat-popover-list" role="listbox" aria-label={trUi("Working folders")}>
                {folders.map((folder) => {
                  const active = sameFolder(folder, cwd, homeDirectory, platform)
                  const name = folderLabel(folder, homeDirectory, platform)
                  const subtitle = displayFolderPath(folder, homeDirectory, platform)
                  return (
                    <button
                      key={folder}
                      type="button"
                      role="option"
                      aria-selected={active}
                      title={subtitle}
                      onClick={() => {
                        setOpen(false)
                        onChoose(folder)
                      }}
                    >
                      <span className="chat-popover-row w-full">
                        <span className="min-w-0 flex-1 truncate font-medium">{name}</span>
                        {active && <CheckIcon aria-hidden="true" className="size-3.5 shrink-0 opacity-70" />}
                      </span>
                      <span className="chat-folder-popover-path truncate">{subtitle}</span>
                    </button>
                  )
                })}
                <div className="chat-folder-popover-sep" role="separator" />
                <button
                  type="button"
                  onClick={() => {
                    setOpen(false)
                    browse()
                  }}
                >
                  <span className="chat-popover-row">
                    <FolderOpenIcon aria-hidden="true" className="size-4 shrink-0 opacity-75" />
                    <span>{trUi("Choose folder…")}</span>
                  </span>
                </button>
              </div>
            </Popover.Popup>
          </Popover.Positioner>
        </Popover.Portal>
      </Popover.Root>
      <FolderPicker
        open={browsing}
        onOpenChange={setBrowsing}
        initialPath={Option.some(cwd)}
        title={trUi("Choose working folder")}
        description={trUi("Relative paths and searches for this chat will start in this folder.")}
        confirmLabel={trUi("Use folder")}
        onChoose={onChoose}
      />
    </>
  )
}

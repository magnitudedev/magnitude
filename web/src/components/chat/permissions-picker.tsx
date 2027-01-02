import { useUiText, type UiTranslator, type UiMessage } from "../../i18n/draft"
import { useState } from "react"
import { Popover } from "@base-ui/react/popover"
import type { AgentMode } from "@magnitudedev/sdk"
import { CheckIcon, EyeIcon, ShieldIcon } from "@phosphor-icons/react"
import { ActionTooltip } from "../ui/tooltip"

const permissions = {
  full: {
    label: "Full access",
    icon: ShieldIcon,
    description: "Read and change files in any folder and run shell commands.",
  },
  read_only: {
    label: "Read only",
    icon: EyeIcon,
    description: "Read and search files in any folder. No file changes or shell commands.",
  },
} satisfies Record<AgentMode, { label: UiMessage; icon: typeof ShieldIcon; description: UiMessage }>

export const permissionOptions = (trUi: UiTranslator) => (["full", "read_only"] as const).map(value => ({ value, label: trUi(permissions[value].label) }))

export function PermissionsPicker({ mode, disabled, onChange }: {
  mode: AgentMode
  disabled: boolean
  onChange: (next: AgentMode) => void
}) {
  const trUi = useUiText()
  const [open, setOpen] = useState(false)
  const { icon: Icon, label } = permissions[mode]
  return <Popover.Root open={open} onOpenChange={setOpen}>
    <ActionTooltip label={trUi("Change permissions")} disabled={open} trigger={
      <Popover.Trigger disabled={disabled} aria-label={trUi("Change permissions: {label}", { label: trUi(label) })} className="chat-permissions">
        <Icon size={14} className="mx-px" /><span>{trUi(label)}</span>
      </Popover.Trigger>
    } />
    <Popover.Portal>
      <Popover.Positioner side="top" align="start" sideOffset={7} className="isolate z-50">
        <Popover.Popup className="chat-popover w-80 max-w-[var(--available-width)]" aria-label={trUi("Agent permissions")}>
          <div className="chat-popover-list">
            {permissionOptions(trUi).map(({ value: key }) => {
              const option = permissions[key]
              return <button key={key} type="button" aria-pressed={mode === key} disabled={disabled}
                onClick={() => {
                  if (mode !== key) onChange(key)
                  setOpen(false)
                }}>
                <span className="chat-popover-row w-full font-medium">
                  <option.icon size={14} className="mx-px" />{trUi(option.label)}
                  {mode === key && <CheckIcon className="ml-auto" size={15} weight="bold" />}
                </span>
                <span className="pl-6 text-xs leading-[1.45] text-slate-600 dark:text-slate-300">{trUi(option.description)}</span>
              </button>
            })}
          </div>
        </Popover.Popup>
      </Popover.Positioner>
    </Popover.Portal>
  </Popover.Root>
}

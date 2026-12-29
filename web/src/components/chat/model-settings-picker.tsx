import { useUiText } from "../../i18n/draft"
import { useRef, useState, type KeyboardEvent } from "react"
import { Popover } from "@base-ui/react/popover"
import { CaretDownIcon } from "@phosphor-icons/react"
import { NamedLogo, labForName } from "../model-logo"
import { ModelPickerOption, ModelSearch, matchesModelSearch, sortPickerModels, stepModelRows, type PickerModel } from "./model-picker"

/**
 * Settings → Chat's choice of which model to set: the chat picker's rows, order (loaded first, then by name) and
 * search, in a popover wide enough for long names and quants.
 */
export function ModelSettingsPicker({ models, model, onModel }: {
  models: readonly PickerModel[]
  /** The model being set, or none yet when Settings couldn't open on the model it was asked for. */
  model: PickerModel | undefined
  onModel: (id: string) => void
}) {
  const trUi = useUiText()
  const [open, setOpen] = useState(false)
  const [search, setSearch] = useState("")
  const popup = useRef<HTMLDivElement>(null)
  const list = useRef<HTMLDivElement>(null)
  const shown = sortPickerModels(models).filter(entry => matchesModelSearch(entry.name, search))
  const pick = (id: string) => { onModel(id); setOpen(false); setSearch("") }
  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    if (event.key === "ArrowDown" || event.key === "ArrowUp") stepModelRows(event, list.current)
  }
  return <Popover.Root open={open} onOpenChange={next => { setOpen(next); if (!next) setSearch("") }}>
    <Popover.Trigger aria-label={trUi("Edit defaults for: {name}", { name: model?.name ?? trUi("none chosen") })} className="model-settings-trigger">
      {model && <NamedLogo name={model.model.name} lab={labForName(model.model.name)} className="size-3 shrink-0" />}
      <span className="min-w-0 flex-1 truncate text-left">{model?.name ?? trUi("Choose a model")}</span>
      <CaretDownIcon aria-hidden="true" className="size-4 shrink-0 text-slate-500 dark:text-slate-400" />
    </Popover.Trigger>
    <Popover.Portal>
      <Popover.Positioner side="bottom" align="end" sideOffset={6} className="isolate z-50">
        <Popover.Popup ref={popup} initialFocus={popup} className="chat-popover w-[25rem] max-w-[calc(100vw-2rem)]" onKeyDown={onKeyDown}>
          <ModelSearch value={search} onChange={setSearch} onPickFirst={() => { if (shown[0]) pick(shown[0].model.id) }} />
          <div ref={list} role="listbox" aria-label={trUi("Choose a model to configure")} className="chat-popover-list">
            {shown.length === 0 && <p className="px-2 py-1.5 text-slate-500">{trUi("No models match.")}</p>}
            {shown.map(entry => (
              <ModelPickerOption key={entry.model.id} entry={entry} current={entry.model.id === model?.model.id}
                onSelect={picked => pick(picked.id)} />
            ))}
          </div>
        </Popover.Popup>
      </Popover.Positioner>
    </Popover.Portal>
  </Popover.Root>
}

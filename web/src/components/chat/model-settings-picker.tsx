import { useRef, useState, type KeyboardEvent } from "react"
import { Popover } from "@base-ui/react/popover"
import { CaretDownIcon, MagnifyingGlassIcon } from "@phosphor-icons/react"
import { Input } from "../ui/input"
import { NamedLogo, labForName } from "../model-logo"
import { ModelPickerOption, sortPickerModels, type PickerModel } from "./model-picker"

/** Whether a model's name holds every word of the search, ignoring case and order. */
export const matchesModelSearch = (name: string, search: string): boolean => {
  const haystack = name.toLowerCase()
  return search.toLowerCase().split(/\s+/).every(word => haystack.includes(word))
}

/**
 * Settings → Chat's choice of which model to set: the chat picker's rows and order (loaded first, then by name) in
 * a popover wide enough for long names and quants, with a search box on top for long model lists.
 */
export function ModelSettingsPicker({ models, model, onModel }: {
  models: readonly PickerModel[]
  model: PickerModel
  onModel: (id: string) => void
}) {
  const [open, setOpen] = useState(false)
  const [search, setSearch] = useState("")
  const list = useRef<HTMLDivElement>(null)
  const shown = sortPickerModels(models).filter(entry => matchesModelSearch(entry.name, search.trim()))
  const rows = () => [...(list.current?.querySelectorAll<HTMLButtonElement>("button") ?? [])]
  const choose = (id: string) => { onModel(id); setOpen(false); setSearch("") }
  // Enter in the search box takes the first match. Down from it enters the list; Up and Down move through the list,
  // and Up from its first row returns to the search box.
  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    const first = shown[0]
    if (event.key === "Enter" && event.target instanceof HTMLInputElement && first) {
      event.preventDefault()
      choose(first.model.id)
      return
    }
    if (event.key !== "ArrowDown" && event.key !== "ArrowUp") return
    const all = rows()
    const index = all.indexOf(document.activeElement as HTMLButtonElement)
    const next = index === -1
      ? event.key === "ArrowDown" ? all[0] : undefined
      : all[index + (event.key === "ArrowDown" ? 1 : -1)]
    event.preventDefault()
    if (next) next.focus()
    else if (index === 0) list.current?.closest(".chat-popover")?.querySelector<HTMLInputElement>("input")?.focus()
  }
  return <Popover.Root open={open} onOpenChange={next => { setOpen(next); if (!next) setSearch("") }}>
    <Popover.Trigger aria-label={`Model to set: ${model.name}`} className="model-settings-trigger">
      <NamedLogo name={model.model.name} lab={labForName(model.model.name)} className="size-3 shrink-0" />
      <span className="min-w-0 flex-1 truncate text-left">{model.name}</span>
      <CaretDownIcon aria-hidden="true" className="size-4 shrink-0 text-slate-500 dark:text-slate-400" />
    </Popover.Trigger>
    <Popover.Portal>
      <Popover.Positioner side="bottom" align="end" sideOffset={6} className="isolate z-50">
        <Popover.Popup className="chat-popover w-[28rem] max-w-[calc(100vw-2rem)]" onKeyDown={onKeyDown}>
          <div className="relative shrink-0 border-b border-slate-200 p-2 dark:border-slate-600">
            <MagnifyingGlassIcon aria-hidden="true" className="pointer-events-none absolute left-4.5 top-1/2 size-3.5 -translate-y-1/2 text-slate-400" />
            <Input autoFocus value={search} onChange={event => setSearch(event.target.value)} placeholder="Find a model"
              aria-label="Find a model" className="h-8 pl-8 text-[13px]" />
          </div>
          <div ref={list} role="listbox" aria-label="Model to set" className="chat-popover-list">
            {shown.length === 0 && <p className="px-2 py-1.5 text-slate-500">No models match.</p>}
            {shown.map(entry => (
              <ModelPickerOption key={entry.model.id} entry={entry} current={entry.model.id === model.model.id}
                onSelect={picked => choose(picked.id)} />
            ))}
          </div>
        </Popover.Popup>
      </Popover.Positioner>
    </Popover.Portal>
  </Popover.Root>
}

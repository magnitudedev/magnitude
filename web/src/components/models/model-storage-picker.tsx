import { useUiText } from "../../i18n/draft"
import { useEffect, useRef, useState } from "react"
import { Cause, Option } from "effect"
import { Result, useAtomSet, useAtomValue } from "@effect-atom/atom-react"
import { ArrowCounterClockwiseIcon, CaretDownIcon, CircleNotchIcon, FolderOpenIcon, FolderSimpleIcon } from "@phosphor-icons/react"
import { ServerSettingsFailed } from "@magnitudedev/sdk"
import { formatStorageSize, useAgentClient } from "@magnitudedev/client-common"
import { cn } from "@/lib/utils"
import { FolderPicker, choosePath, useNativeOpenPath } from "../folder-picker"

/** Shortens a long filesystem path for compact inline display while preserving the tail segments. */
export const compactStoragePath = (path: string): string => {
  const homeAbbreviated = path.replace(/^\/(?:Users|home)\/[^/]+(?=\/|$)/, "~")
  if (homeAbbreviated.length <= 34) return homeAbbreviated
  const sep = homeAbbreviated.includes("\\") ? "\\" : "/"
  const parts = homeAbbreviated.split(/[\\/]/).filter(Boolean)
  if (parts.length <= 2) return homeAbbreviated
  return `${parts[0] === "~" ? "~" : ""}${sep}…${sep}${parts.slice(-2).join(sep)}`
}

/**
 * Compact inline model storage display with an upward dropdown for changing the download folder
 * in-place (synced with Settings → Model storage).
 */
export function ModelStorageInline({ freeDiskBytes }: { freeDiskBytes: number | null }) {
  const trUi = useUiText()
  const client = useAgentClient()
  const settings = useAtomValue(client.Configuration.GetModelStorage({})).result
  const save = useAtomSet(client.Configuration.SetModelStorage)
  const saving = useAtomValue(client.Configuration.SetModelStorage)
  const [open, setOpen] = useState(false)
  const [choosing, setChoosing] = useState(false)
  const trigger = useRef<HTMLButtonElement>(null)
  const menu = useRef<HTMLDivElement>(null)
  const native = useNativeOpenPath()

  const current = Result.isSuccess(settings) ? settings.value : null
  const busy = saving.waiting
  const refusal = !busy && Result.isFailure(saving)
    ? Option.flatMap(Cause.failureOption(saving.cause), error => error instanceof ServerSettingsFailed ? Option.some(error.message) : Option.none())
    : Option.none<string>()
  const errorText = !busy && Result.isFailure(saving)
    ? Option.getOrElse(refusal, () => "Couldn’t switch the model folder. Check that it’s writable.")
    : null

  useEffect(() => {
    if (!open) return
    const onPointerDown = (event: Event) => {
      const target = event.target as Node | null
      if (!target) return
      if (trigger.current?.contains(target) || menu.current?.contains(target)) return
      setOpen(false)
    }
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== "Escape") return
      event.preventDefault()
      event.stopPropagation()
      setOpen(false)
    }
    document.addEventListener("pointerdown", onPointerDown, true)
    document.addEventListener("mousedown", onPointerDown, true)
    document.addEventListener("keydown", onKeyDown, true)
    return () => {
      document.removeEventListener("pointerdown", onPointerDown, true)
      document.removeEventListener("mousedown", onPointerDown, true)
      document.removeEventListener("keydown", onKeyDown, true)
    }
  }, [open])

  const applyPath = (next: Option.Option<string>) => {
    setOpen(false)
    save({ path: next })
  }

  const openFolderChooser = choosePath(
    native,
    { title: trUi("Choose a folder for downloaded models"), defaultPath: current ? Option.some(current.path) : Option.none() },
    path => applyPath(Option.some(path)),
    () => setChoosing(true),
  )

  const chooseFolder = () => {
    setOpen(false)
    openFolderChooser()
  }

  if (!current) return null

  return <div className="relative inline-flex max-w-full flex-col items-start">
    <FolderPicker open={choosing} onOpenChange={setChoosing} initialPath={Option.some(current.path)}
      title={trUi("Choose a folder for downloaded models")} description={trUi("Folders on the computer running Magnitude.")} confirmLabel={trUi("Use this folder")}
      onChoose={path => applyPath(Option.some(path))} />
    <button ref={trigger} type="button" disabled={busy} aria-expanded={open} aria-haspopup="menu" onClick={() => setOpen(value => !value)}
      title={trUi("Download location: {path}", { path: current.path })}
      className="group inline-flex max-w-full items-center gap-1.5 text-left text-xs text-slate-500 transition-colors hover:text-slate-800 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-500 disabled:opacity-60 dark:text-slate-400 dark:hover:text-slate-200">
      {busy
        ? <CircleNotchIcon aria-hidden="true" className="size-3.5 shrink-0 text-blue-600 motion-safe:animate-spin dark:text-blue-400" />
        : <FolderSimpleIcon aria-hidden="true" className="size-3.5 shrink-0 text-slate-400 group-hover:text-slate-600 dark:text-slate-500 dark:group-hover:text-slate-300" />}
      <span className="shrink-0">{busy ? trUi("Switching folder…") : trUi("Save to")}</span>
      {!busy && <span className="min-w-0 truncate font-medium text-slate-700 underline decoration-slate-300 decoration-dotted underline-offset-2 group-hover:text-slate-900 group-hover:decoration-slate-500 dark:text-slate-300 dark:decoration-slate-600 dark:group-hover:text-slate-100 dark:group-hover:decoration-slate-400" data-testid="onboarding-storage-path">{compactStoragePath(current.path)}</span>}
      {!busy && <CaretDownIcon aria-hidden="true" className={cn("size-3 shrink-0 text-slate-400 transition-transform group-hover:text-slate-600 dark:group-hover:text-slate-300", open && "rotate-180")} />}
    </button>
    {errorText && <p role="alert" className="mt-1 max-w-md truncate text-[11px] text-red-600 dark:text-red-400" title={errorText}>{errorText}</p>}
    {open && <div ref={menu} role="menu" className="absolute bottom-full left-0 z-30 mb-2 w-80 max-w-[calc(100vw-3rem)] rounded-xl border border-slate-200 bg-white p-2 shadow-lg dark:border-slate-700 dark:bg-slate-850">
      <div className="px-2 py-1.5">
        <div className="flex items-center justify-between gap-2 text-[11px] font-medium text-slate-500 dark:text-slate-400">
          <span>{trUi("Model storage")}</span>
          {freeDiskBytes !== null && <span className="tabular-nums">{formatStorageSize(freeDiskBytes)}{" "}{trUi("free")}</span>}
        </div>
        <p className="mt-1 break-all font-mono text-[11px] text-slate-700 dark:text-slate-300">{current.path}</p>
      </div>
      <div className="my-1 border-t border-slate-200 dark:border-slate-750" />
      <button type="button" role="menuitem" onClick={chooseFolder}
        className="flex w-full items-center gap-2 rounded-lg px-2 py-1.5 text-left text-xs font-medium text-slate-700 hover:bg-slate-100 focus-visible:outline-2 focus-visible:outline-blue-500 dark:text-slate-200 dark:hover:bg-slate-800">
        <FolderOpenIcon aria-hidden="true" className="size-3.5 text-slate-500 dark:text-slate-400" />
        {trUi("Choose folder…")}
      </button>
      {current.source === "Configured" && <button type="button" role="menuitem" onClick={() => applyPath(Option.none())}
        className="flex w-full items-center gap-2 rounded-lg px-2 py-1.5 text-left text-xs text-slate-600 hover:bg-slate-100 focus-visible:outline-2 focus-visible:outline-blue-500 dark:text-slate-300 dark:hover:bg-slate-800">
        <ArrowCounterClockwiseIcon aria-hidden="true" className="size-3.5 text-slate-500 dark:text-slate-400" />
        {trUi("Use default ({path})", { path: compactStoragePath(current.defaultPath) })}
      </button>}
    </div>}
  </div>
}

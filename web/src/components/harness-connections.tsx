import { useUiText } from "../i18n/draft"
import { ErrorNotice } from "./error-notice"
import type { HarnessConnectionStatus, HarnessId } from "@magnitudedev/sdk"
import { Option } from "effect"
import { useState } from "react"
import type { ProviderModelId } from "@magnitudedev/sdk"
import { harnessCommand, harnessInstallationUrl } from "@magnitudedev/sdk"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "./ui/select"
import { MagnifyingGlassIcon, ArrowUpRightIcon } from "@phosphor-icons/react"
import { CopyCommand } from "./copy-command"
import { TooltipProvider } from "./ui/tooltip"
import { HarnessLogo } from "./harness-logo"


type Props = {
  connections: readonly HarnessConnectionStatus[]
  busy: boolean
  canConnect: boolean
  onConnect: (id: HarnessId) => void
  models: readonly CommandModel[]
  defaultModel: ProviderModelId | undefined
  platform: string
  onDisconnect: (id: HarnessId) => void
}

export function HarnessConnections({ connections, busy, canConnect, onConnect, onDisconnect, models, defaultModel, platform }: Props) {
  const trUi = useUiText()
  const [query, filter] = useState("")
  const matches = connections.filter(row => row.name.toLowerCase().includes(query.trim().toLowerCase()))
  const rank = (row: HarnessConnectionStatus) => !row.installed ? 2 : row.inspection._tag === "Connected" ? 0 : 1
  function entry(row: HarnessConnectionStatus) {
    const { id, name, installed, inspection } = row
    const active = installed && inspection._tag === "Connected"
    const repair = installed && row.managed && inspection._tag === "Disconnected"
    const unavailable = installed && inspection._tag === "Unavailable"
    return (
      <article key={id} aria-label={name} className="workspace-agent" data-linked={active}>
        <HarnessLogo id={id} name={name} />
        <div className="workspace-identity">
          <h3>{name}</h3>
          <span role="status" data-warning={repair || unavailable}>
            {!installed ? trUi("Not installed") : active ? trUi("Connected") : repair ? trUi("Connection needs repair") : unavailable ? trUi("Status unavailable") : trUi("Installed")}
          </span>
        </div>
        <div className="workspace-agent-actions">
          {!installed ? (
            <a href={harnessInstallationUrl(id)} target="_blank" rel="noreferrer">
              {trUi("Install")}{" "}<ArrowUpRightIcon size={14} />
            </a>
          ) : <>
            {!active && <button disabled={busy || !canConnect} onClick={() => onConnect(id)}>{repair ? trUi("Repair connection") : trUi("Connect")}</button>}
            {(active || (row.managed && !repair)) && <button className="workspace-connect" disabled={busy} onClick={() => onDisconnect(id)}>{trUi("Disconnect")}</button>}
          </>}
        </div>
        {unavailable && <div className="col-span-full mt-2"><ErrorNotice title={trUi("Couldn’t verify this connection")} description={trUi("The agent’s configuration could not be read or validated. Check it before reconnecting.")} /></div>}
        {active && <>
          <div className="workspace-command">
            <HarnessCommand harness={id} name={name} version={row.version} models={models} defaultModel={defaultModel} platform={platform} />
          </div>
          <details className="col-span-full mt-2 text-xs text-slate-500">
            <summary className="w-fit cursor-pointer">{trUi("Configuration files")}</summary>
            <ul className="my-2 space-y-1">{row.configurationFiles.map(file => <li key={file} className="break-all font-mono">{file}</li>)}</ul>
            {models.length > 0 && <p>{trUi("Run this in {terminal} from your project folder.", { terminal: platform === "win32" ? trUi("PowerShell") : trUi("your terminal") })}</p>}
            {id === "pi" && Option.isSome(row.plugin) && <a href="https://pi.dev/packages/@magnitudedev/pi-extension" target="_blank" rel="noreferrer">{trUi("Includes Pi extension ↗")}</a>}
            <button className="mt-2 underline" disabled={busy || !canConnect} onClick={() => onConnect(id)}>{trUi("Refresh connection")}</button>
          </details>
        </>}
      </article>
    )
  }
  return (
    <TooltipProvider><div className="workspace-connections">
      <div className="workspace-sectionhead">
        <h2>{trUi("Apps and agents")}</h2>
        <label className="workspace-search">
          <MagnifyingGlassIcon size={16} />
          <input
            placeholder={trUi("Search agents")}
            type="search"
            value={query}
            onChange={(e) => filter(e.target.value)}
          />
        </label>
      </div>
      <div className="workspace-agents">
        {matches.sort((a,b) => rank(a)-rank(b)).map(entry)}
      </div>
      {!matches.length && <p>{trUi("No matching agents")}</p>}
    </div></TooltipProvider>
  )
}

export interface CommandModel { readonly id: ProviderModelId; readonly label: string }

export function HarnessCommand({ harness, name, version, models, defaultModel, platform }: { harness: HarnessId; name: string; version: Option.Option<string>; models: readonly CommandModel[]; defaultModel: ProviderModelId | undefined; platform: string }) {
  const trUi = useUiText()
  const [selection, setSelection] = useState<string | null>(null)
  const selected = models.find(model => model.id === selection) ?? models.find(model => model.id === defaultModel) ?? models[0]
  if (!selected) return <p>{trUi("Download a compatible model to get a command for this agent.")}</p>
  const command = harnessCommand(harness, selected.id, platform, version)
  return <div className="space-y-2">
    <div className="flex min-w-0 flex-col items-stretch gap-2 md:flex-row md:items-center md:gap-3"><div className="flex min-w-0 max-w-full shrink-0 items-center gap-2 md:max-w-[35%]"><Select items={models.map(model => ({ value: model.id, label: model.label }))} value={selected.id} onValueChange={setSelection}><SelectTrigger variant="inline" aria-label={trUi("{name} model", { name })} className="min-w-0 max-w-full py-1 text-slate-800 dark:text-slate-200"><SelectValue className="min-w-0"><span className="truncate" title={selected.label}>{selected.label}</span></SelectValue></SelectTrigger><SelectContent className="w-max min-w-64 max-w-[calc(100vw-2rem)]">{models.map(model => <SelectItem key={model.id} value={model.id}>{model.label}</SelectItem>)}</SelectContent></Select></div>
    <CopyCommand key={command} command={command} label={trUi("Copy {name} command", { name })} />
    </div>
    {harness === "openclaw" && <><p className="text-xs">{trUi("With your gateway running, open the TUI, then enter this inside it to select the model for the current session:")}</p><CopyCommand key={selected.id} command={`/model magnitude/${selected.id}`} label={trUi("Copy OpenClaw model command")} /></>}
  </div>
}

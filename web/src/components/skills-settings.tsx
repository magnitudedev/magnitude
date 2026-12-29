import { useUiText, type UiMessage } from "../i18n/draft"
import { useState } from "react"
import { Result, useAtomSet, useAtomValue } from "@effect-atom/atom-react"
import { Cause, Option } from "effect"
import { useAgentClient } from "@magnitudedev/client-common"
import type { Skill, SkillFolder, SkillUse } from "@magnitudedev/sdk"
import { DotsThreeIcon, FolderIcon, FolderPlusIcon, LightningIcon, MagnifyingGlassIcon, WarningIcon } from "@phosphor-icons/react"
import { Popover } from "@base-ui/react/popover"
import { ErrorNotice } from "./error-notice"
import { FolderPicker, choosePath, useNativeOpenPath } from "./folder-picker"
import { skillFile, useOpenInPanel } from "./panel/state"
import { SettingsGroup, SettingsHeading } from "./settings-row"
import { Button } from "./ui/button"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "./ui/select"
import { Switch } from "./ui/switch"

const USE_LABELS: Readonly<Record<SkillUse, UiMessage>> = { Automatic: "Automatic", Manual: "Only when I pick it", Off: "Off" }

/** A path shown with the home folder as ~, as people write it. */
const shortPath = (path: string, home: string) => home.length > 0 && path.startsWith(home) ? `~${path.slice(home.length)}` : path

const homeOf = (folders: ReadonlyArray<SkillFolder>) => {
  const builtIn = folders.find((folder) => folder.kind === "BuiltIn")
  return builtIn ? builtIn.path.replace(/[\\/]\.agents[\\/]skills$/, "").replace(/[\\/]\.claude[\\/]skills$/, "") : ""
}

const failureMessage = (result: Result.Result<unknown, unknown>, trUi: ReturnType<typeof useUiText>) => Result.isFailure(result) && !result.waiting
  ? Option.getOrUndefined(Option.map(Cause.failureOption(result.cause), (error) => (error as { readonly message?: string }).message ?? trUi("That didn't work. Try again.")))
  : undefined

/** Settings › Skills: the folders Magnitude reads skills from, then every skill in them and how each is used. */
export function SkillsSettings({ onOpenChat }: { onOpenChat: () => void }) {
  const trUi = useUiText()
  const client = useAgentClient()
  const snapshot = useAtomValue(client.Skills.WatchSkills({})).result
  const addFolder = useAtomSet(client.Skills.AddSkillFolder)
  const added = useAtomValue(client.Skills.AddSkillFolder)
  const openInPanel = useOpenInPanel()
  const openSkill = (skill: Skill) => {
    openInPanel(skillFile(skill))
    onOpenChat()
  }
  const native = useNativeOpenPath()
  const [browsing, setBrowsing] = useState(false)
  const [query, setQuery] = useState("")
  const choose = choosePath(native, { title: trUi("Add a skill folder"), defaultPath: Option.none() }, path => addFolder({ path }), () => setBrowsing(true))
  const addError = failureMessage(added, trUi)
  if (Result.isFailure(snapshot)) return <ErrorNotice title={trUi("Couldn’t read your skills")} description={trUi("Magnitude can’t read its skill settings right now. Try again in a moment.")} />
  if (!Result.isSuccess(snapshot)) return <p className="px-1 text-sm text-slate-500">{trUi("Loading skills…")}</p>
  const { folders, skills } = snapshot.value
  const home = homeOf(folders)
  const words = query.toLowerCase().split(/\s+/).filter(Boolean)
  const shown = skills.filter((skill) => words.every((word) => `${skill.name} ${skill.description}`.toLowerCase().includes(word)))
  return <>
    <SettingsGroup label={trUi("Skill folders")} action={
      <Button size="sm" variant="outline" onClick={choose}><FolderPlusIcon />{trUi("Add folder…")}</Button>
    }>
      {folders.map((folder) => <FolderRow key={folder.id} folder={folder} home={home} />)}
    </SettingsGroup>
    {addError !== undefined && <ErrorNotice className="mt-3" title={trUi("Couldn’t add that folder")} description={addError} />}
    <section aria-label={trUi("Skills")} className="mt-7">
      <SettingsHeading label={trUi("Skills")}>
        {skills.length > 0 && (
          <label className="skills-search">
            <MagnifyingGlassIcon aria-hidden="true" />
            <input type="search" placeholder={trUi("Search skills")} aria-label={trUi("Search skills")} value={query} onChange={(event) => setQuery(event.target.value)} />
          </label>
        )}
      </SettingsHeading>
      {skills.length === 0 ? (
        <div className="rounded-lg border border-dashed border-slate-300 px-4 py-8 text-center dark:border-slate-700">
          <LightningIcon aria-hidden="true" className="mx-auto mb-2 size-6 text-slate-400" />
          <p className="text-sm font-medium">{trUi("No skills yet")}</p>
          <p className="mx-auto mt-1 max-w-sm text-xs text-slate-500">{trUi("Magnitude looks for skills in the folders above: each skill is a folder with a SKILL.md inside. Add a folder that holds yours.")}</p>
          <Button size="sm" variant="outline" className="mt-3" onClick={choose}><FolderPlusIcon />{trUi("Add folder…")}</Button>
        </div>
      ) : (
        <div className="divide-y divide-slate-200 rounded-lg border border-slate-300 bg-white dark:divide-slate-800 dark:border-slate-750 dark:bg-slate-850">
          {shown.map((skill) => <SkillRow key={skill.id} skill={skill} skills={skills} folders={folders} home={home} onOpen={openSkill} />)}
          {shown.length === 0 && <p className="px-4 py-3 text-sm text-slate-500">{trUi("No skills match.")}</p>}
        </div>
      )}
    </section>
    <FolderPicker open={browsing} onOpenChange={setBrowsing} initialPath={Option.none()} title={trUi("Add a skill folder")} description={trUi("Choose a folder of skills, or one skill's own folder (the folder holding its SKILL.md).")} confirmLabel={trUi("Add folder")} onChoose={(path) => addFolder({ path })} />
  </>
}

function FolderRow({ folder, home }: { folder: SkillFolder; home: string }) {
  const trUi = useUiText()
  const client = useAgentClient()
  const setEnabled = useAtomSet(client.Skills.SetSkillFolderEnabled)
  const remove = useAtomSet(client.Skills.RemoveSkillFolder, { mode: "promise" })
  const reveal = useAtomSet(client.Files.RevealPath)
  const [removeError, setRemoveError] = useState<string | null>(null)
  const onRemove = () => {
    setRemoveError(null)
    remove({ folder: folder.id }).catch((error: unknown) => {
      const msg = error && typeof error === "object" && "message" in error ? String(error.message) : trUi("That didn't work. Try again.")
      setRemoveError(msg)
    })
  }
  const count = folder.holds === "Skill" ? trUi("One skill") : folder.skillCount === 1 ? trUi("1 skill") : trUi("{count} skills", { count: folder.skillCount })
  const status = Option.getOrElse(folder.problem, () => count)
  return <div className="flex items-center gap-3 px-4 py-2.5">
    <FolderIcon aria-hidden="true" className="size-4 shrink-0 text-slate-500" />
    <div className="min-w-0 flex-1">
      <p className="truncate font-mono text-[12.5px]" title={folder.path}>{shortPath(folder.path, home)}</p>
      <p className={`text-xs ${Option.isSome(folder.problem) ? "text-orange-700 dark:text-orange-400" : "text-slate-500"}`}>{folder.kind === "BuiltIn" ? trUi("{status} · Built in", { status }) : status}</p>
      {removeError !== null && <p className="text-xs text-red-600">{removeError}</p>}
    </div>
    <Switch aria-label={trUi("Read skills from {path}", { path: shortPath(folder.path, home) })} checked={folder.enabled} onCheckedChange={(enabled) => setEnabled({ folder: folder.id, enabled })} />
    <RowMenu label={trUi("More for {name}", { name: shortPath(folder.path, home) })} items={[
      ...(Option.isNone(folder.problem) ? [{ label: trUi("Show in folder"), run: () => reveal({ path: folder.path }) }] : []),
      ...(folder.kind === "Added" ? [{ label: trUi("Remove"), run: onRemove }] : []),
    ]} />
  </div>
}

function SkillRow({ skill, skills, folders, home, onOpen }: { skill: Skill; skills: ReadonlyArray<Skill>; folders: ReadonlyArray<SkillFolder>; home: string; onOpen: (skill: Skill) => void }) {
  const trUi = useUiText()
  const client = useAgentClient()
  const setUse = useAtomSet(client.Skills.SetSkillUse)
  const reveal = useAtomSet(client.Files.RevealPath)
  const folder = folders.find((candidate) => candidate.id === skill.folder)
  const winner = Option.flatMap(skill.shadowedBy, (id) => Option.fromNullable(skills.find((candidate) => candidate.id === id)))
  const uses: ReadonlyArray<SkillUse> = skill.invocation === "AgentOnly" ? ["Automatic", "Off"] : ["Automatic", "Manual", "Off"]
  const usable = Option.isNone(skill.problem) && Option.isNone(skill.shadowedBy)
  return <div className={`flex items-center gap-3 px-4 py-2.5 ${usable ? "" : "opacity-60"}`}>
    {Option.isSome(skill.problem) ? <WarningIcon aria-hidden="true" className="size-4 shrink-0 text-orange-600" /> : <LightningIcon aria-hidden="true" className="size-4 shrink-0 text-slate-500" />}
    <div className="min-w-0 flex-1">
      <p className="truncate text-sm font-medium">{skill.name}</p>
      {Option.match(skill.problem, {
        onSome: (problem) => <p className="text-xs text-orange-700 dark:text-orange-400">{problem}</p>,
        onNone: () => skill.description.length > 0 && <p className="truncate text-xs text-slate-600 dark:text-slate-400" title={skill.description}>{skill.description}</p>,
      })}
      <p className="truncate text-[11px] text-slate-400" title={skill.path}>
        {Option.match(winner, {
          onSome: (used) => trUi("Not used: the skill with this name in {path} is used instead", { path: shortPath(used.path, home) }),
          onNone: () => folder ? trUi("From {path}", { path: shortPath(folder.path, home) }) : shortPath(skill.path, home),
        })}
      </p>
    </div>
    {usable && (
      <Select items={uses.map((use) => ({ value: use, label: trUi(USE_LABELS[use]) }))} value={skill.use} onValueChange={(value) => value !== null && setUse({ skill: skill.id, use: value as SkillUse })}>
        <SelectTrigger aria-label={trUi("How {name} is used", { name: skill.name })} className="min-w-44"><SelectValue /></SelectTrigger>
        <SelectContent>{uses.map((use) => <SelectItem key={use} value={use}>{trUi(USE_LABELS[use])}</SelectItem>)}</SelectContent>
      </Select>
    )}
    <RowMenu label={trUi("More for {name}", { name: skill.name })} items={[
      ...(Option.isNone(skill.problem) ? [{ label: trUi("Open in right panel"), run: () => onOpen(skill) }] : []),
      { label: trUi("Show in folder"), run: () => reveal({ path: skill.path }) },
    ]} />
  </div>
}

function RowMenu({ label, items }: { label: string; items: ReadonlyArray<{ readonly label: string; readonly run: () => void }> }) {
  const [open, setOpen] = useState(false)
  if (items.length === 0) return <span className="size-8 shrink-0" />
  return <Popover.Root open={open} onOpenChange={setOpen}>
    <Popover.Trigger aria-label={label} title={label} className="inline-flex size-8 shrink-0 items-center justify-center rounded-md text-slate-500 hover:bg-slate-100 hover:text-slate-900 dark:hover:bg-slate-800 dark:hover:text-slate-100"><DotsThreeIcon weight="bold" className="size-4" /></Popover.Trigger>
    <Popover.Portal>
      <Popover.Positioner side="bottom" align="end" sideOffset={4} className="isolate z-[60]">
        <Popover.Popup className="chat-popover w-44">
          <div className="chat-popover-list">
            {items.map((item) => <button key={item.label} type="button" onClick={() => { setOpen(false); item.run() }}><span className="chat-popover-row">{item.label}</span></button>)}
          </div>
        </Popover.Popup>
      </Popover.Positioner>
    </Popover.Portal>
  </Popover.Root>
}

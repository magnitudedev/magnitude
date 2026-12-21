import { useRef, useState } from "react"
import { Option, Schema } from "effect"
import { Atom, Result, useAtomSet, useAtomValue } from "@effect-atom/atom-react"
import { type InferenceModel, RequestedTurnSettings, type SavedModelDefaults, ServingModelId } from "@magnitudedev/sdk"
import {
  changedChatDefaults,
  chatModelDefaults,
  chatStartingSettings,
  reasoningEffortFor,
  reasoningLevels,
  type SessionRequestSettings,
  localModelResidency,
  useAgentClient,
} from "@magnitudedev/client-common"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "../ui/select"
import { permissionOptions } from "./permissions-picker"
import { SettingsGroup, SettingsRow } from "../settings-row"
import { ErrorNotice } from "../error-notice"
import { ChatSettingsFields } from "./settings"
import { sortPickerModels, type PickerModel } from "./model-picker"
import { ModelSettingsPicker } from "./model-settings-picker"
import { chatModelsPending, useChatModels } from "./served-models"
import { ChatModelSettingsSkeleton } from "./skeletons"
import { errorText } from "./shared"

const SAVE_DELAY_MS = 400

/**
 * The downloaded model (its local model id) whose chat settings Settings should open on, set by that model's
 * "Chat settings" shortcut on the Models page and spent when Settings opens.
 */
export const chatSettingsTarget = Atom.keepAlive(Atom.make<string | null>(null))

function DefaultPermissions() {
  const { Configuration } = useAgentClient()
  const current = useAtomValue(Configuration.GetDefaultChatMode({})).result
  const save = useAtomSet(Configuration.SetDefaultChatMode)
  const saving = useAtomValue(Configuration.SetDefaultChatMode)
  const error = errorText(current) ?? (!saving.waiting && errorText(saving))
  return <SettingsGroup>
    <SettingsRow label="Default permissions" hint="Applies to new chats. You can change permissions in each chat."
      alert={error && <p role="alert" className="text-xs text-red-600 dark:text-red-400">{error}</p>}
      control={Result.isSuccess(current) && (
        <Select items={permissionOptions} value={current.value} disabled={saving.waiting}
          onValueChange={mode => { if (mode && mode !== current.value) save({ mode }) }}>
          <SelectTrigger aria-label="Default permissions" className="w-44 text-[13px]"><SelectValue /></SelectTrigger>
          <SelectContent>{permissionOptions.map(({ value, label }) => <SelectItem key={value} value={value}>{label}</SelectItem>)}</SelectContent>
        </Select>
      )} />
  </SettingsGroup>
}

type ChatSettingsProps = { onOpenModels?: () => void; initialModel?: string }

export function ChatModelSettings(props: ChatSettingsProps) {
  return <>
    <DefaultPermissions />
    <PerModelSettings {...props} />
  </>
}

/**
 * Settings → Chat: each model's settings, which every chat with that model uses from its next message. A chat
 * itself chooses only its model and thinking level.
 */
function PerModelSettings({ onOpenModels, initialModel }: ChatSettingsProps) {
  const client = useAgentClient()
  const { result, local, models, localFor, nameOf, contextFor, contextLimitFor } = useChatModels()
  const savedResult = useAtomValue(client.Session.ListModelDefaults({})).result
  const [chosen, setChosen] = useState<string | undefined>(undefined)
  // The model on show, so the default stays put when another model loads or a list refresh reorders the picker.
  const shown = useRef<string | undefined>(undefined)
  if (Result.isFailure(result) || Result.isFailure(savedResult)) return <ErrorNotice title="Couldn’t read chat settings" description={errorText(Result.isFailure(result) ? result : savedResult) ?? "Try again."} />
  if (chatModelsPending({ servable: result, local, defaults: savedResult, models })) return <ChatModelSettingsSkeleton />
  if (!Result.isSuccess(result) || !Result.isSuccess(savedResult)) return null
  const saved = savedResult.value
  // The picker's rows, in its order: without a choice or a shortcut, Settings opens on the first (a loaded model).
  const pickerModels = sortPickerModels(models.map((entry): PickerModel => {
    const found = localFor(entry.id)
    return {
      model: entry,
      name: nameOf(entry),
      context: contextFor(entry),
      loaded: found !== undefined && Option.exists(localModelResidency(found), (residency) => residency._tag === "Ready"),
      note: ServingModelId.make(entry.id) in saved ? "Custom settings" : null,
    }
  }))
  const targeted = initialModel === undefined ? undefined : models.find(entry => localFor(entry.id)?.modelId === initialModel)?.id
  // A shortcut to a model chat can't use now (it stopped fitting or went away since): say so instead of opening
  // another model's settings, which could then be edited by mistake.
  if (initialModel !== undefined && targeted === undefined && chosen === undefined && pickerModels.length > 0) return <SettingsGroup>
    <SettingsRow label="Model" hint="The model you opened can't be used for chat right now, so it has no chat settings. Choose a model to set."
      control={<ModelSettingsPicker models={pickerModels} model={undefined} onModel={setChosen} />} />
  </SettingsGroup>
  const current = pickerModels.find(entry => entry.model.id === (chosen ?? targeted ?? shown.current)) ?? pickerModels[0]
  const model = current?.model
  if (!current || !model) return <p className="text-sm text-slate-500">Download a model to set its chat settings.</p>
  shown.current = model.id
  const localModel = localFor(model.id)
  const limit = contextLimitFor(model)
  const contextMode = localModel?.contextChoice._tag === "Fixed"
    ? "custom"
    : limit !== undefined
      ? "auto-limited"
      : "auto-native"
  return <>
    <SettingsGroup>
      <SettingsRow label="Model" hint="Each model keeps its own settings. Every chat with it uses them from its next message."
        control={<ModelSettingsPicker models={pickerModels} model={current} onModel={setChosen} />} />
    </SettingsGroup>
    <ModelSettings key={model.id} model={model} saved={saved} context={contextFor(model)} contextLimit={limit} contextMode={contextMode} onOpenModels={onOpenModels} />
  </>
}

/** One model's settings, saved a moment after each change; Reset returns it to its standard settings. */
function ModelSettings({ model, saved, context, contextLimit, contextMode, onOpenModels }: {
  model: InferenceModel
  saved: SavedModelDefaults
  context: number
  contextLimit: number | undefined
  contextMode: "auto-native" | "auto-limited" | "custom"
  onOpenModels?: () => void
}) {
  const client = useAgentClient()
  const save = useAtomSet(client.Session.SaveModelDefaults)
  const clear = useAtomSet(client.Session.ClearModelDefaults)
  const saving = useAtomValue(client.Session.SaveModelDefaults)
  const [edits, setEdits] = useState<Partial<SessionRequestSettings>>({})
  const pending = useRef<ReturnType<typeof setTimeout> | undefined>(undefined)
  const shown: SessionRequestSettings = { ...chatStartingSettings(model, saved), ...edits }
  const valid = (settings: SessionRequestSettings) => Schema.is(Schema.typeSchema(RequestedTurnSettings))(settings)
  const standard = changedChatDefaults(shown, model, {})
  const customized = ServingModelId.make(model.id) in saved || standard.size > 0
  const patch = (change: Partial<SessionRequestSettings>) => {
    const next = { ...edits, ...change }
    setEdits(next)
    clearTimeout(pending.current)
    const settings = { ...chatStartingSettings(model, saved), ...next }
    if (valid(settings)) pending.current = setTimeout(() => save({ model: ServingModelId.make(model.id), defaults: chatModelDefaults(settings, model) }), SAVE_DELAY_MS)
  }
  const reset = () => {
    clearTimeout(pending.current)
    setEdits({})
    clear({ model: ServingModelId.make(model.id) })
  }
  const levels = reasoningLevels(model)
  const effort = Option.getOrUndefined(reasoningEffortFor(model, shown.reasoningEffort))
  return <SettingsGroup>
    <SettingsRow label={customized ? "Customized" : "Standard settings"}
      hint={customized ? "Changed settings are marked with a dot." : "The settings this model's makers recommend."}
      alert={Result.isFailure(saving) && !saving.waiting ? <ErrorNotice title="These settings weren’t saved" description={errorText(saving) ?? "Try again."} /> : undefined}
      control={customized && <button type="button" className="text-xs font-medium text-slate-500 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-100" onClick={reset}>Reset to standard</button>} />
    {levels.length > 1 && <SettingsRow label="Thinking" hint="Where new chats start; each chat can change it beside Send."
      control={<div role="radiogroup" aria-label="Default thinking level" className="model-picker-levels">
        {levels.map(level => <button key={level.value} type="button" role="radio" aria-checked={level.value === effort} onClick={() => patch({ reasoningEffort: Option.some(level.value) })}>{level.label}</button>)}
      </div>} />}
    <div className="px-4 pb-5">
      {!valid(shown) && <p role="alert" className="mt-3 text-xs text-red-600 dark:text-red-400">Some values are out of range, so they haven't been saved.</p>}
      <ChatSettingsFields settings={shown} patch={patch} context={context || undefined} contextLimit={contextLimit}
        contextMode={contextMode} onOpenModels={onOpenModels}
        maxOutput={model.top_provider.max_completion_tokens || undefined} changed={standard} />
    </div>
  </SettingsGroup>
}

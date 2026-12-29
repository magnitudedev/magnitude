import { useUiText } from "../../i18n/draft"
import { useRef, useState, type ReactNode } from "react"
import { ArrowCounterClockwiseIcon, CheckIcon } from "@phosphor-icons/react"
import { Option } from "effect"
import { Atom, Result, useAtomSet, useAtomValue } from "@effect-atom/atom-react"
import { type InferenceModel, type SavedModelDefaults, ServingModelId } from "@magnitudedev/sdk"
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
import { ActionTooltip } from "../ui/tooltip"
import { permissionOptions } from "./permissions-picker"
import { SettingsGroup, SettingsRow } from "../settings-row"
import { ErrorNotice } from "../error-notice"
import { CustomLabel, ChatSettingsFields, invalidChatFields, ModelContext, standardNumbers } from "./settings"
import { sortPickerModels, type PickerModel } from "./model-picker"
import { ModelSettingsPicker } from "./model-settings-picker"
import { chatModelsPending, useChatModels } from "./served-models"
import { ChatModelSettingsSkeleton } from "./skeletons"
import { errorText } from "./shared"
import { CustomInstructionsRow } from "./custom-instructions"
import { ToolCallLimitRow } from "./tool-call-limit"

const SAVE_DELAY_MS = 400

/** Entering the displayed default explicitly is equivalent to leaving the setting unset. */
function customFields(settings: SessionRequestSettings, model: InferenceModel) {
  const fields = new Set(changedChatDefaults(settings, model, {}))
  const defaults = standardNumbers(model.top_provider.max_completion_tokens || undefined)
  for (const key of Object.keys(defaults) as Array<keyof typeof defaults>) {
    if (Option.getOrUndefined(settings[key]) === defaults[key]) fields.delete(key)
  }
  return fields
}

/**
 * The downloaded model (its local model id) whose chat settings Settings should open on, set by that model's
 * "Chat settings" shortcut on the Models page and spent when Settings opens.
 */
export const chatSettingsTarget = Atom.keepAlive(Atom.make<string | null>(null))

function ChatGeneralSettings() {
  const trUi = useUiText()
  const options = permissionOptions(trUi)
  const { Configuration } = useAgentClient()
  const current = useAtomValue(Configuration.GetDefaultChatMode({})).result
  const save = useAtomSet(Configuration.SetDefaultChatMode)
  const saving = useAtomValue(Configuration.SetDefaultChatMode)
  const error = errorText(current) ?? (!saving.waiting && errorText(saving))
  return <SettingsGroup>
    <SettingsRow label={trUi("Default permissions")} hint={trUi("Applies to new chats. You can change permissions in each chat.")}
      alert={error && <p role="alert" className="text-xs text-red-600 dark:text-red-400">{error}</p>}
      control={Result.isSuccess(current) && (
        <Select items={options} value={current.value} disabled={saving.waiting}
          onValueChange={mode => { if (mode && mode !== current.value) save({ mode }) }}>
          <SelectTrigger aria-label={trUi("Default permissions")} className="w-44 text-[13px]"><SelectValue /></SelectTrigger>
          <SelectContent>{options.map(({ value, label }) => <SelectItem key={value} value={value}>{label}</SelectItem>)}</SelectContent>
        </Select>
      )} />
    <ToolCallLimitRow />
    <CustomInstructionsRow />
  </SettingsGroup>
}

type ChatSettingsProps = { onOpenModels?: () => void; initialModel?: string }

export function ChatModelSettings(props: ChatSettingsProps) {
  return <>
    <ChatGeneralSettings />
    <PerModelSettings {...props} />
  </>
}

/**
 * Settings → Chat: each model's settings, which every chat with that model uses from its next message. A chat
 * itself chooses only its model and thinking level.
 */
function PerModelSettings({ onOpenModels, initialModel }: ChatSettingsProps) {
  const trUi = useUiText()
  const client = useAgentClient()
  const { result, local, models, localFor, nameOf, contextFor, contextLimitFor } = useChatModels()
  const savedResult = useAtomValue(client.Session.ListModelDefaults({})).result
  const [chosen, setChosen] = useState<string | undefined>(undefined)
  // The model on show, so the default stays put when another model loads or a list refresh reorders the picker.
  const shown = useRef<string | undefined>(undefined)
  if (Result.isFailure(result) || Result.isFailure(savedResult)) return <ErrorNotice title={trUi("Couldn’t read chat settings")} description={errorText(Result.isFailure(result) ? result : savedResult) ?? trUi("Try again.")} />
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
      note: ServingModelId.make(entry.id) in saved ? trUi("Custom settings") : null,
    }
  }))
  const targeted = initialModel === undefined ? undefined : models.find(entry => localFor(entry.id)?.modelId === initialModel)?.id
  // A shortcut to a model chat can't use now (it stopped fitting or went away since): say so instead of opening
  // another model's settings, which could then be edited by mistake.
  if (initialModel !== undefined && targeted === undefined && chosen === undefined && pickerModels.length > 0) return <SettingsGroup>
    <SettingsRow label={trUi("Model defaults")} hint={trUi("This model is unavailable in Chat. Choose another model to edit its defaults.")}
      control={<ModelSettingsPicker models={pickerModels} model={undefined} onModel={setChosen} />} />
  </SettingsGroup>
  const current = pickerModels.find(entry => entry.model.id === (chosen ?? targeted ?? shown.current)) ?? pickerModels[0]
  const model = current?.model
  if (!current || !model) return <p className="mt-4 text-sm text-slate-500">{trUi("Download a model to set its chat defaults.")}</p>
  shown.current = model.id
  const localModel = localFor(model.id)
  const limit = contextLimitFor(model)
  const contextMode = localModel?.contextChoice._tag === "Fixed"
    ? "custom"
    : limit !== undefined
      ? "auto-limited"
      : "auto-native"
  return <SettingsGroup>
    <ModelSettings key={model.id} model={model} saved={saved}
      picker={<ModelSettingsPicker models={pickerModels} model={current} onModel={setChosen} />} />
    <ModelContext context={contextFor(model) || undefined} contextLimit={limit} contextMode={contextMode} onOpenModels={onOpenModels} />
  </SettingsGroup>
}

/** One model's settings, saved a moment after each change; Reset returns it to its standard settings. */
function ModelSettings({ model, saved, picker }: { model: InferenceModel; saved: SavedModelDefaults; picker: ReactNode }) {
  const trUi = useUiText()
  const client = useAgentClient()
  const save = useAtomSet(client.Session.SaveModelDefaults)
  const clear = useAtomSet(client.Session.ClearModelDefaults)
  const saving = useAtomValue(client.Session.SaveModelDefaults)
  const clearing = useAtomValue(client.Session.ClearModelDefaults)
  const [action, setAction] = useState<"idle" | "queued" | "save" | "reset">("idle")
  const [edits, setEdits] = useState<Partial<SessionRequestSettings>>({})
  const pending = useRef<ReturnType<typeof setTimeout> | undefined>(undefined)
  const shown: SessionRequestSettings = { ...chatStartingSettings(model, saved), ...edits }
  const invalid = invalidChatFields(shown)
  const overrides = customFields(shown, model)
  const id = ServingModelId.make(model.id)
  const customized = overrides.size > 0
  const operation = action === "save" ? saving : action === "reset" ? clearing : undefined
  const error = operation && !operation.waiting ? errorText(operation) : undefined
  const pendingSave = action === "queued" || operation?.waiting ||
    (action === "save" && changedChatDefaults(shown, model, saved).size > 0) ||
    (action === "reset" && id in saved)
  const status = invalid.size > 0 || error ? "Not saved" : pendingSave ? "Saving…" :
    customized || action !== "idle" ? "Saved" : "Saves automatically"
  const patch = (change: Partial<SessionRequestSettings>) => {
    const defaults = standardNumbers(model.top_provider.max_completion_tokens || undefined)
    const normalized: Partial<SessionRequestSettings> = { ...change }
    for (const key of Object.keys(defaults) as Array<keyof typeof defaults>) {
      const candidate = normalized[key]
      if (candidate !== undefined && Option.isSome(candidate) && candidate.value === defaults[key]) {
        ;(normalized as Record<string, unknown>)[key] = Option.none()
      }
    }
    const next = { ...edits, ...normalized }
    setEdits(next)
    clearTimeout(pending.current)
    const settings = { ...chatStartingSettings(model, saved), ...next }
    if (invalidChatFields(settings).size > 0) {
      setAction("idle")
      return
    }
    setAction("queued")
    pending.current = setTimeout(() => {
      if (customFields(settings, model).size === 0) {
        reset()
      } else {
        setAction("save")
        save({ model: id, defaults: chatModelDefaults(settings, model) })
      }
    }, SAVE_DELAY_MS)
  }
  const reset = () => {
    clearTimeout(pending.current)
    setEdits({})
    setAction("reset")
    clear({ model: id })
  }
  const levels = reasoningLevels(model)
  const effort = Option.getOrUndefined(reasoningEffortFor(model, shown.reasoningEffort))
  return <>
    <SettingsRow
      label={<span className="inline-flex flex-wrap items-center gap-x-3">
        {trUi("Model defaults")}
        <span role="status" className="inline-flex items-center gap-1 text-xs font-normal text-slate-500 dark:text-slate-400">
          {status === "Saved" && <CheckIcon aria-hidden="true" className="size-3.5" />}
          {trUi(status)}
        </span>
      </span>}
      hint={trUi("Sampling defaults apply to Chat, the local API, and connected agents when a client doesn’t specify a value.")}
      control={<div className="flex min-w-0 items-center gap-2 md:max-lg:max-w-56">
        <ActionTooltip label={customized ? trUi("Reset this model to its defaults") : trUi("These settings are already at their defaults.")} trigger={
          <span className={customized ? "inline-flex shrink-0" : "inline-flex shrink-0 cursor-not-allowed"}>
            <button type="button" aria-label={trUi("Reset to standard")} onClick={reset} disabled={!customized || (action === "reset" && clearing.waiting)}
              className="inline-flex h-8 items-center gap-1.5 rounded-md px-2 text-xs font-medium text-slate-600 enabled:hover:bg-slate-100 disabled:pointer-events-none disabled:opacity-50 dark:text-slate-300 dark:enabled:hover:bg-slate-800">
              <ArrowCounterClockwiseIcon aria-hidden="true" className="size-3.5" />{trUi("Reset")}
            </button>
          </span>
        } />
        {picker}
      </div>}
    />
    {levels.length > 1 && <SettingsRow
      label={<span className="inline-flex items-center gap-1.5">{trUi("Thinking")}{overrides.has("reasoningEffort") && <CustomLabel />}</span>}
      hint={trUi("Chat only. You can override this in each chat.")}
      control={<div role="radiogroup" aria-label={trUi("Default thinking level")} className="model-picker-levels">
        {levels.map(level => <button key={level.value} type="button" role="radio" aria-checked={level.value === effort} onClick={() => patch({ reasoningEffort: Option.some(level.value) })}>{level.label}</button>)}
      </div>} />}
    {error && <ErrorNotice title={action === "reset" ? trUi("Couldn’t reset this model") : trUi("These settings weren’t saved")} description={error} />}
    <ChatSettingsFields settings={shown} patch={patch}
      maxOutput={model.top_provider.max_completion_tokens || undefined} changed={overrides} invalid={invalid} />
  </>
}

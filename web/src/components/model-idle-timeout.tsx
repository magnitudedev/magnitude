import { useUiText } from "../i18n/draft"
import { Cause, Option } from "effect"
import { Result, useAtomSet, useAtomValue } from "@effect-atom/atom-react"
import { useAgentClient } from "@magnitudedev/client-common"
import { ServerSettingsFailed, type ModelIdleTimeoutMinutes, type ModelIdleTimeoutSettings } from "@magnitudedev/sdk"
import { ErrorNotice } from "./error-notice"
import { SettingsRow } from "./settings-row"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "./ui/select"
import { Skeleton } from "./ui/skeleton"

export const NEVER_VALUE = "never"

export interface IdleTimeoutOption {
  readonly value: string
  readonly label: string
}

const MINUTE_PRESETS: ReadonlyArray<{ readonly minutes: number; readonly label: string }> = [
  { minutes: 15, label: "15 minutes" },
  { minutes: 30, label: "30 minutes" },
  { minutes: 60, label: "1 hour" },
  { minutes: 120, label: "2 hours" },
  { minutes: 240, label: "4 hours" },
]

export const formatCustomMinutesLabel = (minutes: number): string =>
  minutes === 1 ? "1 minute" : `${minutes} minutes`

export const idleTimeoutValue = (minutes: ModelIdleTimeoutMinutes): string =>
  minutes === null ? NEVER_VALUE : String(minutes)

export const parseIdleTimeoutValue = (value: string): ModelIdleTimeoutMinutes | undefined => {
  if (value === NEVER_VALUE) return null
  if (!/^\d+$/.test(value)) return undefined
  const parsed = Number(value)
  return Number.isSafeInteger(parsed) && parsed >= 1 && parsed <= 65_535 ? parsed : undefined
}

/**
 * Builds the dropdown choices for `Unload idle models`. Any custom minute value hand-edited in
 * `config.json` is inserted in numeric order so it is shown and preserved rather than clobbered.
 */
export const buildIdleTimeoutOptions = (
  current: ModelIdleTimeoutMinutes,
): ReadonlyArray<IdleTimeoutOption> => {
  const minuteEntries = MINUTE_PRESETS.some(preset => preset.minutes === current) || current === null
    ? MINUTE_PRESETS
    : [...MINUTE_PRESETS, { minutes: current, label: formatCustomMinutesLabel(current) }].sort(
      (left, right) => left.minutes - right.minutes,
    )
  return [
    ...minuteEntries.map(({ minutes, label }) => ({ value: String(minutes), label })),
    { value: NEVER_VALUE, label: "Never" },
  ]
}

export function ModelIdleTimeoutRowView({
  settings,
  saving,
  errorMessage,
  onChange,
}: {
  readonly settings: Result.Result<ModelIdleTimeoutSettings, unknown>
  readonly saving: boolean
  readonly errorMessage: string | undefined
  readonly onChange: (minutes: ModelIdleTimeoutMinutes) => void
}) {
  const trUi = useUiText()
  const current = Result.isSuccess(settings) ? settings.value : null
  const options = current ? buildIdleTimeoutOptions(current.minutes) : []
  const selectedValue = current ? idleTimeoutValue(current.minutes) : undefined
  const alert = !saving && errorMessage !== undefined
    ? <ErrorNotice title={trUi("The idle unload setting wasn’t saved")} description={errorMessage} />
    : Result.isFailure(settings)
    ? <ErrorNotice title={trUi("Couldn’t read the idle unload setting")} description={trUi("The running service’s idle timeout has not been changed.")} />
    : undefined
  const control = current
    ? <Select
        items={options}
        value={selectedValue}
        disabled={saving}
        onValueChange={next => {
          if (next === null) return
          const parsed = parseIdleTimeoutValue(String(next))
          if (parsed === undefined || parsed === current.minutes) return
          onChange(parsed)
        }}
      >
        <SelectTrigger aria-label={trUi("Unload idle models")} className="w-44 text-[13px]"><SelectValue /></SelectTrigger>
        <SelectContent>
          {options.map(option => <SelectItem key={option.value} value={option.value}>{option.label}</SelectItem>)}
        </SelectContent>
      </Select>
    : Result.isInitial(settings)
    ? <Skeleton aria-hidden="true" className="h-8 w-44" />
    : undefined
  return <SettingsRow
    label={trUi("Unload idle models")}
    hint={trUi("Frees memory after a model sits unused.")}
    alert={alert}
    control={control}
  />
}

export function ModelIdleTimeoutRow() {
  const trUi = useUiText()
  const client = useAgentClient()
  const settings = useAtomValue(client.Configuration.GetModelIdleTimeout({})).result
  const save = useAtomSet(client.Configuration.SetModelIdleTimeout)
  const saving = useAtomValue(client.Configuration.SetModelIdleTimeout)
  const failed = !saving.waiting && Result.isFailure(saving)
  const errorMessage = failed
    ? Option.match(Cause.failureOption(saving.cause), {
      onSome: error => error instanceof ServerSettingsFailed ? error.message : trUi("Your previous idle unload setting is still in use."),
      onNone: () => trUi("Your previous idle unload setting is still in use."),
    })
    : undefined
  return <ModelIdleTimeoutRowView
    settings={settings}
    saving={saving.waiting}
    errorMessage={errorMessage}
    onChange={minutes => save({ minutes })}
  />
}

import { useUiText, translateUi, type UiTranslator } from "../../i18n/draft"
import { Cause, Option } from "effect"
import { Result, useAtomSet, useAtomValue } from "@effect-atom/atom-react"
import { useAgentClient } from "@magnitudedev/client-common"
import {
  DEFAULT_MAX_TOOL_CALLS_PER_TURN,
  ServerSettingsFailed,
  type MaxToolCallsPerTurn,
  type MaxToolCallsPerTurnSettings,
} from "@magnitudedev/sdk"
import { ErrorNotice } from "../error-notice"
import { SettingsRow } from "../settings-row"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "../ui/select"
import { Skeleton } from "../ui/skeleton"
import { number } from "./shared"

export const UNLIMITED_TOOL_CALLS_VALUE = "unlimited"

export interface ToolCallLimitOption {
  readonly value: string
  readonly label: string
}

const TOOL_CALL_PRESETS: ReadonlyArray<number> = [25, 50, 100, 250, 500, 1000]

export const formatToolCallLimitLabel = (limit: number, trUi: UiTranslator = (source, params) => translateUi("en", source, params)): string =>
  limit === DEFAULT_MAX_TOOL_CALLS_PER_TURN
    ? trUi("{count} (default)", { count: number(limit) })
    : trUi(limit === 1 ? "{count} call" : "{count} calls", { count: number(limit) })

export const toolCallLimitValue = (limit: MaxToolCallsPerTurn): string =>
  limit === null ? UNLIMITED_TOOL_CALLS_VALUE : String(limit)

export const parseToolCallLimitValue = (value: string): MaxToolCallsPerTurn | undefined => {
  if (value === UNLIMITED_TOOL_CALLS_VALUE) return null
  if (!/^\d+$/.test(value)) return undefined
  const parsed = Number(value)
  return Number.isSafeInteger(parsed) && parsed >= 1 && parsed <= 100_000 ? parsed : undefined
}

/**
 * Builds dropdown choices for `Tool calls per turn`. Any custom integer hand-edited in `config.json`
 * is inserted in numeric order so it is shown and preserved rather than clobbered.
 */
export const buildToolCallLimitOptions = (
  current: MaxToolCallsPerTurn,
  trUi: UiTranslator = (source, params) => translateUi("en", source, params),
): ReadonlyArray<ToolCallLimitOption> => {
  const numericEntries = TOOL_CALL_PRESETS.includes(current ?? -1) || current === null
    ? TOOL_CALL_PRESETS
    : [...TOOL_CALL_PRESETS, current].sort((left, right) => left - right)
  return [
    ...numericEntries.map((limit) => ({ value: String(limit), label: formatToolCallLimitLabel(limit, trUi) })),
    { value: UNLIMITED_TOOL_CALLS_VALUE, label: trUi("Unlimited") },
  ]
}

export function ToolCallLimitRowView({
  settings,
  saving,
  errorMessage,
  onChange,
}: {
  readonly settings: Result.Result<MaxToolCallsPerTurnSettings, unknown>
  readonly saving: boolean
  readonly errorMessage: string | undefined
  readonly onChange: (maxToolCallsPerTurn: MaxToolCallsPerTurn) => void
}) {
  const trUi = useUiText()
  const current = Result.isSuccess(settings) ? settings.value : null
  const options = current ? buildToolCallLimitOptions(current.maxToolCallsPerTurn, trUi) : []
  const selectedValue = current ? toolCallLimitValue(current.maxToolCallsPerTurn) : undefined
  const alert = !saving && errorMessage !== undefined
    ? <ErrorNotice title={trUi("The tool-call limit wasn’t saved")} description={errorMessage} />
    : Result.isFailure(settings)
    ? <ErrorNotice title={trUi("Couldn’t read the tool-call limit")} description={trUi("Turns will continue using the default of 100 tool calls.")} />
    : undefined
  const control = current
    ? <Select
        items={options}
        value={selectedValue}
        disabled={saving}
        onValueChange={next => {
          if (next === null) return
          const parsed = parseToolCallLimitValue(String(next))
          if (parsed === undefined || parsed === current.maxToolCallsPerTurn) return
          onChange(parsed)
        }}
      >
        <SelectTrigger aria-label={trUi("Tool calls per turn")} className="w-44 text-[13px]"><SelectValue /></SelectTrigger>
        <SelectContent>
          {options.map(option => <SelectItem key={option.value} value={option.value}>{option.label}</SelectItem>)}
        </SelectContent>
      </Select>
    : Result.isInitial(settings)
    ? <Skeleton aria-hidden="true" className="h-8 w-44" />
    : undefined
  return <SettingsRow
    label={trUi("Tool calls per turn")}
    hint={trUi("Pauses a turn after this many tool calls so you can review or continue.")}
    alert={alert}
    control={control}
  />
}

export function ToolCallLimitRow() {
  const trUi = useUiText()
  const client = useAgentClient()
  const settings = useAtomValue(client.Configuration.GetMaxToolCallsPerTurn({})).result
  const save = useAtomSet(client.Configuration.SetMaxToolCallsPerTurn)
  const saving = useAtomValue(client.Configuration.SetMaxToolCallsPerTurn)
  const failed = !saving.waiting && Result.isFailure(saving)
  const errorMessage = failed
    ? Option.match(Cause.failureOption(saving.cause), {
      onSome: error => error instanceof ServerSettingsFailed ? error.message : trUi("Your previous tool-call limit is still in use."),
      onNone: () => trUi("Your previous tool-call limit is still in use."),
    })
    : undefined
  return <ToolCallLimitRowView
    settings={settings}
    saving={saving.waiting}
    errorMessage={errorMessage}
    onChange={maxToolCallsPerTurn => save({ maxToolCallsPerTurn })}
  />
}

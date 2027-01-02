import { useUiText } from "../../i18n/draft"
import { formatStopSequences, parseStopSequences } from "./stop-sequences"
import { useId, useState, type ReactNode } from "react"
import { Option, ParseResult, Schema } from "effect"
import { ENGINE_SAMPLING_DEFAULTS, RequestedTurnSettings } from "@magnitudedev/sdk"
import type { ChatDefaultsKey, SessionRequestSettings } from "@magnitudedev/client-common"
import { CaretDownIcon, CaretRightIcon, WarningCircleIcon } from "@phosphor-icons/react"
import { ActionTooltip } from "../ui/tooltip"
import { Input } from "../ui/input"
import { none, number, value } from "./shared"

const validateSettings = Schema.validateEither(RequestedTurnSettings, { errors: "all" })

/** The same schema that gates autosave identifies each control that needs attention. */
export function invalidChatFields(settings: SessionRequestSettings): ReadonlySet<PropertyKey> {
  const result = validateSettings(settings)
  return new Set(result._tag === "Left"
    ? ParseResult.ArrayFormatter.formatErrorSync(result.left).map(issue => issue.path[0])
    : [])
}

export const standardNumbers = (maxOutput?: number) => ({
  maxOutputTokens: maxOutput,
  ...ENGINE_SAMPLING_DEFAULTS,
  seed: undefined,
})

export function CustomLabel() {
  const trUi = useUiText()
  return <span className="text-xs font-normal text-slate-500 dark:text-slate-400">{trUi("Custom")}</span>
}

function ScopeNote({ text }: { text: string }) {
  return <span className="text-[11px] font-normal text-slate-400 dark:text-slate-500">{text}</span>
}

function Setting({
  title,
  children,
  value: numberValue,
  error,
  changed,
  chatOnly,
}: {
  title: string
  children: ReactNode
  value?: ReactNode
  error?: { id: string; message: string }
  changed?: boolean
  chatOnly?: boolean
}) {
  const trUi = useUiText()
  return (
    <div className="mt-5 first:mt-0">
      <div className="mb-3 flex items-center justify-between gap-3">
        <span className="inline-flex items-center gap-1.5 text-[13px] font-medium">
          {title}
          {chatOnly && <ScopeNote text={trUi("Chat only")} />}
          {error ? (
            <>
              <ActionTooltip defaultOpen label={error.message} trigger={
                <span role="img" tabIndex={0} aria-label={trUi("Invalid {title}", { title })} aria-describedby={error.id}
                  className="inline-flex size-5 cursor-help items-center justify-center rounded text-red-600 dark:text-red-400">
                  <WarningCircleIcon aria-hidden="true" className="size-4" />
                </span>
              } />
              <span id={error.id} role="alert" className="sr-only">{error.message}</span>
            </>
          ) : changed && <CustomLabel />}
        </span>
        {numberValue !== undefined && (
          <span className="text-xs tabular-nums text-slate-500 dark:text-slate-400">
            {numberValue}
          </span>
        )}
      </div>
      {children}
    </div>
  )
}

const advancedKeys: ReadonlyArray<ChatDefaultsKey> = [
  "topP",
  "topK",
  "minP",
  "repetitionPenalty",
  "presencePenalty",
  "frequencyPenalty",
  "seed",
  "stop",
]

/** A model's chat settings, each marked when it differs from the model's standard settings. */
export function ChatSettingsFields({
  settings: s,
  patch,
  maxOutput,
  changed: differs,
  invalid = invalidChatFields(s),
}: {
  settings: SessionRequestSettings
  patch: (change: Partial<SessionRequestSettings>) => void
  maxOutput?: number
  changed: ReadonlySet<ChatDefaultsKey>
  invalid?: ReadonlySet<PropertyKey>
}) {
  const trUi = useUiText()
  const [advanced, setAdvanced] = useState(false)
  const [stopText, setStopText] = useState(() => formatStopSequences(s.stop))
  // Typed text stays as typed while it means these stops; a reset replaces it.
  const shownStopText =
    JSON.stringify(parseStopSequences(stopText)) === JSON.stringify(s.stop)
      ? stopText
      : formatStopSequences(s.stop)
  const changed = (key: ChatDefaultsKey) => differs.has(key)
  const prefix = useId()
  const defaults = standardNumbers(maxOutput)
  const temperature = value(s.temperature) ?? defaults.temperature
  const stopError = invalid.has("stop") ? {
    id: prefix + "-stop",
    message: s.stop.length > 16 ? trUi("Use at most 16 sequences.") : trUi("Limit each sequence to 1,024 characters."),
  } : undefined
  const numeric = (
    label: string,
    key:
      | "maxOutputTokens"
      | "topK"
      | "minP"
      | "repetitionPenalty"
      | "presencePenalty"
      | "frequencyPenalty"
      | "seed",
    min: number,
    max: number,
    step = 1,
    chatOnly = false
  ) => {
    const error = invalid.has(key) ? {
      id: prefix + "-" + key,
      message: key === "repetitionPenalty"
        ? trUi("Enter a value greater than 0 and at most 100.")
        : `Enter ${step === 1 ? "a whole number" : "a value"} from ${number(min)} to ${number(max)}.`,
    } : undefined
    return (
      <Setting title={label} changed={changed(key)} error={error} chatOnly={chatOnly}>
        <Input
          aria-label={label}
          aria-invalid={error ? true : undefined}
          className="aria-invalid:focus-visible:outline-none! aria-invalid:focus-visible:ring-0!"
          aria-describedby={error?.id}
          type="number"
          min={min}
          max={max}
          step={step}
          placeholder={key === "seed" ? trUi("Random") : "—"}
          disabled={key === "maxOutputTokens" && maxOutput === undefined && Option.isNone(s.maxOutputTokens)}
          value={value(s[key]) ?? defaults[key] ?? ""}
          onChange={(e) => patch({ [key]: e.target.value === "" ? none() : Option.some(e.target.valueAsNumber) })}
        />
      </Setting>
    )
  }
  return (
    <>
      <div className="px-4 py-5">
        <Setting
          title={trUi("Temperature")}
          value={temperature}
          changed={changed("temperature")}
        >
          <input
            aria-label={trUi("Temperature")}
            type="range"
            min="0"
            max="2"
            step=".1"
            value={temperature}
            onChange={(e) =>
              patch({ temperature: Option.some(Number(e.target.value)) })
            }
            className="w-full accent-blue-700"
          />
          <div className="mt-2 flex justify-between text-[11px] text-slate-500">
            <span>{trUi("Precise")}</span>
            <span>{trUi("Creative")}</span>
          </div>
        </Setting>
        {numeric("Max output tokens", "maxOutputTokens", 1, 2_000_000, 1, true)}
      </div>
      <button
        type="button"
        onClick={() => setAdvanced(!advanced)}
        aria-expanded={advanced}
        className="flex w-full cursor-pointer items-center justify-between px-4 py-3.5 text-left text-[13px] font-medium transition-colors hover:bg-slate-50/80 focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-blue-500 dark:hover:bg-slate-800/40"
      >
        <span className="inline-flex items-center gap-1.5">
          {trUi("Advanced")}
          {!advanced && (advancedKeys.some(key => invalid.has(key))
            ? <ActionTooltip label={trUi("Expand Advanced to review invalid settings.")} trigger={
                <span role="img" aria-label={trUi("Invalid advanced settings")} className="inline-flex text-red-600 dark:text-red-400">
                  <WarningCircleIcon aria-hidden="true" className="size-4" />
                </span>
              } />
            : advancedKeys.some(changed) && <CustomLabel />)}
        </span>
        {advanced ? <CaretDownIcon /> : <CaretRightIcon />}
      </button>
      {advanced && (
        <div className="px-4 py-5">
          <Setting title={trUi("Top P")} value={value(s.topP) ?? defaults.topP} changed={changed("topP")}>
            <input
              aria-label={trUi("Top P")}
              type="range"
              min=".01"
              max="1"
              step=".01"
              value={value(s.topP) ?? defaults.topP}
              onChange={(e) =>
                patch({ topP: Option.some(Number(e.target.value)) })
              }
              className="w-full accent-blue-700"
            />
          </Setting>
          {numeric("Top K", "topK", 0, 1 << 24)}
          {numeric("Min P", "minP", 0, 1, 0.01)}
          {numeric(
            "Repetition penalty",
            "repetitionPenalty",
            0.01,
            100,
            0.01
          )}
          {numeric("Presence penalty", "presencePenalty", -2, 2, 0.1)}
          {numeric("Frequency penalty", "frequencyPenalty", -2, 2, 0.1)}
          {numeric("Seed", "seed", 0, 0xffffffff, 1, true)}
          <Setting title={trUi("Stop sequences")} changed={changed("stop")} error={stopError} chatOnly>
            <textarea
              aria-label={trUi("Stop sequences")}
              aria-invalid={stopError ? true : undefined}
              aria-describedby={stopError?.id}
              placeholder={trUi("One sequence per line")}
              rows={3}
              value={shownStopText}
              onChange={(e) => {
                setStopText(e.target.value)
                patch({ stop: parseStopSequences(e.target.value) })
              }}
              className="w-full rounded-md border border-slate-300 bg-white p-2 text-[13px] aria-invalid:border-red-600 aria-invalid:focus-visible:outline-none! dark:border-slate-700 dark:bg-slate-900 dark:aria-invalid:border-red-400"
            />
            <p className="mt-2 text-xs leading-5 text-slate-500">
              {trUi("One per line. Use {escape} for a newline.", { escape: "\\n" })}
            </p>
          </Setting>
        </div>
      )}
    </>
  )
}

export function ModelContext({
  context,
  contextLimit,
  contextMode,
  onOpenModels,
}: {
  context?: number
  contextLimit?: number
  contextMode: "auto-native" | "auto-limited" | "custom"
  onOpenModels?: () => void
}) {
  const trUi = useUiText()
  return (
    <div className="px-4 py-3">
      <div className="flex items-center justify-between text-[13px]">
        <span className="inline-flex items-center gap-2 font-medium">
          {trUi("Context window")}
          {contextMode === "custom" && (
            <span className="rounded border border-slate-300 px-1.5 text-[11px] font-medium text-slate-600 dark:border-slate-600 dark:text-slate-300">
              {trUi("Custom")}
            </span>
          )}
        </span>
        <span className="tabular-nums text-slate-600 dark:text-slate-300">
          {context === undefined
            ? "—"
            : contextLimit === undefined
              ? number(context)
              : trUi("{context} of {limit}", { context: number(context), limit: number(contextLimit) })}
        </span>
      </div>
      <p className="mt-1 text-xs leading-5 text-slate-500 dark:text-slate-400">
        {contextMode === "auto-limited" && trUi("Largest context that fits on this computer. ")}
        {trUi("Shared by Chat, the local API, and connected agents.")}{" "}
        {onOpenModels && (
          <button
            type="button"
            onClick={onOpenModels}
            className="font-medium text-blue-700 hover:underline dark:text-blue-400"
          >
            {trUi("Change in Models")}
          </button>
        )}
      </p>
    </div>
  )
}

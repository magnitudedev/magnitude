import { useUiText } from "../../i18n/draft"
import { useEffect, useRef, useState } from "react"
import { CheckIcon } from "@phosphor-icons/react"
import { Cause, Option } from "effect"
import { Result, useAtomSet, useAtomValue } from "@effect-atom/atom-react"
import { useAgentClient } from "@magnitudedev/client-common"
import {
  MAX_CHAT_PROMPT_LENGTH,
  ServerSettingsFailed,
  type ChatInstructionsSettings,
} from "@magnitudedev/sdk"
import { ErrorNotice } from "../error-notice"
import { SettingsRow } from "../settings-row"
import { Button } from "../ui/button"
import { Skeleton } from "../ui/skeleton"

const SAVE_DELAY_MS = 400

export function CustomInstructionsRowView({
  settings,
  saving,
  errorMessage,
  onSave,
}: {
  readonly settings: Result.Result<ChatInstructionsSettings, unknown>
  readonly saving: boolean
  readonly errorMessage: string | undefined
  readonly onSave: (instructions: Option.Option<string>) => void
}) {
  const trUi = useUiText()
  const current = Result.isSuccess(settings) ? settings.value : null
  const savedText = current ? Option.getOrElse(current.instructions, () => "") : ""

  const [draft, setDraft] = useState<string | null>(null)
  const [action, setAction] = useState<"idle" | "queued" | "save" | "clear">("idle")
  const pending = useRef<ReturnType<typeof setTimeout> | undefined>(undefined)
  const queuedValue = useRef<string | null>(null)
  const prevSaved = useRef(savedText)
  const latestSave = useRef(onSave)
  const latestSavedText = useRef(savedText)
  latestSave.current = onSave
  latestSavedText.current = savedText

  useEffect(() => {
    if (savedText !== prevSaved.current) {
      prevSaved.current = savedText
      if (action !== "queued" && !saving) {
        setDraft(null)
      }
    }
  }, [savedText, action, saving])

  const flushPending = () => {
    if (pending.current !== undefined) {
      clearTimeout(pending.current)
      pending.current = undefined
    }
    const next = queuedValue.current
    queuedValue.current = null
    if (next === null) return
    const trimmed = next.trim()
    if (trimmed === latestSavedText.current) {
      setAction("idle")
      return
    }
    setAction(trimmed.length === 0 ? "clear" : "save")
    latestSave.current(trimmed.length === 0 ? Option.none() : Option.some(trimmed))
  }

  useEffect(() => () => {
    if (pending.current !== undefined) {
      clearTimeout(pending.current)
      pending.current = undefined
    }
    const next = queuedValue.current
    queuedValue.current = null
    if (next === null) return
    const trimmed = next.trim()
    if (trimmed !== latestSavedText.current) {
      latestSave.current(trimmed.length === 0 ? Option.none() : Option.some(trimmed))
    }
  }, [])

  const shownText = draft ?? savedText
  const hasText = shownText.length > 0
  const hasSaved = savedText.length > 0
  const hasError = !saving && errorMessage !== undefined
  const pendingSave =
    action === "queued" ||
    saving ||
    (!hasError && action === "save" && draft !== null && draft.trim() !== savedText) ||
    (!hasError && action === "clear" && savedText.length > 0)
  const status = hasError
    ? "Not saved"
    : pendingSave
    ? "Saving…"
    : hasSaved || action !== "idle"
    ? "Saved"
    : "Saves automatically"

  const handleChange = (value: string) => {
    setDraft(value)
    queuedValue.current = value
    setAction("queued")
    if (pending.current !== undefined) clearTimeout(pending.current)
    pending.current = setTimeout(flushPending, SAVE_DELAY_MS)
  }

  const handleClear = () => {
    if (pending.current !== undefined) {
      clearTimeout(pending.current)
      pending.current = undefined
    }
    queuedValue.current = null
    setDraft("")
    if (savedText.length > 0) {
      setAction("clear")
      onSave(Option.none())
    } else {
      setAction("idle")
      setDraft(null)
    }
  }

  const alert = hasError
    ? <ErrorNotice title={trUi("Custom instructions weren’t saved")} description={errorMessage} />
    : Result.isFailure(settings)
    ? <ErrorNotice title={trUi("Couldn’t read custom instructions")} description={trUi("Chats will continue without custom instructions.")} />
    : undefined

  return (
    <SettingsRow
      label={
        <span className="inline-flex flex-wrap items-center gap-x-3">
          {trUi("Custom instructions")}
          {current && (
            <span
              role="status"
              className="inline-flex items-center gap-1 text-xs font-normal text-slate-500 dark:text-slate-400"
            >
              {status === "Saved" && <CheckIcon aria-hidden="true" className="size-3.5" />}
              {trUi(status)}
            </span>
          )}
        </span>
      }
      hint={trUi("Added to Magnitude's instructions in every chat. Applies on your next message.")}
      alert={alert}
      control={
        current && hasText ? (
          <Button
            type="button"
            size="sm"
            variant="ghost"
            disabled={saving}
            onClick={handleClear}
          >
            {trUi("Clear")}
          </Button>
        ) : undefined
      }
    >
      {current ? (
        <div className="mt-3">
          <textarea
            aria-label={trUi("Custom instructions")}
            placeholder={trUi("For example: Always reply concisely, prefer TypeScript, or explain tradeoffs before editing.")}
            rows={4}
            maxLength={MAX_CHAT_PROMPT_LENGTH}
            value={shownText}
            onChange={(event) => handleChange(event.target.value)}
            onBlur={flushPending}
            className="w-full resize-y rounded-md border border-slate-300 bg-white px-3 py-2 text-[13px] leading-5 text-slate-900 placeholder:text-slate-400 focus-visible:outline-2 focus-visible:outline-blue-500 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100 dark:placeholder:text-slate-500"
          />
          {current.hasSystemPromptOverride && (
            <p className="mt-2 text-xs leading-5 text-slate-500 dark:text-slate-400">
              {trUi("A custom base system prompt is active via")}{" "}
              <code className="rounded bg-slate-100 px-1 py-0.5 font-mono text-[11px] text-slate-700 dark:bg-slate-800 dark:text-slate-300">
                chatSystemPrompt
              </code>{" "}
              in{" "}
              <code className="rounded bg-slate-100 px-1 py-0.5 font-mono text-[11px] text-slate-700 dark:bg-slate-800 dark:text-slate-300">
                config.json
              </code>
              {trUi(". These instructions are appended to it.")}
            </p>
          )}
        </div>
      ) : Result.isInitial(settings) ? (
        <Skeleton aria-hidden="true" className="mt-3 h-24 w-full" />
      ) : null}
    </SettingsRow>
  )
}

export function CustomInstructionsRow() {
  const trUi = useUiText()
  const client = useAgentClient()
  const settings = useAtomValue(client.Configuration.GetChatInstructions({})).result
  const save = useAtomSet(client.Configuration.SetChatInstructions)
  const saving = useAtomValue(client.Configuration.SetChatInstructions)
  const failed = !saving.waiting && Result.isFailure(saving)
  const errorMessage = failed
    ? Option.match(Cause.failureOption(saving.cause), {
      onSome: (error) =>
        error instanceof ServerSettingsFailed
          ? error.message
          : trUi("Your previous custom instructions are still in use."),
      onNone: () => trUi("Your previous custom instructions are still in use."),
    })
    : undefined

  return (
    <CustomInstructionsRowView
      settings={settings}
      saving={saving.waiting}
      errorMessage={errorMessage}
      onSave={(instructions) => save({ instructions })}
    />
  )
}

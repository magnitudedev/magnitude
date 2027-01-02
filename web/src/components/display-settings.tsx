import { useUiText, type UiMessage } from "../i18n/draft"
import { useMemo } from "react"
import { Cause, Effect, Option } from "effect"
import { Atom, Result, useAtomSet, useAtomValue } from "@effect-atom/atom-react"
import { MinusIcon, PlusIcon } from "@phosphor-icons/react"
import { useAgentClient } from "@magnitudedev/client-common"
import {
  DEFAULT_CHAT_FONT_SIZE,
  ServerSettingsFailed,
  type ChatFontSize,
  type ChatFontSizeSettings,
} from "@magnitudedev/sdk"
import {
  DEFAULT_UI_ZOOM,
  MAX_UI_ZOOM,
  MIN_UI_ZOOM,
  formatUiZoomPercent,
  stepUiZoom,
  type UiZoom,
} from "@magnitudedev/sdk/desktop-host"
import { uiZoomReadError } from "../appearance"
import { useSession } from "../session"
import { setUiZoom, useUiZoom } from "../stores/ui-zoom-store"
import { ErrorNotice } from "./error-notice"
import { SettingsRow } from "./settings-row"
import { Button } from "./ui/button"

export const CHAT_FONT_SIZE_OPTIONS: ReadonlyArray<{ readonly value: ChatFontSize; readonly label: UiMessage }> = [
  { value: "small", label: "Small" },
  { value: "default", label: "Default" },
  { value: "large", label: "Large" },
  { value: "xlarge", label: "Extra Large" },
]

export function UiZoomRowView({
  zoom,
  platform,
  saving,
  saveError,
  readError,
  onSave,
}: {
  readonly zoom: UiZoom
  readonly platform?: string
  readonly saving: boolean
  readonly saveError: string | undefined
  readonly readError: string | null
  readonly onSave: (next: UiZoom) => void
}) {
  const trUi = useUiText()
  const hint = platform === "darwin"
    ? trUi("Scales the entire app window (⌘+, ⌘-, ⌘0).")
    : trUi("Scales the entire app window (Ctrl++, Ctrl+-, Ctrl+0).")
  const alert = !saving
    ? saveError !== undefined
      ? <ErrorNotice title={trUi("Your interface zoom wasn’t saved")} description={saveError} />
      : readError
      ? <ErrorNotice title={trUi("Couldn’t read your saved interface zoom")} description={trUi("100% zoom is being used for this window.")} />
      : undefined
    : undefined
  return <SettingsRow
    label={trUi("Interface zoom")}
    hint={hint}
    alert={alert}
    control={<>
      {zoom !== DEFAULT_UI_ZOOM && (
        <Button size="sm" variant="ghost" disabled={saving} onClick={() => onSave(DEFAULT_UI_ZOOM)}>{trUi("Reset")}</Button>
      )}
      <div className="inline-flex items-center rounded-md border border-slate-300 p-0.5 dark:border-slate-700" role="group" aria-label={trUi("Interface zoom")}>
        <Button
          size="sm"
          variant="ghost"
          aria-label={trUi("Zoom out")}
          disabled={saving || zoom <= MIN_UI_ZOOM}
          onClick={() => onSave(stepUiZoom(zoom, "out"))}
        >
          <MinusIcon />
        </Button>
        <span
          className="min-w-[3.25rem] select-none px-1.5 text-center text-[13px] font-medium tabular-nums text-slate-900 dark:text-slate-100"
          data-testid="ui-zoom-value"
        >
          {formatUiZoomPercent(zoom)}
        </span>
        <Button
          size="sm"
          variant="ghost"
          aria-label={trUi("Zoom in")}
          disabled={saving || zoom >= MAX_UI_ZOOM}
          onClick={() => onSave(stepUiZoom(zoom, "in"))}
        >
          <PlusIcon />
        </Button>
      </div>
    </>}
  />
}

export function UiZoomRow() {
  const trUi = useUiText()
  const session = useSession()
  const zoom = useUiZoom()
  const readError = useAtomValue(uiZoomReadError)
  const hostZoom = Option.getOrUndefined(session.zoom)
  const saveAction = useMemo(
    () => Atom.fn((next: UiZoom) =>
      hostZoom
        ? hostZoom.save(next).pipe(Effect.tap(saved => Effect.sync(() => setUiZoom(saved))))
        : Effect.void,
    ),
    [hostZoom],
  )
  const save = useAtomSet(saveAction)
  const saving = useAtomValue(saveAction)
  if (Option.isNone(session.zoom)) return null
  const platform = Option.getOrUndefined(Option.map(session.clientWindow, window => window.platform))
  const saveError = !saving.waiting && Result.isFailure(saving)
    ? Option.match(Cause.failureOption(saving.cause), {
      onSome: error => typeof error === "object" && error !== null && "message" in error && typeof error.message === "string"
        ? error.message
        : trUi("Your previous interface zoom is still in use."),
      onNone: () => trUi("Your previous interface zoom is still in use."),
    })
    : undefined
  return <UiZoomRowView
    zoom={zoom}
    platform={platform}
    saving={saving.waiting}
    saveError={saveError}
    readError={readError}
    onSave={save}
  />
}

export function ChatFontSizeRowView({
  settings,
  saving,
  errorMessage,
  onChange,
}: {
  readonly settings: Result.Result<ChatFontSizeSettings, unknown>
  readonly saving: boolean
  readonly errorMessage: string | undefined
  readonly onChange: (chatFontSize: ChatFontSize) => void
}) {
  const trUi = useUiText()
  const active: ChatFontSize = Result.isSuccess(settings) ? settings.value.chatFontSize : DEFAULT_CHAT_FONT_SIZE
  const alert = !saving && errorMessage !== undefined
    ? <ErrorNotice title={trUi("Your text size wasn’t saved")} description={errorMessage} />
    : Result.isFailure(settings)
    ? <ErrorNotice title={trUi("Couldn’t read your saved text size")} description={trUi("Default text size is being used.")} />
    : undefined
  return <SettingsRow
    label={trUi("Text size")}
    hint={trUi("Text size for chat messages, code blocks, and the prompt composer.")}
    alert={alert}
    control={
      <div className="inline-flex rounded-md border border-slate-300 p-0.5 dark:border-slate-700" role="group" aria-label={trUi("Text size")}>
        {CHAT_FONT_SIZE_OPTIONS.map(({ value, label }) => (
          <Button
            key={value}
            size="sm"
            variant={active === value ? "secondary" : "ghost"}
            aria-pressed={active === value}
            disabled={saving}
            onClick={() => onChange(value)}
          >
            {trUi(label)}
          </Button>
        ))}
      </div>
    }
  />
}

export function ChatFontSizeRow() {
  const trUi = useUiText()
  const client = useAgentClient()
  const settings = useAtomValue(client.Configuration.GetChatFontSize({})).result
  const save = useAtomSet(client.Configuration.SetChatFontSize)
  const saving = useAtomValue(client.Configuration.SetChatFontSize)
  const failed = !saving.waiting && Result.isFailure(saving)
  const errorMessage = failed
    ? Option.match(Cause.failureOption(saving.cause), {
      onSome: error => error instanceof ServerSettingsFailed ? error.message : trUi("Your previous text size is still in use."),
      onNone: () => trUi("Your previous text size is still in use."),
    })
    : undefined
  return <ChatFontSizeRowView
    settings={settings}
    saving={saving.waiting}
    errorMessage={errorMessage}
    onChange={chatFontSize => save({ chatFontSize })}
  />
}

import { sharedUiText, translateUi, useUiText, type UiTranslator } from "../../i18n/draft"
import { memo, useEffect, useState } from "react"
import { Effect, Option } from "effect"
import { DEFAULT_MAX_TOOL_CALLS_PER_TURN, type LiveState, type NoticeEntry, type SessionId, type StoredFile, type TranscriptEntry, type UserPart } from "@magnitudedev/sdk"
import { activitySummary, duration, thoughtLabel, thoughtMs, timeline, toolLine, turnMetrics, type BlockItem, type TimelineItem } from "@magnitudedev/client-common"
import {
  BrainIcon,
  CaretRightIcon,
  CheckIcon,
  CopyIcon,
  FileIcon,
  FolderIcon,
  ImageIcon,
  LightningIcon,
  StopCircleIcon,
} from "@phosphor-icons/react"
import { ChatMarkdown } from "./markdown"
import { ActivityButton, ToolLineRow } from "./tool-line"
import { TurnStatus, useNow } from "./activity"
import { number, SentAt } from "./shared"
import { writeClipboardText } from "../../lib/clipboard"

export interface TranscriptActions {
  readonly sessionId: SessionId
  readonly notify: (text: string) => void
  readonly openFile: (path: string) => void
  readonly openBlob: (file: StoredFile) => void
  readonly openPart: (part: Exclude<UserPart, { _tag: "text" }>) => void
  readonly modelName: (id: string) => string
}

const baseName = (path: string) => path.replace(/[\\/]+$/, "").split(/[\\/]/).pop() || path

export const storedFileLabel = (file: StoredFile): string =>
  Option.getOrElse(file.name, () => file.mediaType.startsWith("image/") ? "image" : file.id)

export const userPartLabel = (part: Exclude<UserPart, { _tag: "text" }>): string => {
  switch (part._tag) {
    case "file":
      return storedFileLabel(part.file)
    case "file_mention":
      return Option.match(part.range, {
        onNone: () => baseName(part.path),
        onSome: (range) => `${baseName(part.path)}:${range.start}-${range.end}`,
      })
    case "directory_mention":
      return baseName(part.path)
    case "skill":
      return part.name
  }
}

export function SavedFileChip({ file, onOpen, onRemove }: { file: StoredFile; onOpen?: () => void; onRemove?: () => void }) {
  const trUi = useUiText()
  const Icon = file.mediaType.startsWith("image/") ? ImageIcon : FileIcon
  const label = storedFileLabel(file)
  return (
    <span className="chat-chip">
      <button type="button" className="chat-chip-open" onClick={onOpen} disabled={onOpen === undefined}>
        <Icon aria-hidden="true" />
        <span className="truncate">{label}</span>
      </button>
      {onRemove && <button type="button" aria-label={trUi("Remove {name}", { name: label })} className="chat-chip-remove" onClick={onRemove}>×</button>}
    </span>
  )
}

export function UserPartChip({ part, onOpen }: { part: Exclude<UserPart, { _tag: "text" }>; onOpen?: () => void }) {
  if (part._tag === "file") return <SavedFileChip file={part.file} onOpen={onOpen} />
  const Icon = part._tag === "directory_mention"
    ? FolderIcon
    : part._tag === "skill"
    ? LightningIcon
    : Option.exists(part.snapshot, (s) => s.content.some((b) => b._tag === "file" && b.file.mediaType.startsWith("image/")))
    ? ImageIcon
    : FileIcon
  const label = userPartLabel(part)
  return (
    <span className="chat-chip">
      <button type="button" className="chat-chip-open" onClick={onOpen} disabled={onOpen === undefined}>
        <Icon aria-hidden="true" />
        <span className="truncate">{label}</span>
      </button>
    </span>
  )
}

/** Reconstructs readable user bubble text from ordered `UserPart[]`. */
export const userPartsText = (parts: ReadonlyArray<UserPart>): string =>
  parts
    .map((part) => {
      switch (part._tag) {
        case "text":
          return part.text
        case "file_mention":
          return Option.match(part.range, {
            onNone: () => `@${baseName(part.path)}`,
            onSome: (range) => `@${baseName(part.path)}:${range.start}-${range.end}`,
          })
        case "directory_mention":
          return `@${baseName(part.path)}`
        case "skill":
          return `$${part.name}`
        case "file":
          return ""
      }
    })
    .join("")
    .trim()

/** "Thinking for 12s", counting up from when the thought began. */
function ThinkingFor({ started }: { started: number }) {
  const trUi = useUiText()
  const now = useNow()
  return <>{thoughtLabel(now - started, true, sharedUiText(trUi))}</>
}

/** A stretch of thinking: counting up while it runs, how long it took after, opening to what the model thought. */
function ThoughtRow({ thought, active }: { thought: Extract<BlockItem, { _tag: "thought" }>; active: boolean }) {
  const trUi = useUiText()
  const [open, setOpen] = useState(false)
  return (
    <div className="chat-tool">
      <ActivityButton tone={active ? "running" : "done"} expanded={open} onClick={() => setOpen(!open)}>
        {active ? <BrainIcon aria-hidden="true" className="chat-tool-icon" /> : <CheckIcon aria-hidden="true" className="chat-tool-icon" />}
        <span className={active ? "chat-tool-label chat-status-shimmer" : "chat-tool-label"}>
          {active ? <ThinkingFor started={thought.started} /> : thoughtLabel(thoughtMs(thought), false, sharedUiText(trUi))}
        </span>
      </ActivityButton>
      {open && <div className="chat-tool-details chat-thought">{thought.text}</div>}
    </div>
  )
}

/** Measure the whole interval, including gaps between calls, without counting parallel work twice. */
function workedFor(items: readonly BlockItem[], trUi: UiTranslator) {
  let start = Infinity
  let end = -Infinity
  for (const item of items) {
    const from = item._tag === "thought" ? item.started : Option.getOrUndefined(item.call.started)
    const to = item._tag === "thought" ? Option.getOrUndefined(item.ended) : Option.getOrUndefined(item.call.end)?.time
    if (from !== undefined) start = Math.min(start, from)
    if (to !== undefined) end = Math.max(end, to)
  }
  return start > end ? trUi("Activity") : trUi("Worked for {duration}", { duration: end - start < 1000 ? "<1s" : duration(end - start) })
}

/** Keep one disclosure mounted as the latest step changes. Commands and output live inside it. */
export function ActivityRow({
  item,
  live,
  actions,
  running,
  initialOpen = false,
}: {
  running: boolean
  item: Extract<TimelineItem, { _tag: "activity" }>
  live: LiveState
  actions: TranscriptActions
  initialOpen?: boolean
}) {
  const trUi = useUiText()
  const [open, setOpen] = useState(initialOpen)
  const tailFor = (callId: string) => Option.match(live.toolOutput, { onNone: () => undefined, onSome: (output) => output.callId === callId ? output.tail : undefined })
  const single = item.items.length === 1 ? item.items[0] : undefined
  if (single?._tag === "call") {
    return (
      <div className="workspace-activity workspace-activity-single">
        <ToolLineRow
          call={single.call}
          sessionId={actions.sessionId}
          openFile={actions.openFile}
          openBlob={actions.openBlob}
          tail={tailFor(single.call.id)}
          active={running}
          open={open}
          onToggle={() => setOpen(!open)}
        />
      </div>
    )
  }
  const latest = item.items.at(-1)!
  const latestLine = latest._tag === "call" ? toolLine(latest.call, sharedUiText(trUi)) : undefined
  const stopped = item.calls.some((call) => Option.isSome(call.started) && Option.exists(call.end, ({ outcome }) => outcome._tag === "interrupted"))
  const status = running
    ? latest._tag === "thought" ? <ThinkingFor started={latest.started} />
      : latestLine?.tone === "error" ? trUi("Working")
      : latestLine?.kind === "shell" ? trUi("Running command")
      : [latestLine?.label, latestLine && Option.getOrUndefined(latestLine.target)].filter(Boolean).join(" ")
    : item.calls.length === 0 ? activitySummary(item, sharedUiText(trUi)) : workedFor(item.items, trUi)
  return (
    <div className="workspace-activity">
      <div className="workspace-activity-row" data-tone={running ? "running" : stopped ? "stopped" : "done"}>
        <button type="button" aria-expanded={open} onClick={() => setOpen(!open)}>
          {!running && stopped && <StopCircleIcon size={14} />}
          <span aria-live="polite" className="min-w-0 truncate">
            <span className={running ? "chat-tool-label chat-status-shimmer" : "chat-tool-label"}>{status}</span>
          </span>
          <CaretRightIcon size={13} className="shrink-0" />
        </button>
      </div>
      {open && (single?._tag === "thought" ? (
        <div className="workspace-steps chat-thought">{single.text}</div>
      ) : (
        <div className="workspace-steps">
          {item.items.map((entry) => entry._tag === "call"
            ? <ToolLineRow key={entry.call.id} call={entry.call} sessionId={actions.sessionId} openFile={actions.openFile} openBlob={actions.openBlob} tail={tailFor(entry.call.id)} />
            : <ThoughtRow key={entry.key} thought={entry} active={entry.active} />)}
        </div>
      ))}
    </div>
  )
}

/** Copying a message's text, shown with its time when the message is hovered. */
function CopyText({ text, label, notify }: { text: string; label: string; notify: (text: string) => void }) {
  const trUi = useUiText()
  const [copied, setCopied] = useState(false)
  useEffect(() => {
    if (!copied) return
    const timer = setTimeout(() => setCopied(false), 1500)
    return () => clearTimeout(timer)
  }, [copied])
  return (
    <button type="button" className="chat-message-action" aria-label={copied ? trUi("Copied") : label} disabled={text.length === 0}
      onClick={() => Effect.runFork(writeClipboardText(text).pipe(Effect.match({ onSuccess: () => setCopied(true), onFailure: () => notify("Couldn't copy to the clipboard.") })))}>
      {copied ? <CheckIcon /> : <CopyIcon />}
    </button>
  )
}

/** Timing and copy actions belong only to completed responses. */
function TurnEnd({ item, ended, notify }: { item: Extract<TimelineItem, { _tag: "turn_end" }>; ended: number; notify: (text: string) => void }) {
  const trUi = useUiText()
  const { prefillTokensPerSecond, tokensPerSecond } = turnMetrics(item.steps)
  return (
    <div className="chat-turn-end">
      <span className="chat-turn-time">{trUi("Worked for {duration}", { duration: duration(ended - item.started) })}</span>
      <span className="chat-message-actions chat-turn-actions">
        <SentAt time={ended} />
        {prefillTokensPerSecond !== undefined && <span>{trUi("· Prefill {speed} tok/s", { speed: number(Math.round(prefillTokensPerSecond)) })}</span>}
        {tokensPerSecond !== undefined && <span>{trUi("· Decode {speed} tok/s", { speed: number(Math.round(tokensPerSecond)) })}</span>}
        {item.text.length > 0 && <CopyText text={item.text} label={trUi("Copy response")} notify={notify} />}
      </span>
    </div>
  )
}

export const noticeText = (entry: NoticeEntry, trUi: UiTranslator = (source, params) => translateUi("en", source, params)): string => {
  switch (entry.kind) {
    case "stopped":
      return trUi("Stopped")
    case "closed":
      return trUi("Stopped when Magnitude closed. Send a message to continue.")
    case "tool_limit": {
      const limit = Option.getOrElse(entry.toolCallLimit, () => DEFAULT_MAX_TOOL_CALLS_PER_TURN)
      return trUi(limit === 1 ? "Paused after {limit} tool call. Send a message to continue." : "Paused after {limit} tool calls. Send a message to continue.", { limit })
    }
    case "failed":
      return trUi("The model could not finish this turn.")
    case "compaction_failed":
      return trUi("This conversation no longer fits in the model’s context and could not be summarized. Start a new conversation to continue.")
  }
}

export const Transcript = memo(function Transcript({
  entries,
  live,
  running,
  actions,
}: {
  entries: ReadonlyArray<TranscriptEntry>
  live: LiveState
  running: boolean
  actions: TranscriptActions
}) {
  const trUi = useUiText()
  const items = timeline(entries, live, running, sharedUiText(trUi))
  // The timeline keeps the last activity open between steps. Once the engine reports
  // a new wait, let that phase take over from the previous tool or thought.
  const waiting = Option.isSome(live.retryAt) || Option.exists(live.phase, p => p.phase._tag !== "generating")
  const activeRow = (item: Extract<TimelineItem, { _tag: "activity" }>) =>
    item.running && (!waiting || item.items.some(part => part._tag === "thought" ? part.active : Option.isNone(part.call.end)))
  // A user message stands alone; everything after it until the next one is the response, hovered as one.
  const groups: Array<{ readonly key: string; readonly items: Array<(typeof items)[number]> }> = []
  for (const item of items) {
    const open = groups[groups.length - 1]
    if (item._tag === "user" || open === undefined || open.items[0]?._tag === "user") groups.push({ key: item.key, items: [item] })
    else open.items.push(item)
  }
  return (
    <>
      {groups.map((group) => group.items[0]?._tag === "user"
        ? <UserMessage key={group.key} item={group.items[0]} actions={actions} />
        : <div key={group.key} className="chat-hover-group space-y-5">{group.items.map(render)}</div>)}
    </>
  )

  function render(item: TimelineItem, index: number, group: TimelineItem[]) {
        switch (item._tag) {
          case "user":
            return <UserMessage key={item.key} item={item} actions={actions} />
          case "text":
            return <ChatMarkdown key={item.key} content={item.text} notify={actions.notify} openFile={actions.openFile} />
          case "activity":
            return <ActivityRow key={item.key} item={item} running={activeRow(item)} live={live} actions={actions} />
          case "turn_end": {
            if (Option.isSome(item.ended)) return <TurnEnd key={item.key} item={item} ended={item.ended.value} notify={actions.notify} />
            const previous = group[index - 1]
            if (previous?._tag === "activity" && activeRow(previous)) return null
            if (previous?._tag === "compaction" && Option.isNone(previous.entry.end)) return null
            return <TurnStatus key={item.key} live={live} started={item.started} />
          }
          case "notice":
            return <p key={item.key} className="chat-notice" data-kind={item.entry.kind}>{noticeText(item.entry, trUi)}</p>
          case "failure":
            return (
              <div key={item.key} role="alert" className="chat-notice" data-kind="failed">
                {item.headline}
                <details className="chat-failure-detail"><summary>{trUi("Details")}</summary><pre>{item.detail}</pre></details>
              </div>
            )
          case "compaction":
            if (Option.isNone(item.entry.end)) return <TurnStatus key={item.key} live={live} started={item.entry.started} />
            return (
              <div key={item.key} className="chat-divider">
                {Option.exists(item.entry.end, (end) => end.outcome._tag === "completed")
                  ? trUi("Earlier conversation summarized")
                  : Option.exists(item.entry.end, (end) => end.outcome._tag === "interrupted")
                  ? trUi("Stopped summarizing")
                  : trUi("Couldn't summarize the earlier conversation")}
              </div>
            )
          case "model_switched":
            return <div key={item.key} className="chat-divider">{trUi("Switched to")}{" "}{actions.modelName(item.entry.model)}</div>
        }
  }
})

/** A user message: its attachments/mentions and text, with its time and a copy button under it on hover. */
function UserMessage({ item, actions }: { item: Extract<TimelineItem, { _tag: "user" }>; actions: TranscriptActions }) {
  const trUi = useUiText()
  const chips = item.entry.parts.filter((part): part is Exclude<UserPart, { _tag: "text" }> => part._tag !== "text")
  const text = userPartsText(item.entry.parts)
  return (
    <div className="chat-hover-group ml-auto flex w-fit max-w-[88%] flex-col items-end gap-2">
      {chips.length > 0 && (
        <div className="flex flex-wrap justify-end gap-1.5">
          {chips.map((part, index) => (
            <UserPartChip key={index} part={part} onOpen={() => actions.openPart(part)} />
          ))}
        </div>
      )}
      {text.length > 0 && (
        <div className="max-w-full whitespace-pre-wrap rounded-2xl bg-slate-150 px-4 py-3 text-sm leading-6 [overflow-wrap:anywhere] dark:bg-slate-800">
          {text}
        </div>
      )}
      <span className="chat-message-actions -mt-1">
        {text.length > 0 && <CopyText text={text} label={trUi("Copy message")} notify={actions.notify} />}
        <SentAt time={item.entry.time} />
      </span>
    </div>
  )
}

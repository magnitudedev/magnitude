import { memo, useEffect, useState } from "react"
import { Effect, Option } from "effect"
import type { LiveState, NoticeEntry, SessionId, StoredFile, TranscriptEntry, UserPart } from "@magnitudedev/sdk"
import { activitySummary, duration, thoughtLabel, thoughtMs, timeline, toolLine, turnMetrics, type BlockItem, type TimelineItem } from "@magnitudedev/client-common"
import {
  BrainIcon,
  CaretDownIcon,
  CaretRightIcon,
  CheckIcon,
  CopyIcon,
  FileIcon,
  FolderIcon,
  ImageIcon,
  LightningIcon,
  CircleNotchIcon,
  StopCircleIcon,
  WarningCircleIcon,
} from "@phosphor-icons/react"
import { ChatMarkdown } from "./markdown"
import { ToolIcon, ToolLineRow } from "./tool-line"
import { useNow } from "./activity"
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
  const Icon = file.mediaType.startsWith("image/") ? ImageIcon : FileIcon
  const label = storedFileLabel(file)
  return (
    <span className="chat-chip">
      <button type="button" className="chat-chip-open" onClick={onOpen} disabled={onOpen === undefined}>
        <Icon aria-hidden="true" />
        <span className="truncate">{label}</span>
      </button>
      {onRemove && <button type="button" aria-label={`Remove ${label}`} className="chat-chip-remove" onClick={onRemove}>×</button>}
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
  const now = useNow()
  return <>{thoughtLabel(now - started, true)}</>
}

/** A stretch of thinking: counting up while it runs, how long it took after, opening to what the model thought. */
function ThoughtRow({
  thought,
  active,
  top,
  open: controlledOpen,
  onToggle,
}: {
  thought: Extract<BlockItem, { _tag: "thought" }>
  active: boolean
  top: boolean
  open?: boolean
  onToggle?: () => void
}) {
  const [localOpen, setLocalOpen] = useState(false)
  const open = controlledOpen ?? localOpen
  const toggle = onToggle ?? (() => setLocalOpen((value) => !value))
  return (
    <div className="chat-tool">
      <div className="chat-tool-line" data-tone={active ? "running" : "done"} onClick={toggle}>
        <button type="button" className="chat-tool-toggle" aria-expanded={open}>
          {top && !active ? <CheckIcon aria-hidden="true" className="chat-tool-icon" /> : <BrainIcon aria-hidden="true" className="chat-tool-icon" />}
          <span className={active ? "chat-tool-label chat-status-shimmer" : "chat-tool-label"}>
            {active ? <ThinkingFor started={thought.started} /> : thoughtLabel(thoughtMs(thought), false)}
          </span>
        </button>
        <RowCaret open={open} />
      </div>
      {open && <div className="chat-tool-details chat-thought">{thought.text}</div>}
    </div>
  )
}

function RowCaret({ open }: { open: boolean }) {
  return (
    <button type="button" className="chat-tool-caret" aria-label={open ? "Hide details" : "Show details"}>
      {open ? <CaretDownIcon /> : <CaretRightIcon />}
    </button>
  )
}

/**
 * One activity row: the thinking and tool calls between two pieces of the agent's text. While it runs it
 * shows the current step's icon and a shimmering label; once done, a checkmark (a warning if a call failed)
 * and a summary. It opens to each step on a rail, and a row of a single step opens straight to its details.
 */
function ActivityRow({ item, live, actions }: { item: Extract<TimelineItem, { _tag: "activity" }>; live: LiveState; actions: TranscriptActions }) {
  const [open, setOpen] = useState(false)
  const tailFor = (callId: string) => Option.match(live.toolOutput, { onNone: () => undefined, onSome: (output) => output.callId === callId ? output.tail : undefined })
  const only = item.items.length === 1 ? item.items[0]! : undefined
  if (only?._tag === "call") {
    return <ToolLineRow call={only.call} sessionId={actions.sessionId} openFile={actions.openFile} openBlob={actions.openBlob} tail={tailFor(only.call.id)} top active={item.running} open={open} onToggle={() => setOpen((value) => !value)} />
  }
  if (only?._tag === "thought") return <ThoughtRow thought={only} active={item.running} top open={open} onToggle={() => setOpen((value) => !value)} />
  const latest = item.items.at(-1)!
  const latestLine = latest._tag === "call" ? toolLine(latest.call) : undefined
  const errors = item.calls.filter((call) => Option.exists(call.end, ({ outcome }) => outcome._tag === "failed")).length
  const stopped = item.calls.filter((call) => Option.isSome(call.started) && Option.exists(call.end, ({ outcome }) => outcome._tag === "interrupted")).length
  const tail = latest._tag === "call" && item.running ? tailFor(latest.call.id) : undefined
  return (
    <div className="chat-tool">
      <div className="chat-tool-line" data-tone={item.running ? "running" : errors > 0 ? "error" : stopped > 0 ? "stopped" : "done"} onClick={() => setOpen(!open)}>
        <button type="button" className="chat-tool-toggle" aria-expanded={open}>
          {item.running
            ? latestLine ? <ToolIcon line={latestLine} /> : <BrainIcon aria-hidden="true" className="chat-tool-icon" />
            : errors > 0 ? <WarningCircleIcon aria-hidden="true" className="chat-tool-icon chat-tool-icon-error" />
            : stopped > 0 ? <StopCircleIcon aria-hidden="true" className="chat-tool-icon" />
            : <CheckIcon aria-hidden="true" className="chat-tool-icon" />}
          <span className={item.running ? "chat-tool-label chat-status-shimmer" : "chat-tool-label"}>
            {item.running ? latest._tag === "call" ? toolLine(latest.call).label : <ThinkingFor started={latest.started} /> : activitySummary(item)}
          </span>
        </button>
        {item.running && latestLine && Option.match(latestLine.target, { onNone: () => null, onSome: (target) => <span className="chat-tool-target" title={target}>{target}</span> })}
        {!item.running && item.calls.length > 1 && (errors > 0 || stopped > 0) && (
          <span className="chat-tool-detail">{[errors > 0 ? `${errors} failed` : "", stopped > 0 ? "stopped" : ""].filter(Boolean).join(" · ")}</span>
        )}
        <RowCaret open={open} />
      </div>
      {tail !== undefined && tail.length > 0 && !open && <pre className="chat-tool-tail">{tail.split("\n").slice(-6).join("\n")}</pre>}
      {open && (
        <div className="chat-tool-details">
          {item.items.map((entry) => entry._tag === "call"
            ? <ToolLineRow key={entry.call.id} call={entry.call} sessionId={actions.sessionId} openFile={actions.openFile} openBlob={actions.openBlob} tail={tailFor(entry.call.id)} />
            : <ThoughtRow key={entry.key} thought={entry} active={entry.active} top={false} />)}
        </div>
      )}
    </div>
  )
}

/** Copying a message's text, shown with its time when the message is hovered. */
function CopyText({ text, label, notify }: { text: string; label: string; notify: (text: string) => void }) {
  const [copied, setCopied] = useState(false)
  useEffect(() => {
    if (!copied) return
    const timer = setTimeout(() => setCopied(false), 1500)
    return () => clearTimeout(timer)
  }, [copied])
  return (
    <button type="button" className="chat-message-action" aria-label={copied ? "Copied" : label} disabled={text.length === 0}
      onClick={() => Effect.runFork(writeClipboardText(text).pipe(Effect.match({ onSuccess: () => setCopied(true), onFailure: () => notify("Couldn't copy to the clipboard.") })))}>
      {copied ? <CheckIcon /> : <CopyIcon />}
    </button>
  )
}

function WorkingFor({ started }: { started: number }) {
  const now = useNow()
  return <span className="chat-turn-time" role="timer">Working for {duration(now - started)}</span>
}

/** A turn's footer: how long it has worked, always shown; once done, its time, speed and a copy button follow on hover. */
function TurnEnd({ item, notify }: { item: Extract<TimelineItem, { _tag: "turn_end" }>; notify: (text: string) => void }) {
  return Option.match(item.ended, {
    onNone: () => <div className="chat-turn-end"><WorkingFor started={item.started} /></div>,
    onSome: (ended) => {
      const speed = turnMetrics(item.steps).tokensPerSecond
      return (
        <div className="chat-turn-end">
          <span className="chat-turn-time">Worked for {duration(ended - item.started)}</span>
          <span className="chat-message-actions chat-turn-actions">
            <SentAt time={ended} />
            {speed !== undefined && <span className="tabular-nums">· {number(speed)} tok/s</span>}
            {item.text.length > 0 && <CopyText text={item.text} label="Copy response" notify={notify} />}
          </span>
        </div>
      )
    },
  })
}

const noticeText = (kind: NoticeEntry["kind"]) => {
  switch (kind) {
    case "stopped":
      return "Stopped"
    case "closed":
      return "Stopped when Magnitude closed. Send a message to continue."
    case "tool_limit":
      return "Paused after 100 tool calls. Send a message to continue."
    case "failed":
      return "The model could not finish this turn."
    case "compaction_failed":
      return "This conversation no longer fits in the model’s context and could not be summarized. Start a new conversation to continue."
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
  const items = timeline(entries, live, running)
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

  function render(item: (typeof items)[number]) {
        switch (item._tag) {
          case "user":
            return <UserMessage key={item.key} item={item} actions={actions} />
          case "text":
            return <ChatMarkdown key={item.key} content={item.text} notify={actions.notify} openFile={actions.openFile} />
          case "activity":
            return <ActivityRow key={item.key} item={item} live={live} actions={actions} />
          case "turn_end":
            return <TurnEnd key={item.key} item={item} notify={actions.notify} />
          case "notice":
            return <p key={item.key} className="chat-notice" data-kind={item.entry.kind}>{noticeText(item.entry.kind)}</p>
          case "failure":
            return (
              <div key={item.key} role="alert" className="chat-notice" data-kind="failed">
                {item.headline}
                <details className="chat-failure-detail"><summary>Details</summary><pre>{item.detail}</pre></details>
              </div>
            )
          case "compaction":
            return (
              <div key={item.key} className="chat-divider">
                {Option.isNone(item.entry.end)
                  ? <><CircleNotchIcon aria-hidden="true" className="motion-safe:animate-spin" /> Summarizing earlier conversation</>
                  : Option.exists(item.entry.end, (end) => end.outcome._tag === "completed")
                  ? "Earlier conversation summarized"
                  : Option.exists(item.entry.end, (end) => end.outcome._tag === "interrupted")
                  ? "Stopped summarizing"
                  : "Couldn't summarize the earlier conversation"}
              </div>
            )
          case "model_switched":
            return <div key={item.key} className="chat-divider">Switched to {actions.modelName(item.entry.model)}</div>
        }
  }
})

/** A user message: its attachments/mentions and text, with its time and a copy button under it on hover. */
function UserMessage({ item, actions }: { item: Extract<TimelineItem, { _tag: "user" }>; actions: TranscriptActions }) {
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
        {text.length > 0 && <CopyText text={text} label="Copy message" notify={actions.notify} />}
        <SentAt time={item.entry.time} />
      </span>
    </div>
  )
}

import { useState } from "react"
import { Option } from "effect"
import { useAtomValue, Result } from "@effect-atom/atom-react"
import type { BlobId, ContentBlock, SessionId, StoredFile, ToolCallEntry } from "@magnitudedev/sdk"
import { editDiff, editLineCounts, printedOutput, toolLine, useAgentClient, type ToolKind, type ToolLine } from "@magnitudedev/client-common"
import {
  CaretDownIcon,
  CaretRightIcon,
  CheckIcon,
  FilePlusIcon,
  FileTextIcon,
  MagnifyingGlassIcon,
  PencilSimpleIcon,
  StopCircleIcon,
  TerminalWindowIcon,
  WarningCircleIcon,
  WrenchIcon,
  LightningIcon,
  FolderOpenIcon,
} from "@phosphor-icons/react"

const icons: { readonly [Kind in ToolKind]: typeof FileTextIcon } = {
  read: FileTextIcon,
  write: FilePlusIcon,
  edit: PencilSimpleIcon,
  glob: FolderOpenIcon,
  grep: MagnifyingGlassIcon,
  shell: TerminalWindowIcon,
  skill: LightningIcon,
  other: WrenchIcon,
}

/** A call's icon: what kind of call it is, a warning if it failed, a stop sign if it was stopped; a finished top-level row shows a checkmark. */
export function ToolIcon({ line, top = false }: { line: ToolLine; top?: boolean }) {
  if (line.tone === "error") return <WarningCircleIcon aria-hidden="true" className="chat-tool-icon chat-tool-icon-error" />
  if (line.tone === "stopped") return <StopCircleIcon aria-hidden="true" className="chat-tool-icon" />
  if (top && line.tone === "done") return <CheckIcon aria-hidden="true" className="chat-tool-icon" />
  const Icon = icons[line.kind]
  return <Icon aria-hidden="true" className="chat-tool-icon" />
}

function DiffView({ oldString, newString }: { oldString: string; newString: string }) {
  return (
    <pre className="chat-tool-diff">
      {editDiff(oldString, newString).map((line, index) => (
        <div key={index} className={line._tag === "same" ? "chat-diff-same" : line._tag === "added" ? "chat-diff-added" : "chat-diff-removed"}>
          {line._tag === "same" ? " " : line._tag === "added" ? "+" : "-"} {line.text}
        </div>
      ))}
    </pre>
  )
}

const OUTPUT_PAGE_LINES = 5000

/** A long output's saved lines, a page at a time, each following page loaded on request. */
function FullOutput({ sessionId, blobId }: { sessionId: SessionId; blobId: BlobId }) {
  const [pages, setPages] = useState(1)
  return <>{Array.from({ length: pages }, (_, index) => (
    <OutputPage key={index} sessionId={sessionId} blobId={blobId} offset={index * OUTPUT_PAGE_LINES} last={index === pages - 1} more={() => setPages(pages + 1)} />
  ))}</>
}

function OutputPage({ sessionId, blobId, offset, last, more }: { sessionId: SessionId; blobId: BlobId; offset: number; last: boolean; more: () => void }) {
  const client = useAgentClient()
  const page = useAtomValue(client.Session.ReadToolOutput({ sessionId, blobId, offset, limit: OUTPUT_PAGE_LINES })).result
  if (Result.isInitial(page)) return <p className="chat-tool-note">Loading the full output…</p>
  if (Result.isFailure(page)) return <p className="chat-tool-note">The full output could not be loaded.</p>
  const shown = Math.min(offset + OUTPUT_PAGE_LINES, page.value.totalLines)
  return <>
    <pre className="chat-tool-output chat-tool-output-whole">{printedOutput(page.value.text)}</pre>
    {last && shown < page.value.totalLines && (
      <button type="button" className="chat-tool-open" onClick={more}>
        Show more ({shown.toLocaleString()} of {page.value.totalLines.toLocaleString()} lines shown)
      </button>
    )}
  </>
}

const COMMAND_TAIL_LINES = 20

/** Extracts preview text and the first spilled blob (if any) from `ContentBlock[]`. */
const extractTextAndSaved = (blocks: ReadonlyArray<ContentBlock>): { readonly text: string; readonly saved: Option.Option<StoredFile>; readonly truncated: boolean } => {
  const texts: string[] = []
  let saved: Option.Option<StoredFile> = Option.none()
  let truncated = false
  for (const block of blocks) {
    if (block._tag === "text") {
      if (block.text.length > 0) texts.push(block.text)
      if (Option.isNone(saved) && Option.isSome(block.saved)) saved = block.saved
      if (Option.exists(block.truncated, Boolean)) truncated = true
    } else {
      const label = Option.getOrElse(block.file.name, () => block.file.id)
      texts.push(`[${block.file.mediaType}: ${label}]`)
    }
  }
  return { text: texts.join("\n"), saved, truncated }
}

/**
 * A command's output: its last lines, under a line standing for the ones collapsed above them. Showing all puts
 * them back in place, read from the saved blob when the output was too long to keep.
 */
function CommandOutput({ output, saved, truncated, sessionId }: { output: string; saved: Option.Option<StoredFile>; truncated: boolean; sessionId: SessionId }) {
  const [full, setFull] = useState(false)
  const savedFile = Option.getOrUndefined(saved)
  const savedTruncated = savedFile !== undefined && Option.exists(savedFile.truncated, Boolean)
  const lines = output.length > 0 ? output.split("\n") : []
  if (full) {
    return savedFile
      ? <FullOutput sessionId={sessionId} blobId={savedFile.id} />
      : <pre className="chat-tool-output chat-tool-output-whole">{output}</pre>
  }
  if (output.length === 0 && !savedFile) return null
  const tail = lines.slice(-COMMAND_TAIL_LINES)
  const collapsed = lines.length - tail.length
  const showExpand = collapsed > 0 || savedFile !== undefined || truncated
  const expandLabel = savedFile !== undefined
    ? (savedTruncated ? "[Output truncated — show saved partial output]" : "[Output truncated — show full saved output]")
    : `[… ${collapsed.toLocaleString()} ${collapsed === 1 ? "line" : "lines"} collapsed, show all]`
  return (
    <pre className="chat-tool-output chat-tool-output-whole">
      {showExpand && (
        <button type="button" className="chat-tool-collapsed" onClick={() => setFull(true)}>
          {expandLabel}
        </button>
      )}
      {tail.join("\n")}
    </pre>
  )
}

function ToolDetailsView({ call, sessionId, openFile, tail }: { call: ToolCallEntry; sessionId: SessionId; openFile: (path: string) => void; tail?: string }) {
  const [full, setFull] = useState(false)
  return Option.match(call.end, {
    onNone: () => (
      <>
        <pre className="chat-tool-output">{prettyInput(call.input)}</pre>
        {tail !== undefined && tail.length > 0 && <pre className="chat-tool-output">{tail}</pre>}
      </>
    ),
    onSome: ({ outcome }) => {
      if (outcome._tag === "failed") {
        const extra = Option.map(outcome.content, extractTextAndSaved)
        return (
          <>
            <p className="chat-tool-note">{outcome.message}</p>
            {Option.isSome(extra) && extra.value.text.length > 0 && (
              <pre className="chat-tool-output">{extra.value.text}</pre>
            )}
          </>
        )
      }
      if (outcome._tag === "interrupted") {
        return <p className="chat-tool-note">{Option.isSome(call.started) ? "Stopped before it finished." : "Not run."}</p>
      }

      const details = Option.getOrUndefined(outcome.details)
      const { text, saved, truncated } = extractTextAndSaved(outcome.content)
      const savedFile = Option.getOrUndefined(saved)

      if (details?._tag === "command") {
        return <CommandOutput output={text} saved={saved} truncated={truncated} sessionId={sessionId} />
      }

      if (details?._tag === "file_change") {
        const change = details.changes[0]
        if (Option.isSome(change.before) && Option.isSome(change.after)) {
          return <DiffView oldString={change.before.value} newString={change.after.value} />
        }
        if (Option.isSome(change.after)) {
          return <pre className="chat-tool-output">{change.after.value}</pre>
        }
        return text.length > 0 ? <pre className="chat-tool-output">{text}</pre> : null
      }

      return (
        <>
          {details?._tag === "file_read" && details.kind !== "directory" && (
            <button type="button" className="chat-tool-open" onClick={() => openFile(details.path)}>Open {details.path}</button>
          )}
          {!full && text.length > 0 && <pre className="chat-tool-output">{text}</pre>}
          {savedFile && !full && (
            <button type="button" className="chat-tool-open" onClick={() => setFull(true)}>
              {Option.exists(savedFile.truncated, Boolean) ? "Show saved partial output" : "Show full output"}
            </button>
          )}
          {full && savedFile && <FullOutput sessionId={sessionId} blobId={savedFile.id} />}
        </>
      )
    },
  })
}

const prettyInput = (input: string) => {
  try {
    return JSON.stringify(JSON.parse(input), null, 2)
  } catch {
    return input
  }
}

export function ToolLineRow({
  call,
  sessionId,
  openFile,
  tail,
  top = false,
  active,
  open: controlledOpen,
  onToggle,
}: {
  call: ToolCallEntry
  sessionId: SessionId
  openFile: (path: string) => void
  tail?: string
  top?: boolean
  active?: boolean
  open?: boolean
  onToggle?: () => void
}) {
  const [localOpen, setLocalOpen] = useState(false)
  const open = controlledOpen ?? localOpen
  const toggle = onToggle ?? (() => setLocalOpen((value) => !value))
  const line = toolLine(call)
  const running = active ?? (line.tone === "running" || line.tone === "pending")
  const path = Option.getOrUndefined(line.path)
  const counts = (() => {
    const details = Option.flatMap(call.end, ({ outcome }) => outcome._tag === "completed" ? outcome.details : Option.none())
    return Option.match(details, {
      onNone: () => undefined,
      onSome: (d) => {
        if (d._tag !== "file_change") return undefined
        const change = d.changes[0]
        return Option.isSome(change.before) && Option.isSome(change.after)
          ? editLineCounts(change.before.value, change.after.value)
          : undefined
      },
    })
  })()
  return (
    <div className="chat-tool">
      {/* The whole row toggles the details; its buttons keep that reachable by keyboard, and a file name opens the file instead. */}
      <div className="chat-tool-line" data-tone={line.tone} onClick={toggle}>
        <button type="button" className="chat-tool-toggle" aria-expanded={open}>
          <ToolIcon line={line} top={top && !running} />
          <span className={running ? "chat-tool-label chat-status-shimmer" : "chat-tool-label"}>{line.label}</span>
        </button>
        {Option.match(line.target, {
          onNone: () => null,
          onSome: (target) => path !== undefined
            ? <button type="button" className="chat-tool-target chat-tool-target-file" title={path} onClick={(event) => { event.stopPropagation(); openFile(path) }}>{counts ? target.replace(/ \+\d+ −\d+$/, "") : target}</button>
            : <span className="chat-tool-target" title={target}>{target}</span>,
        })}
        {counts && <span className="chat-tool-counts"><span className="chat-diff-added-count">+{counts.added}</span> <span className="chat-diff-removed-count">−{counts.removed}</span></span>}
        {Option.match(line.detail, { onNone: () => null, onSome: (detail) => <span className="chat-tool-detail">{detail}</span> })}
        <button type="button" className="chat-tool-caret" aria-label={open ? "Hide details" : "Show details"}>
          {open ? <CaretDownIcon /> : <CaretRightIcon />}
        </button>
      </div>
      {tail !== undefined && tail.length > 0 && !open && <pre className="chat-tool-tail">{tail.split("\n").slice(-6).join("\n")}</pre>}
      {open && <div className="chat-tool-details"><ToolDetailsView call={call} sessionId={sessionId} openFile={openFile} tail={tail} /></div>}
    </div>
  )
}

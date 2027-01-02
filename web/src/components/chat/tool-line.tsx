import { useUiText, sharedUiText } from "../../i18n/draft"
import { useState, type ReactNode } from "react"
import { Option } from "effect"
import { useAtomValue, Result } from "@effect-atom/atom-react"
import type { BlobId, ContentBlock, SessionId, StoredFile, ToolCallEntry } from "@magnitudedev/sdk"
import { commandDetailsNote, editDiff, editLineCounts, printedOutput, resolvedFileChange, toolLine, useAgentClient, type ToolKind, type ToolLine } from "@magnitudedev/client-common"
import {
  CaretRightIcon,
  SidebarSimpleIcon,
  FileIcon,
  FilePlusIcon,
  FileTextIcon,
  ImageIcon,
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

function ToolIcon({ line }: { line: ToolLine }) {
  if (line.tone === "error") return <WarningCircleIcon aria-hidden="true" className="chat-tool-icon chat-tool-icon-error" />
  if (line.tone === "stopped") return <StopCircleIcon aria-hidden="true" className="chat-tool-icon" />
  const Icon = icons[line.kind]
  return <Icon aria-hidden="true" className="chat-tool-icon" />
}

/** One focus and pointer target for the entire activity line. */
export function ActivityButton({ tone, title, expanded, onClick, children }: {
  tone: ToolLine["tone"]
  title?: string
  expanded?: boolean
  onClick: () => void
  children: ReactNode
}) {
  return (
    <button type="button" className="chat-tool-line" data-tone={tone} title={title} aria-expanded={expanded} onClick={onClick}>
      {children}
      {expanded === undefined
        ? <SidebarSimpleIcon aria-hidden="true" size={14} className="chat-tool-indicator" mirrored />
        : <CaretRightIcon aria-hidden="true" size={13} className="chat-tool-indicator" />}
    </button>
  )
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
  const trUi = useUiText()
  const client = useAgentClient()
  const page = useAtomValue(client.Session.ReadToolOutput({ sessionId, blobId, offset, limit: OUTPUT_PAGE_LINES })).result
  if (Result.isInitial(page)) return <p className="chat-tool-note">{trUi("Loading the full output…")}</p>
  if (Result.isFailure(page)) return <p className="chat-tool-note">{trUi("The full output could not be loaded.")}</p>
  const shown = Math.min(offset + OUTPUT_PAGE_LINES, page.value.totalLines)
  return <>
    <pre className="chat-tool-output chat-tool-output-whole">{printedOutput(page.value.text)}</pre>
    {last && shown < page.value.totalLines && (
      <button type="button" className="chat-tool-open" onClick={more}>
        {trUi("Show more ({shown} of {total} lines shown)", { shown: shown.toLocaleString(), total: page.value.totalLines.toLocaleString() })}
      </button>
    )}
  </>
}

const COMMAND_TAIL_LINES = 20

const storedFileLabel = (file: StoredFile): string =>
  Option.getOrElse(file.name, () => file.mediaType.startsWith("image/") ? "image" : file.id)

/**
 * A command's text block: its last lines, under a line standing for the ones collapsed above them. Showing all puts
 * them back in place, read from the saved blob when the output was too long to keep.
 */
function CommandTextBlock({ block, sessionId }: { block: Extract<ContentBlock, { _tag: "text" }>; sessionId: SessionId }) {
  const trUi = useUiText()
  const [full, setFull] = useState(false)
  const savedFile = Option.getOrUndefined(block.saved)
  const savedTruncated = savedFile !== undefined && Option.exists(savedFile.truncated, Boolean)
  const truncated = Option.exists(block.truncated, Boolean)
  const output = block.text
  const lines = output.length > 0 ? output.split("\n") : []
  if (full) {
    return savedFile
      ? <FullOutput sessionId={sessionId} blobId={savedFile.id} />
      : <pre className="chat-tool-output chat-tool-output-whole">{output}</pre>
  }
  if (output.length === 0 && !savedFile && !truncated) return null
  const tail = lines.slice(-COMMAND_TAIL_LINES)
  const collapsed = lines.length - tail.length
  const showExpand = collapsed > 0 || savedFile !== undefined
  const expandLabel = savedFile !== undefined
    ? (savedTruncated ? trUi("[Output truncated — show saved partial output]") : trUi("[Output truncated — show full saved output]"))
    : trUi(collapsed === 1 ? "[… {count} line collapsed, show all]" : "[… {count} lines collapsed, show all]", { count: collapsed.toLocaleString() })
  return (
    <pre className="chat-tool-output chat-tool-output-whole">
      {showExpand && (
        <button type="button" className="chat-tool-collapsed" onClick={() => setFull(true)}>
          {expandLabel}
        </button>
      )}
      {tail.join("\n")}
      {!showExpand && truncated && "\n" + trUi("[Output truncated]")}
    </pre>
  )
}

/** One non-command text block, with independent access to its own saved blob when spilled. */
function TextBlockView({ block, sessionId }: { block: Extract<ContentBlock, { _tag: "text" }>; sessionId: SessionId }) {
  const trUi = useUiText()
  const [full, setFull] = useState(false)
  const savedFile = Option.getOrUndefined(block.saved)
  const truncated = Option.exists(block.truncated, Boolean)
  if (full && savedFile) {
    return <FullOutput sessionId={sessionId} blobId={savedFile.id} />
  }
  return (
    <>
      {block.text.length > 0 && <pre className="chat-tool-output">{block.text}</pre>}
      {savedFile && (
        <button type="button" className="chat-tool-open" onClick={() => setFull(true)}>
          {Option.exists(savedFile.truncated, Boolean) ? trUi("Show saved partial output") : trUi("Show full output")}
        </button>
      )}
      {!savedFile && truncated && <p className="chat-tool-note">{trUi("Output truncated.")}</p>}
    </>
  )
}

/** Renders every recorded `ContentBlock` in exact order: text blocks (each with its own saved blob) and clickable file blocks. */
function ContentBlocksView({
  blocks,
  sessionId,
  openBlob,
  command = false,
}: {
  blocks: ReadonlyArray<ContentBlock>
  sessionId: SessionId
  openBlob: (file: StoredFile) => void
  command?: boolean
}) {
  if (blocks.length === 0) return null
  return (
    <>
      {blocks.map((block, index) => {
        if (block._tag === "file") {
          const Icon = block.file.mediaType.startsWith("image/") ? ImageIcon : FileIcon
          const label = storedFileLabel(block.file)
          return (
            <div key={`file-${block.file.id}-${index}`} className="my-1">
              <span className="chat-chip">
                <button type="button" className="chat-chip-open" onClick={() => openBlob(block.file)}>
                  <Icon aria-hidden="true" />
                  <span className="truncate">{label}</span>
                </button>
              </span>
            </div>
          )
        }
        return command
          ? <CommandTextBlock key={`cmd-${index}`} block={block} sessionId={sessionId} />
          : <TextBlockView key={`txt-${index}`} block={block} sessionId={sessionId} />
      })}
    </>
  )
}

function ToolDetailsView({
  call,
  sessionId,
  openFile,
  openBlob,
  tail,
}: {
  call: ToolCallEntry
  sessionId: SessionId
  openFile: (path: string) => void
  openBlob: (file: StoredFile) => void
  tail?: string
}) {
  const trUi = useUiText()
  return Option.match(call.end, {
    onNone: () => (
      <>
        <pre className="chat-tool-output">{prettyInput(call.input)}</pre>
        {tail !== undefined && tail.length > 0 && <pre className="chat-tool-output">{tail}</pre>}
      </>
    ),
    onSome: ({ outcome }) => {
      if (outcome._tag === "failed") {
        const isCommand = Option.exists(outcome.details, (d) => d._tag === "command")
        return (
          <>
            <p className="chat-tool-note">{outcome.message}</p>
            {Option.isSome(outcome.content) && (
              <ContentBlocksView blocks={outcome.content.value} sessionId={sessionId} openBlob={openBlob} command={isCommand} />
            )}
          </>
        )
      }
      if (outcome._tag === "interrupted") {
        const isCommand = Option.exists(outcome.details, (d) => d._tag === "command") || call.name === "shell"
        return (
          <>
            <p className="chat-tool-note">{Option.isSome(call.started) ? trUi("Stopped before it finished.") : trUi("Not run.")}</p>
            {Option.isSome(outcome.content) && (
              <ContentBlocksView blocks={outcome.content.value} sessionId={sessionId} openBlob={openBlob} command={isCommand} />
            )}
          </>
        )
      }

      const details = Option.getOrUndefined(outcome.details)

      if (details?._tag === "command") {
        const hasOutput = outcome.content.some((block) =>
          block._tag === "file" || block.text.length > 0 || Option.isSome(block.saved) || Option.exists(block.truncated, Boolean))
        const note = commandDetailsNote(call, details, hasOutput, sharedUiText(trUi))
        return (
          <>
            {note && <p className="chat-tool-note">{note}</p>}
            <ContentBlocksView blocks={outcome.content} sessionId={sessionId} openBlob={openBlob} command />
          </>
        )
      }

      if (details?._tag === "file_change") {
        return (
          <>
            {details.changes.map((change, index) => {
              const resolved = resolvedFileChange(call, change, index)
              return (
                <div key={`${change.path}-${index}`} className="chat-tool-change">
                  <button type="button" className="chat-tool-open" onClick={() => openFile(change.path)}>
                    {change.path}
                  </button>
                  {Option.isSome(resolved.before) && Option.isSome(resolved.after) ? (
                    <DiffView oldString={resolved.before.value} newString={resolved.after.value} />
                  ) : Option.isSome(resolved.after) ? (
                    <pre className="chat-tool-output">{resolved.after.value}</pre>
                  ) : Option.isSome(resolved.before) ? (
                    <pre className="chat-tool-output">{resolved.before.value}</pre>
                  ) : null}
                </div>
              )
            })}
            <ContentBlocksView blocks={outcome.content} sessionId={sessionId} openBlob={openBlob} />
          </>
        )
      }

      return <ContentBlocksView blocks={outcome.content} sessionId={sessionId} openBlob={openBlob} />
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
  openBlob,
  tail,
  active = false,
  open: controlledOpen,
  onToggle,
}: {
  call: ToolCallEntry
  sessionId: SessionId
  openFile: (path: string) => void
  openBlob: (file: StoredFile) => void
  tail?: string
  active?: boolean
  open?: boolean
  onToggle?: () => void
}) {
  const trUi = useUiText()
  const [localOpen, setLocalOpen] = useState(false)
  const line = toolLine(call, sharedUiText(trUi))
  const running = active || line.tone === "running" || line.tone === "pending"
  const outcome = Option.getOrUndefined(call.end)?.outcome
  const details = outcome?._tag === "completed" ? Option.getOrUndefined(outcome.details) : undefined
  // Listings and patches need their recorded results, not a single file.
  const direct = line.tone === "done" && (
    (line.kind === "read" && !(details?._tag === "file_read" && details.kind === "directory")) ||
    (line.kind === "write" && !(details?._tag === "file_change" && details.changes.length > 1))
  )
  const path = direct ? Option.getOrUndefined(line.path) : undefined
  const open = path === undefined && (controlledOpen ?? localOpen)
  const toggle = onToggle ?? (() => setLocalOpen(value => !value))
  const change = details?._tag === "file_change" ? resolvedFileChange(call, details.changes[0], 0) : undefined
  const counts = change && Option.isSome(change.before) && Option.isSome(change.after)
    ? editLineCounts(change.before.value, change.after.value)
    : undefined
  const target = Option.getOrUndefined(line.target)
  const detail = Option.getOrUndefined(line.detail)
  const failure = outcome?._tag === "failed" ? outcome : undefined
  const hasOutput = failure && Option.exists(failure.content, blocks => blocks.some(block =>
    block._tag === "file" || Option.isSome(block.saved) || (block.text.trim() !== "" && block.text.trim() !== failure.message.trim())))
  const summary = (
    <>
      <ToolIcon line={line} />
      <span className={running ? "chat-tool-label chat-status-shimmer" : "chat-tool-label"}>{line.label}</span>
      {target && <span className="chat-tool-target">{counts ? target.replace(/ \+\d+ −\d+$/, "") : target}</span>}
      {counts && <span className="chat-tool-counts"><span className="chat-diff-added-count">+{counts.added}</span> <span className="chat-diff-removed-count">−{counts.removed}</span></span>}
    </>
  )
  if (failure && !hasOutput) {
    return (
      <div className="chat-tool-line chat-tool-failure" data-tone="error" title={target}>
        {summary}
        <span className="chat-tool-detail">{failure.message}</span>
      </div>
    )
  }
  return (
    <div className="chat-tool">
      <ActivityButton tone={line.tone} title={path ?? target} expanded={path === undefined ? open : undefined}
        onClick={path === undefined ? toggle : () => openFile(path)}>
        {summary}
        {detail && !(open && failure?.message === detail) && <span className="chat-tool-detail">{detail}</span>}
      </ActivityButton>
      {tail !== undefined && tail.length > 0 && !open && <pre className="chat-tool-tail">{tail.split("\n").slice(-6).join("\n")}</pre>}
      {open && <div className="chat-tool-details"><ToolDetailsView call={call} sessionId={sessionId} openFile={openFile} openBlob={openBlob} tail={tail} /></div>}
    </div>
  )
}

import { useState } from "react"
import { Option } from "effect"
import { useAtomValue, Result } from "@effect-atom/atom-react"
import type { BlobId, ContentBlock, SessionId, StoredFile, ToolCallEntry } from "@magnitudedev/sdk"
import { editDiff, editLineCounts, printedOutput, resolvedFileChange, toolLine, useAgentClient, type ToolKind, type ToolLine } from "@magnitudedev/client-common"
import {
  CaretDownIcon,
  CaretRightIcon,
  CheckIcon,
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

const storedFileLabel = (file: StoredFile): string =>
  Option.getOrElse(file.name, () => file.mediaType.startsWith("image/") ? "image" : file.id)

/**
 * A command's text block: its last lines, under a line standing for the ones collapsed above them. Showing all puts
 * them back in place, read from the saved blob when the output was too long to keep.
 */
function CommandTextBlock({ block, sessionId }: { block: Extract<ContentBlock, { _tag: "text" }>; sessionId: SessionId }) {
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
      {!showExpand && truncated && "\n[Output truncated]"}
    </pre>
  )
}

/** One non-command text block, with independent access to its own saved blob when spilled. */
function TextBlockView({ block, sessionId }: { block: Extract<ContentBlock, { _tag: "text" }>; sessionId: SessionId }) {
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
          {Option.exists(savedFile.truncated, Boolean) ? "Show saved partial output" : "Show full output"}
        </button>
      )}
      {!savedFile && truncated && <p className="chat-tool-note">Output truncated.</p>}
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
            <p className="chat-tool-note">{Option.isSome(call.started) ? "Stopped before it finished." : "Not run."}</p>
            {Option.isSome(outcome.content) && (
              <ContentBlocksView blocks={outcome.content.value} sessionId={sessionId} openBlob={openBlob} command={isCommand} />
            )}
          </>
        )
      }

      const details = Option.getOrUndefined(outcome.details)

      if (details?._tag === "command") {
        return <ContentBlocksView blocks={outcome.content} sessionId={sessionId} openBlob={openBlob} command />
      }

      if (details?._tag === "file_change") {
        const multi = details.changes.length > 1
        return (
          <>
            {details.changes.map((change, index) => {
              const resolved = resolvedFileChange(call, change, index)
              return (
                <div key={`${change.path}-${index}`} className="chat-tool-change">
                  {multi && (
                    <button type="button" className="chat-tool-open" onClick={() => openFile(change.path)}>
                      {change.path}
                    </button>
                  )}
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

      return (
        <>
          {details?._tag === "file_read" && details.kind !== "directory" && (
            <button type="button" className="chat-tool-open" onClick={() => openFile(details.path)}>Open {details.path}</button>
          )}
          <ContentBlocksView blocks={outcome.content} sessionId={sessionId} openBlob={openBlob} />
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
  openBlob,
  tail,
  top = false,
  active,
  open: controlledOpen,
  onToggle,
}: {
  call: ToolCallEntry
  sessionId: SessionId
  openFile: (path: string) => void
  openBlob: (file: StoredFile) => void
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
        const resolved = resolvedFileChange(call, d.changes[0], 0)
        return Option.isSome(resolved.before) && Option.isSome(resolved.after)
          ? editLineCounts(resolved.before.value, resolved.after.value)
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
      {open && <div className="chat-tool-details"><ToolDetailsView call={call} sessionId={sessionId} openFile={openFile} openBlob={openBlob} tail={tail} /></div>}
    </div>
  )
}

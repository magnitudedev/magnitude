import { useState } from "react"
import { Option } from "effect"
import { useAtomValue, Result } from "@effect-atom/atom-react"
import type { SessionId, ToolCallEntry, ToolOutputCut } from "@magnitudedev/sdk"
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
function FullOutput({ sessionId, call }: { sessionId: SessionId; call: ToolCallEntry }) {
  const [pages, setPages] = useState(1)
  return <>{Array.from({ length: pages }, (_, index) => (
    <OutputPage key={index} sessionId={sessionId} call={call} offset={index * OUTPUT_PAGE_LINES} last={index === pages - 1} more={() => setPages(pages + 1)} />
  ))}</>
}

function OutputPage({ sessionId, call, offset, last, more }: { sessionId: SessionId; call: ToolCallEntry; offset: number; last: boolean; more: () => void }) {
  const client = useAgentClient()
  const page = useAtomValue(client.Session.ReadToolOutput({ sessionId, callId: call.id, offset, limit: OUTPUT_PAGE_LINES })).result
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

/**
 * A command's output: its last lines, under a line standing for the ones collapsed above them. Showing all puts
 * them back in place, read from the saved file when the output was too long to keep.
 */
function CommandOutput({ output, cut, sessionId, call }: { output: string; cut: ToolOutputCut | undefined; sessionId: SessionId; call: ToolCallEntry }) {
  const [full, setFull] = useState(false)
  const lines = output.split("\n")
  if (full) return cut ? <FullOutput sessionId={sessionId} call={call} /> : <pre className="chat-tool-output chat-tool-output-whole">{output}</pre>
  if (output.length === 0) return null
  const tail = lines.slice(-COMMAND_TAIL_LINES)
  const collapsed = (cut ? cut.totalLines : lines.length) - tail.length
  return (
    <pre className="chat-tool-output chat-tool-output-whole">
      {collapsed > 0 && (
        <button type="button" className="chat-tool-collapsed" onClick={() => setFull(true)}>
          [… {collapsed.toLocaleString()} {collapsed === 1 ? "line" : "lines"} collapsed, show all]
        </button>
      )}
      {tail.join("\n")}
    </pre>
  )
}

function ToolDetails({ call, sessionId, openFile, tail }: { call: ToolCallEntry; sessionId: SessionId; openFile: (path: string) => void; tail?: string }) {
  const [full, setFull] = useState(false)
  return Option.match(call.end, {
    onNone: () => (
      <>
        <pre className="chat-tool-output">{prettyInput(call.input)}</pre>
        {tail !== undefined && tail.length > 0 && <pre className="chat-tool-output">{tail}</pre>}
      </>
    ),
    onSome: ({ result }) => {
      if (result._tag === "error") return <p className="chat-tool-note">{result.message}</p>
      if (result._tag === "interrupted") return <p className="chat-tool-note">{result.started ? "Stopped before it finished." : "Not run."}</p>
      const display = result.display
      const cut = Option.getOrUndefined(result.cut)
      if (display._tag === "shell") {
        return <CommandOutput output={Option.getOrElse(display.output, () => result.preview)} cut={cut} sessionId={sessionId} call={call} />
      }
      const body = (() => {
        switch (display._tag) {
          case "edit":
            return <DiffView oldString={display.oldString} newString={display.newString} />
          case "write":
            return <pre className="chat-tool-output">{display.content}</pre>
          default:
            return <pre className="chat-tool-output">{full ? null : result.preview}</pre>
        }
      })()
      return (
        <>
          {display._tag === "read" && display.kind !== "directory" && (
            <button type="button" className="chat-tool-open" onClick={() => openFile(display.path)}>Open {display.path}</button>
          )}
          {!full && body}
          {cut && !full && <button type="button" className="chat-tool-open" onClick={() => setFull(true)}>Show full output ({cut.totalLines.toLocaleString()} lines)</button>}
          {full && <FullOutput sessionId={sessionId} call={call} />}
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
    const display = Option.flatMap(call.end, ({ result }) => result._tag === "success" ? Option.some(result.display) : Option.none())
    return Option.match(display, { onNone: () => undefined, onSome: (d) => d._tag === "edit" ? editLineCounts(d.oldString, d.newString) : undefined })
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
      {open && <div className="chat-tool-details"><ToolDetails call={call} sessionId={sessionId} openFile={openFile} tail={tail} /></div>}
    </div>
  )
}

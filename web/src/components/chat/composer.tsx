import { useUiText, sharedUiText, translateUi, type UiTranslator } from "../../i18n/draft"
import { useLayoutEffect, useRef, useState, type ReactNode } from "react"
import { flushSync } from "react-dom"
import { Option } from "effect"
import { Atom, type Registry, Result, useAtomValue } from "@effect-atom/atom-react"
import { isViewableImageMediaType, VIEWABLE_IMAGE_MEDIA_TYPES, type ContextUsage, type MentionCandidate, type PendingMessage, type RawMentionOccurrence, type RawMessageUpload, type SessionId, type Skill } from "@magnitudedev/sdk"
import { draftSendable, type PendingUpload, type PreparingUpload, preparingUploads, type SessionDraft, sessionDraft, uploadProblem, useAgentClient } from "@magnitudedev/client-common"
import { ArrowLeftIcon, ArrowsInSimpleIcon, ArrowsOutSimpleIcon, ArrowUpIcon, CircleNotchIcon, FileIcon, FolderIcon, LightningIcon, MagnifyingGlassIcon, PaperPlaneRightIcon, PencilSimpleIcon, PlusIcon, SquareIcon } from "@phosphor-icons/react"
import { Popover } from "@base-ui/react/popover"
import { FolderPicker, choosePath, useNativeOpenPath } from "../folder-picker"
import { Button } from "../ui/button"
import { ActionTooltip } from "../ui/tooltip"
import { contextLabel } from "./shared"
import { composingKey, submitsChatMessage } from "./keyboard"
import { SavedFileChip, userPartsText } from "./transcript"
import { useOpenInPanel } from "../panel/state"
import { matchingSkills, usePickableSkills } from "./skills"
import { appendPosition, insertMention, mentionAtCaret, mentionSegments, mentionsAfterInsert, shiftMentions, skillQueryAt } from "./mentions"
import { MESSAGE_CHARS, clipboardImageFiles, shouldInterceptDrop } from "./paste"

const TEXT_TYPES = /^(text\/|application\/(json|xml|javascript|x-yaml|toml|x-sh))/
const TEXT_EXTENSIONS = /\.(txt|md|markdown|csv|tsv|json|ya?ml|toml|xml|html?|css|js|jsx|ts|tsx|py|rb|go|rs|java|c|h|cpp|hpp|sh|zsh|ini|cfg|log|sql)$/i

const unsearched: Atom.Atom<{ readonly result: Result.Result<{ readonly candidates: ReadonlyArray<MentionCandidate> }, unknown> }> = Atom.make({
  result: Result.initial<{ readonly candidates: ReadonlyArray<MentionCandidate> }, unknown>(),
})

const toBase64 = (buffer: ArrayBuffer) => {
  let binary = ""
  const bytes = new Uint8Array(buffer)
  for (let i = 0; i < bytes.length; i += 0x8000) binary += String.fromCharCode(...bytes.subarray(i, i + 0x8000))
  return btoa(binary)
}

const imageSize = (url: string) => new Promise<{ width: number; height: number }>((resolve) => {
  const image = new Image()
  image.onload = () => resolve({ width: image.naturalWidth, height: image.naturalHeight })
  image.onerror = () => resolve({ width: 0, height: 0 })
  image.src = url
})

/** A chosen or pasted file as an upload: images and text files the model reads directly, anything else saved for its tools. */
export const fileToUpload = async (file: File, pasted = false): Promise<PendingUpload> => {
  const data = toBase64(await file.arrayBuffer())
  const key = `${file.name}:${file.size}:${Date.now()}:${Math.random()}`
  const imageType = VIEWABLE_IMAGE_MEDIA_TYPES.find((type) => type === file.type)
  if (imageType !== undefined) {
    const previewUrl = URL.createObjectURL(file)
    const { width, height } = await imageSize(previewUrl)
    const upload: RawMessageUpload = pasted
      ? { type: "raw_image_clipboard", data, mediaType: imageType, width, height }
      : { type: "raw_image_file", data, filename: file.name, mediaType: imageType, width, height }
    return { key, name: pasted ? "Pasted image" : file.name, upload, previewUrl: Option.some(previewUrl) }
  }
  if ((TEXT_TYPES.test(file.type) || TEXT_EXTENSIONS.test(file.name)) && file.size <= 500 * 1024) {
    return { key, name: file.name, upload: { type: "raw_text_file", data, filename: file.name }, previewUrl: Option.none() }
  }
  return { key, name: file.name, upload: { type: "raw_file", data, filename: file.name, mediaType: file.type || "application/octet-stream" }, previewUrl: Option.none() }
}

/** Stops waiting for a file being read, which then does not join the draft. */
export const removePreparing = (registry: Registry.Registry, id: SessionId | null, item: PreparingUpload) =>
  registry.update(preparingUploads(id), (items) => items.filter((other) => other !== item))

/**
 * Adds files to a conversation's draft. Each is listed as being read until it joins, so the message waits for it;
 * one the user removes meanwhile does not join.
 */
export const attachFiles = async (registry: Registry.Registry, id: SessionId | null, files: FileList | ReadonlyArray<File>, pasted: boolean, notify: (text: string) => void, trUi: UiTranslator = (source, params) => translateUi("en", source, params)) => {
  const draft = sessionDraft(id)
  const preparing = preparingUploads(id)
  const reading = [...files].flatMap((file) => {
    const problem = uploadProblem([...registry.get(draft).uploads, ...registry.get(preparing)], { name: pasted ? trUi("The pasted image") : file.name, size: file.size, image: isViewableImageMediaType(file.type) }, sharedUiText(trUi))
    if (Option.isSome(problem)) {
      notify(problem.value)
      return []
    }
    const item: PreparingUpload = { key: `${Date.now()}-${Math.random()}`, name: pasted ? "Pasted image" : file.name, size: file.size, pasted }
    registry.set(preparing, [...registry.get(preparing), item])
    return [{ file, item }]
  })
  // Read side by side, so one that never ends holds up only itself.
  await Promise.all(reading.map(async ({ file, item }, index) => {
    // A dropped folder arrives as a File that cannot be read; the files beside it are still added.
    const upload = await fileToUpload(file, pasted).catch(() => undefined)
    if (!registry.get(preparing).includes(item)) {
      if (upload !== undefined && Option.isSome(upload.previewUrl)) URL.revokeObjectURL(upload.previewUrl.value)
      return
    }
    if (upload === undefined) notify(trUi("{name} could not be added. To include a folder, use + and choose it.", { name: file.name }))
    else {
      // Files chosen together keep the order they were chosen in, whichever is read first.
      const uploads = registry.get(draft).uploads
      const later = uploads.findIndex((other) => reading.slice(index + 1).some((next) => next.item.key === other.key))
      registry.set(draft, { ...registry.get(draft), uploads: uploads.toSpliced(later === -1 ? uploads.length : later, 0, { ...upload, key: item.key }) })
    }
    removePreparing(registry, id, item)
  }))
}

/** The conversation's draft if it can be sent as it is now, which may be newer than what was last rendered. */
export const draftToSend = (registry: Registry.Registry, id: SessionId | null): SessionDraft | undefined => {
  const draft = registry.get(sessionDraft(id))
  return draftSendable(draft, registry.get(preparingUploads(id))) ? draft : undefined
}

/** The `@query` the caret is in, if any: an @ at the start or after a space, then no spaces. */
/**
 * The mention being typed before the caret: an `@` at the start of a word and what follows it. It may span
 * spaces, since file names often have them; the menu shows only while something matches, so prose after
 * an `@` shows nothing.
 */
const mentionAt = (text: string, caret: number, taken: ReadonlyArray<RawMentionOccurrence>) => {
  const before = text.slice(0, caret)
  const match = /(^|\s)@((?:[^\s@][^\n@]{0,79})?)$/.exec(before)
  if (match === null) return undefined
  const start = caret - match[2]!.length - 1
  return taken.some((occurrence) => occurrence.placement._tag === "inline" && occurrence.placement.start === start)
    ? undefined
    : { start, query: match[2]! }
}

export function ContextRing({ context, compacting }: { context: ContextUsage; compacting: boolean }) {
  const trUi = useUiText()
  const limit = Option.getOrUndefined(context.limit)
  const fraction = limit ? Math.min(1, context.used / limit) : 0
  const radius = 7
  const circumference = 2 * Math.PI * radius
  const label = limit
    ? trUi("{used} of {limit}{detail}", { used: contextLabel(context.used), limit: contextLabel(limit), detail: compacting ? trUi(" · compacting") : "" })
    : contextLabel(context.used)
  return (
    <ActionTooltip
      label={label}
      trigger={
        <span role="img" aria-label={trUi("Context used: {label}", { label })} className="chat-context-ring" data-compacting={compacting}>
          <svg viewBox="0 0 18 18" width="18" height="18">
            <circle cx="9" cy="9" r={radius} className="chat-context-track" />
            <circle
              cx="9" cy="9" r={radius}
              className="chat-context-fill"
              data-level={fraction > 0.85 ? "high" : fraction > 0.6 ? "mid" : "low"}
              strokeDasharray={`${circumference * fraction} ${circumference}`}
              transform="rotate(-90 9 9)"
            />
          </svg>
        </span>
      }
    />
  )
}

function PendingRow({
  message,
  running,
  onSendNow,
  onEdit,
}: {
  message: PendingMessage
  running: boolean
  onSendNow: () => Promise<boolean>
  onEdit: () => Promise<boolean>
}) {
  const trUi = useUiText()
  // One withdrawal per queued message: Edit again would return its text a second time.
  const [state, setState] = useState<"idle" | "sending" | "withdrawing">("idle")
  const acting = state === "withdrawing" || (state === "sending" && running)
  const rawText = userPartsText(message.parts)
  const fileCount = message.parts.filter((part) => part._tag === "file").length
  const text = rawText.length > 0 ? rawText : fileCount > 0 ? trUi(fileCount === 1 ? "{count} attachment" : "{count} attachments", { count: fileCount }) : ""
  return (
    <div className="chat-pending-row">
      <span className="chat-pending-text" title={rawText}>{text.replace(/\s+/g, " ")}</span>
      {running && (
        <ActionTooltip label={trUi("Send now")} trigger={
          <button
            type="button"
            aria-label={trUi("Send now")}
            className="chat-pending-action"
            disabled={acting}
            onClick={() => {
              if (acting) return
              setState("sending")
              void onSendNow().then((ok) => { if (!ok) setState("idle") })
            }}
          ><PaperPlaneRightIcon /></button>
        } />
      )}
      <ActionTooltip label={trUi("Edit")} trigger={
        <button
          type="button"
          aria-label={trUi("Edit queued message")}
          className="chat-pending-action"
          disabled={acting}
          onClick={() => {
            if (acting) return
            setState("withdrawing")
            void onEdit().then((ok) => { if (!ok) setState("idle") })
          }}
        ><PencilSimpleIcon /></button>
      } />
    </div>
  )
}

export function Composer({
  cwd,
  draft,
  setDraft,
  preparing,
  onRemovePreparing,
  onAttach,
  pending,
  running,
  canSend,
  sending,
  stopping,
  onSubmit,
  onStop,
  onSendNow,
  onEditPending,
  context,
  compacting,
  permissions,
  controls,
  inputRef,
  notify,
  expanded = false,
  onToggleExpanded,
}: {
  cwd: string
  draft: SessionDraft
  setDraft: (next: SessionDraft | ((current: SessionDraft) => SessionDraft)) => void
  preparing: ReadonlyArray<PreparingUpload>
  onRemovePreparing: (item: PreparingUpload) => void
  onAttach: (files: FileList | ReadonlyArray<File>, pasted: boolean) => void
  pending: ReadonlyArray<PendingMessage>
  running: boolean
  canSend: boolean
  sending: boolean
  stopping: boolean
  onSubmit: () => void
  onStop: () => void
  onSendNow: (message: PendingMessage) => Promise<boolean>
  onEditPending: (message: PendingMessage) => Promise<boolean>
  context: ContextUsage | undefined
  compacting: boolean
  permissions: ReactNode
  controls: ReactNode
  inputRef: React.RefObject<HTMLTextAreaElement | null>
  notify: (text: string) => void
  expanded?: boolean
  onToggleExpanded?: () => void
}) {
  const trUi = useUiText()
  const client = useAgentClient()
  const files = useRef<HTMLInputElement>(null)
  const [mention, setMention] = useState<{ start: number; query: string } | undefined>(undefined)
  const [skillQuery, setSkillQuery] = useState<{ start: number; query: string } | undefined>(undefined)
  const [highlight, setHighlight] = useState(0)
  const skills = usePickableSkills(skillQuery !== undefined)
  const skillOptions: ReadonlyArray<Skill> = skillQuery === undefined ? [] : matchingSkills(skills, skillQuery.query).slice(0, 8)
  const backdrop = useRef<HTMLDivElement>(null)
  const [dragging, setDragging] = useState(false)
  const [grown, setGrown] = useState(false)
  const openInPanel = useOpenInPanel()
  const candidatesResult = useAtomValue(
    mention !== undefined
      ? client.Files.SearchMentions({ cwd, query: mention.query, limit: 40, visibleLimit: 8, includeRecent: true })
      : unsearched,
  ).result
  const candidates: ReadonlyArray<MentionCandidate> = mention !== undefined && Result.isSuccess(candidatesResult) ? candidatesResult.value.candidates.slice(0, 8) : []

  // The new text is committed before the caret moves, in the same event, so nothing typed next lands where the
  // re-render would have left the caret.
  const commitDraft = (next: Pick<SessionDraft, "text" | "mentions">, caret: number) => {
    flushSync(() => {
      setDraft((current) => ({ ...current, ...next }))
      setMention(undefined)
      setSkillQuery(undefined)
    })
    const node = inputRef.current
    if (node) {
      node.focus()
      node.setSelectionRange(caret, caret)
    }
  }

  const choose = (candidate: MentionCandidate) => {
    if (mention === undefined) return
    const inserted = insertMention(draft.text, mention.start, mention.start + 1 + mention.query.length, {
      occurrenceId: `${Date.now()}-${Math.random()}`,
      attachment: candidate.kind === "directory" ? { type: "mention_directory", path: candidate.path } : { type: "mention_file", path: candidate.path },
    })
    commitDraft({ text: inserted.text, mentions: [...shiftMentions(draft.text, inserted.text, draft.mentions), inserted.mention] }, inserted.caret)
  }

  /** Completes a directory candidate as `@Folder/` and keeps the menu open to search inside it. */
  const drillDirectory = (candidate: MentionCandidate) => {
    if (mention === undefined) return
    const path = candidate.path.endsWith("/") ? candidate.path : `${candidate.path}/`
    const end = mention.start + 1 + mention.query.length
    const nextText = `${draft.text.slice(0, mention.start)}@${path}${draft.text.slice(end)}`
    const caret = mention.start + 1 + path.length
    const nextMentions = shiftMentions(draft.text, nextText, draft.mentions)
    flushSync(() => {
      setDraft((current) => ({ ...current, text: nextText, mentions: nextMentions }))
      setMention({ start: mention.start, query: path })
      setHighlight(0)
    })
    const node = inputRef.current
    if (node) {
      node.focus()
      node.setSelectionRange(caret, caret)
    }
  }

  // Paths chosen with the + menu join the message as mentions at the caret, as typing @ and picking them does.
  const mentionPaths = (paths: ReadonlyArray<string>, kind: "file" | "directory") => {
    const node = inputRef.current
    const caret = node?.selectionStart ?? draft.text.length
    const before = draft.text.slice(0, caret)
    const lead = before.length > 0 && !/\s$/.test(before) ? " " : ""
    let text = before + lead
    const occurrences: RawMentionOccurrence[] = []
    for (const path of paths) {
      const inserted = `@${path} `
      occurrences.push({
        occurrenceId: `${Date.now()}-${Math.random()}`,
        attachment: kind === "directory" ? { type: "mention_directory", path } : { type: "mention_file", path },
        placement: { _tag: "inline", start: text.length, end: text.length + inserted.length - 1 },
      })
      text += inserted
    }
    commitDraft({ text: text + draft.text.slice(caret), mentions: [...mentionsAfterInsert(draft.mentions, caret, text.length - caret), ...occurrences] }, text.length)
  }

  // A skill picked after typing $ takes the place of what was typed; one picked from the + menu goes after the text.
  const chooseSkill = (skill: Skill) => {
    const occurrence = { occurrenceId: `${Date.now()}-${Math.random()}`, attachment: { type: "mention_skill" as const, path: skill.path, name: skill.name } }
    const typed = skillQuery
    const base = typed === undefined ? appendPosition(draft.text) : { text: draft.text, at: typed.start }
    const inserted = insertMention(base.text, base.at, typed === undefined ? base.at : typed.start + 1 + typed.query.length, occurrence)
    commitDraft({ text: inserted.text, mentions: [...shiftMentions(draft.text, inserted.text, draft.mentions), inserted.mention] }, inserted.caret)
  }

  // Auto-grow the textarea cleanly to fit content in normal mode, and fill the pane in expanded mode.
  useLayoutEffect(() => {
    const node = inputRef.current
    if (!node) return
    const sync = () => {
      if (expanded) {
        node.style.height = ""
      } else {
        node.style.height = "auto"
        const base = parseFloat(getComputedStyle(node).minHeight) || 56
        const height = node.scrollHeight
        node.style.height = `${height}px`
        setGrown(height > base + 2)
      }
      if (backdrop.current) backdrop.current.scrollTop = node.scrollTop
    }
    sync()
    if (typeof ResizeObserver === "undefined") return
    const observer = new ResizeObserver(sync)
    observer.observe(node)
    return () => observer.disconnect()
  }, [draft.text, expanded, inputRef])

  return (
    <div className="chat-composer-stack" data-expanded={expanded || undefined}>
      {pending.length > 0 && (
        <div className="chat-pending" aria-label={trUi("Queued messages")}>
          {pending.map((message) => (
            <PendingRow key={message.id} message={message} running={running} onSendNow={() => onSendNow(message)} onEdit={() => onEditPending(message)} />
          ))}
        </div>
      )}
      <form
        onSubmit={(event) => {
          event.preventDefault()
          onSubmit()
        }}
        onDragOver={(event) => {
          if (event.dataTransfer.types.includes("Files")) {
            event.preventDefault()
            setDragging(true)
          }
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(event) => {
          setDragging(false)
          if (shouldInterceptDrop(event.dataTransfer)) {
            event.preventDefault()
            onAttach(event.dataTransfer.files, false)
          }
        }}
        data-dragging={dragging}
        data-attached={pending.length > 0}
        data-expanded={expanded || undefined}
        className="chat-composer rounded-xl border border-slate-300 bg-white p-3 transition-colors dark:border-slate-700 dark:bg-slate-850"
      >
        {(draft.uploads.length > 0 || draft.saved.length > 0 || preparing.length > 0) && (
          <div className="mb-2 flex flex-wrap gap-1.5">
            {draft.saved.map((file, index) => (
              <SavedFileChip key={`saved-${file.id}-${index}`} file={file} onRemove={() => setDraft((current) => ({ ...current, saved: current.saved.filter((_, i) => i !== index) }))} />
            ))}
            {draft.uploads.map((upload) => (
              <span key={upload.key} className="chat-chip">
                <span className="chat-chip-open">
                  {Option.match(upload.previewUrl, {
                    onNone: () => <FileIcon aria-hidden="true" />,
                    onSome: (url) => <img src={url} alt="" className="chat-chip-thumb" />,
                  })}
                  <span className="truncate">{upload.upload.type === "raw_image_clipboard" ? trUi("Pasted image") : upload.name}</span>
                </span>
                <button type="button" aria-label={trUi("Remove {name}", { name: upload.upload.type === "raw_image_clipboard" ? trUi("Pasted image") : upload.name })} className="chat-chip-remove" onClick={() => setDraft((current) => ({ ...current, uploads: current.uploads.filter((item) => item.key !== upload.key) }))}>×</button>
              </span>
            ))}
            {preparing.map((item) => (
              <span key={item.key} className="chat-chip" aria-busy="true">
                <span className="chat-chip-open">
                  <CircleNotchIcon aria-hidden="true" className="shrink-0 motion-safe:animate-spin" />
                  <span className="truncate">{item.pasted ? trUi("Pasted image") : item.name}</span>
                </span>
                <button type="button" aria-label={trUi("Remove {name}", { name: item.pasted ? trUi("Pasted image") : item.name })} className="chat-chip-remove" onClick={() => onRemovePreparing(item)}>×</button>
              </span>
            ))}
          </div>
        )}
        <div className="chat-composer-input-row">
          <div className="chat-composer-input-wrap">
          {skillOptions.length > 0 && (
            <div role="listbox" aria-label={trUi("Skills")} className="chat-mention-menu">
              {skillOptions.map((skill, index) => (
                <button
                  key={skill.id}
                  type="button"
                  role="option"
                  aria-selected={index === highlight}
                  className="chat-mention-option chat-skill-option"
                  onMouseDown={(event) => {
                    event.preventDefault()
                    chooseSkill(skill)
                  }}
                >
                  <LightningIcon aria-hidden="true" />
                  <span className="chat-skill-text"><span className="truncate">{skill.name}</span><span className="chat-skill-description truncate">{skill.description}</span></span>
                </button>
              ))}
            </div>
          )}
          {mention !== undefined && candidates.length > 0 && (
            <div role="listbox" aria-label={trUi("Files")} className="chat-mention-menu">
              {candidates.map((candidate, index) => (
                <button
                  key={candidate.path}
                  type="button"
                  role="option"
                  aria-selected={index === highlight}
                  className="chat-mention-option"
                  onMouseDown={(event) => {
                    event.preventDefault()
                    choose(candidate)
                  }}
                >
                  {candidate.kind === "directory" ? <FolderIcon aria-hidden="true" /> : <FileIcon aria-hidden="true" />}
                  <span className="truncate">{candidate.path}</span>
                </button>
              ))}
            </div>
          )}
          <div ref={backdrop} aria-hidden="true" className="chat-input-backdrop p-1 text-sm leading-6">
            {mentionSegments(draft.text, draft.mentions).map((segment, index) => segment.mention
              ? <span key={segment.mention.occurrenceId} className="chat-input-mention" data-kind={segment.mention.attachment.type === "mention_skill" ? "skill" : "file"}>{segment.text}</span>
              : <span key={`text-${index}`}>{segment.text}</span>)}
            {"\u200b"}
          </div>
          <textarea
            ref={inputRef}
            autoFocus
            rows={2}
            maxLength={MESSAGE_CHARS}
            aria-label={trUi("Message")}
            placeholder={running ? trUi("Add to the conversation…") : trUi("Ask Magnitude to do something…")}
            value={draft.text}
            onChange={(event) => {
              const text = event.target.value
              const mentions = shiftMentions(draft.text, text, draft.mentions)
              // A file may have joined the draft since this render.
              setDraft((current) => ({ ...current, text, mentions }))
              setMention(mentionAt(text, event.target.selectionStart, mentions))
              setSkillQuery(skillQueryAt(text, event.target.selectionStart, mentions))
              setHighlight(0)
            }}
            onScroll={(event) => { if (backdrop.current) backdrop.current.scrollTop = event.currentTarget.scrollTop }}
            onPaste={(event) => {
              // Office copies text with a picture of it beside; text that comes with a picture is pasted as text.
              const images = clipboardImageFiles(event.clipboardData)
              const pasted = event.clipboardData.getData("text/plain")
              // The message box holds at most MESSAGE_CHARS, and would silently drop the rest of a long log.
              const replaced = event.currentTarget.selectionEnd - event.currentTarget.selectionStart
              if (draft.text.length - replaced + pasted.length > MESSAGE_CHARS) {
                event.preventDefault()
                notify(trUi("That text is too long to paste into a message. Save it to a file and attach the file instead."))
                return
              }
              if (pasted.length > 0) return
              if (images.length > 0) {
                event.preventDefault()
                onAttach(images, true)
              }
            }}
            onKeyDown={(event) => {
              if (composingKey(event.nativeEvent.isComposing, event.keyCode)) return
              // A chip goes whole: Backspace after it or Delete before it removes the mention and its space.
              const node = event.currentTarget
              if ((event.key === "Backspace" || event.key === "Delete") && node.selectionStart === node.selectionEnd) {
                const hit = mentionAtCaret(draft.text, draft.mentions, node.selectionStart, event.key)
                if (hit !== undefined) {
                  event.preventDefault()
                  const text = draft.text.slice(0, hit.from) + draft.text.slice(hit.to)
                  const others = draft.mentions.filter((occurrence) => occurrence.occurrenceId !== hit.occurrence.occurrenceId)
                  commitDraft({ text, mentions: shiftMentions(draft.text, text, others) }, hit.from)
                  return
                }
              }
              if (skillOptions.length > 0) {
                if (event.key === "ArrowDown") { event.preventDefault(); setHighlight((highlight + 1) % skillOptions.length); return }
                if (event.key === "ArrowUp") { event.preventDefault(); setHighlight((highlight + skillOptions.length - 1) % skillOptions.length); return }
                if (event.key === "Enter" || event.key === "Tab") { event.preventDefault(); chooseSkill(skillOptions[Math.min(highlight, skillOptions.length - 1)]!); return }
                if (event.key === "Escape") { event.preventDefault(); setSkillQuery(undefined); return }
              }
              if (mention !== undefined && candidates.length > 0) {
                const selected = candidates[Math.min(highlight, candidates.length - 1)]!
                if (event.key === "ArrowDown") { event.preventDefault(); setHighlight((highlight + 1) % candidates.length); return }
                if (event.key === "ArrowUp") { event.preventDefault(); setHighlight((highlight + candidates.length - 1) % candidates.length); return }
                if (event.key === "Tab" && selected.kind === "directory") { event.preventDefault(); drillDirectory(selected); return }
                if (event.key === "Enter" || event.key === "Tab") { event.preventDefault(); choose(selected); return }
                if (event.key === "Escape") { event.preventDefault(); setMention(undefined); return }
              }
              if (onToggleExpanded && (event.metaKey || event.ctrlKey) && event.shiftKey && event.key.toLowerCase() === "e") {
                event.preventDefault()
                onToggleExpanded()
                return
              }
              if (expanded && onToggleExpanded && event.key === "Escape") {
                event.preventDefault()
                onToggleExpanded()
                return
              }
              if (submitsChatMessage(event.key, event.shiftKey, event.nativeEvent.isComposing, event.keyCode)) {
                event.preventDefault()
                onSubmit()
              }
            }}
            className="chat-input relative block w-full resize-none bg-transparent p-1 text-sm leading-6 outline-none dark:placeholder:text-slate-500"
          />
          </div>
          {onToggleExpanded && (expanded || grown) && (
            <ActionTooltip
              side="top"
              label={expanded ? trUi("Collapse editor (Esc)") : trUi("Expand editor")}
              trigger={
                <button
                  type="button"
                  className="chat-composer-expand"
                  aria-label={expanded ? trUi("Collapse prompt editor") : trUi("Expand prompt editor")}
                  aria-expanded={expanded}
                  onClick={() => {
                    onToggleExpanded()
                    inputRef.current?.focus()
                  }}
                >
                  {expanded ? <ArrowsInSimpleIcon size={15} /> : <ArrowsOutSimpleIcon size={15} />}
                </button>
              }
            />
          )}
        </div>
        <div className="mt-3 flex items-end justify-between gap-2">
          <div className="flex shrink-0 items-center">
            <input ref={files} type="file" multiple hidden onChange={(event) => {
              if (event.target.files) onAttach(event.target.files, false)
              event.target.value = ""
            }} />
            <AddMenu cwd={cwd} input={inputRef} onSkill={chooseSkill} onFiles={(paths) => mentionPaths(paths, "file")} onFolder={(path) => mentionPaths([path], "directory")} onUpload={() => files.current?.click()} />
            {permissions}
          </div>
          <div className="flex min-w-0 items-center justify-end gap-1">
            {context !== undefined && <ContextRing context={context} compacting={compacting} />}
            <div className="mr-2 flex min-w-0 items-center overflow-hidden">{controls}</div>
          {/* A running turn can always be stopped, also while a message to queue is being written. */}
          {running && (
            <Button type="button" size="icon" className="shrink-0" variant={canSend ? "outline" : "default"} aria-label={trUi("Stop")} disabled={stopping}
              onClick={() => { onStop(); inputRef.current?.focus() }}>
              <SquareIcon weight="fill" />
            </Button>
          )}
          {(!running || canSend) && (
            <Button type="submit" size="icon" className={running ? "ml-1 shrink-0" : "shrink-0"} aria-label={running ? trUi("Queue message") : trUi("Send message")} disabled={!canSend}>
              {sending ? <CircleNotchIcon className="motion-safe:animate-spin" /> : <ArrowUpIcon weight="bold" />}
            </Button>
          )}
          </div>
        </div>
      </form>
    </div>
  )
}

/**
 * The composer's + menu: files or a folder chosen with the system's own dialog join the message as mentions, and a
 * skill chosen from its list joins it as instructions. A browser has no dialog for the computer running Magnitude,
 * so it uploads files from this device and browses that computer's folders in the app.
 */
function AddMenu({ cwd, onSkill, onFiles, onFolder, onUpload, input }: { cwd: string; onSkill: (skill: Skill) => void; onFiles: (paths: ReadonlyArray<string>) => void; onFolder: (path: string) => void; onUpload: () => void; input: React.RefObject<HTMLTextAreaElement | null> }) {
  const trUi = useUiText()
  const native = useNativeOpenPath()
  const [open, setOpen] = useState(false)
  const [choosingSkill, setChoosingSkill] = useState(false)
  const [query, setQuery] = useState("")
  const [browsing, setBrowsing] = useState(false)
  const skills = usePickableSkills(choosingSkill)
  const shown = matchingSkills(skills, query)
  const changeOpen = (next: boolean) => {
    setOpen(next)
    if (!next) {
      setChoosingSkill(false)
      setQuery("")
    }
  }
  const chooseFiles = () => {
    changeOpen(false)
    onUpload()
  }
  const browseFolder = choosePath(native, { title: trUi("Add a folder"), defaultPath: Option.some(cwd) }, onFolder, () => setBrowsing(true))
  const chooseFolder = () => {
    changeOpen(false)
    browseFolder()
  }
  return <>
    <Popover.Root open={open} onOpenChange={changeOpen}>
      <ActionTooltip label={trUi("Add files, a folder or a skill")} trigger={<Popover.Trigger aria-label={trUi("Add files, a folder or a skill")} className="chat-composer-icon"><PlusIcon /></Popover.Trigger>} />
      <Popover.Portal>
        <Popover.Positioner side="top" align="start" sideOffset={6} className="isolate z-50">
          <Popover.Popup finalFocus={input} className={choosingSkill ? "chat-popover w-80" : "chat-popover w-48"}>
            {choosingSkill ? (
              <>
                <div className="chat-skill-search">
                  <button type="button" aria-label={trUi("Back")} className="chat-skill-back" onClick={() => { setChoosingSkill(false); setQuery("") }}><ArrowLeftIcon /></button>
                  <MagnifyingGlassIcon aria-hidden="true" className="size-4 shrink-0 opacity-60" />
                  <input autoFocus type="search" aria-label={trUi("Search skills")} placeholder={trUi("Search skills")} value={query} onChange={(event) => setQuery(event.target.value)}
                    onKeyDown={(event) => {
                      if (composingKey(event.nativeEvent.isComposing, event.keyCode)) { event.stopPropagation(); return }
                      if (event.key === "Enter" && shown[0]) { event.preventDefault(); onSkill(shown[0]); changeOpen(false) }
                    }} />
                </div>
                <div className="chat-popover-list" role="listbox" aria-label={trUi("Skills")}>
                  {shown.map((skill) => (
                    <button key={skill.id} type="button" role="option" aria-selected={false} onClick={() => { onSkill(skill); changeOpen(false) }}>
                      <span className="chat-popover-row"><LightningIcon className="size-4 shrink-0" /><span className="truncate">{skill.name}</span></span>
                      <span className="chat-skill-description">{skill.description}</span>
                    </button>
                  ))}
                  {shown.length === 0 && <p className="chat-skill-empty">{skills.length === 0 ? trUi("No skills yet. Add them in Settings, under Skills.") : trUi("No skills match.")}</p>}
                </div>
              </>
            ) : (
              <div className="chat-popover-list">
                <button type="button" onClick={chooseFiles}><span className="chat-popover-row"><FileIcon className="size-4 shrink-0" />{trUi("Add files")}</span></button>
                <button type="button" onClick={chooseFolder}><span className="chat-popover-row"><FolderIcon className="size-4 shrink-0" />{trUi("Add a folder")}</span></button>
                <button type="button" onClick={() => setChoosingSkill(true)}><span className="chat-popover-row"><LightningIcon className="size-4 shrink-0" />{trUi("Use a skill")}</span></button>
              </div>
            )}
          </Popover.Popup>
        </Popover.Positioner>
      </Popover.Portal>
    </Popover.Root>
    <FolderPicker open={browsing} onOpenChange={setBrowsing} initialPath={Option.some(cwd)} title={trUi("Add a folder")} description={trUi("Choose a folder on the computer running Magnitude to mention in your message.")} confirmLabel={trUi("Add folder")} onChoose={onFolder} />
  </>
}

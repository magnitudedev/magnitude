import { isUtf8 } from "node:buffer"
import { FileSystem } from "@effect/platform/FileSystem"
import { Path } from "@effect/platform/Path"
import { Effect, Option, type ParseResult, Schema } from "effect"
import * as Native from "@magnitudedev/icn-protocol/schemas"
import { MAX_IMAGE_FILE_UPLOAD_BYTES, MAX_TEXT_FILE_UPLOAD_BYTES } from "@magnitudedev/acn-protocol/schemas/attachments"
import type {
  ContentBlock,
  GenerationParams,
  StoredFile,
  ToolCallOutcome,
  UserPart,
} from "@magnitudedev/acn-protocol/schemas/agent-event"
import type { ToolDetails } from "@magnitudedev/acn-protocol/schemas/tool-display"
import type { ServingModelId } from "@magnitudedev/acn-protocol/schemas/serving-usage"
import { blobFilePath } from "./blobs"
import type { AgentModelCapabilities } from "./capabilities"
import {
  estimatedPreparedImageBytes,
  exceedsDecodedImageCapacity,
  exceedsImageDimensions,
  isViewableImageMediaType,
  MAX_REQUEST_PREPARED_IMAGE_BYTES,
  UNKNOWN_IMAGE_PREPARED_BYTES,
  viewableImageInfo,
} from "./images"
import {
  buildSystemPrompt,
  EMPTY_AGENT_PROMPT_SETTINGS,
  environmentMessage,
  type HostContext,
  skillsNote,
  SUMMARY_PREAMBLE,
} from "./prompt"
import { modeAtCompactionCut, visibleEntries, type WindowEntry, type WindowState } from "./projections/window"
import type { EphemeralSkillsState } from "./services"
import { toolkit, toolNames } from "./tools"
import { renderSkillSnapshot } from "./tools/skill"

// Deterministic request renderer: renders `WindowState` + frozen live ambients (`HostContext`,
// `AgentModelCapabilities`, `EphemeralSkillsState`, tool definitions) into `ChatCompletionRequest`.
// Zero baked prompt prose in `events.sqlite`; zero disk reads on replay (blobs are only read lazily
// here for active uncompacted entries).

type Part = Native.ChatContentPartRequestEncoded
type Message = Native.ChatMessageRequestEncoded

const offeredTools = (rendered: string) =>
  JSON.parse(rendered) as ReadonlyArray<{ readonly function: { readonly name: string } }>

export interface RequestInput {
  readonly host: HostContext
  readonly toolsJson: string
  readonly systemPrompt?: string
  readonly model: ServingModelId
  readonly capabilities: AgentModelCapabilities
  readonly params: GenerationParams
  readonly window: WindowState
  readonly skills?: EphemeralSkillsState
  readonly sessionDirectory: string
  readonly extra: ReadonlyArray<Message>
  readonly tools: boolean
}

export { estimatedPreparedImageBytes, MAX_REQUEST_PREPARED_IMAGE_BYTES } from "./images"

const MAX_IMAGES = 16
const IMAGES_AFTER_DROP = 8
/**
 * Cap total raw image bytes carried in a single inference request (~26.7 MiB base64) so the
 * JSON body stays safely beneath `magnitude-inference`'s 32 MiB `MAX_HTTP_BODY_BYTES` ceiling.
 */
export const MAX_REQUEST_IMAGE_BYTES = 20 * 1024 * 1024

/** How many of the oldest images are shown only by their anchor line: dropped in batches, so the cache moves rarely. */
export const droppedImages = (total: number) => total <= MAX_IMAGES ? 0 : IMAGES_AFTER_DROP * Math.floor((total - (IMAGES_AFTER_DROP + 1)) / IMAGES_AFTER_DROP)

const preparedBytesOf = (image: StoredFile): number =>
  Option.isSome(image.width) && Option.isSome(image.height)
    ? estimatedPreparedImageBytes(image.width.value, image.height.value)
    : UNKNOWN_IMAGE_PREPARED_BYTES

const undecodableImage = (image: StoredFile): boolean =>
  image.bytes <= 0
  || image.bytes > MAX_IMAGE_FILE_UPLOAD_BYTES
  || (Option.isSome(image.width) && Option.isSome(image.height)
    && (exceedsImageDimensions(image.width.value, image.height.value)
      || exceedsDecodedImageCapacity(image.width.value, image.height.value)))

/**
 * Selects images to omit: filters out ineligible images first (exceeding per-image limits or failing
 * header validation), then applies count (`MAX_IMAGES`), raw byte (`MAX_REQUEST_IMAGE_BYTES`), and
 * prepared pixel tensor (`MAX_REQUEST_PREPARED_IMAGE_BYTES`) budgets only to the remaining eligible
 * images so invalid attachments never evict valid ones. Always preserves at least the newest eligible
 * image when it fits per-image limits.
 */
export const droppedImageIds = (
  images: ReadonlyArray<StoredFile>,
  ineligibleIds?: ReadonlySet<StoredFile["id"]>,
): ReadonlySet<StoredFile["id"]> => {
  const dropped = new Set<StoredFile["id"]>()
  const eligible: Array<StoredFile> = []
  for (const image of images) {
    if (undecodableImage(image) || ineligibleIds?.has(image.id)) {
      dropped.add(image.id)
    } else {
      eligible.push(image)
    }
  }
  let dropCount = droppedImages(eligible.length)
  let totalBytes = 0
  let totalPreparedBytes = 0
  let keptCount = 0
  for (let i = eligible.length - 1; i >= dropCount; i -= 1) {
    const next = eligible[i]!
    const preparedBytes = preparedBytesOf(next)
    const exceedsRaw = totalBytes + next.bytes > MAX_REQUEST_IMAGE_BYTES
    const exceedsPrepared = totalPreparedBytes + preparedBytes > MAX_REQUEST_PREPARED_IMAGE_BYTES
    if ((exceedsRaw || exceedsPrepared) && keptCount > 0) {
      dropCount = i + 1
      break
    }
    totalBytes += next.bytes
    totalPreparedBytes += preparedBytes
    keptCount += 1
  }
  for (let i = 0; i < dropCount; i += 1) {
    dropped.add(eligible[i]!.id)
  }
  return dropped
}

const field = <K extends string, A>(key: K, value: Option.Option<A>) =>
  Option.match(value, { onNone: () => ({}), onSome: (present) => ({ [key]: present }) as { readonly [P in K]: A } })

const allowed = toolNames(toolkit.filter(tool => tool.readOnly))
const blocked = toolNames(toolkit.filter(tool => !tool.readOnly))
const modeReminder = (mode: "full" | "read_only", transition = true) => reminder(mode === "full"
  ? `Read-only mode is now disabled. You may use ${blocked} again.`
  : `Read-only mode is ${transition ? "now " : ""}enabled. Do not call ${blocked}; only ${allowed} are allowed.`)

const reminder = (text: string) => `<system-reminder>\n${text}\n</system-reminder>`

const isImageFile = (file: StoredFile) => isViewableImageMediaType(file.mediaType)

const imagesFromBlocks = (blocks: ReadonlyArray<ContentBlock>): ReadonlyArray<StoredFile> =>
  blocks.flatMap((block) => (block._tag === "file" && isImageFile(block.file) ? [block.file] : []))

const imagesOfEntry = (entry: WindowEntry): ReadonlyArray<StoredFile> => {
  switch (entry._tag) {
    case "user":
      return entry.parts.flatMap((part) => {
        if (part._tag === "file" && isImageFile(part.file)) return [part.file]
        if (part._tag === "file_mention" && Option.isSome(part.snapshot)) {
          return imagesFromBlocks(part.snapshot.value.content)
        }
        return []
      })
    case "tool": {
      const blocks = entry.outcome._tag === "completed"
        ? entry.outcome.content
        : Option.getOrElse(entry.outcome.content, () => [] as ReadonlyArray<ContentBlock>)
      return imagesFromBlocks(blocks)
    }
    default:
      return []
  }
}

const collapseParts = (parts: ReadonlyArray<Part>): string | ReadonlyArray<Part> => {
  if (parts.length === 0) return ""
  if (parts.every((part) => part.type === "text")) {
    return parts.map((part) => (part as Extract<Part, { type: "text" }>).text).join("\n")
  }
  return parts
}

const formatCommandTimeout = (ms: number): string => {
  const roundedMs = Math.round(Math.max(0, ms))
  if (roundedMs < 1000) return `${roundedMs} ms`
  const seconds = roundedMs / 1000
  return Number.isInteger(seconds) ? `${seconds} s` : `${Number(seconds.toFixed(1))} s`
}

const renderToolDetailsFraming = (
  details: ToolDetails,
  contentParts: ReadonlyArray<Part>,
): ReadonlyArray<Part> => {
  const pushText = (text: string): Part => ({ type: "text", text })
  switch (details._tag) {
    case "file_read": {
      if (details.kind === "image") return contentParts
      if (details.kind === "directory") {
        const total = Option.getOrElse(details.totalLines, () => 0)
        const end = Option.getOrElse(details.endLine, () => total)
        const more = Math.max(0, total - end)
        const header = `${details.path} (${total} ${total === 1 ? "entry" : "entries"})`
        const footer = more > 0 ? `[${more} more entries; read a subfolder or use glob to narrow it]` : undefined
        return [
          pushText(header),
          ...contentParts,
          ...(footer !== undefined ? [pushText(footer)] : []),
        ]
      }
      const total = Option.getOrElse(details.totalLines, () => 0)
      if (total === 0) return [pushText(`${details.path} is empty.`)]
      const start = Option.getOrElse(details.startLine, () => 1)
      const end = Option.getOrElse(details.endLine, () => total)
      const source = details.kind === "document" ? ", extracted document text" : ""
      const header = `${details.path} (lines ${start}-${end} of ${total}${source})`
      const footer = end < total
        ? `[Showing lines ${start}-${end} of ${total}. Continue reading with offset: ${end + 1}]`
        : undefined
      return [
        pushText(header),
        ...contentParts,
        ...(footer !== undefined ? [pushText(footer)] : []),
      ]
    }
    case "file_change": {
      const lines = details.changes.map((change) => {
        if (change.type === "create") {
          const n = Option.getOrElse(change.lines, () => 0)
          return `Created ${change.path} (${n} ${n === 1 ? "line" : "lines"}).`
        }
        if (change.type === "delete") {
          return `Deleted ${change.path}.`
        }
        if (Option.isSome(change.replacements)) {
          const count = change.replacements.value
          const occ = count === 1 ? "1 occurrence" : `${count} occurrences`
          const at = Option.match(change.startLine, {
            onNone: () => "",
            onSome: (start) => {
              const span = Option.getOrElse(change.lines, () => 1)
              return ` (lines ${start}-${start + Math.max(0, span - 1)})`
            },
          })
          return `Edited ${change.path}: replaced ${occ}${at}.`
        }
        const n = Option.getOrElse(change.lines, () => 0)
        return `Wrote ${change.path} (${n} ${n === 1 ? "line" : "lines"}).`
      })
      return [pushText(lines.join("\n")), ...contentParts]
    }
    case "search": {
      const scope = Option.match(details.path, { onNone: () => "", onSome: (p) => ` in ${p}` })
      if (details.matches === 0) {
        const skipped = "Hidden folders and files ignored by .gitignore were not searched."
        if (contentParts.length > 0) {
          return [
            pushText(`No matches found${scope}. Some paths could not be opened:`),
            ...contentParts,
            pushText(skipped),
          ]
        }
        return [pushText(`No matches found${scope}. ${skipped}`)]
      }
      const plus = details.truncated ? "+" : ""
      const countText = `${details.matches}${plus} ${details.matches === 1 && !details.truncated ? "match" : "matches"}`
      const filesText = Option.match(details.files, {
        onNone: () => "",
        onSome: (f) => ` in ${f} ${f === 1 ? "file" : "files"}`,
      })
      const header = `${countText}${filesText}${scope}:`
      const footer = details.truncated ? "[More matches; narrow the pattern or path]" : undefined
      return [
        pushText(header),
        ...contentParts,
        ...(footer !== undefined ? [pushText(footer)] : []),
      ]
    }
    case "command": {
      const took = `Took ${(details.durationMs / 1000).toFixed(1)} s.`
      const status = details.timedOut
        ? Option.match(details.timeoutMs, {
            onNone: () => `[Stopped: the command timed out. ${took}]`,
            onSome: (limitMs) => `[Stopped: timed out after ${formatCommandTimeout(limitMs)} limit. ${took}]`,
          })
        : Option.isSome(details.exitCode)
        ? `[Exit code ${details.exitCode.value}. ${took}]`
        : Option.isSome(details.signal)
        ? `[Ended by signal ${details.signal.value}. ${took}]`
        : `[No exit code. ${took}]`
      return [...contentParts, pushText(status)]
    }
  }
}

export const buildRequest = (input: RequestInput): Effect.Effect<Native.ChatCompletionRequest, ParseResult.ParseError, FileSystem | Path> => Effect.gen(function* () {
  const fs = yield* FileSystem
  const path = yield* Path
  const entries = visibleEntries(input.window)
  const summaryImages = Option.match(input.window.summary, {
    onNone: (): ReadonlyArray<StoredFile> => [],
    onSome: (summary) => imagesFromBlocks(summary.content),
  })
  const images = [...summaryImages, ...entries.flatMap(imagesOfEntry)]
  const prefetchedBlobs = new Map<StoredFile["id"], Uint8Array>()
  const invalidImageIds = new Set<StoredFile["id"]>()
  const resolvedImages: ReadonlyArray<StoredFile> = input.capabilities.vision
    ? yield* Effect.forEach(images, (file) => {
        if (Option.isSome(file.width) && Option.isSome(file.height)) {
          return Effect.succeed(file)
        }
        const absPath = blobFilePath(path, input.sessionDirectory, file.id)
        return fs.readFile(absPath).pipe(
          Effect.option,
          Effect.map((maybeBytes) => {
            if (Option.isNone(maybeBytes)) return file
            const data = maybeBytes.value
            prefetchedBlobs.set(file.id, data)
            return Option.match(viewableImageInfo(data), {
              onNone: () => {
                invalidImageIds.add(file.id)
                return { ...file, bytes: data.byteLength }
              },
              onSome: ({ mediaType, width, height }) => ({
                ...file,
                mediaType,
                bytes: data.byteLength,
                width: Option.some(width),
                height: Option.some(height),
              }),
            })
          }),
        )
      })
    : images
  const resolvedById = new Map(resolvedImages.map((file) => [file.id, file]))
  const dropped = droppedImageIds(resolvedImages, invalidImageIds)

  const renderFile = (file: StoredFile): Effect.Effect<ReadonlyArray<Part>> => Effect.gen(function* () {
    const absPath = blobFilePath(path, input.sessionDirectory, file.id)
    const label = Option.getOrElse(file.name, () => file.id)

    if (isImageFile(file)) {
      const resolved = resolvedById.get(file.id) ?? file
      const dims = Option.isSome(resolved.width) && Option.isSome(resolved.height)
        ? `, ${resolved.width.value}x${resolved.height.value}`
        : ""
      const anchor = `[Image: ${label}, saved at ${absPath}${dims}]`
      if (!input.capabilities.vision) {
        return [{ type: "text", text: `${anchor}\n[This model cannot view images.]` }]
      }
      if (dropped.has(file.id)) {
        const reason = invalidImageIds.has(file.id)
          ? "[Image left out because the file is not a valid viewable image (PNG, JPEG, or WebP).]"
          : undecodableImage(resolved)
          ? "[Image left out because it exceeds the model's image limits.]"
          : "[Older image left out to save space; read the file to see it again.]"
        return [{ type: "text", text: `${anchor}\n${reason}` }]
      }
      const cached = prefetchedBlobs.get(file.id)
      const bytes = cached !== undefined
        ? Option.some(cached)
        : yield* fs.readFile(absPath).pipe(Effect.option)
      return Option.match(bytes, {
        onNone: (): ReadonlyArray<Part> => [{ type: "text", text: `${anchor}\n[The image file is missing.]` }],
        onSome: (data): ReadonlyArray<Part> => {
          if (data.byteLength === 0 || data.byteLength > MAX_IMAGE_FILE_UPLOAD_BYTES) {
            return [{ type: "text", text: `${anchor}\n[Image left out because it exceeds the model's image limits.]` }]
          }
          const header = viewableImageInfo(data)
          if (Option.isNone(header)) {
            return [{ type: "text", text: `${anchor}\n[Image left out because the file is not a valid viewable image (PNG, JPEG, or WebP).]` }]
          }
          if (
            exceedsImageDimensions(header.value.width, header.value.height)
            || exceedsDecodedImageCapacity(header.value.width, header.value.height)
          ) {
            return [{ type: "text", text: `${anchor}\n[Image left out because it exceeds the model's image limits.]` }]
          }
          return [
            { type: "text", text: anchor },
            { type: "image_url", image_url: { url: `data:${header.value.mediaType};base64,${Buffer.from(data).toString("base64")}` } },
          ]
        },
      })
    }

    if (file.mediaType.startsWith("text/") && file.bytes <= MAX_TEXT_FILE_UPLOAD_BYTES) {
      const bytes = yield* fs.readFile(absPath).pipe(Effect.option)
      if (Option.isSome(bytes) && !bytes.value.includes(0) && isUtf8(bytes.value)) {
        const text = new TextDecoder().decode(bytes.value)
        return [{ type: "text", text: `[Attached file: ${label}, saved at ${absPath}]\n${text}\n[End of ${label}]` }]
      }
    }

    return [{ type: "text", text: `[Attached file: ${label} (${file.mediaType}), saved at ${absPath}]` }]
  })

  const renderContentBlock = (block: ContentBlock): Effect.Effect<ReadonlyArray<Part>> => {
    if (block._tag === "file") return renderFile(block.file)

    let note = ""
    if (Option.isSome(block.saved)) {
      const absPath = blobFilePath(path, input.sessionDirectory, block.saved.value.id)
      const savedTruncated = Option.exists(block.saved.value.truncated, Boolean)
      const inlineTruncated = Option.exists(block.truncated, Boolean)
      if (savedTruncated) {
        // CRITICAL: whenever `saved.truncated === true`, ALWAYS suppress "full output saved" wording.
        note = inlineTruncated
          ? `[Output truncated; partial output saved at ${absPath}]`
          : `[Partial output saved at ${absPath}]`
      } else {
        note = inlineTruncated
          ? `[Output truncated; full output saved at ${absPath}]`
          : `[Raw output saved at ${absPath}]`
      }
    } else if (Option.exists(block.truncated, Boolean)) {
      note = "[Output truncated]"
    }

    const combined = block.text.length > 0 && note.length > 0
      ? `${block.text}\n${note}`
      : block.text.length > 0
      ? block.text
      : note
    return Effect.succeed(combined.length > 0 ? [{ type: "text", text: combined }] : [])
  }

  const renderContentBlocks = (blocks: ReadonlyArray<ContentBlock>): Effect.Effect<ReadonlyArray<Part>> =>
    Effect.map(Effect.forEach(blocks, renderContentBlock), (chunks) => chunks.flat())

  const renderUserPart = (part: UserPart): Effect.Effect<ReadonlyArray<Part>> => {
    switch (part._tag) {
      case "text":
        return Effect.succeed(part.text.length > 0 ? [{ type: "text", text: part.text }] : [])
      case "file":
        return renderFile(part.file)
      case "file_mention": {
        const rangeLabel = Option.match(part.range, {
          onNone: () => "",
          onSome: (range) => ` lines ${range.start}-${range.end}`,
        })
        const header: Part = { type: "text", text: `[Mentioned file: ${part.path}${rangeLabel}]` }
        // Never silently re-read host `path` when `snapshot` is absent.
        return Option.match(part.snapshot, {
          onNone: () => Effect.succeed([header]),
          onSome: (snapshot) =>
            Effect.map(renderContentBlocks(snapshot.content), (blocks) => [header, ...blocks]),
        })
      }
      case "directory_mention": {
        const text = Option.match(part.snapshot, {
          onNone: () => `[Mentioned folder: ${part.path}]`,
          onSome: (snapshot) => {
            const truncated = Option.exists(snapshot.truncated, Boolean) ? "\n[More entries omitted]" : ""
            return `[Mentioned folder: ${part.path}]\n${snapshot.entries.join("\n")}${truncated}`
          },
        })
        return Effect.succeed([{ type: "text", text }])
      }
      case "skill": {
        const text = Option.match(part.snapshot, {
          onNone: () => `[Mentioned skill: ${part.name} (${part.path})]`,
          onSome: (snapshot) =>
            `[Skill: ${part.name}, from ${part.path}. The user picked this skill for this message: follow its instructions below.]\n${renderSkillSnapshot(part.name, part.path, snapshot)}\n[End of skill ${part.name}]`,
        })
        return Effect.succeed([{ type: "text", text }])
      }
    }
  }

  const renderToolOutcome = (entry: Extract<WindowEntry, { _tag: "tool" }>): Effect.Effect<ReadonlyArray<Part>> =>
    Effect.gen(function* () {
      const { started, outcome, name, input: rawInput } = entry
      switch (outcome._tag) {
        case "completed": {
          if (name === "skill" && Option.isNone(outcome.details) && outcome.content.length > 0) {
            const parsedName = (() => {
              try {
                const obj = JSON.parse(rawInput) as { name?: unknown }
                return typeof obj?.name === "string" ? obj.name : ""
              } catch {
                return ""
              }
            })()
            const [bodyBlock, filesBlock, ...rest] = outcome.content
            const parts: Part[] = []
            const bodyParts = yield* renderContentBlock(bodyBlock!)
            if (parsedName.length > 0) parts.push({ type: "text", text: `Skill: ${parsedName}\n` })
            parts.push(...bodyParts)
            if (filesBlock !== undefined) {
              if (filesBlock._tag === "text") {
                const moreNote = Option.exists(filesBlock.truncated, Boolean) ? "\n[and more files in this folder]" : ""
                parts.push({
                  type: "text",
                  text: `\n[Other files in this skill's folder, which you can read:]\n${filesBlock.text}${moreNote}`,
                })
              } else {
                parts.push(...(yield* renderContentBlock(filesBlock)))
              }
            }
            if (rest.length > 0) parts.push(...(yield* renderContentBlocks(rest)))
            return parts
          }
          const contentParts = yield* renderContentBlocks(outcome.content)
          return Option.match(outcome.details, {
            onNone: () => contentParts,
            onSome: (details) => renderToolDetailsFraming(details, contentParts),
          })
        }
        case "failed": {
          const extra = Option.isSome(outcome.content) ? yield* renderContentBlocks(outcome.content.value) : []
          const parts: Part[] = [{ type: "text", text: outcome.message }, ...extra]
          return Option.match(outcome.details, {
            onNone: () => parts,
            onSome: (details) => (details._tag === "command" ? renderToolDetailsFraming(details, parts) : parts),
          })
        }
        case "interrupted": {
          const extra = Option.isSome(outcome.content) ? yield* renderContentBlocks(outcome.content.value) : []
          const note: Part = {
            type: "text",
            text: started ? "[Stopped before it finished.]" : "[Not run: interrupted before it started.]",
          }
          return [...extra, note]
        }
      }
    })

  const renderEntry = (entry: WindowEntry, index: number): Effect.Effect<Message | undefined> => {
    switch (entry._tag) {
      case "user":
        return Effect.map(Effect.forEach(entry.parts, renderUserPart), (chunks): Message => ({
          role: "user",
          content: collapseParts(chunks.flat()),
        }))
      case "assistant":
        return Effect.succeed<Message>({
          role: "assistant",
          content: entry.text.length > 0 ? entry.text : null,
          ...(entry.reasoning.length > 0 && entry.model === input.model ? { reasoning_content: entry.reasoning } : {}),
          ...(entry.toolCalls.length > 0
            ? { tool_calls: entry.toolCalls.map((call) => ({ id: call.callId, type: "function" as const, function: { name: call.name, arguments: call.input } })) }
            : {}),
        })
      case "tool": {
        // A synthetic user turn would make some templates drop earlier reasoning.
        // Attach the transition only to the newly appended final tool result.
        const next = entries[index + 1]
        const note = input.capabilities.tools && next?._tag === "mode" ? modeReminder(next.mode) : undefined
        return Effect.map(renderToolOutcome(entry), (parts): Message => ({
          role: "tool",
          tool_call_id: entry.callId,
          content: collapseParts(note ? [...parts, { type: "text", text: note }] : parts),
        }))
      }
      case "mode":
        if (!input.capabilities.tools || entries[index - 1]?._tag === "tool") return Effect.succeed(undefined)
        return Effect.succeed<Message>({ role: "user", content: modeReminder(entry.mode) })
      case "note":
        return Effect.succeed<Message>({ role: "user", content: reminder(entry.text) })
    }
  }

  const rawHistory = yield* Effect.forEach(entries, renderEntry)

  // Interleave ephemeral step-boundary skill diffs at their recorded positions so earlier KV cache stays untouched.
  const history: Message[] = []
  const diffs = input.capabilities.tools && input.skills !== undefined ? input.skills.diffs : []
  const diffsByPos = new Map<number, string[]>()
  for (const diff of diffs) {
    const pos = Math.max(0, Math.min(rawHistory.length, diff.atEntryCount))
    const list = diffsByPos.get(pos) ?? []
    list.push(diff.text)
    diffsByPos.set(pos, list)
  }
  for (let i = 0; i <= rawHistory.length; i++) {
    const atPos = diffsByPos.get(i)
    if (atPos !== undefined) {
      for (const text of atPos) history.push({ role: "user", content: reminder(text) })
    }
    const message = rawHistory[i]
    if (message) history.push(message)
  }

  const summaryMessages: Message[] = yield* Option.match(input.window.summary, {
    onNone: () => Effect.succeed([] as Message[]),
    onSome: (summary) =>
      Effect.map(renderContentBlocks(summary.content), (parts): Message[] => [
        {
          role: "user",
          content: collapseParts([{ type: "text", text: `${SUMMARY_PREAMBLE}\n` }, ...parts]),
        },
      ]),
  })

  const openingSkills: Message[] = (() => {
    if (!input.capabilities.tools || input.skills === undefined) return []
    const note = skillsNote(input.skills.baseline, Option.getOrUndefined(input.capabilities.contextLength))
    return note === undefined ? [] : [{ role: "user", content: reminder(note) }]
  })()

  const { params } = input
  const stop = Option.getOrUndefined(params.stop)
  return yield* Schema.decode(Native.ChatCompletionRequest)({
    model: input.model,
    stream: true,
    timings_per_token: true,
    messages: wellFormed([
      {
        role: "system",
        content: input.systemPrompt ?? buildSystemPrompt({
          tools: input.capabilities.tools,
          ...EMPTY_AGENT_PROMPT_SETTINGS,
        }),
      },
      { role: "user", content: environmentMessage(input.host) },
      ...summaryMessages,
      ...(input.capabilities.tools && Option.isSome(input.window.summary) && modeAtCompactionCut(input.window) === "read_only"
        ? [{ role: "user" as const, content: modeReminder("read_only", false) }] : []),
      ...openingSkills,
      ...history,
      ...input.extra,
    ]),
    ...(input.tools && input.capabilities.tools ? { tools: offeredTools(input.toolsJson) } : {}),
    ...field("reasoning_effort", params.reasoningEffort),
    ...field("temperature", params.temperature),
    ...field("max_tokens", params.maxOutputTokens),
    ...field("top_p", params.topP),
    ...field("top_k", params.topK),
    ...field("min_p", params.minP),
    ...field("repetition_penalty", params.repetitionPenalty),
    ...field("presence_penalty", params.presencePenalty),
    ...field("frequency_penalty", params.frequencyPenalty),
    ...field("seed", params.seed),
    ...(stop !== undefined && stop.length > 0 ? { stop } : {}),
  } as never)
})

/**
 * Messages with every half of a character split in two (a lone UTF-16 surrogate, as a page or file cut mid-emoji can
 * leave) written as U+FFFD: the engine refuses a request carrying one, which would fail every later step too.
 */
const wellFormed = <A>(value: A): A => {
  if (typeof value === "string") return value.toWellFormed() as A
  if (Array.isArray(value)) return value.map(wellFormed) as A
  if (value !== null && typeof value === "object") return Object.fromEntries(Object.entries(value).map(([key, inner]) => [key, wellFormed(inner)])) as A
  return value
}

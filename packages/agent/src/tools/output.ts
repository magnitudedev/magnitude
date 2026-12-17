import { Effect, Option } from "effect"
import type { ContentBlock } from "@magnitudedev/acn-protocol/schemas/agent-event"
import { writeBlobAtomically } from "../blobs"
import { OUTPUT_LINE_LIMIT } from "../policy"

// Centralized tool-output bounding over `ContentBlock[]` (for all tools: built-ins, errors,
// interruptions, and future MCP tools). Spills oversized text blocks to `blobs/`, leaves `file`
// blocks untouched in place, and preserves zero-budget text blocks in position.

const encoder = new TextEncoder()
const decoder = new TextDecoder()

export interface Cut {
  readonly text: string
  readonly shownLines: number
  readonly totalLines: number
  readonly cut: boolean
  readonly partial: boolean
}

const fits = (lines: ReadonlyArray<string>, limitBytes: number) => encoder.encode(lines.join("\n")).length <= limitBytes

/** As much of a line as fits in `limitBytes` from the kept end, saying it was cut. */
const partOfLine = (line: string, limitBytes: number, keep: "head" | "tail") => {
  const marker = "[line cut]"
  const bytes = encoder.encode(line)
  const room = Math.max(0, limitBytes - marker.length - 4)
  if (room === 0) return ""
  const kept = decoder.decode(keep === "head" ? bytes.subarray(0, room) : bytes.subarray(bytes.length - room)).replace(/^\uFFFD+|\uFFFD+$/g, "")
  return keep === "head" ? `${kept}... ${marker}` : `${marker} ...${kept}`
}

/** The longest run of whole lines from the chosen end that fits the byte and line limits, and part of the next one when it alone is too long (`partial`). */
export const cutText = (text: string, limitBytes: number, keep: "head" | "tail"): Cut => {
  const lines = text.split("\n")
  if (lines.length <= OUTPUT_LINE_LIMIT && fits(lines, limitBytes)) {
    return { text, shownLines: lines.length, totalLines: lines.length, cut: false, partial: false }
  }
  const shown: string[] = []
  let bytes = 0
  let partial = false
  const ordered = keep === "head" ? lines : lines.slice().reverse()
  for (const line of ordered) {
    const size = encoder.encode(line).length + 1
    if (shown.length >= OUTPUT_LINE_LIMIT || bytes + size > limitBytes) {
      // A line too long for the room left (minified JSON, a one-line log) is shown in part rather than not at all.
      const room = limitBytes - bytes
      if (shown.length < OUTPUT_LINE_LIMIT && (shown.length === 0 || room > 1024)) {
        const piece = partOfLine(line, room, keep)
        if (piece.length > 0) {
          shown.push(piece)
          partial = true
        }
      }
      break
    }
    shown.push(line)
    bytes += size
  }
  const kept = keep === "head" ? shown : shown.reverse()
  return { text: kept.join("\n"), shownLines: kept.length, totalLines: lines.length, cut: true, partial }
}

/** A line cut to at most `max` characters, saying so. */
export const cutLine = (line: string, max = 2000) =>
  line.length <= max ? line : `${line.slice(0, max)}... [line cut at ${max} characters]`

export interface BoundOptions {
  readonly sessionDirectory: string
  readonly limitBytes: number
  readonly keep?: "head" | "tail"
}

/**
 * Single centralized output-bounding pass over `ContentBlock[]` for every tool call outcome.
 * - `file` blocks are left untouched in place (never consume text byte budget).
 * - `text` blocks that exceed remaining byte or line budget are cut inline and their full text is
 *   spilled atomically to `sessions/<sessionId>/blobs/<id>` (unless `block.saved` already exists).
 * - If a non-empty `text` block receives zero remaining budget, it is preserved in exact position as
 *   `{ _tag: "text", text: "", saved?, truncated: Some(true) }`.
 */
export const boundToolOutput = (
  blocks: ReadonlyArray<ContentBlock>,
  options: BoundOptions,
) =>
  Effect.gen(function* () {
    let remaining = Math.max(0, options.limitBytes)
    const keep = options.keep ?? "head"
    const bounded: ContentBlock[] = []

    for (const block of blocks) {
      if (block._tag === "file") {
        bounded.push(block)
        continue
      }

      const rawBytes = encoder.encode(block.text)
      const lineCount = block.text.length === 0 ? 0 : block.text.split("\n").length
      if (rawBytes.length <= remaining && lineCount <= OUTPUT_LINE_LIMIT) {
        remaining = Math.max(0, remaining - rawBytes.length)
        bounded.push(block)
        continue
      }

      // Spill full text to blobs/ if the tool has not already saved a fuller copy (e.g. shell raw stream).
      const saved = Option.isSome(block.saved)
        ? block.saved
        : yield* writeBlobAtomically(options.sessionDirectory, {
            bytes: rawBytes,
            mediaType: "text/plain",
          }).pipe(Effect.option)

      if (remaining <= 0) {
        bounded.push({
          _tag: "text",
          text: "",
          saved,
          truncated: Option.some(true),
        })
        continue
      }

      const cut = cutText(block.text, remaining, keep)
      const cutBytes = encoder.encode(cut.text).length
      // Ensure we never exceed remaining even when a single line had to be hard-cut.
      const finalText = cutBytes <= remaining
        ? cut.text
        : decoder.decode(encoder.encode(cut.text).subarray(0, remaining)).replace(/\uFFFD+$/, "")
      remaining = Math.max(0, remaining - encoder.encode(finalText).length)
      bounded.push({
        _tag: "text",
        text: finalText,
        saved,
        truncated: Option.some(true),
      })
    }

    return bounded as ReadonlyArray<ContentBlock>
  })

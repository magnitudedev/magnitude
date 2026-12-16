import { OUTPUT_LINE_LIMIT } from "../policy"

// Cutting a result once, when it is recorded, by the tool that knows its output (cowork 6b). Shell
// keeps the tail, because errors come last; files and listings keep the head.

const encoder = new TextEncoder()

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
  const kept = new TextDecoder().decode(keep === "head" ? bytes.subarray(0, room) : bytes.subarray(bytes.length - room)).replace(/^�+|�+$/g, "")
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
        shown.push(partOfLine(line, room, keep))
        partial = true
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

const decoder = new TextDecoder()

/**
 * The backstop over every result, whatever tool made it: the head within `limitBytes`, cut at a line where
 * one is near, so no result exceeds the limit by mistake.
 */
export const capResult = (text: string, limitBytes: number): string => {
  const bytes = encoder.encode(text)
  if (bytes.length <= limitBytes) return text
  const kept = decoder.decode(bytes.subarray(0, limitBytes)).replace(/�+$/, "")
  const lastLine = kept.lastIndexOf("\n")
  const head = lastLine >= kept.length / 2 ? kept.slice(0, lastLine) : kept
  return `${head}\n[Output cut: showing the first ${Math.ceil(encoder.encode(head).length / 1024)} KB of ${Math.ceil(bytes.length / 1024)} KB]`
}

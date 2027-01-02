import type { RawMentionOccurrence } from "@magnitudedev/sdk"

// Mentions written into the message: a file as @path and a skill as $name, each covering its own text so the
// composer can draw it as a chip in place, keep it anchored while the text around it changes, and delete it whole.

export type InlineMention = RawMentionOccurrence & { readonly placement: { readonly _tag: "inline"; readonly start: number; readonly end: number } }

export const isInline = (occurrence: RawMentionOccurrence): occurrence is InlineMention => occurrence.placement._tag === "inline"

/** The text a mention is written as: $ and a skill's name, or @ and a file's path. */
export const mentionToken = (attachment: RawMentionOccurrence["attachment"]) =>
  attachment.type === "mention_skill" ? `$${attachment.name}` : `@${attachment.path}`

/**
 * The mentions after the text changed from `before` to `after`: those before the edit stay, those after it move
 * by its length, and one the edit touched is dropped, since its text is no longer what was picked.
 */
export const shiftMentions = (before: string, after: string, mentions: ReadonlyArray<RawMentionOccurrence>, editStart?: number): ReadonlyArray<RawMentionOccurrence> => {
  if (before === after) return mentions
  // Repeated tokens make a text diff ambiguous. Prefer the known edit position.
  let prefix = editStart ?? 0
  if (editStart === undefined) {
    while (prefix < before.length && prefix < after.length && before[prefix] === after[prefix]) prefix++
  }
  let suffix = 0
  while (suffix < before.length - prefix && suffix < after.length - prefix && before[before.length - 1 - suffix] === after[after.length - 1 - suffix]) suffix++
  const editEnd = before.length - suffix
  const delta = after.length - before.length
  return mentions.flatMap((occurrence) => {
    if (!isInline(occurrence)) return [occurrence]
    const { start, end } = occurrence.placement
    if (end <= prefix) return [occurrence]
    if (start >= editEnd) return [{ ...occurrence, placement: { _tag: "inline" as const, start: start + delta, end: end + delta } }]
    return []
  })
}

/**
 * The mentions after `length` characters were inserted at `at`: those before it stay, those from it on move by the
 * inserted length, and one the insertion splits is dropped.
 */
export const mentionsAfterInsert = (mentions: ReadonlyArray<RawMentionOccurrence>, at: number, length: number): ReadonlyArray<RawMentionOccurrence> =>
  mentions.flatMap((occurrence) => {
    if (!isInline(occurrence)) return [occurrence]
    const { start, end } = occurrence.placement
    if (end <= at) return [occurrence]
    if (start >= at) return [{ ...occurrence, placement: { _tag: "inline" as const, start: start + length, end: end + length } }]
    return []
  })

/**
 * The text a Backspace (or Delete) at `caret` removes when it meets a mention: the whole mention and the space
 * after it, so a chip goes in one keystroke.
 */
export const mentionAtCaret = (text: string, mentions: ReadonlyArray<RawMentionOccurrence>, caret: number, key: "Backspace" | "Delete") => {
  for (const occurrence of mentions) {
    if (!isInline(occurrence)) continue
    const { start, end } = occurrence.placement
    const spaced = text[end] === " " ? end + 1 : end
    const hit = key === "Backspace" ? caret > start && caret <= spaced : caret >= start && caret < end
    if (hit) return { occurrence, from: start, to: spaced }
  }
  return undefined
}

/** The skill being asked for before the caret: a $ at the start of a word and the letters after it. */
export const skillQueryAt = (text: string, caret: number, mentions: ReadonlyArray<RawMentionOccurrence>) => {
  const match = /(^|\s)\$([A-Za-z][\w.-]*)?$/.exec(text.slice(0, caret))
  if (match === null) return undefined
  const start = caret - (match[2]?.length ?? 0) - 1
  return mentions.some((occurrence) => isInline(occurrence) && occurrence.placement.start === start) ? undefined : { start, query: match[2] ?? "" }
}

/**
 * Writes a mention into the text in place of `from`–`to`, followed by a space, and returns the new text, the mention
 * covering its token and where the caret goes.
 */
export const insertMention = (text: string, from: number, to: number, occurrence: Omit<RawMentionOccurrence, "placement">) => {
  const token = mentionToken(occurrence.attachment)
  const next = `${text.slice(0, from)}${token} ${text.slice(to).replace(/^ /, "")}`
  const mention: InlineMention = { ...occurrence, placement: { _tag: "inline", start: from, end: from + token.length } }
  return { text: next, mention, caret: from + token.length + 1 }
}

/** Where a mention added from the + menu goes: after the text, with a space between when the text doesn't end in one. */
export const appendPosition = (text: string) => {
  const lead = text.length > 0 && !/\s$/.test(text) ? " " : ""
  return { text: text + lead, at: text.length + lead.length }
}

/** The text in pieces for drawing: plain runs, and each mention's own text as a chip. */
export const mentionSegments = (text: string, mentions: ReadonlyArray<RawMentionOccurrence>) => {
  const inline = mentions.filter(isInline).filter((occurrence) => occurrence.placement.end <= text.length).sort((a, b) => a.placement.start - b.placement.start)
  const segments: Array<{ readonly text: string; readonly mention?: InlineMention }> = []
  let at = 0
  for (const occurrence of inline) {
    if (occurrence.placement.start < at) continue
    if (occurrence.placement.start > at) segments.push({ text: text.slice(at, occurrence.placement.start) })
    segments.push({ text: text.slice(occurrence.placement.start, occurrence.placement.end), mention: occurrence })
    at = occurrence.placement.end
  }
  if (at < text.length) segments.push({ text: text.slice(at) })
  return segments
}

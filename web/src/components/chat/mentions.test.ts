import { describe, expect, it } from "vitest"
import type { RawMentionOccurrence } from "@magnitudedev/sdk"
import { appendPosition, insertMention, mentionAtCaret, mentionSegments, mentionsAfterInsert, shiftMentions, skillQueryAt } from "./mentions"

const skill = { occurrenceId: "s", attachment: { type: "mention_skill" as const, path: "/skills/house-style", name: "house-style" } }
const file = { occurrenceId: "f", attachment: { type: "mention_file" as const, path: "notes.md" } }

describe("inline mentions", () => {
  it("keeps the second chip when deleting the first of two identical file mentions", () => {
    const first = insertMention("", 0, 0, file)
    const second = insertMention(first.text, first.caret, first.caret, { ...file, occurrenceId: "second" })
    const hit = mentionAtCaret(second.text, [first.mention, second.mention], 0, "Delete")!
    const remaining = shiftMentions(second.text, second.text.slice(hit.to), [first.mention, second.mention], hit.from)
    expect(remaining).toEqual([{ ...second.mention, placement: first.mention.placement }])
  })

  it("writes a skill as $name in place, followed by a space, with the caret after it", () => {
    const inserted = insertMention("look at $hou please", 8, 12, skill)
    expect(inserted.text).toBe("look at $house-style please")
    expect(inserted.mention.placement).toEqual({ _tag: "inline", start: 8, end: 20 })
    expect(inserted.caret).toBe(21)
    expect(inserted.text.slice(8, 20)).toBe("$house-style")
  })

  it("adds a mention from the + menu after the text, with a space when it needs one", () => {
    expect(appendPosition("")).toEqual({ text: "", at: 0 })
    expect(appendPosition("write to Priya")).toEqual({ text: "write to Priya ", at: 15 })
    expect(appendPosition("write to Priya ")).toEqual({ text: "write to Priya ", at: 15 })
    const { text, at } = appendPosition("write to Priya")
    expect(insertMention(text, at, at, skill).text).toBe("write to Priya $house-style ")
  })

  it("keeps mentions anchored when text changes around them and drops one whose text was edited", () => {
    const { text, mention } = insertMention("hi ", 3, 3, skill)
    const mentions: ReadonlyArray<RawMentionOccurrence> = [mention]
    const before = shiftMentions(text, `oh ${text}`, mentions)
    expect(before[0]!.placement).toEqual({ _tag: "inline", start: 6, end: 18 })
    expect(shiftMentions(text, `${text}and more`, mentions)).toEqual(mentions)
    expect(shiftMentions(text, text.replace("house", "hose"), mentions)).toEqual([])
    expect(shiftMentions(text, text, mentions)).toBe(mentions)
  })

  it("deletes a whole chip with one Backspace after it or one Delete before it", () => {
    const { text, mention } = insertMention("ask ", 4, 4, skill)
    expect(mentionAtCaret(text, [mention], text.length, "Backspace")).toMatchObject({ from: 4, to: text.length })
    expect(mentionAtCaret(text, [mention], 16, "Backspace")).toMatchObject({ from: 4 })
    expect(mentionAtCaret(text, [mention], 4, "Backspace")).toBeUndefined()
    expect(mentionAtCaret(text, [mention], 4, "Delete")).toMatchObject({ from: 4, to: text.length })
    expect(mentionAtCaret(text, [mention], 2, "Delete")).toBeUndefined()
  })

  it("opens the skill picker for $ at the start of any word, but not for money or inside words", () => {
    expect(skillQueryAt("$", 1, [])).toEqual({ start: 0, query: "" })
    expect(skillQueryAt("I want you to look at $hou", 26, [])).toEqual({ start: 22, query: "hou" })
    expect(skillQueryAt("it costs $5", 11, [])).toBeUndefined()
    expect(skillQueryAt("US$hou", 6, [])).toBeUndefined()
    expect(skillQueryAt("$house-style done", 17, [])).toBeUndefined()
    const { text, mention } = insertMention("", 0, 0, skill)
    expect(skillQueryAt(text.trim(), 12, [mention])).toBeUndefined()
  })

  it("splits the text into plain runs and chips for drawing", () => {
    const first = insertMention("read ", 5, 5, file)
    const second = insertMention(`${first.text}in `, `${first.text}in `.length, `${first.text}in `.length, skill)
    expect(mentionSegments(second.text, [first.mention, second.mention]).map((segment) => [segment.text, segment.mention?.occurrenceId ?? null])).toEqual([
      ["read ", null], ["@notes.md", "f"], [" in ", null], ["$house-style", "s"], [" ", null],
    ])
  })
  it("moves mentions after text inserted before them, as + inserts files at the caret, and drops one it splits", () => {
    const { text, mention } = insertMention("see ", 4, 4, file)
    expect(text.slice(4, 13)).toBe("@notes.md")
    expect(mentionsAfterInsert([mention], 0, 7)[0]!.placement).toEqual({ _tag: "inline", start: 11, end: 20 })
    expect(mentionsAfterInsert([mention], text.length, 7)).toEqual([mention])
    expect(mentionsAfterInsert([mention], 6, 7)).toEqual([])
  })
})

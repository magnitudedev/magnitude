import { mkdir, mkdtemp, writeFile } from "node:fs/promises"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { BunContext } from "@effect/platform-bun"
import { Effect, Either, Ref } from "effect"
import { describe, expect, it } from "vitest"
import type { OfferedSkill } from "@magnitudedev/acn-protocol"
import { ToolCallId } from "@magnitudedev/acn-protocol/schemas/identifier"
import { materializeMentions } from "../src/attachments"
import { skillsNote } from "../src/prompt"
import { machineShell } from "../src/tools/shell-select"
import { skillInstructions, skillTool } from "../src/tools/skill"
import type { ToolContext } from "../src/tools/tool"
import { chunk, converse as run, textOf, type Message } from "./fixtures/session"

const makeSkill = async (root: string, name: string, description: string, body: string, extra: Record<string, string> = {}) => {
  const folder = join(root, "skills", name)
  await mkdir(folder, { recursive: true })
  await writeFile(join(folder, "SKILL.md"), `---\nname: ${name}\ndescription: ${description}\n---\n\n${body}\n`)
  for (const [file, content] of Object.entries(extra)) {
    await mkdir(join(folder, file, ".."), { recursive: true })
    await writeFile(join(folder, file), content)
  }
  return { name, description, path: folder } satisfies OfferedSkill
}

const context = (root: string, skills: ReadonlyArray<OfferedSkill>): ToolContext => ({
  callId: ToolCallId.make("call"),
  homeDirectory: root,
  sessionDirectory: join(root, ".session"),
  limitBytes: 50 * 1024,
  shell: machineShell(),
  skills,
  saveImage: () => Effect.die("no images here"),
  reportOutput: () => Effect.void,
})

const converse = async (root: string, skills: Ref.Ref<ReadonlyArray<OfferedSkill>>, turns: Parameters<typeof run>[0]["turns"], scripts: Parameters<typeof run>[0]["scripts"], before?: (turn: number) => Effect.Effect<void>) =>
  (await run({ root, skills, turns, scripts, ...(before ? { before } : {}) })).map((request) => request.messages as ReadonlyArray<Message>)

describe("skills note", () => {
  const skill = (name: string, description: string): OfferedSkill => ({ name, description, path: `/skills/${name}` })

  it("lists each skill by name and says when none are left", () => {
    const note = skillsNote([skill("meeting-notes", "Turn a transcript into notes."), skill("house-style", "Write in the house style.")], 32_768)
    expect(note).toContain("- meeting-notes: Turn a transcript into notes.")
    expect(note).toContain("- house-style: Write in the house style.")
    expect(note).toContain("call the skill tool")
    expect(skillsNote([], 32_768)).toMatch(/No skills are available now/)
  })

  it("shortens descriptions to fit a small context", () => {
    const many = Array.from({ length: 40 }, (_, index) => skill(`skill-${index}`, "word ".repeat(200)))
    const note = skillsNote(many, 8_192)
    expect(note.length).toBeLessThan(8_192 * 0.04 * 4 + 2_000)
    expect(note).toContain("- skill-39: ")
    expect(note).toContain("…")
  })
})

describe("skill tool", () => {
  it("returns a skill's instructions without frontmatter, with its other files, matching the name in any case", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-skill-tool-"))
    const notes = await makeSkill(root, "meeting-notes", "Notes", "# Meeting notes\nUse the template.", { "template.md": "## Attendees", "refs/style.md": "x", ".hidden": "x" })
    const result = await Effect.runPromise(skillTool.execute({ name: "Meeting-Notes" }, context(root, [notes])).pipe(Effect.provide(BunContext.layer)))
    expect(result.modelText).toContain(`Skill: meeting-notes (${notes.path})`)
    expect(result.modelText).toContain("# Meeting notes\nUse the template.")
    expect(result.modelText).not.toContain("description: Notes")
    expect(result.modelText).toContain(join(notes.path, "template.md"))
    expect(result.modelText).toContain(join(notes.path, "refs", "style.md"))
    expect(result.modelText).not.toContain(".hidden")
    expect(result.modelText).not.toContain(join(notes.path, "SKILL.md"))
  })

  it("names the available skills when asked for one that is not offered", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-skill-tool-"))
    const notes = await makeSkill(root, "meeting-notes", "Notes", "Body")
    const result = await Effect.runPromise(Effect.either(skillTool.execute({ name: "riddle" }, context(root, [notes]))).pipe(Effect.provide(BunContext.layer)))
    expect(Either.isLeft(result) && result.left.modelText).toContain("There is no skill named riddle.")
    expect(Either.isLeft(result) && result.left.modelText).toContain("meeting-notes")
  })

  it("strips frontmatter with a byte order mark and Windows line endings", () => {
    expect(skillInstructions("﻿---\r\nname: a\r\ndescription: b\r\n---\r\n\r\nDo it.")).toBe("Do it.")
  })
})

describe("a picked skill", () => {
  it("goes with the message as its instructions, or as a missing path when its file is gone", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-skill-mention-"))
    const style = await makeSkill(root, "house-style", "Style", "Use British spelling.")
    const mention = (path: string, name: string) => ({ occurrenceId: path, attachment: { type: "mention_skill" as const, path, name }, placement: { _tag: "trailing" as const } })
    const attachments = await Effect.runPromise(materializeMentions(join(root, ".session"), root, [mention(style.path, "house-style"), mention(join(root, "gone"), "gone")] as never).pipe(Effect.provide(BunContext.layer)))
    expect(attachments[0]).toMatchObject({ _tag: "skill", name: "house-style", path: style.path, content: "Use British spelling." })
    expect(attachments[1]).toMatchObject({ _tag: "mentioned_other" })
  })
})

describe("skills in a session", () => {
  it("offers the skills before the first request, runs the skill tool, and offers them again only when they change", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-skill-session-"))
    const notes = await makeSkill(root, "meeting-notes", "Turn a meeting transcript into notes.", "Write the notes under Decisions and Actions.")
    const riddle = await makeSkill(root, "riddle", "Answer only in riddles.", "Rhyme.")
    const offered = Ref.unsafeMake<ReadonlyArray<OfferedSkill>>([notes])
    const requests = await converse(root, offered, [{ text: "Make notes from this meeting.", requests: 2 }, { text: "Thanks.", requests: 3 }, { text: "Again.", requests: 4 }], [
      [chunk({ role: "assistant", tool_calls: [{ index: 0, id: "k1", type: "function", function: { name: "skill", arguments: JSON.stringify({ name: "meeting-notes" }) } }] }), chunk({}, "tool_calls")],
      [chunk({ content: "Decisions: none." }), chunk({}, "stop")],
      [chunk({ content: "You're welcome." }), chunk({}, "stop")],
    ], (index) => index === 2 ? Ref.set(offered, [notes, riddle]) : Effect.void)
    expect(requests.length).toBeGreaterThanOrEqual(3)
    const first = requests[0]!
    const noteIndex = first.findIndex((message) => textOf(message).includes("- meeting-notes: Turn a meeting transcript into notes."))
    const userIndex = first.findIndex((message) => textOf(message).includes("Make notes from this meeting."))
    expect(noteIndex).toBeGreaterThanOrEqual(0)
    expect(noteIndex).toBeLessThanOrEqual(userIndex)
    expect(JSON.stringify(first)).not.toContain("riddle")
    const tool = requests[1]!.find((message) => message.role === "tool")
    expect(textOf(tool!)).toContain("Write the notes under Decisions and Actions.")
    const notesIn = (messages: ReadonlyArray<Message>) => messages.filter((message) => textOf(message).includes("These skills are available now")).length
    expect(notesIn(requests[2]!)).toBe(1)
    const last = requests.at(-1)!
    expect(notesIn(last)).toBe(2)
    expect(textOf(last.findLast((message) => textOf(message).includes("These skills are available now"))!)).toContain("- riddle: Answer only in riddles.")
  })

  it("sends a picked skill's instructions with the message", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-skill-session-"))
    const style = await makeSkill(root, "house-style", "Write in the house style.", "Sign off as Best, Sam.")
    const offered = Ref.unsafeMake<ReadonlyArray<OfferedSkill>>([])
    const mention = { occurrenceId: "skill", attachment: { type: "mention_skill", path: style.path, name: "house-style" }, placement: { _tag: "trailing" } }
    const requests = await converse(root, offered, [{ text: "Write a thank-you note.", requests: 1, mentions: [mention] }], [[chunk({ role: "assistant", content: "Thank you. Best, Sam" }), chunk({}, "stop")]])
    const user = requests[0]!.findLast((message) => message.role === "user")!
    expect(textOf(user)).toContain("[Skill: house-style")
    expect(textOf(user)).toContain("Sign off as Best, Sam.")
  })
})

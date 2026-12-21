import { mkdir, mkdtemp, writeFile } from "node:fs/promises"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { BunContext } from "@effect/platform-bun"
import { Effect, Either, Option, Ref } from "effect"
import { describe, expect, it } from "vitest"
import { ToolCallId } from "@magnitudedev/acn-protocol/schemas/identifier"
import { materializeMessage } from "../src/attachments"
import { skillsDiffNote, skillsNote } from "../src/prompt"
import type { OfferedSkill } from "../src/services"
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
  workingDirectory: root,
  homeDirectory: root,
  sessionDirectory: join(root, ".session"),
  limitBytes: 50 * 1024,
  shell: machineShell(),
  skills,
  saveImage: () => Effect.die("no images here"),
  reportOutput: () => Effect.void,
})

const converse = async (
  root: string,
  skills: Ref.Ref<ReadonlyArray<OfferedSkill>>,
  turns: Parameters<typeof run>[0]["turns"],
  scripts: Parameters<typeof run>[0]["scripts"],
  before?: (turn: number) => Effect.Effect<void>,
) => (await run({ root, skills, turns, scripts, ...(before ? { before } : {}) })).map((request) => request.messages as ReadonlyArray<Message>)

describe("skills note", () => {
  const skill = (name: string, description: string): OfferedSkill => ({ name, description, path: `/skills/${name}` })

  it("lists each skill by name and omits the note when none are installed", () => {
    const note = skillsNote([skill("meeting-notes", "Turn a transcript into notes."), skill("house-style", "Write in the house style.")], 32_768)
    expect(note).toContain('- meeting-notes: "Turn a transcript into notes."')
    expect(note).toContain('- house-style: "Write in the house style."')
    expect(note).toContain("Ignore them for ordinary conversation")
    expect(note).toContain("call the skill tool")
    expect(skillsNote([], 32_768)).toBeUndefined()
  })

  it("computes minimal mid-session diff notes when skills change", () => {
    const a = skill("meeting-notes", "Notes")
    const b = skill("riddle", "Riddles")
    expect(skillsDiffNote([a], [a], 32_768)).toBeUndefined()
    const added = skillsDiffNote([a], [a, b], 32_768)
    expect(added).toContain("Now available:")
    expect(added).toContain('- riddle: "Riddles"')
    const removed = skillsDiffNote([a, b], [b], 32_768)
    expect(removed).toContain("No longer available: meeting-notes.")
  })

  it("counts JSON escaping in the budget and leaves a valid quoted description", () => {
    const note = skillsNote([skill("quoted", '"\\\n🧠'.repeat(500))], 1)
    const quoted = note!.split("\n")[1]!.slice("- quoted: ".length)
    expect(quoted.length).toBeLessThanOrEqual(570)
    expect(JSON.parse(quoted)).toMatch(/…$/)
  })

  it("shortens descriptions to fit a small context", () => {
    const many = Array.from({ length: 40 }, (_, index) => skill(`skill-${index}`, "word ".repeat(200)))
    const note = skillsNote(many, 8_192)
    expect(note).toBeDefined()
    expect(note!.length).toBeLessThan(8_192 * 0.04 * 4 + 2_000)
    expect(note).toContain("- skill-39: ")
    expect(note).toContain("…")
  })
})

describe("skill tool", () => {
  it("returns raw skill instructions and supporting file paths without baked framing, matching the name in any case", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-skill-tool-"))
    const notes = await makeSkill(root, "meeting-notes", "Notes", "# Meeting notes\nUse the template.", { "template.md": "## Attendees", "refs/style.md": "x", ".hidden": "x" })
    const result = await Effect.runPromise(skillTool.execute({ name: "Meeting-Notes" }, context(root, [notes])).pipe(Effect.provide(BunContext.layer)))
    expect(Option.isNone(result.details)).toBe(true)
    expect(result.content).toHaveLength(2)
    const body = result.content[0]!._tag === "text" ? result.content[0]!.text : ""
    const files = result.content[1]!._tag === "text" ? result.content[1]!.text : ""
    expect(body).toBe("# Meeting notes\nUse the template.")
    expect(body).not.toContain("Skill: meeting-notes")
    expect(body).not.toContain("description: Notes")
    expect(files).not.toContain("[Other files")
    expect(files).toContain(join(notes.path, "template.md"))
    expect(files).toContain(join(notes.path, "refs", "style.md"))
    expect(files).not.toContain(".hidden")
    expect(files).not.toContain(join(notes.path, "SKILL.md"))
  })

  it("names the available skills when asked for one that is not offered", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-skill-tool-"))
    const notes = await makeSkill(root, "meeting-notes", "Notes", "Body")
    const result = await Effect.runPromise(Effect.either(skillTool.execute({ name: "riddle" }, context(root, [notes]))).pipe(Effect.provide(BunContext.layer)))
    expect(Either.isLeft(result)).toBe(true)
    if (Either.isLeft(result)) {
      expect(result.left.message).toContain("There is no skill named riddle.")
      const hint = (result.left.content ?? []).map((b) => b._tag === "text" ? b.text : "").join("\n")
      expect(hint).toContain("meeting-notes")
    }
  })

  it("strips frontmatter with a byte order mark and Windows line endings", () => {
    expect(skillInstructions("﻿---\r\nname: a\r\ndescription: b\r\n---\r\n\r\nDo it.")).toBe("Do it.")
  })
})

describe("a picked skill", () => {
  it("captures raw SKILL.md + files in SkillSnapshot, or snapshot: None when missing", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-skill-mention-"))
    const style = await makeSkill(root, "house-style", "Style", "Use British spelling.", { "examples.md": "colour" })
    const mention = (path: string, name: string) => ({ occurrenceId: path, attachment: { type: "mention_skill" as const, path, name }, placement: { _tag: "trailing" as const } })
    const { parts } = await Effect.runPromise(
      materializeMessage({
        sessionDirectory: join(root, ".session"),
        homeDirectory: root,
        text: "",
        uploads: [],
        mentions: [mention(style.path, "house-style"), mention(join(root, "gone"), "gone")],
      }).pipe(Effect.provide(BunContext.layer)),
    )
    expect(parts[0]?._tag).toBe("skill")
    if (parts[0]?._tag === "skill") {
      expect(parts[0].name).toBe("house-style")
      expect(Option.isSome(parts[0].snapshot)).toBe(true)
      if (Option.isSome(parts[0].snapshot)) {
        expect(parts[0].snapshot.value.skillMd).toContain("Use British spelling.")
        expect(parts[0].snapshot.value.files).toEqual([join(style.path, "examples.md")])
      }
    }
    expect(parts[1]?._tag).toBe("skill")
    if (parts[1]?._tag === "skill") {
      expect(Option.isNone(parts[1].snapshot)).toBe(true)
    }
  })
})

describe("skills in a session", () => {
  it("snapshots baseline skills on open, preserves KV prefix cache, and appends a step-boundary diff when skills change", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-skill-session-"))
    const notes = await makeSkill(root, "meeting-notes", "Turn a meeting transcript into notes.", "Write the notes under Decisions and Actions.")
    const riddle = await makeSkill(root, "riddle", "Answer only in riddles.", "Rhyme.")
    const offered = Ref.unsafeMake<ReadonlyArray<OfferedSkill>>([notes])
    const requests = await converse(
      root,
      offered,
      [{ text: "Make notes from this meeting.", requests: 2 }, { text: "Thanks.", requests: 3 }, { text: "Again.", requests: 4 }],
      [
        [chunk({ role: "assistant", tool_calls: [{ index: 0, id: "k1", type: "function", function: { name: "skill", arguments: JSON.stringify({ name: "meeting-notes" }) } }] }), chunk({}, "tool_calls")],
        [chunk({ content: "Decisions: none." }), chunk({}, "stop")],
        [chunk({ content: "You're welcome." }), chunk({}, "stop")],
      ],
      (index) => index === 2 ? Ref.set(offered, [notes, riddle]) : Effect.void,
    )
    expect(requests.length).toBeGreaterThanOrEqual(3)
    const first = requests[0]!
    const noteIndex = first.findIndex((message) => textOf(message).includes('- meeting-notes: "Turn a meeting transcript into notes."'))
    const userIndex = first.findIndex((message) => textOf(message).includes("Make notes from this meeting."))
    expect(noteIndex).toBeGreaterThanOrEqual(0)
    expect(noteIndex).toBeLessThanOrEqual(userIndex)
    expect(JSON.stringify(first)).not.toContain("riddle")

    const tool = requests[1]!.find((message) => message.role === "tool")
    expect(textOf(tool!)).toContain("Write the notes under Decisions and Actions.")

    // Prefix stays byte-identical on turn 2 and turn 3 (diff note appended at step boundary!).
    const last = requests.at(-1)!
    expect(JSON.stringify(last.slice(0, requests[2]!.length))).toBe(JSON.stringify(requests[2]!))
    const diffMessage = last.findLast((message) => textOf(message).includes("Available skills changed:"))
    expect(diffMessage).toBeDefined()
    expect(textOf(diffMessage!)).toContain('- riddle: "Answer only in riddles."')
  })

  it("sends a picked skill's instructions with frontmatter stripped at render time", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-skill-session-"))
    const style = await makeSkill(root, "house-style", "Write in the house style.", "Sign off as Best, Sam.")
    const offered = Ref.unsafeMake<ReadonlyArray<OfferedSkill>>([])
    const mention = { occurrenceId: "skill", attachment: { type: "mention_skill", path: style.path, name: "house-style" }, placement: { _tag: "trailing" } }
    const requests = await converse(root, offered, [{ text: "Write a thank-you note.", requests: 1, mentions: [mention] }], [[chunk({ role: "assistant", content: "Thank you. Best, Sam" }), chunk({}, "stop")]])
    const user = requests[0]!.findLast((message) => message.role === "user")!
    expect(textOf(user)).toContain("[Skill: house-style")
    expect(textOf(user)).toContain("Sign off as Best, Sam.")
    expect(textOf(user)).not.toContain("description: Write in the house style.")
  })
})

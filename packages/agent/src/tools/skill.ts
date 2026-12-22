import { FileSystem } from "@effect/platform/FileSystem"
import { Path } from "@effect/platform/Path"
import { Effect, Option, Schema } from "effect"
import type { SkillSnapshot } from "@magnitudedev/acn-protocol/schemas/agent-event"
import { cutText } from "./output"
import { defineTool, failure, success, textBlock } from "./tool"

const SkillInput = Schema.Struct({
  name: Schema.String.annotations({ description: "The name of a skill from the list of available skills." }),
})

/** The most files of a skill's folder listed for the model; a larger folder sets `filesTruncated`. */
const MAX_LISTED_FILES = 60
const MAX_DEPTH = 3
const DEFAULT_SKILL_MD_LIMIT_BYTES = 50 * 1024

const FRONTMATTER = /^﻿?---[ \t]*\r?\n[\s\S]*?\r?\n---[ \t]*(?:\r?\n|$)/

/** A skill's instructions: its SKILL.md without the frontmatter, which only names and describes it. */
export const skillInstructions = (text: string) => text.replace(FRONTMATTER, "").replace(/^﻿/, "").trim()

/** The files of a skill's folder other than SKILL.md, as absolute paths, a few levels deep. */
const skillFiles = (folder: string) => Effect.gen(function* () {
  const fs = yield* FileSystem
  const path = yield* Path
  const found: Array<string> = []
  let more = 0
  const visit = (directory: string, depth: number): Effect.Effect<void> => Effect.gen(function* () {
    const names = yield* fs.readDirectory(directory).pipe(Effect.orElseSucceed(() => []))
    for (const name of [...names].sort((a, b) => a.localeCompare(b))) {
      if (name.startsWith(".") || (depth === 0 && name === "SKILL.md")) continue
      const entry = path.join(directory, name)
      const info = yield* fs.stat(entry).pipe(Effect.option)
      if (info._tag === "None") continue
      if (info.value.type === "Directory") {
        if (depth + 1 < MAX_DEPTH) yield* visit(entry, depth + 1)
      } else if (found.length < MAX_LISTED_FILES) found.push(entry)
      else more += 1
    }
  })
  yield* visit(folder, 0)
  return { found, more }
})

/**
 * Shared skill loader used by both `$skill` user mentions and the `skill` tool.
 * Captures raw `SKILL.md` (with separate `skillMdTruncated` flag) and supporting `files[]`
 * (with separate `filesTruncated` flag).
 */
export const loadSkillSnapshot = (folder: string, limitBytes = DEFAULT_SKILL_MD_LIMIT_BYTES) =>
  Effect.gen(function* () {
    const fs = yield* FileSystem
    const path = yield* Path
    const raw = yield* fs.readFileString(path.join(folder, "SKILL.md"))
    const cut = cutText(raw, limitBytes, "head")
    const { found, more } = yield* skillFiles(folder)
    return {
      skillMd: cut.text,
      skillMdTruncated: cut.cut ? Option.some(true) : Option.none(),
      files: found,
      filesTruncated: more > 0 ? Option.some(true) : Option.none(),
    } satisfies SkillSnapshot
  })

/** Deterministic prompt/tool rendering for a loaded skill snapshot. */
export const renderSkillSnapshot = (name: string, folder: string, snapshot: SkillSnapshot): string => {
  const body = skillInstructions(snapshot.skillMd)
  const truncatedNote = Option.exists(snapshot.skillMdTruncated, Boolean)
    ? `\n[SKILL.md truncated; read ${folder}/SKILL.md for the rest]`
    : ""
  const files = snapshot.files.length === 0 ? "" : [
    "",
    "[Other files in this skill's folder, which you can read:]",
    ...snapshot.files,
    ...(Option.exists(snapshot.filesTruncated, Boolean) ? ["[and more files in this folder]"] : []),
  ].join("\n")
  return `Skill: ${name} (${folder})\n\n${body}${truncatedNote}${files}`
}

export const skillTool = defineTool({
  name: "skill",
  readOnly: true,
  description: () => [
    "Start a skill: written instructions for a particular kind of work, from the list of available skills.",
    "Call it with the skill's name as soon as the user's request matches a skill's description, before doing the work, then follow the instructions it returns until the work is done.",
    "It also lists the other files in the skill's folder, such as templates or references, which you can open with read.",
  ].join(" "),
  input: SkillInput,
  execute: (input, context) => Effect.gen(function* () {
    const wanted = input.name.trim().toLowerCase()
    const skill = context.skills.find((candidate) => candidate.name.toLowerCase() === wanted)
    if (skill === undefined) {
      const names = context.skills.map((candidate) => candidate.name)
      return yield* Effect.fail(failure(
        `There is no skill named ${input.name}.`,
        names.length > 0 ? { content: [textBlock(names.join("\n"))] } : {},
      ))
    }
    const fs = yield* FileSystem
    const path = yield* Path
    const raw = yield* fs.readFileString(path.join(skill.path, "SKILL.md")).pipe(
      Effect.mapError(() => failure(`The skill ${skill.name} could not be read from ${skill.path}.`)),
    )
    const { found, more } = yield* skillFiles(skill.path)
    // Persist raw facts (instructions body + optional supporting file list); truncation, spilling,
    // and prompt framing happen via `boundToolOutput` and `request.ts`, never baked into events.
    const blocks = [
      textBlock(skillInstructions(raw)),
      ...(found.length > 0 ? [textBlock(found.join("\n"), { truncated: more > 0 })] : []),
    ]
    return success(blocks)
  }),
})

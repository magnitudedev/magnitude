import { FileSystem } from "@effect/platform/FileSystem"
import { Path } from "@effect/platform/Path"
import { Effect, Schema } from "effect"
import { defineTool, failure, success } from "./tool"

const SkillInput = Schema.Struct({
  name: Schema.String.annotations({ description: "The name of a skill from the list of available skills." }),
})

/** The most files of a skill's folder listed for the model; a larger folder says how many more it holds. */
const MAX_LISTED_FILES = 60
const MAX_DEPTH = 3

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

export const skillTool = defineTool({
  name: "skill",
  description: () => [
    "Start a skill: written instructions for a particular kind of work, from the list of available skills.",
    "Call it with the skill's name as soon as the user's request matches a skill's description, before doing the work, then follow the instructions it returns until the work is done.",
    "It also lists the other files in the skill's folder, such as templates or references, which you can open with read.",
  ].join(" "),
  input: SkillInput,
  execute: (input, context) => Effect.gen(function* () {
    const fs = yield* FileSystem
    const path = yield* Path
    const wanted = input.name.trim().toLowerCase()
    const skill = context.skills.find((candidate) => candidate.name.toLowerCase() === wanted)
    if (skill === undefined) {
      const names = context.skills.map((candidate) => candidate.name)
      return yield* Effect.fail(failure(
        `There is no skill named ${input.name}.`,
        names.length > 0 ? `The available skills are: ${names.join(", ")}.` : "No skills are available now, so do the work without one.",
      ))
    }
    const text = yield* fs.readFileString(path.join(skill.path, "SKILL.md")).pipe(
      Effect.mapError(() => failure(`The skill ${skill.name} could not be read from ${skill.path}.`, "Tell the user, and do the work without it.")),
    )
    const { found, more } = yield* skillFiles(skill.path)
    const files = found.length === 0 ? "" : [
      "",
      "[Other files in this skill's folder, which you can read:]",
      ...found,
      ...(more > 0 ? [`[and ${more} more]`] : []),
    ].join("\n")
    return success(
      `Skill: ${skill.name} (${skill.path})\n\n${skillInstructions(text)}${files}`,
      { _tag: "skill", name: skill.name, path: skill.path },
    )
  }),
})

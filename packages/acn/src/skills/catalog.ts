import { FileSystem, Path } from "@effect/platform"
import { Effect, Option } from "effect"
import {
  SkillFolderId,
  SkillId,
  type OfferedSkill,
  type Skill,
  type SkillFolder,
  type SkillInvocation,
  type SkillsSnapshot,
  type SkillUse,
} from "@magnitudedev/acn-protocol"
import type { SkillsConfig } from "@magnitudedev/storage"

// Reading skills from disk: the folders Magnitude looks in, the skills each holds, and which of two skills
// with the same name is used. Everything here reads; nothing writes.

export const SKILL_FILE = "SKILL.md"

/** The folders every machine is read from, before any the user adds: the cross-agent standard, then Claude's. */
export const builtInFolders = (home: string, path: Path.Path) => [path.join(home, ".agents", "skills"), path.join(home, ".claude", "skills")]

/** What a SKILL.md says about itself: its frontmatter's name and description, who may start it, and its instructions. */
export interface SkillFile {
  readonly name: string
  readonly description: string
  readonly invocation: SkillInvocation
  readonly body: string
  readonly problem: Option.Option<string>
}

const FRONTMATTER = /^﻿?---[ \t]*\r?\n([\s\S]*?)\r?\n---[ \t]*(?:\r?\n|$)/

const yamlBoolean = (value: unknown) => value === true || value === "true"

/**
 * Frontmatter read as one `key: value` per line, for files whose values strict YAML rejects, such as a description
 * with an unquoted colon in it. Each value is the rest of its line, without surrounding quotes.
 */
const plainFrontmatter = (text: string): Record<string, unknown> => {
  const data: Record<string, unknown> = {}
  for (const line of text.split(/\r?\n/)) {
    const field = /^([A-Za-z][\w-]*):[ \t]*(.*)$/.exec(line)
    if (field) data[field[1]!] = field[2]!.trim().replace(/^(["'])(.*)\1$/, "$2")
  }
  return data
}

/** Reads a SKILL.md: a skill without a name or a description is listed with what is missing, and never offered. */
export const parseSkillFile = (text: string): SkillFile => {
  const match = FRONTMATTER.exec(text)
  const body = (match ? text.slice(match[0].length) : text.replace(/^﻿/, "")).trim()
  if (!match) return { name: "", description: "", invocation: "Anyone", body, problem: Option.some("SKILL.md has no frontmatter with a name and a description.") }
  let data: Record<string, unknown>
  try {
    const parsed: unknown = Bun.YAML.parse(match[1]!)
    data = parsed !== null && typeof parsed === "object" && !Array.isArray(parsed) ? parsed as Record<string, unknown> : {}
  } catch {
    data = plainFrontmatter(match[1]!)
    if (Object.keys(data).length === 0) return { name: "", description: "", invocation: "Anyone", body, problem: Option.some("SKILL.md's frontmatter is not valid YAML.") }
  }
  const stringOf = (value: unknown) => typeof value === "string" ? value.trim() : typeof value === "number" ? String(value) : ""
  const name = stringOf(data.name)
  const description = stringOf(data.description).replace(/\s+/g, " ")
  const invocation: SkillInvocation = yamlBoolean(data["disable-model-invocation"]) ? "UserOnly" : data["user-invocable"] === false || data["user-invocable"] === "false" ? "AgentOnly" : "Anyone"
  const problem = name === "" ? Option.some("SKILL.md has no name.") : description === "" ? Option.some("SKILL.md has no description.") : Option.none()
  return { name, description, invocation, body, problem }
}

/** How a skill is used when the user has not chosen: as its file says. A skill only the agent may start is never manual. */
export const effectiveUse = (invocation: SkillInvocation, chosen: Option.Option<SkillUse>): SkillUse => {
  const use = Option.getOrElse(chosen, (): SkillUse => invocation === "UserOnly" ? "Manual" : "Automatic")
  return invocation === "AgentOnly" && use === "Manual" ? "Automatic" : use
}

interface FoundSkill {
  readonly path: string
  readonly file: SkillFile
}

interface ScannedFolder {
  readonly path: string
  readonly holds: "Skills" | "Skill"
  readonly skills: ReadonlyArray<FoundSkill>
  readonly problem: Option.Option<string>
}

const readSkill = (directory: string) => Effect.gen(function* () {
  const fs = yield* FileSystem.FileSystem
  const path = yield* Path.Path
  const text = yield* fs.readFileString(path.join(directory, SKILL_FILE)).pipe(Effect.option)
  return Option.map(text, (content): FoundSkill => ({ path: directory, file: parseSkillFile(content) }))
})

/** A folder's skills: itself when it holds a SKILL.md, else each subfolder that does, followed through links once each. */
export const scanFolder = (folder: string) => Effect.gen(function* () {
  const fs = yield* FileSystem.FileSystem
  const path = yield* Path.Path
  const info = yield* fs.stat(folder).pipe(Effect.option)
  if (Option.isNone(info)) return { path: folder, holds: "Skills", skills: [], problem: Option.some("Folder not found.") } satisfies ScannedFolder
  if (info.value.type !== "Directory") return { path: folder, holds: "Skills", skills: [], problem: Option.some("This is not a folder.") } satisfies ScannedFolder
  const own = yield* readSkill(folder)
  if (Option.isSome(own)) return { path: folder, holds: "Skill", skills: [own.value], problem: Option.none() } satisfies ScannedFolder
  const names = yield* fs.readDirectory(folder).pipe(Effect.either)
  if (names._tag === "Left") return { path: folder, holds: "Skills", skills: [], problem: Option.some("Magnitude can't read this folder.") } satisfies ScannedFolder
  const seen = new Set<string>()
  const skills: Array<FoundSkill> = []
  for (const name of [...names.right].filter((entry) => !entry.startsWith(".")).sort((a, b) => a.localeCompare(b))) {
    const child = path.join(folder, name)
    const real = yield* fs.realPath(child).pipe(Effect.orElseSucceed(() => child))
    if (seen.has(real)) continue
    seen.add(real)
    const childInfo = yield* fs.stat(child).pipe(Effect.option)
    if (Option.isNone(childInfo) || childInfo.value.type !== "Directory") continue
    const skill = yield* readSkill(child)
    if (Option.isSome(skill)) skills.push(skill.value)
  }
  return { path: folder, holds: "Skills", skills, problem: Option.none() } satisfies ScannedFolder
})

/** Every folder in the order skills are looked up: the user's own first, so a skill they added wins over one of the same name. */
const foldersInOrder = (config: SkillsConfig, home: string, path: Path.Path) => [
  ...config.addedFolders.map((folder) => ({ path: folder.path, kind: "Added" as const, enabled: folder.enabled })),
  ...builtInFolders(home, path).map((folder) => ({ path: folder, kind: "BuiltIn" as const, enabled: !config.disabledBuiltInFolders.includes(folder) })),
]

/**
 * The snapshot clients show: built-in folders first, then the user's, and every skill of every enabled folder.
 * Skills are taken in lookup order, so of two with the same name the first is used and the other names it.
 */
export const readSkills = (config: SkillsConfig, home: string) => Effect.gen(function* () {
  const path = yield* Path.Path
  const ordered = foldersInOrder(config, home, path)
  const scanned = yield* Effect.forEach(ordered, (folder) => Effect.map(scanFolder(folder.path), (scan) => ({ ...folder, scan })), { concurrency: 8 })
  const winners = new Map<string, SkillId>()
  const skills: Array<Skill> = []
  for (const folder of scanned) {
    if (!folder.enabled) continue
    for (const found of folder.scan.skills) {
      const id = SkillId.make(found.path)
      const key = found.file.name.toLowerCase()
      const shadowedBy = key === "" ? Option.none<SkillId>() : Option.fromNullable(winners.get(key))
      if (key !== "" && Option.isNone(shadowedBy)) winners.set(key, id)
      skills.push({
        id,
        name: found.file.name === "" ? path.basename(found.path) : found.file.name,
        description: found.file.description,
        folder: SkillFolderId.make(folder.path),
        path: found.path,
        use: effectiveUse(found.file.invocation, Option.fromNullable(config.uses[found.path])),
        invocation: found.file.invocation,
        shadowedBy,
        problem: found.file.problem,
      })
    }
  }
  const folderOf = (folder: (typeof scanned)[number]): SkillFolder => ({
    id: SkillFolderId.make(folder.path),
    path: folder.path,
    kind: folder.kind,
    holds: folder.scan.holds,
    enabled: folder.enabled,
    skillCount: folder.scan.skills.length,
    problem: folder.scan.problem,
  })
  const folders = [...scanned.filter((folder) => folder.kind === "BuiltIn"), ...scanned.filter((folder) => folder.kind === "Added")].map(folderOf)
  return { folders, skills: skills.sort((a, b) => a.name.localeCompare(b.name, undefined, { sensitivity: "base" })) } satisfies SkillsSnapshot
})

/** The skills the agent may start on its own: set to Automatic, readable, and the one used for their name. */
export const offeredSkills = (snapshot: SkillsSnapshot): ReadonlyArray<OfferedSkill> => snapshot.skills
  .filter((skill) => skill.use === "Automatic" && skill.invocation !== "UserOnly" && Option.isNone(skill.problem) && Option.isNone(skill.shadowedBy))
  .map((skill) => ({ name: skill.name, description: skill.description, path: skill.path }))

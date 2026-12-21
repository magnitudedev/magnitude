import { mkdir, mkdtemp, symlink, writeFile } from "node:fs/promises"
import { join } from "node:path"
import { tmpdir } from "node:os"
import { describe, expect, test } from "vitest"
import { BunFileSystem, BunPath } from "@effect/platform-bun"
import { Effect, Layer, Option } from "effect"
import type { SkillsConfig } from "@magnitudedev/storage"
import { effectiveUse, offeredSkills, parseSkillFile, readSkills, scanFolder } from "./catalog"

const platform = Layer.mergeAll(BunFileSystem.layer, BunPath.layer)
const run = <A, E>(effect: Effect.Effect<A, E, never>) => Effect.runPromise(effect)

const skillFile = (name: string, description: string, extra = "") => `---\nname: ${name}\ndescription: ${description}\n${extra}---\n\n# ${name}\n\nDo the thing.\n`

const writeSkill = async (folder: string, directory: string, content: string) => {
  await mkdir(join(folder, directory), { recursive: true })
  await writeFile(join(folder, directory, "SKILL.md"), content)
}

const config = (overrides: Partial<SkillsConfig> = {}): SkillsConfig => ({ addedFolders: [], disabledBuiltInFolders: [], uses: {}, ...overrides })

describe("parseSkillFile", () => {
  test("reads the name, a folded description and the body", () => {
    const file = parseSkillFile("---\nname: meeting-notes\ndescription: >\n  Turn a transcript\n  into notes.\n---\n\n# Notes\nBody text\n")
    expect(file.name).toBe("meeting-notes")
    expect(file.description).toBe("Turn a transcript into notes.")
    expect(file.body).toBe("# Notes\nBody text")
    expect(file.invocation).toBe("Anyone")
    expect(Option.isNone(file.problem)).toBe(true)
  })

  test("accepts a byte order mark and Windows line endings", () => {
    const file = parseSkillFile("﻿---\r\nname: a\r\ndescription: b\r\n---\r\nBody")
    expect(file.name).toBe("a")
    expect(file.body).toBe("Body")
  })

  test("marks who may start it", () => {
    expect(parseSkillFile(skillFile("a", "b", "disable-model-invocation: true\n")).invocation).toBe("UserOnly")
    expect(parseSkillFile(skillFile("a", "b", "user-invocable: false\n")).invocation).toBe("AgentOnly")
  })

  test("names what is missing", () => {
    expect(Option.getOrNull(parseSkillFile("# Just markdown").problem)).toMatch(/no frontmatter/)
    expect(Option.getOrNull(parseSkillFile("---\ndescription: x\n---\n").problem)).toBe("SKILL.md has no name.")
    expect(Option.getOrNull(parseSkillFile("---\nname: x\n---\n").problem)).toBe("SKILL.md has no description.")
    expect(Option.getOrNull(parseSkillFile("---\n[unclosed\n---\n").problem)).toMatch(/not valid YAML/)
  })

  test("reads a description with an unquoted colon, which strict YAML rejects", () => {
    const file = parseSkillFile("---\nname: house-style\ndescription: Write in the house style: British spelling, sign off as Best, Sam.\ndisable-model-invocation: true\n---\nBody")
    expect(file.name).toBe("house-style")
    expect(file.description).toBe("Write in the house style: British spelling, sign off as Best, Sam.")
    expect(file.invocation).toBe("UserOnly")
    expect(Option.isNone(file.problem)).toBe(true)
  })
})

describe("effectiveUse", () => {
  test("follows the file until the user chooses", () => {
    expect(effectiveUse("Anyone", Option.none())).toBe("Automatic")
    expect(effectiveUse("UserOnly", Option.none())).toBe("Manual")
    expect(effectiveUse("Anyone", Option.some("Off"))).toBe("Off")
  })

  test("never makes an agent-only skill manual", () => {
    expect(effectiveUse("AgentOnly", Option.some("Manual"))).toBe("Automatic")
  })
})

describe("scanFolder", () => {
  test("reads each subfolder with a SKILL.md, skipping hidden folders, files and repeated links", async () => {
    const folder = await mkdtemp(join(tmpdir(), "magnitude-skills-"))
    await writeSkill(folder, "beta", skillFile("beta", "B"))
    await writeSkill(folder, "alpha", skillFile("alpha", "A"))
    await writeSkill(folder, ".hidden", skillFile("hidden", "H"))
    await mkdir(join(folder, "empty"))
    await writeFile(join(folder, "notes.md"), "not a skill")
    await symlink(join(folder, "alpha"), join(folder, "zeta-link"))
    const scan = await run(scanFolder(folder).pipe(Effect.provide(platform)))
    expect(scan.holds).toBe("Skills")
    expect(scan.skills.map((skill) => skill.file.name)).toEqual(["alpha", "beta"])
  })

  test("treats a folder holding a SKILL.md as one skill", async () => {
    const folder = await mkdtemp(join(tmpdir(), "magnitude-skill-"))
    await writeFile(join(folder, "SKILL.md"), skillFile("solo", "One"))
    const scan = await run(scanFolder(folder).pipe(Effect.provide(platform)))
    expect(scan.holds).toBe("Skill")
    expect(scan.skills.map((skill) => skill.path)).toEqual([folder])
  })

  test("reports a missing folder", async () => {
    const scan = await run(scanFolder(join(tmpdir(), "magnitude-no-such-folder-")).pipe(Effect.provide(platform)))
    expect(Option.getOrNull(scan.problem)).toBe("Folder not found.")
  })
})

describe("readSkills", () => {
  const setUp = async () => {
    const home = await mkdtemp(join(tmpdir(), "magnitude-home-"))
    const agents = join(home, ".agents", "skills")
    const claude = join(home, ".claude", "skills")
    const added = await mkdtemp(join(tmpdir(), "magnitude-added-"))
    await writeSkill(agents, "notes", skillFile("notes", "From agents"))
    await writeSkill(claude, "notes", skillFile("Notes", "From claude"))
    await writeSkill(claude, "riddle", skillFile("riddle", "Riddles"))
    await writeSkill(claude, "manual", skillFile("manual", "Mine", "disable-model-invocation: true\n"))
    await writeSkill(claude, "broken", "no frontmatter")
    await writeSkill(added, "riddle", skillFile("riddle", "Team riddles"))
    return { home, agents, claude, added }
  }

  test("lists built-in folders first and lets the earliest folder win a name, case-insensitively", async () => {
    const { home, agents, claude, added } = await setUp()
    const snapshot = await run(readSkills(config({ addedFolders: [{ path: added, enabled: true }] }), home).pipe(Effect.provide(platform)))
    expect(snapshot.folders.map((folder) => [folder.path, folder.kind, folder.skillCount])).toEqual([
      [agents, "BuiltIn", 1],
      [claude, "BuiltIn", 4],
      [added, "Added", 1],
    ])
    const byPath = new Map(snapshot.skills.map((skill) => [skill.path, skill]))
    expect(Option.getOrNull(byPath.get(join(claude, "notes"))!.shadowedBy)).toBe(join(agents, "notes"))
    expect(Option.getOrNull(byPath.get(join(claude, "riddle"))!.shadowedBy)).toBe(join(added, "riddle"))
    expect(Option.isNone(byPath.get(join(added, "riddle"))!.shadowedBy)).toBe(true)
    expect(byPath.get(join(claude, "broken"))!.name).toBe("broken")
    expect(Option.isSome(byPath.get(join(claude, "broken"))!.problem)).toBe(true)
  })

  test("offers only automatic, readable skills that win their name", async () => {
    const { home, agents, added } = await setUp()
    const snapshot = await run(readSkills(config({ addedFolders: [{ path: added, enabled: true }] }), home).pipe(Effect.provide(platform)))
    expect(offeredSkills(snapshot).map((skill) => skill.path).sort()).toEqual([join(added, "riddle"), join(agents, "notes")].sort())
  })

  test("leaves out the skills of a switched-off folder and applies chosen uses", async () => {
    const { home, agents, claude } = await setUp()
    const snapshot = await run(readSkills(config({ disabledBuiltInFolders: [agents], uses: { [join(claude, "riddle")]: "Off" } }), home).pipe(Effect.provide(platform)))
    expect(snapshot.folders.find((folder) => folder.path === agents)!.enabled).toBe(false)
    expect(snapshot.skills.some((skill) => skill.path.startsWith(agents))).toBe(false)
    expect(snapshot.skills.find((skill) => skill.path === join(claude, "riddle"))!.use).toBe("Off")
    expect(offeredSkills(snapshot).map((skill) => skill.name)).toEqual(["Notes"])
  })
})

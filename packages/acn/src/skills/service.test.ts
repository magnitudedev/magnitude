import { mkdir, mkdtemp, readFile, writeFile } from "node:fs/promises"
import { join } from "node:path"
import { tmpdir } from "node:os"
import { describe, expect, test } from "vitest"
import { BunFileSystem, BunPath } from "@effect/platform-bun"
import { Chunk, Effect, Either, Layer, Option, Stream } from "effect"
import { SkillFolderId, SkillId } from "@magnitudedev/acn-protocol"
import { SkillCatalog, skillCatalogLayer } from "./service"

const catalogIn = (dataDir: string) => skillCatalogLayer(dataDir).pipe(Layer.provide(Layer.mergeAll(BunFileSystem.layer, BunPath.layer)))

const withCatalog = <A, E>(dataDir: string, f: (catalog: SkillCatalog["Type"]) => Effect.Effect<A, E>) =>
  Effect.runPromise(Effect.flatMap(SkillCatalog, f).pipe(Effect.provide(catalogIn(dataDir))))

const teamFolder = async () => {
  const folder = await mkdtemp(join(tmpdir(), "magnitude-team-skills-"))
  await mkdir(join(folder, "house-style"))
  await writeFile(join(folder, "house-style", "SKILL.md"), "---\nname: house-style\ndescription: Write in the team style\n---\nUse British spelling.\n")
  return folder
}

describe("SkillCatalog", () => {
  test("adds a folder, saves a skill's use, and removes the folder", async () => {
    const dataDir = await mkdtemp(join(tmpdir(), "magnitude-data-"))
    const folder = await teamFolder()
    const skill = SkillId.make(join(folder, "house-style"))
    const snapshot = await withCatalog(dataDir, (catalog) => Effect.gen(function* () {
      yield* catalog.addFolder(`${folder}/`)
      yield* catalog.addFolder(folder)
      yield* catalog.setUse(skill, "Manual")
      return yield* Stream.runHead(catalog.watch)
    }))
    const value = Option.getOrThrow(snapshot)
    expect(value.folders.filter((entry) => entry.path === folder)).toHaveLength(1)
    expect(value.skills.find((entry) => entry.id === skill)?.use).toBe("Manual")
    const saved = JSON.parse(await readFile(join(dataDir, "config.json"), "utf8"))
    expect(saved.skills.addedFolders).toEqual([{ path: folder, enabled: true }])
    expect(saved.skills.uses[skill]).toBe("Manual")

    const offered = await withCatalog(dataDir, (catalog) => catalog.offered)
    expect(offered.some((entry) => entry.path === skill)).toBe(false)

    const after = await withCatalog(dataDir, (catalog) => catalog.removeFolder(SkillFolderId.make(folder)).pipe(Effect.zipRight(Stream.runHead(catalog.watch))))
    expect(Option.getOrThrow(after).folders.some((entry) => entry.path === folder)).toBe(false)
  })

  test("refuses relative paths, missing folders and folders it did not add", async () => {
    const dataDir = await mkdtemp(join(tmpdir(), "magnitude-data-"))
    const results = await withCatalog(dataDir, (catalog) => Effect.all([
      Effect.either(catalog.addFolder("skills")),
      Effect.either(catalog.addFolder(join(tmpdir(), "magnitude-missing-skill-folder"))),
      Effect.either(catalog.removeFolder(SkillFolderId.make("/nowhere"))),
      Effect.either(catalog.setFolderEnabled(SkillFolderId.make("/nowhere"), false)),
    ]))
    const messages = results.map((result) => Either.isLeft(result) ? result.left.message : "")
    expect(messages[0]).toBe("Choose a full folder path.")
    expect(messages[1]).toMatch(/Folder not found/)
    expect(messages[2]).toMatch(/Only folders you added/)
    expect(messages[3]).toMatch(/not in your list/)
  })

  test("switching an added folder off leaves its skills out of what the agent is offered", async () => {
    const dataDir = await mkdtemp(join(tmpdir(), "magnitude-data-"))
    const folder = await teamFolder()
    const [before, after] = await withCatalog(dataDir, (catalog) => Effect.gen(function* () {
      yield* catalog.addFolder(folder)
      const before = yield* catalog.offered
      yield* catalog.setFolderEnabled(SkillFolderId.make(folder), false)
      return [before, yield* catalog.offered] as const
    }))
    expect(before.some((entry) => entry.name === "house-style")).toBe(true)
    expect(after.some((entry) => entry.name === "house-style")).toBe(false)
  })

  test("watch emits again after a change", async () => {
    const dataDir = await mkdtemp(join(tmpdir(), "magnitude-data-"))
    const folder = await teamFolder()
    const emitted = await withCatalog(dataDir, (catalog) => Effect.gen(function* () {
      const fiber = yield* Stream.take(catalog.watch, 2).pipe(Stream.runCollect, Effect.fork)
      yield* Effect.sleep("50 millis")
      yield* catalog.addFolder(folder)
      return yield* fiber.await
    }).pipe(Effect.flatten))
    const [first, second] = Chunk.toReadonlyArray(emitted)
    expect(first!.folders.some((entry) => entry.path === folder)).toBe(false)
    expect(second!.folders.some((entry) => entry.path === folder)).toBe(true)
  })
})

import { FileSystem, Path } from "@effect/platform"
import { Context, Effect, Layer, Option, PubSub, Schedule, Stream } from "effect"
import { homedir } from "node:os"
import { isAbsolute, normalize } from "node:path"
import {
  SkillsFailed,
  type OfferedSkill,
  type SkillFolderId,
  type SkillId,
  type SkillsSnapshot,
  type SkillUse,
} from "@magnitudedev/acn-protocol"
import { GlobalStorage, makeConfigStorage, makeGlobalStorage, type SkillsConfig } from "@magnitudedev/storage"
import { builtInFolders, offeredSkills, readSkills, scanFolder } from "./catalog"

/**
 * The skill folders and skills: `watch` emits them on subscribe and again whenever they change (after any setting
 * changes, and on a two-second scan while observed); `offered` reads the skills the agent may start fresh from disk.
 */
export interface SkillCatalogApi {
  readonly watch: Stream.Stream<SkillsSnapshot>
  readonly offered: Effect.Effect<ReadonlyArray<OfferedSkill>>
  readonly addFolder: (path: string) => Effect.Effect<void, SkillsFailed>
  readonly removeFolder: (folder: SkillFolderId) => Effect.Effect<void, SkillsFailed>
  readonly setFolderEnabled: (folder: SkillFolderId, enabled: boolean) => Effect.Effect<void, SkillsFailed>
  readonly setUse: (skill: SkillId, use: SkillUse) => Effect.Effect<void, SkillsFailed>
}
export class SkillCatalog extends Context.Tag("SkillCatalog")<SkillCatalog, SkillCatalogApi>() {}

const EMPTY: SkillsConfig = { addedFolders: [], disabledBuiltInFolders: [], uses: {} }

const unsaved = new SkillsFailed({ message: "Your skill settings could not be saved. Check access to the Magnitude configuration and try again." })

/** The skill catalog for the Magnitude data folder `dataDir`, whose configuration keeps the user's skill settings. */
export const skillCatalogLayer = (dataDir: string) => Layer.effect(SkillCatalog, Effect.gen(function* () {
  const fs = yield* FileSystem.FileSystem
  const path = yield* Path.Path
  const config = yield* makeConfigStorage().pipe(Effect.provideService(GlobalStorage, makeGlobalStorage({ root: dataDir })))
  const writes = yield* Effect.makeSemaphore(1)
  const changed = yield* PubSub.sliding<void>(1)
  const home = homedir()
  const provide = <A, E>(effect: Effect.Effect<A, E, FileSystem.FileSystem | Path.Path>) => effect.pipe(Effect.provideService(FileSystem.FileSystem, fs), Effect.provideService(Path.Path, path))

  const settings = config.load().pipe(
    Effect.map((saved) => Option.getOrElse(saved.skills, () => EMPTY)),
    Effect.orElseSucceed(() => EMPTY),
  )
  const snapshot = Effect.flatMap(settings, (current) => provide(readSkills(current, home)))
  const update = (f: (current: SkillsConfig) => SkillsConfig) =>
    writes.withPermits(1)(config.update((saved) => ({ ...saved, skills: Option.some(f(Option.getOrElse(saved.skills, () => EMPTY))) }))).pipe(
      Effect.mapError(() => unsaved),
      Effect.zipRight(PubSub.publish(changed, undefined)),
      Effect.asVoid,
    )

  return SkillCatalog.of({
    watch: Stream.concat(Stream.succeed(undefined), Stream.merge(Stream.fromPubSub(changed), Stream.fromSchedule(Schedule.spaced("2 seconds")))).pipe(
      Stream.mapEffect(() => snapshot),
      Stream.changesWith((a, b) => JSON.stringify(a) === JSON.stringify(b)),
    ),
    offered: Effect.map(snapshot, offeredSkills),
    addFolder: (raw) => Effect.gen(function* () {
      const trimmed = raw.trim()
      if (trimmed.length === 0 || !isAbsolute(trimmed)) return yield* new SkillsFailed({ message: "Choose a full folder path." })
      const folder = normalize(trimmed).replace(/[\\/]+$/, "")
      const scan = yield* provide(scanFolder(folder))
      if (Option.isSome(scan.problem)) return yield* new SkillsFailed({ message: `${folder} can't be added: ${scan.problem.value}` })
      if (builtInFolders(home, path).includes(folder)) return yield* new SkillsFailed({ message: "Magnitude already reads skills from this folder." })
      yield* update((current) => current.addedFolders.some((existing) => existing.path === folder)
        ? current
        : { ...current, addedFolders: [...current.addedFolders, { path: folder, enabled: true }] })
    }),
    removeFolder: (folder) => Effect.gen(function* () {
      const current = yield* settings
      if (!current.addedFolders.some((existing) => existing.path === folder)) {
        return yield* new SkillsFailed({ message: "Only folders you added can be removed. Switch a built-in folder off instead." })
      }
      yield* update((latest) => ({ ...latest, addedFolders: latest.addedFolders.filter((existing) => existing.path !== folder) }))
    }),
    setFolderEnabled: (folder, enabled) => Effect.gen(function* () {
      if (builtInFolders(home, path).includes(folder)) {
        return yield* update((current) => ({
          ...current,
          disabledBuiltInFolders: enabled ? current.disabledBuiltInFolders.filter((path) => path !== folder) : [...new Set([...current.disabledBuiltInFolders, folder])],
        }))
      }
      const current = yield* settings
      if (!current.addedFolders.some((existing) => existing.path === folder)) return yield* new SkillsFailed({ message: "That skill folder is not in your list." })
      yield* update((latest) => ({ ...latest, addedFolders: latest.addedFolders.map((existing) => existing.path === folder ? { ...existing, enabled } : existing) }))
    }),
    setUse: (skill, use) => update((current) => ({ ...current, uses: { ...current.uses, [skill]: use } })),
  })
}))

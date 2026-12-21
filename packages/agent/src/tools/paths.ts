import { FileSystem } from "@effect/platform/FileSystem"
import { Path } from "@effect/platform/Path"
import { Effect, Exit, Option } from "effect"
import { failure, textBlock } from "./tool"

/**
 * An input path as an absolute one: `~` is the home folder, an absolute path is kept as given,
 * and a relative path resolves under the session's working folder.
 */
export const resolvePath = (
  input: string,
  workingDirectory: string,
  homeDirectory: string = workingDirectory,
) => Effect.map(Path, (path) => {
  const trimmed = input.trim()
  if (trimmed === "~") return homeDirectory
  if (trimmed.startsWith("~/") || trimmed.startsWith("~\\")) return path.join(homeDirectory, trimmed.slice(2))
  return path.isAbsolute(trimmed) ? path.normalize(trimmed) : path.resolve(workingDirectory, trimmed)
})

const distance = (left: string, right: string) => {
  const a = left.toLowerCase()
  const b = right.toLowerCase()
  const row = Array.from({ length: b.length + 1 }, (_, index) => index)
  for (let i = 1; i <= a.length; i++) {
    let previous = row[0]!
    row[0] = i
    for (let j = 1; j <= b.length; j++) {
      const current = row[j]!
      row[j] = Math.min(row[j]! + 1, row[j - 1]! + 1, previous + (a[i - 1] === b[j - 1] ? 0 : 1))
      previous = current
    }
  }
  return row[b.length]!
}

/** Names in the missing path's folder close to its name, for a "did you mean" hint. */
export const nearMisses = (missing: string) => Effect.gen(function* () {
  const fs = yield* FileSystem
  const path = yield* Path
  const directory = path.dirname(missing)
  const name = path.basename(missing)
  const names = yield* fs.readDirectory(directory).pipe(Effect.orElseSucceed((): ReadonlyArray<string> => []))
  return names
    .map((candidate) => ({ candidate, score: candidate.toLowerCase().includes(name.toLowerCase()) ? 0 : distance(candidate, name) }))
    .filter(({ score }) => score <= Math.max(2, Math.floor(name.length / 3)))
    .sort((left, right) => left.score - right.score)
    .slice(0, 5)
    .map(({ candidate }) => path.join(directory, candidate))
})

/**
 * An existing file a tool may change: a regular file (not a folder, pipe or device) whose owner may write it. A
 * file the user made read-only is refused, since the rename that writes it would otherwise replace it regardless.
 */
export const changeableFile = (target: string) => Effect.gen(function* () {
  const fs = yield* FileSystem
  const info = yield* fs.stat(target).pipe(Effect.catchAll(() => Effect.flatMap(nearMisses(target), (candidates) => Effect.fail(failure(
    `${target} does not exist.`,
    candidates.length > 0 ? { content: [textBlock(candidates.join("\n"))] } : {},
  )))))
  if (info.type === "Directory") return yield* Effect.fail(failure(`${target} is a folder.`))
  if (info.type !== "File") return yield* Effect.fail(failure(`${target} is not a regular file (it is a ${info.type}).`))
  if ((info.mode & 0o200) === 0) return yield* Effect.fail(failure(`${target} is read-only.`))
  return info
})

const withoutAccents =(name: string) => name.normalize("NFD").replace(/\p{M}/gu, "").normalize("NFC")

/**
 * The one name in the missing path's folder that differs from its name only in accents or Unicode form, if
 * there is exactly one: small models drop accents ("resumé" for "résumé"), and Linux tells NFC and NFD names apart.
 */
export const accentTwin = (missing: string) => Effect.gen(function* () {
  const fs = yield* FileSystem
  const path = yield* Path
  const wanted = withoutAccents(path.basename(missing))
  const names = yield* fs.readDirectory(path.dirname(missing)).pipe(Effect.orElseSucceed((): ReadonlyArray<string> => []))
  const twins = names.filter((name) => withoutAccents(name) === wanted)
  return twins.length === 1 ? Option.some(path.join(path.dirname(missing), twins[0]!)) : Option.none<string>()
})

/**
 * Writes through a temporary file and a rename, so a stop never leaves a half-written file. A link is written
 * through to the file it points at, and an existing file keeps its permissions.
 */
export const writeAtomically = (target: string, content: string | Uint8Array) => Effect.gen(function* () {
  const fs = yield* FileSystem
  const path = yield* Path
  const destination = yield* fs.realPath(target).pipe(Effect.orElseSucceed(() => target))
  const mode = yield* fs.stat(destination).pipe(Effect.map((info) => info.mode & 0o7777), Effect.option)
  yield* fs.makeDirectory(path.dirname(destination), { recursive: true })
  const temporary = path.join(path.dirname(destination), `.${path.basename(destination)}.${process.pid}.${Date.now()}.tmp`)
  yield* Effect.gen(function* () {
    yield* typeof content === "string" ? fs.writeFileString(temporary, content) : fs.writeFile(temporary, content)
    if (mode._tag === "Some") yield* fs.chmod(temporary, mode.value).pipe(Effect.ignore)
    yield* fs.rename(temporary, destination)
  }).pipe(Effect.onExit((exit) => Exit.isSuccess(exit) ? Effect.void : fs.remove(temporary).pipe(Effect.ignore)))
})

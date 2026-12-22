import { mkdir, mkdtemp, readdir, readFile, symlink, writeFile } from "node:fs/promises"
import { join } from "node:path"
import { tmpdir } from "node:os"
import { describe, expect, it } from "vitest"
import { Data, Deferred, Effect, Either, Fiber } from "effect"
import { DirectoryPathSchema, RelativePathSchema } from "@magnitudedev/acn-protocol"
import { FileSystemManager, type OpenedDirectory } from "./file-system-manager"
import { Layer } from "effect"
import { BunCommandExecutor, BunFileSystem, BunPath } from "@effect/platform-bun"
import { FileSystemManagerLive } from "./file-system-manager"

const testFileSystemManagerLayer = FileSystemManagerLive.pipe(Layer.provide(Layer.mergeAll(
  BunFileSystem.layer,
  BunPath.layer,
  BunCommandExecutor.layer.pipe(Layer.provide(BunFileSystem.layer)),
)))

const path = RelativePathSchema.make

const withOpenRoot = <A, E>(
  body: (open: OpenedDirectory, root: string) => Effect.Effect<A, E>,
): Promise<A> =>
  Effect.runPromise(Effect.gen(function* () {
    const root = yield* Effect.promise(() => mkdtemp(join(tmpdir(), "magnitude-fsm-")))
    return yield* Effect.gen(function* () {
      const fileSystem = yield* FileSystemManager
      const open = yield* fileSystem.openDirectory(DirectoryPathSchema.make(root))
      return yield* body(open, root)
    }).pipe(Effect.provide(testFileSystemManagerLayer))
  }))

describe("FileSystemManager", () => {
  it("normalizes directory input lexically and rejects unusable input", async () => {
    await Effect.runPromise(Effect.gen(function* () {
      const fileSystem = yield* FileSystemManager
      expect(yield* fileSystem.normalizeDirectory("/a/b/../c/")).toBe("/a/c")
      const empty = yield* Effect.either(fileSystem.normalizeDirectory("   "))
      expect(Either.isLeft(empty)).toBe(true)
    }).pipe(Effect.provide(testFileSystemManagerLayer)))
  })

  it("opening a missing or non-directory path fails with its precise error", async () => {
    await Effect.runPromise(Effect.gen(function* () {
      const root = yield* Effect.promise(() => mkdtemp(join(tmpdir(), "magnitude-fsm-")))
      yield* Effect.promise(() => writeFile(join(root, "file.txt"), "x"))
      const fileSystem = yield* FileSystemManager
      const missing = yield* Effect.either(
        fileSystem.openDirectory(DirectoryPathSchema.make(join(root, "missing"))),
      )
      expect(Either.isLeft(missing)).toBe(true)
      if (Either.isLeft(missing)) expect(missing.left._tag).toBe("DirectoryNotFound")
      const file = yield* Effect.either(
        fileSystem.openDirectory(DirectoryPathSchema.make(join(root, "file.txt"))),
      )
      expect(Either.isLeft(file)).toBe(true)
      if (Either.isLeft(file)) expect(file.left._tag).toBe("PathNotDirectory")
    }).pipe(Effect.provide(testFileSystemManagerLayer)))
  })

  it("rejects symlinked targets and symlinked ancestors inside an opened root", async () => {
    await withOpenRoot((open, root) => Effect.gen(function* () {
      yield* Effect.promise(async () => {
        await mkdir(join(root, "real"))
        await writeFile(join(root, "real", "file.txt"), "content")
        await symlink(join(root, "real"), join(root, "linked"))
        await symlink(join(root, "real", "file.txt"), join(root, "linked-file.txt"))
      })
      const linkedFile = yield* Effect.either(open.readFile(path("linked-file.txt")))
      expect(Either.isLeft(linkedFile)).toBe(true)
      if (Either.isLeft(linkedFile)) expect(linkedFile.left._tag).toBe("FileAccessDenied")

      const throughLinkedDirectory = yield* Effect.either(
        open.readFile(path("linked/file.txt")),
      )
      expect(Either.isLeft(throughLinkedDirectory)).toBe(true)
      if (Either.isLeft(throughLinkedDirectory)) {
        expect(throughLinkedDirectory.left._tag).toBe("FileAccessDenied")
      }

      const direct = yield* open.readFile(path("real/file.txt"))
      expect(new TextDecoder().decode(direct)).toBe("content")
    }))
  })

  it("listDirectory omits symlinks and reports kinds with sizes", async () => {
    await withOpenRoot((open, root) => Effect.gen(function* () {
      yield* Effect.promise(async () => {
        await mkdir(join(root, "sub"))
        await writeFile(join(root, "a.txt"), "aaaa")
        await symlink(join(root, "a.txt"), join(root, "link.txt"))
      })
      const entries = yield* open.listDirectory(path(""))
      const names = entries.map((entry) => entry.name).sort()
      expect(names).toEqual(["a.txt", "sub"])
    }))
  })

  it("walkFiles is bounded and skips dot entries", async () => {
    await withOpenRoot((open, root) => Effect.gen(function* () {
      yield* Effect.promise(async () => {
        await mkdir(join(root, ".hidden"))
        await writeFile(join(root, ".hidden", "secret.txt"), "x")
        await mkdir(join(root, "src"))
        for (let index = 0; index < 5; index++) {
          await writeFile(join(root, "src", `file-${index}.ts`), "x")
        }
      })
      const files = yield* open.walkFiles({ limit: 3 })
      expect(files).toHaveLength(3)
      expect(files.every((file) => !file.includes(".hidden"))).toBe(true)
    }))
  })

  it("writeFileAtomic aborts on guard failure and leaves the target untouched", async () => {
    await withOpenRoot((open, root) => Effect.gen(function* () {
      yield* Effect.promise(() => writeFile(join(root, "target.txt"), "before"))
      class GuardRejected extends Data.TaggedError("GuardRejected") {}
      const rejected = yield* Effect.either(open.writeFileAtomic(
        path("target.txt"),
        new TextEncoder().encode("after"),
        { guard: Effect.fail(new GuardRejected()) },
      ))
      expect(Either.isLeft(rejected)).toBe(true)
      expect(yield* Effect.promise(() => readFile(join(root, "target.txt"), "utf8"))).toBe("before")

      yield* open.writeFileAtomic(path("target.txt"), new TextEncoder().encode("after"))
      expect(yield* Effect.promise(() => readFile(join(root, "target.txt"), "utf8"))).toBe("after")
    }))
  })

  it("moveEntry never overwrites an existing destination", async () => {
    await withOpenRoot((open, root) => Effect.gen(function* () {
      yield* Effect.promise(async () => {
        await writeFile(join(root, "source.txt"), "source")
        await writeFile(join(root, "taken.txt"), "taken")
      })
      const conflict = yield* Effect.either(
        open.moveEntry(path("source.txt"), path("taken.txt")),
      )
      expect(Either.isLeft(conflict)).toBe(true)
      if (Either.isLeft(conflict)) expect(conflict.left._tag).toBe("FileAlreadyExists")

      yield* open.moveEntry(path("source.txt"), path("moved.txt"))
      expect(yield* Effect.promise(() => readFile(join(root, "moved.txt"), "utf8"))).toBe("source")
    }))
  })

  it("writeFileAtomic serializes guard+commit per canonical path across opened directories without blocking other files", async () => {
    await Effect.runPromise(Effect.gen(function* () {
      const parent = yield* Effect.promise(() => mkdtemp(join(tmpdir(), "magnitude-fsm-race-")))
      const realRoot = join(parent, "real")
      const linkedRoot = join(parent, "linked")
      yield* Effect.promise(async () => {
        await mkdir(realRoot)
        await symlink(realRoot, linkedRoot)
        await writeFile(join(realRoot, "target.txt"), "v0")
        await writeFile(join(realRoot, "other.txt"), "o0")
      })

      const fileSystem = yield* FileSystemManager
      const openReal = yield* fileSystem.openDirectory(DirectoryPathSchema.make(realRoot))
      const openLinked = yield* fileSystem.openDirectory(DirectoryPathSchema.make(linkedRoot))

      class GuardRejected extends Data.TaggedError("GuardRejected") {}
      const firstInGuard = yield* Deferred.make<void>()
      const releaseFirst = yield* Deferred.make<void>()
      let secondGuardEntered = false
      let secondObserved: string | undefined

      const firstFiber = yield* Effect.fork(Effect.either(openReal.writeFileAtomic(
        path("target.txt"),
        new TextEncoder().encode("v1"),
        {
          guard: Effect.gen(function* () {
            const seen = new TextDecoder().decode(yield* openReal.readFile(path("target.txt")))
            if (seen !== "v0") return yield* new GuardRejected()
            yield* Deferred.succeed(firstInGuard, undefined)
            yield* Deferred.await(releaseFirst)
          }),
        },
      )))

      yield* Deferred.await(firstInGuard)

      // A concurrent write to a different file proceeds while target.txt's lock is held.
      yield* openReal.writeFileAtomic(path("other.txt"), new TextEncoder().encode("o1"))
      expect(yield* Effect.promise(() => readFile(join(realRoot, "other.txt"), "utf8"))).toBe("o1")

      // A concurrent write to the same canonical target via a symlinked root alias must wait
      // until the first write commits, then observe "v1" in its guard and abort cleanly.
      const secondFiber = yield* Effect.fork(Effect.either(openLinked.writeFileAtomic(
        path("target.txt"),
        new TextEncoder().encode("v2"),
        {
          guard: Effect.gen(function* () {
            secondGuardEntered = true
            secondObserved = new TextDecoder().decode(yield* openLinked.readFile(path("target.txt")))
            if (secondObserved !== "v0") return yield* new GuardRejected()
          }),
        },
      )))

      yield* Effect.sleep("25 millis")
      expect(secondGuardEntered).toBe(false)

      yield* Deferred.succeed(releaseFirst, undefined)
      const [firstOutcome, secondOutcome] = yield* Effect.all([Fiber.join(firstFiber), Fiber.join(secondFiber)])
      expect(Either.isRight(firstOutcome)).toBe(true)
      expect(Either.isLeft(secondOutcome) && secondOutcome.left._tag).toBe("GuardRejected")
      expect(secondObserved).toBe("v1")
      expect(yield* Effect.promise(() => readFile(join(realRoot, "target.txt"), "utf8"))).toBe("v1")
      expect((yield* Effect.promise(() => readdir(realRoot))).sort()).toEqual(["other.txt", "target.txt"])
    }).pipe(Effect.provide(testFileSystemManagerLayer)))
  })

  it("moveEntry serializes concurrent moves to the same destination so only one succeeds", async () => {
    await withOpenRoot((open, root) => Effect.gen(function* () {
      yield* Effect.promise(async () => {
        await writeFile(join(root, "a.txt"), "from-a")
        await writeFile(join(root, "b.txt"), "from-b")
      })
      const [first, second] = yield* Effect.all([
        Effect.either(open.moveEntry(path("a.txt"), path("dest.txt"))),
        Effect.either(open.moveEntry(path("b.txt"), path("dest.txt"))),
      ], { concurrency: "unbounded" })
      const succeeded = [first, second].filter(Either.isRight)
      const failed = [first, second].filter(Either.isLeft)
      expect(succeeded).toHaveLength(1)
      expect(failed).toHaveLength(1)
      expect(failed[0]!.left._tag).toBe("FileAlreadyExists")
      const winner = Either.isRight(first) ? "from-a" : "from-b"
      expect(yield* Effect.promise(() => readFile(join(root, "dest.txt"), "utf8"))).toBe(winner)
    }))
  })
})

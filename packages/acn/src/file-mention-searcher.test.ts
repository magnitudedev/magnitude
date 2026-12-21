import { chmod, mkdir, mkdtemp, readFile, stat, writeFile } from "node:fs/promises"
import { createHash } from "node:crypto"
import { join } from "node:path"
import { tmpdir } from "node:os"
import { describe, expect, test } from "vitest"
import { FileSystem } from "@effect/platform/FileSystem"
import { BunCommandExecutor, BunFileSystem, BunPath } from "@effect/platform-bun"
import { Deferred, Effect, Either, Fiber, Layer, Option, Ref, TestClock, TestContext } from "effect"
import { DirectoryPathSchema } from "@magnitudedev/acn-protocol"
import { FileMentionSearcher, FileMentionSearcherLive, makeFileMentionSearcherLayer } from "./file-mention-searcher"
import { FileSystemManagerLive } from "./file-system-manager"

const platform = Layer.mergeAll(
  BunFileSystem.layer,
  BunPath.layer,
  BunCommandExecutor.layer.pipe(Layer.provide(BunFileSystem.layer)),
)

const searcherLayer = FileMentionSearcherLive.pipe(
  Layer.provide(Layer.mergeAll(
    FileSystemManagerLive.pipe(Layer.provide(platform)),
    platform,
  )),
)

async function makeCwd(): Promise<string> {
  return mkdtemp(join(tmpdir(), "magnitude-file-mentions-"))
}

async function search(cwd: string, query: string, recent: ReadonlyArray<string> = [], homeDirectory?: string) {
  const layer = homeDirectory === undefined
    ? searcherLayer
    : makeFileMentionSearcherLayer(homeDirectory).pipe(
      Layer.provide(Layer.mergeAll(
        FileSystemManagerLive.pipe(Layer.provide(platform)),
        platform,
      )),
    )
  return Effect.runPromise(
    FileMentionSearcher.pipe(
      Effect.flatMap((searcher) => searcher.searchMentions(DirectoryPathSchema.make(cwd), { query, limit: 40, visibleLimit: 8, includeRecent: true, recent })),
      Effect.map((result) => result.candidates.map((candidate) => candidate.path)),
      Effect.provide(layer),
    ),
  )
}

describe("searchMentions", () => {
  test("puts recently mentioned paths that still exist and match first, newest first", async () => {
    const cwd = await makeCwd()
    await mkdir(join(cwd, "Notes"), { recursive: true })
    await Promise.all(["alpha-report.md", "beta-report.md", "gamma-report.md"].map((name) => writeFile(join(cwd, "Notes", name), "")))
    expect((await search(cwd, "", ["Notes/gamma-report.md", "Gone/missing.md", "Notes"])).slice(0, 2)).toEqual(["Notes/gamma-report.md", "Notes"])
    expect((await search(cwd, "report", ["Notes/gamma-report.md"]))[0]).toBe("Notes/gamma-report.md")
    expect(await search(cwd, "alpha", ["Notes/gamma-report.md"])).toEqual(["Notes/alpha-report.md"])
  })

  test("finds a match among thousands of other files, nearer paths first", async () => {
    const cwd = await makeCwd()
    for (let folder = 0; folder < 30; folder++) {
      await mkdir(join(cwd, "projects", `p${folder}`), { recursive: true })
      await Promise.all(Array.from({ length: 60 }, (_, file) => writeFile(join(cwd, "projects", `p${folder}`, `file${file}.ts`), "")))
    }
    await mkdir(join(cwd, "archive", "old", "deep", "er"), { recursive: true })
    await writeFile(join(cwd, "archive", "old", "deep", "er", "budget-2019.csv"), "")
    await mkdir(join(cwd, "Notes", "Finances"), { recursive: true })
    await writeFile(join(cwd, "Notes", "Finances", "budget.csv"), "")

    expect((await search(cwd, "budget")).slice(0, 2)).toEqual(["Notes/Finances/budget.csv", "archive/old/deep/er/budget-2019.csv"])
    expect(await search(cwd, "finan")).toContain("Notes/Finances/")
    expect(await search(cwd, "[budget")).toEqual([])
  })

  test("scopes recent mentions to cwd and relativizes absolute recent paths under cwd", async () => {
    const parent = await makeCwd()
    const projA = join(parent, "proj-a")
    const projB = join(parent, "proj-b")
    await mkdir(join(projA, "src"), { recursive: true })
    await mkdir(join(projB, "src"), { recursive: true })
    await writeFile(join(projA, "src", "app.ts"), "")
    await writeFile(join(projB, "src", "other.ts"), "")
    const recents = [join(projB, "src", "other.ts"), join(projA, "src", "app.ts")]
    const results = await search(projA, "", recents)
    expect(results[0]).toBe("src/app.ts")
    expect(results).not.toContain("src/other.ts")
  })

  test("leaves out generated folders at any depth even when a name matches", async () => {
    const cwd = await makeCwd()
    await mkdir(join(cwd, "app", "node_modules", "budget-lib"), { recursive: true })
    await writeFile(join(cwd, "app", "node_modules", "budget-lib", "budget.js"), "")
    await mkdir(join(cwd, "app", "src"), { recursive: true })
    await writeFile(join(cwd, "app", "src", "budget.ts"), "")
    expect(await search(cwd, "budget")).toEqual(["app/src/budget.ts"])
  })

  test("keeps home-directory mentions at depth 1 on empty query and skips protected/media folders until named explicitly", async () => {
    const home = await makeCwd()
    for (const folder of ["Desktop", "Documents", "Downloads", "Music", "Movies", "Pictures", "Library", "Applications", "Public"]) {
      await mkdir(join(home, folder), { recursive: true })
    }
    await mkdir(join(home, "Downloads", "2026"), { recursive: true })
    await mkdir(join(home, "Downloads", "empty-sub"), { recursive: true })
    await writeFile(join(home, "Downloads", "budget.pdf"), "")
    await writeFile(join(home, "Downloads", "2026", "budget-q1.csv"), "")
    await writeFile(join(home, "Desktop", "budget-desk.txt"), "")
    await writeFile(join(home, "Music", "budget-song.txt"), "")
    await writeFile(join(home, "Pictures", "screenshot.png"), "")
    await mkdir(join(home, "Projects", "desktop"), { recursive: true })
    await writeFile(join(home, "Projects", "budget.csv"), "")
    await writeFile(join(home, "Projects", "desktop", "main.ts"), "")
    await writeFile(join(home, "todo.md"), "")

    // Empty query at home: depth-1 only, hides system/media clutter, keeps Desktop/Documents/Downloads + user entries.
    const empty = await search(home, "", [], home)
    expect(empty).toEqual(["Desktop/", "Documents/", "Downloads/", "Projects/", "todo.md"])

    // Bare query at home: searches non-protected folders (including nested `desktop/`), skips Downloads/Desktop/Music contents,
    // and still matches top-level folder names without entering them.
    expect(await search(home, "budget", [], home)).toEqual(["Projects/budget.csv"])
    expect((await search(home, "down", [], home))[0]).toBe("Downloads/")
    expect(await search(home, "desk", [], home)).toContain("Desktop/")
    expect(await search(home, "desk", [], home)).toContain("Projects/desktop/")
    expect(await search(home, "desk", [], home)).not.toContain("Desktop/budget-desk.txt")
    expect(await search(home, "pict", [], home)).toContain("Pictures/")

    // Explicit folder prefix roots the search inside that folder (case-insensitive and with optional ~/), even for media folders.
    expect(await search(home, "Downloads/", [], home)).toEqual([
      "Downloads/2026/",
      "Downloads/2026/budget-q1.csv",
      "Downloads/budget.pdf",
      "Downloads/empty-sub/",
    ])
    expect(await search(home, "downloads/bud", [], home)).toEqual(["Downloads/budget.pdf", "Downloads/2026/budget-q1.csv"])
    expect(await search(home, "~/Downloads/bud", [], home)).toEqual(["Downloads/budget.pdf", "Downloads/2026/budget-q1.csv"])
    expect(await search(home, "Pictures/screen", [], home)).toEqual(["Pictures/screenshot.png"])
    expect(await search(home, "Music/budget", [], home)).toEqual(["Music/budget-song.txt"])

    if (process.platform !== "win32") {
      await chmod(join(home, "Desktop"), 0o000)
      await chmod(join(home, "Music"), 0o000)
      try {
        // Explicit Downloads search and bare search both succeed cleanly without touching unreadable siblings.
        expect(await search(home, "Downloads/bud", [], home)).toEqual(["Downloads/budget.pdf", "Downloads/2026/budget-q1.csv"])
        expect(await search(home, "budget", [], home)).toEqual(["Projects/budget.csv"])
        // Explicit search into a denied folder returns empty cleanly instead of failing.
        expect(await search(home, "Desktop/", [], home)).toEqual([])
      } finally {
        await chmod(join(home, "Desktop"), 0o755)
        await chmod(join(home, "Music"), 0o755)
      }
    }
  })
})

describe("readFile", () => {
  test("reads a large text file a page at a time, each page ending after a whole line", async () => {
    const cwd = await makeCwd()
    await writeFile(join(cwd, "log.txt"), "first line\nsecond line\nthird\n")
    const read = (offset: number, limit: Option.Option<number>) => Effect.runPromise(FileMentionSearcher.pipe(
      Effect.flatMap((searcher) => searcher.readFile(DirectoryPathSchema.make(cwd), { path: "log.txt", format: "text", offset, limit })),
      Effect.provide(searcherLayer),
    ))
    const first = await read(0, Option.some(15))
    expect([first.content, first.size, first.next]).toEqual(["first line\n", 29, Option.some(11)])
    const second = await read(11, Option.some(15))
    expect([second.content, second.next]).toEqual(["second line\n", Option.some(23)])
    const rest = await read(23, Option.some(15))
    expect([rest.content, rest.next]).toEqual(["third\n", Option.none()])
    expect((await read(0, Option.none())).content).toBe("first line\nsecond line\nthird\n")
  })
})

const run = <A, E>(effect: (searcher: FileMentionSearcher) => Effect.Effect<A, E>) =>
  Effect.runPromise(FileMentionSearcher.pipe(Effect.flatMap(effect), Effect.either, Effect.provide(searcherLayer)))

const hash = (text: string) => createHash("sha256").update(text, "utf8").digest("hex")

describe("listDirectory", () => {
  test("lists one folder, folders first, then names in natural order, marking dotfiles hidden", async () => {
    const cwd = await makeCwd()
    await mkdir(join(cwd, "src"))
    await mkdir(join(cwd, ".git"))
    await writeFile(join(cwd, "file10.md"), "")
    await writeFile(join(cwd, "file2.md"), "")
    await writeFile(join(cwd, ".env"), "")
    const listed = await run((searcher) => searcher.listDirectory(DirectoryPathSchema.make(cwd), { path: "." }))
    expect(Either.getOrThrow(listed).entries).toEqual([
      { name: ".git", kind: "directory", hidden: true },
      { name: "src", kind: "directory", hidden: false },
      { name: ".env", kind: "file", hidden: true },
      { name: "file2.md", kind: "file", hidden: false },
      { name: "file10.md", kind: "file", hidden: false },
    ])
    const missing = await run((searcher) => searcher.listDirectory(DirectoryPathSchema.make(cwd), { path: "nowhere" }))
    expect(Either.isLeft(missing) && missing.left._tag).toBe("DirectoryNotFound")
  })
})

describe("writeFile", () => {
  test("saves edited text when the file is unchanged, and refuses when it changed since it was read", async () => {
    const cwd = await makeCwd()
    await writeFile(join(cwd, "notes.md"), "one\n")
    const save = (content: string, base: string) =>
      run((searcher) => searcher.writeFile(DirectoryPathSchema.make(cwd), { path: "notes.md", content, baseSha256: hash(base) }))
    expect(Either.isRight(await save("one\ntwo\n", "one\n"))).toBe(true)
    expect(await readFile(join(cwd, "notes.md"), "utf8")).toBe("one\ntwo\n")
    const stale = await save("three\n", "one\n")
    expect(Either.isLeft(stale) && stale.left._tag).toBe("FileChangedOnDisk")
    expect(await readFile(join(cwd, "notes.md"), "utf8")).toBe("one\ntwo\n")
  })

  test("two saves from the same version cannot both commit", async () => {
    const cwd = await makeCwd()
    const path = join(cwd, "notes.md")
    await writeFile(path, "original\n")

    await Effect.runPromise(Effect.gen(function* () {
      const firstAtRename = yield* Deferred.make<void>()
      const secondStaged = yield* Deferred.make<void>()
      const contents = yield* Ref.make<Uint8Array>(new TextEncoder().encode("original\n"))
      const controlledFiles = Layer.effect(FileSystem, Effect.gen(function* () {
        const fs = yield* FileSystem
        let opened = 0
        let renames = 0
        return {
          ...fs,
          // Keep the conflict check synchronous so the clock controls the order of commits.
          readFile: (file: string) => file === path ? Ref.get(contents) : fs.readFile(file),
          open: (...args: Parameters<FileSystem["open"]>) => Effect.suspend(() => {
            if (++opened !== 2) return fs.open(...args)
            return Effect.addFinalizer(() => Deferred.succeed(secondStaged, undefined)).pipe(
              Effect.zipRight(fs.open(...args)),
            )
          }),
          rename: (from: string, to: string) => Effect.gen(function* () {
            if (++renames === 1) {
              yield* Deferred.succeed(firstAtRename, undefined)
              yield* Effect.sleep("1 second")
            }
            const bytes = yield* fs.readFile(from)
            yield* fs.rename(from, to)
            yield* Ref.set(contents, bytes)
          }),
        }
      })).pipe(Layer.provide(BunFileSystem.layer))
      const fileServices = Layer.mergeAll(platform, controlledFiles)
      const searcher = FileMentionSearcherLive.pipe(Layer.provide(Layer.mergeAll(
        FileSystemManagerLive.pipe(Layer.provide(fileServices)),
        fileServices,
      )))

      yield* Effect.gen(function* () {
        const service = yield* FileMentionSearcher
        const save = (content: string) => Effect.either(service.writeFile(DirectoryPathSchema.make(cwd), {
          path: "notes.md", content, baseSha256: hash("original\n"),
        }))
        const first = yield* Effect.fork(save("first edit\n"))
        yield* Deferred.await(firstAtRename)
        const second = yield* Effect.fork(save("second edit\n"))
        yield* Deferred.await(secondStaged)
        yield* TestClock.adjust("1 second")

        expect(Either.isRight(yield* Fiber.join(first))).toBe(true)
        const stale = yield* Fiber.join(second)
        expect(Either.isLeft(stale) && stale.left._tag).toBe("FileChangedOnDisk")
      }).pipe(Effect.provide(searcher))
    }).pipe(Effect.provide(TestContext.TestContext)))
    expect(await readFile(path, "utf8")).toBe("first edit\n")
  })

  test("keeps a file's Windows line endings, byte-order mark and permissions", async () => {
    const cwd = await makeCwd()
    const path = join(cwd, "script.ps1")
    await writeFile(path, Buffer.concat([Buffer.from([0xef, 0xbb, 0xbf]), Buffer.from("a\r\nb\r\n")]), { mode: 0o755 })
    const saved = await run((searcher) => searcher.writeFile(DirectoryPathSchema.make(cwd), { path: "script.ps1", content: "a\nb\nc\n", baseSha256: hash("a\r\nb\r\n") }))
    expect(Either.isRight(saved)).toBe(true)
    expect([...await readFile(path)]).toEqual([0xef, 0xbb, 0xbf, ...Buffer.from("a\r\nb\r\nc\r\n")])
    if (process.platform !== "win32") expect((await stat(path)).mode & 0o777).toBe(0o755)
  })

  test("refuses to save over a file that isn't UTF-8 text", async () => {
    const cwd = await makeCwd()
    await writeFile(join(cwd, "latin.txt"), Buffer.from([0x63, 0x61, 0x66, 0xe9]))
    const saved = await run((searcher) => searcher.writeFile(DirectoryPathSchema.make(cwd), { path: "latin.txt", content: "café", baseSha256: hash("café") }))
    expect(Either.isLeft(saved) && saved.left._tag).toBe("FileNotEditable")
  })
})

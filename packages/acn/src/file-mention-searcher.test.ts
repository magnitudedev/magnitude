import { mkdir, mkdtemp, readFile, stat, writeFile } from "node:fs/promises"
import { createHash } from "node:crypto"
import { join } from "node:path"
import { tmpdir } from "node:os"
import { describe, expect, test } from "vitest"
import { BunCommandExecutor, BunFileSystem, BunPath } from "@effect/platform-bun"
import { Effect, Either, Layer, Option } from "effect"
import { DirectoryPathSchema, type RawMentionOccurrence } from "@magnitudedev/acn-protocol"
import { FileMentionSearcher, FileMentionSearcherLive } from "./file-mention-searcher"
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

async function collect(
  cwd: string,
  text: string,
  provided: readonly RawMentionOccurrence[] = [],
): Promise<RawMentionOccurrence[]> {
  return Effect.runPromise(
    FileMentionSearcher.pipe(
      Effect.flatMap((searcher) => searcher.collectMentionOccurrences({
        cwd: DirectoryPathSchema.make(cwd),
        scratchpadPath: "",
        content: text,
        provided,
      })),
      Effect.map((occurrences) => [...occurrences]),
      Effect.provide(searcherLayer),
    ),
  )
}

describe("collectMentionOccurrences", () => {
  test("discovers every inline occurrence and preserves its UTF-16 span", async () => {
    const cwd = await makeCwd()
    await mkdir(join(cwd, "src"))
    await writeFile(join(cwd, "src", "app.ts"), "const app = true\n")
    const text = "😀 see @src/app.ts, then @src/app.ts"

    const mentions = await collect(cwd, text)

    expect(mentions).toHaveLength(2)
    expect(mentions.map(({ attachment, placement }) => ({ attachment, placement }))).toEqual([
      {
        attachment: { type: "mention_file", path: "src/app.ts" },
        placement: { _tag: "inline", start: text.indexOf("@src/app.ts"), end: text.indexOf("@src/app.ts") + 11 },
      },
      {
        attachment: { type: "mention_file", path: "src/app.ts" },
        placement: { _tag: "inline", start: text.lastIndexOf("@src/app.ts"), end: text.lastIndexOf("@src/app.ts") + 11 },
      },
    ])
    expect(mentions[0]?.occurrenceId).not.toBe(mentions[1]?.occurrenceId)
  })

  test("does not discover mentions inside inline or fenced code", async () => {
    const cwd = await makeCwd()
    await writeFile(join(cwd, "README.md"), "# hi\n")
    const text = ["ignore `@README.md`", "```", "@README.md", "```"].join("\n")
    expect(await collect(cwd, text)).toEqual([])
  })

  test("keeps explicit trailing mentions after ordered inline mentions", async () => {
    const cwd = await makeCwd()
    await writeFile(join(cwd, "README.md"), "# hi\n")
    const text = "read @README.md"
    const trailing: RawMentionOccurrence = {
      occurrenceId: "trailing-1",
      attachment: { type: "mention_file", path: "README.md" },
      placement: { _tag: "trailing" },
    }

    const mentions = await collect(cwd, text, [trailing])

    expect(mentions).toHaveLength(2)
    expect(mentions[0]?.placement._tag).toBe("inline")
    expect(mentions[1]).toEqual(trailing)
  })

  test("rejects overlapping or invalid explicit spans as a typed placement error", async () => {
    const cwd = await makeCwd()
    await writeFile(join(cwd, "README.md"), "# hi\n")
    const occurrence: RawMentionOccurrence = {
      occurrenceId: "bad-span",
      attachment: { type: "mention_file", path: "README.md" },
      placement: { _tag: "inline", start: 0, end: 4 },
    }

    const result = await Effect.runPromise(
      FileMentionSearcher.pipe(
        Effect.flatMap((searcher) => searcher.collectMentionOccurrences({
          cwd: DirectoryPathSchema.make(cwd),
          scratchpadPath: "",
          content: "read @README.md",
          provided: [occurrence],
        })),
        Effect.either,
        Effect.provide(searcherLayer),
      ),
    )
    expect(result._tag).toBe("Left")
    if (result._tag === "Left") expect(result.left._tag).toBe("InvalidMentionPlacement")
  })

  test("accepts a skill picked inline as its $name, and refuses one written with @", async () => {
    const cwd = await makeCwd()
    const collect = (content: string, start: number, end: number) => Effect.runPromise(
      FileMentionSearcher.pipe(
        Effect.flatMap((searcher) => searcher.collectMentionOccurrences({
          cwd: DirectoryPathSchema.make(cwd),
          scratchpadPath: "",
          content,
          provided: [{ occurrenceId: "skill", attachment: { type: "mention_skill", path: "/skills/house-style", name: "house-style" }, placement: { _tag: "inline", start, end } }],
        })),
        Effect.either,
        Effect.provide(searcherLayer),
      ),
    )
    const accepted = await collect("look at $house-style please", 8, 20)
    expect(accepted._tag === "Right" && accepted.right.map((occurrence) => occurrence.occurrenceId)).toEqual(["skill"])
    expect((await collect("look at @house-style please", 8, 20))._tag).toBe("Left")
  })
})

async function search(cwd: string, query: string, recent: ReadonlyArray<string> = []) {
  return Effect.runPromise(
    FileMentionSearcher.pipe(
      Effect.flatMap((searcher) => searcher.searchMentions(DirectoryPathSchema.make(cwd), { query, limit: 40, visibleLimit: 8, includeRecent: true, recent })),
      Effect.map((result) => result.candidates.map((candidate) => candidate.path)),
      Effect.provide(searcherLayer),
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

  test("leaves out generated folders at any depth even when a name matches", async () => {
    const cwd = await makeCwd()
    await mkdir(join(cwd, "app", "node_modules", "budget-lib"), { recursive: true })
    await writeFile(join(cwd, "app", "node_modules", "budget-lib", "budget.js"), "")
    await mkdir(join(cwd, "app", "src"), { recursive: true })
    await writeFile(join(cwd, "app", "src", "budget.ts"), "")
    expect(await search(cwd, "budget")).toEqual(["app/src/budget.ts"])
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

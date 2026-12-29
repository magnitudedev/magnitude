import { chmod, lstat, mkdir, mkdtemp, readdir, readFile, stat, symlink, utimes, writeFile } from "node:fs/promises"
import { tmpdir } from "node:os"
import { delimiter, dirname, join } from "node:path"
import * as Command from "@effect/platform/Command"
import { CommandExecutor, makeExecutor } from "@effect/platform/CommandExecutor"
import { BunContext } from "@effect/platform-bun"
import { Effect, Either, Layer, Option, Schema } from "effect"
import { describe, expect, it } from "vitest"
import type { ContentBlock } from "@magnitudedev/acn-protocol/schemas/agent-event"
import { BlobId, ToolCallId } from "@magnitudedev/acn-protocol/schemas/identifier"
import { materializeMessage } from "../src/attachments"
import { editTool } from "../src/tools/edit"
import { boundToolOutput, cutText } from "../src/tools/output"
import { readTool } from "../src/tools/read"
import { globTool, grepTool } from "../src/tools/search"
import { shellTool } from "../src/tools/shell"
import { machineShell } from "../src/tools/shell-select"
import { type Tool, type ToolContext, toolDefinition, type ToolFailure, type ToolSuccess } from "../src/tools/tool"
import { writeTool } from "../src/tools/write"

const context = (root: string, workingDirectory: string = root): ToolContext => ({
  callId: ToolCallId.make("call"),
  workingDirectory,
  homeDirectory: root,
  sessionDirectory: join(root, ".session"),
  limitBytes: 50 * 1024,
  shell: machineShell(),
  skills: [],
  saveImage: () => Effect.die("no images here"),
  reportOutput: () => Effect.void,
})

const run = <I>(tool: Tool<I>, input: I, root: string) =>
  Effect.runPromise(Effect.either(tool.execute(input, context(root))).pipe(Effect.provide(BunContext.layer)))

const failText = (error: ToolFailure) =>
  [error.message, ...(error.content ?? []).map((b) => b._tag === "text" ? b.text : "")].join(" ")

const bodyText = (result: ToolSuccess) =>
  result.content.map((b) => b._tag === "text" ? b.text : "").join("\n")

const firstSaved = (result: ToolSuccess) => {
  for (const block of result.content) {
    if (block._tag === "text" && Option.isSome(block.saved)) return block.saved.value
  }
  return undefined
}

const ok = async <I>(tool: Tool<I>, input: I, root: string) => {
  const result = await run(tool, input, root)
  if (Either.isLeft(result)) throw new Error(failText(result.left))
  return result.right
}

describe("file tools", () => {
  it("writes, reads with line numbers and pages, and finds near misses", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-tools-"))
    const written = await ok(writeTool, { path: "notes/plan.md", content: "one\ntwo\nthree" }, root)
    expect(Option.getOrUndefined(written.details)).toMatchObject({
      _tag: "file_change",
      changes: [{ path: join(root, "notes/plan.md"), type: "create", lines: Option.some(3) }],
    })
    const read = await ok(readTool, { path: "~/notes/plan.md", offset: 2, limit: 1 }, root)
    expect(bodyText(read)).toContain("2: two")
    expect(Option.getOrUndefined(read.details)).toMatchObject({
      _tag: "file_read",
      kind: "file",
      startLine: Option.some(2),
      endLine: Option.some(2),
      totalLines: Option.some(3),
    })
    await writeFile(join(root, "notes", "résumé notes.md"), "Total(gross): 1840.75\n")
    const unaccented = await ok(readTool, { path: "~/notes/resumé notes.md" }, root)
    expect(Option.getOrUndefined(unaccented.details)).toMatchObject({ _tag: "file_read", path: join(root, "notes", "résumé notes.md") })
    expect(bodyText(unaccented)).toBe("1: Total(gross): 1840.75")
    const missing = await run(readTool, { path: "notes/plans.md" }, root)
    expect(Either.isLeft(missing) && failText(missing.left)).toContain("plan.md")
    const listing = await ok(readTool, { path: root }, root)
    expect(bodyText(listing)).toContain("notes/")
    expect(Option.getOrUndefined(listing.details)).toMatchObject({ _tag: "file_read", kind: "directory" })
  })

  it("edits exactly once, keeps CRLF, tolerates curly quotes, and refuses ambiguous matches", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-tools-"))
    const file = join(root, "letter.txt")
    await writeFile(file, "Dear Sam,\r\nIt’s ready.\r\nIt’s ready.\r\nBest\r\n")
    const ambiguous = await run(editTool, { path: file, oldString: "It's ready.", newString: "Done." }, root)
    expect(Either.isLeft(ambiguous) && failText(ambiguous.left)).toContain("appears 2 times")
    const edited = await ok(editTool, { path: file, oldString: "Dear Sam,\nIt's ready.", newString: "Dear Sam,\nIt is done." }, root)
    expect(Option.getOrUndefined(edited.details)).toMatchObject({
      _tag: "file_change",
      changes: [{ path: file, type: "edit", replacements: Option.some(1) }],
    })
    expect(await readFile(file, "utf8")).toBe("Dear Sam,\r\nIt is done.\r\nIt’s ready.\r\nBest\r\n")
    const miss = await run(editTool, { path: file, oldString: "Regards", newString: "x" }, root)
    expect(Either.isLeft(miss) && failText(miss.left)).toContain("was not found")
  })

  it("tolerates curly quotes, dashes and no-break spaces within a line, keeping the rest of the line", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-tools-"))
    const file = join(root, "letter.md")
    await writeFile(file, "Hi Sam, it’s ready – see page\u00a04. It’s “final”.\nBest,\nAda\n")
    const edited = await ok(editTool, { path: file, oldString: "it's ready - see page 4", newString: "it’s done" }, root)
    expect(Option.getOrUndefined(edited.details)).toMatchObject({
      changes: [{ replacements: Option.some(1), startLine: Option.some(1), before: Option.some("it’s ready – see page\u00a04") }],
    })
    expect(await readFile(file, "utf8")).toBe("Hi Sam, it’s done. It’s “final”.\nBest,\nAda\n")

    await writeFile(file, "It’s one. It’s two.\nIt’s\n")
    const ambiguous = await run(editTool, { path: file, oldString: "It's", newString: "It is" }, root)
    expect(Either.isLeft(ambiguous) && failText(ambiguous.left)).toContain("appears 3 times")
    await ok(editTool, { path: file, oldString: "It's", newString: "It is", replaceAll: true }, root)
    expect(await readFile(file, "utf8")).toBe("It is one. It is two.\nIt is\n")
  })

  it("edits through a link, keeps permissions and a BOM, leaves mixed line endings, and edits a Windows-1252 file in Windows-1252", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-tools-"))
    const real = join(root, "dotfiles-zshrc")
    await writeFile(real, "export A=1\n")
    await symlink(real, join(root, ".zshrc"))
    await ok(editTool, { path: "~/.zshrc", oldString: "A=1", newString: "A=2" }, root)
    expect((await lstat(join(root, ".zshrc"))).isSymbolicLink()).toBe(true)
    expect(await readFile(real, "utf8")).toBe("export A=2\n")

    const script = join(root, "deploy.sh")
    await writeFile(script, "#!/bin/sh\necho one\n")
    await chmod(script, 0o755)
    await ok(editTool, { path: script, oldString: "one", newString: "two" }, root)
    if (process.platform !== "win32") expect((await stat(script)).mode & 0o777).toBe(0o755)

    const bom = join(root, "bom.csv")
    await writeFile(bom, "﻿name,amount\nrent,1200\n")
    await ok(editTool, { path: bom, oldString: "1200", newString: "1300" }, root)
    expect(await readFile(bom, "utf8")).toBe("﻿name,amount\nrent,1300\n")

    const mixed = join(root, "mixed.txt")
    await writeFile(mixed, "one\r\ntwo\nthree\n")
    await ok(editTool, { path: mixed, oldString: "three", newString: "3" }, root)
    expect(await readFile(mixed, "utf8")).toBe("one\r\ntwo\n3\n")

    const latin = join(root, "latin1.csv")
    await writeFile(latin, Buffer.from("café,3.50\r\ncrème brûlée,6.00\r\n\x81\r\n", "latin1"))
    const shown = await ok(readTool, { path: latin }, root)
    expect(bodyText(shown)).toContain("1: café")
    await ok(editTool, { path: latin, oldString: "crème brûlée,6.00", newString: "crème brûlée,6.50" }, root)
    expect(await readFile(latin)).toEqual(Buffer.from("café,3.50\r\ncrème brûlée,6.50\r\n\x81\r\n", "latin1"))
    const arrow = await run(editTool, { path: latin, oldString: "3.50", newString: "3.50 → 4.00" }, root)
    expect(Either.isLeft(arrow) && failText(arrow.left)).toContain("is stored as Windows-1252, which has no \"→\"")
    await ok(writeTool, { path: latin, content: "café,4.00\n" }, root)
    expect(await readFile(latin)).toEqual(Buffer.from("café,4.00\r\n", "latin1"))

    const spaced = join(root, "spaced.txt")
    await writeFile(spaced, "a \na \na\n")
    await ok(editTool, { path: spaced, oldString: "a\na", newString: "b", replaceAll: true }, root)
    expect(await readFile(spaced, "utf8")).toBe("b\na\n")
    expect((await readdir(root)).filter((name) => name.endsWith(".tmp"))).toEqual([])
  })

  it("replaces a file keeping its BOM and CRLF line endings, and writes a new file as given", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-tools-"))
    const people = join(root, "people.csv")
    await writeFile(people, "﻿name,city\r\nAna,Lima\r\n")
    await ok(writeTool, { path: people, content: "name,city\nAna,Lima\nLi,Beijing\n" }, root)
    expect(await readFile(people, "utf8")).toBe("﻿name,city\r\nAna,Lima\r\nLi,Beijing\r\n")
    await ok(writeTool, { path: "fresh.txt", content: "one\ntwo\n" }, root)
    expect(await readFile(join(root, "fresh.txt"), "utf8")).toBe("one\ntwo\n")
  })

  it("finds files by name and searches their contents", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-tools-"))
    await writeFile(join(root, "budget-2026.csv"), "rent,1200\nfood,400\n")
    await writeFile(join(root, "todo.md"), "- pay rent\n")
    const found = await ok(globTool, { pattern: "**/*budget*" }, root)
    expect(bodyText(found)).toContain("budget-2026.csv")
    expect(Option.getOrUndefined(found.details)).toMatchObject({ _tag: "search", matches: 1, truncated: false })
    const matches = await ok(grepTool, { pattern: "rent" }, root)
    expect(Option.getOrUndefined(matches.details)).toMatchObject({ _tag: "search", matches: 2, files: Option.some(2) })
    expect(bodyText(matches)).toContain(`${join(root, "todo.md")}:1: - pay rent`)
  })

  it("searches one file with its path on each match, and reports a bad pattern instead of no matches", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-tools-"))
    const log = join(root, "log.txt")
    await writeFile(log, "start\nat 10:30:00 ready\nat 11:00:00 ready\n")
    const matches = await ok(grepTool, { pattern: "ready", path: log }, root)
    expect(Option.getOrUndefined(matches.details)).toMatchObject({ _tag: "search", matches: 2, files: Option.some(1) })
    expect(bodyText(matches)).toContain(`${log}:2: at 10:30:00 ready`)
    const bad = await run(grepTool, { pattern: "foo(", path: root }, root)
    expect(Either.isLeft(bad) && failText(bad.left)).toContain("The search failed")
    expect(Either.isLeft(bad) && failText(bad.left)).toContain("regex parse error")
    expect(Either.isLeft(bad) && failText(bad.left)).not.toContain("put a backslash before")
    const none = await ok(grepTool, { pattern: "absent", path: root }, root)
    expect(Option.getOrUndefined(none.details)).toMatchObject({ _tag: "search", matches: 0 })
  })

  it("reads UTF-16 and empty files, counts a final line break as ending the last line, and refuses a pipe", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-tools-"))
    await writeFile(join(root, "out.txt"), Buffer.concat([Buffer.from([0xff, 0xfe]), Buffer.from("héllo\r\nwörld\r\n", "utf16le")]))
    expect(bodyText(await ok(readTool, { path: "out.txt" }, root))).toBe("1: héllo\n2: wörld")
    await writeFile(join(root, "empty.txt"), "")
    const empty = await ok(readTool, { path: "empty.txt" }, root)
    expect(empty.content).toEqual([])
    expect(Option.getOrUndefined(empty.details)).toMatchObject({ _tag: "file_read", totalLines: Option.some(0) })
    await writeFile(join(root, "two.txt"), "a\nb\n")
    const two = await ok(readTool, { path: "two.txt" }, root)
    expect(bodyText(two)).toBe("1: a\n2: b")
    expect(Option.getOrUndefined(two.details)).toMatchObject({ _tag: "file_read", startLine: Option.some(1), endLine: Option.some(2), totalLines: Option.some(2) })
    const three = await ok(writeTool, { path: "three.txt", content: "a\nb\nc\n" }, root)
    expect(Option.getOrUndefined(three.details)).toMatchObject({ _tag: "file_change", changes: [{ lines: Option.some(3) }] })
    if (process.platform !== "win32") {
      Bun.spawnSync(["mkfifo", join(root, "pipe")])
      const pipe = await run(readTool, { path: "pipe" }, root)
      expect(Either.isLeft(pipe) && failText(pipe.left)).toContain("is not a regular file")
    }
  })

  it("edits and replaces a UTF-16 file in UTF-16, and refuses a read-only file", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-tools-"))
    const notes = join(root, "notes.txt")
    const utf16 = (text: string) => Buffer.concat([Buffer.from([0xff, 0xfe]), Buffer.from(text, "utf16le")])
    await writeFile(notes, utf16("naïve\r\ncafé\r\n"))
    await ok(editTool, { path: notes, oldString: "café", newString: "thé" }, root)
    expect(await readFile(notes)).toEqual(utf16("naïve\r\nthé\r\n"))
    await ok(writeTool, { path: notes, content: "one\ntwo\n" }, root)
    expect(await readFile(notes)).toEqual(utf16("one\r\ntwo\r\n"))
    if (process.platform !== "win32") {
      const locked = join(root, "locked.txt")
      await writeFile(locked, "keep\n")
      await chmod(locked, 0o444)
      const edited = await run(editTool, { path: locked, oldString: "keep", newString: "lose" }, root)
      expect(Either.isLeft(edited) && failText(edited.left)).toContain("is read-only")
      const written = await run(writeTool, { path: locked, content: "lose\n" }, root)
      expect(Either.isLeft(written) && failText(written.left)).toContain("is read-only")
      expect(await readFile(locked, "utf8")).toBe("keep\n")
    }
  })

  it("keeps CRLF on every line around a stray CR, keeps a Windows-1252 file's CRLF when replacing it, and edits UTF-16 BE", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-tools-"))
    const stray = join(root, "stray.txt")
    await writeFile(stray, "a\r\r\nb\r\nc\r\n")
    await ok(editTool, { path: stray, oldString: "b", newString: "B" }, root)
    expect(await readFile(stray, "utf8")).toBe("a\r\nB\r\nc\r\n")
    const batch = join(root, "run.bat")
    await writeFile(batch, Buffer.from("rem caf\xe9\r\necho on\r\n", "latin1"))
    await ok(writeTool, { path: batch, content: "@echo off\ngoto :end\n:end\n" }, root)
    expect(await readFile(batch, "utf8")).toBe("@echo off\r\ngoto :end\r\n:end\r\n")
    const big = join(root, "big-endian.txt")
    const utf16be = (text: string) => Buffer.from(Buffer.from(`﻿${text}`, "utf16le").swap16())
    await writeFile(big, utf16be("one\ntwo\n"))
    await ok(editTool, { path: big, oldString: "two", newString: "deux" }, root)
    expect(await readFile(big)).toEqual(utf16be("one\ndeux\n"))
  })

  it("never lists dependency or .git folders, even for a glob that matches everything", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-tools-"))
    await mkdir(join(root, "app", "node_modules", "pkg"), { recursive: true })
    await mkdir(join(root, "app", ".git"), { recursive: true })
    await writeFile(join(root, "app", "index.js"), "x")
    await writeFile(join(root, "app", "node_modules", "pkg", "index.js"), "x")
    await writeFile(join(root, "app", ".git", "config"), "x")
    for (const pattern of ["*", "**"]) {
      const found = await ok(globTool, { pattern }, root)
      expect(bodyText(found)).toContain(join(root, "app", "index.js"))
      expect(bodyText(found)).not.toContain("node_modules")
      expect(bodyText(found)).not.toContain(".git")
    }
  })

  it("skips ignored files and hidden folders for a wildcard, and finds an ignored file by its name", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-tools-"))
    await writeFile(join(root, ".ignore"), "# needle\nbuild/\ngenerated/\n*.local.json\n")
    for (const file of ["src/Main.ts", "src/été.md", "src/[id].ts", "src/generated/api.ts", "build/main.ts", ".cache/main.ts", "app.local.json"]) {
      await mkdir(join(root, dirname(file)), { recursive: true })
      await writeFile(join(root, file), "needle\n")
    }
    const src = ["src/Main.ts", "src/[id].ts", "src/été.md"]
    const all = [".ignore", ...src]
    for (const [pattern, expected] of [
      ["*", all],
      ["**/*", all],
      ["src/**", src],
      ["{src,build}/**", src],
      ["SRC/*.{ts,json}", ["src/Main.ts", "src/[id].ts"]],
      ["src/\\[id*", ["src/[id].ts"]],
      ["**/*É*", ["src/été.md"]],
      ["*.json", []],
      ["**/app.local.json", ["app.local.json"]],
    ] as const) {
      const listed = bodyText(await ok(globTool, { pattern }, root))
      const searched = bodyText(await ok(grepTool, { pattern: "needle", include: pattern }, root)).replace(/:1: .*$/gm, "")
      for (const text of [listed, searched]) {
        expect(text.split("\n").filter(Boolean).sort(), pattern).toEqual(expected.map((file) => join(root, file)).sort())
      }
    }
    for (const bad of [await run(globTool, { pattern: "src/*.[t" }, root), await run(grepTool, { pattern: "needle", include: "src/*.[t" }, root)]) {
      expect(Either.isLeft(bad) && failText(bad.left)).toContain("unclosed character class")
    }
  })

  it.runIf(process.platform !== "win32")("keeps the whole path of a match when the file name holds colons and digits", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-tools-"))
    await writeFile(join(root, "log 10:30:00.txt"), "start\nready\n")
    const matches = await ok(grepTool, { pattern: "ready", include: "*.txt" }, root)
    expect(bodyText(matches)).toBe(`${join(root, "log 10:30:00.txt")}:2: ready`)
  })

  it("finds files by name whatever their letter case, and hidden ones when the pattern names them", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-tools-"))
    await mkdir(join(root, "app", ".git"), { recursive: true })
    await writeFile(join(root, "Scan 2026.PDF"), "x")
    await writeFile(join(root, "app", ".env"), "KEY=1\n")
    await writeFile(join(root, "app", ".git", ".env"), "KEY=2\n")
    expect(bodyText(await ok(globTool, { pattern: "**/*.pdf" }, root))).toContain("Scan 2026.PDF")
    const env = await ok(globTool, { pattern: "**/.env" }, root)
    expect(bodyText(env)).toContain(join(root, "app", ".env"))
    expect(bodyText(env)).not.toContain(".git")
  })

  it("finds files from a glob given as a full path, and says what a search that found nothing passed over", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-tools-"))
    await mkdir(join(root, "Documents"))
    await writeFile(join(root, "Documents", "lease.pdf"), "x")
    expect(Option.getOrUndefined((await ok(globTool, { pattern: join(root, "Documents", "*.pdf") }, root)).details)).toMatchObject({ _tag: "search", matches: 1 })
    expect(bodyText(await ok(globTool, { pattern: "~/Documents/*.pdf" }, root))).toContain(join(root, "Documents", "lease.pdf"))
    if (process.platform !== "win32") {
      await mkdir(join(root, "locked"))
      await chmod(join(root, "locked"), 0o000)
      const none = await ok(grepTool, { pattern: "absent", path: root }, root)
      await chmod(join(root, "locked"), 0o755)
      expect(Option.getOrUndefined(none.details)).toMatchObject({ _tag: "search", matches: 0 })
      expect(bodyText(none)).toBe(`${join(root, "locked")} (permission denied)`)
    }
  })

  it("matches a glob that starts with ./ or ../ from the folder searched", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-tools-"))
    for (const file of ["project/src/app.ts", "project/src/.env", "project/~/local.md", "shared/util.ts", "Pictures/list.txt", "[old]/app/a.txt", "[old]/b.md"]) {
      await ok(writeTool, { path: file, content: "needle" }, root)
    }
    const project = join(root, "project")
    const find = async (pattern: string, path = project) => bodyText(await ok(globTool, { pattern, path }, root))
    expect(await find("./src/*.ts")).toBe(join(project, "src/app.ts"))
    expect(await find("./**/*.ts")).toBe(join(project, "src/app.ts"))
    expect(await find("./src/.env")).toBe(join(project, "src/.env"))
    expect(await find("./~/*.md")).toBe(join(project, "~/local.md"))
    expect(await find("../shared/*.ts")).toBe(join(root, "shared/util.ts"))
    expect(await find("../shared/**/./*.ts")).toBe(join(root, "shared/util.ts"))
    // The search starts in the sibling folder itself, so a folder skipped in a home-wide search is still found.
    expect(await find("../Pictures/*.txt")).toBe(join(root, "Pictures/list.txt"))
    expect(await find("../*.md", "[old]/app")).toBe(join(root, "[old]/b.md"))
    const sibling = await ok(globTool, { pattern: "../shared/*.ts", path: project }, root)
    expect(Option.getOrUndefined(sibling.details)).toMatchObject({ _tag: "search", path: Option.some(join(root, "shared")) })
    expect(await find("../../shared/util.ts", "project/src")).toBe(join(root, "shared/util.ts"))
    expect(bodyText(await ok(grepTool, { pattern: "needle", include: "./src/*.ts", path: project }, root))).toBe(`${join(project, "src/app.ts")}:1: needle`)
  })

  it("grounds relative paths, glob, grep, and shell in workingDirectory while allowing explicit ~ and absolute paths outside it", async () => {
    const home = await mkdtemp(join(tmpdir(), "magnitude-home-"))
    const project = join(home, "project")
    const outside = join(home, "outside")
    await mkdir(project, { recursive: true })
    await mkdir(outside, { recursive: true })
    await writeFile(join(project, "inside.txt"), "alpha-inside\n")
    await writeFile(join(outside, "external.txt"), "beta-outside\n")

    const runInProject = <I>(tool: Tool<I>, input: I) =>
      Effect.runPromise(Effect.either(tool.execute(input, context(home, project))).pipe(Effect.provide(BunContext.layer)))
    const okInProject = async <I>(tool: Tool<I>, input: I) => {
      const result = await runInProject(tool, input)
      if (Either.isLeft(result)) throw new Error(failText(result.left))
      return result.right
    }

    // Relative read & default glob/grep stay inside project.
    expect(bodyText(await okInProject(readTool, { path: "inside.txt" }))).toContain("1: alpha-inside")
    expect(bodyText(await okInProject(globTool, { pattern: "**/*.txt" }))).toBe(join(project, "inside.txt"))
    expect(bodyText(await okInProject(grepTool, { pattern: "alpha|beta" }))).toContain(join(project, "inside.txt"))
    expect(bodyText(await okInProject(grepTool, { pattern: "alpha|beta" }))).not.toContain("external.txt")

    // Explicit ~/ and absolute paths reach outside the working folder cleanly.
    expect(bodyText(await okInProject(readTool, { path: "~/outside/external.txt" }))).toContain("1: beta-outside")
    expect(bodyText(await okInProject(globTool, { pattern: "*.txt", path: "~/outside" }))).toBe(join(outside, "external.txt"))
    expect(bodyText(await okInProject(grepTool, { pattern: "beta", path: outside }))).toContain("beta-outside")

    // Default shell workdir is the working folder.
    const pwd = await okInProject(shellTool, { command: process.platform === "win32" ? "(Get-Location).Path" : "pwd -P" })
    expect(Option.getOrUndefined(pwd.details)).toMatchObject({ _tag: "command", workdir: Option.some(project), exitCode: Option.some(0) })
  })

  it("lists the newest files first however many match", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-tools-"))
    const names = Array.from({ length: 600 }, (_, index) => join(root, `folder-${index % 40}`, `${index}.pdf`))
    await Promise.all(names.slice(0, 40).map((name) => mkdir(dirname(name), { recursive: true })))
    // In batches, so a low limit on open files is never reached.
    for (let start = 0; start < names.length; start += 50) {
      await Promise.all(names.slice(start, start + 50).map((name, offset) =>
        writeFile(name, "").then(() => utimes(name, 1e9 + start + offset, 1e9 + start + offset))))
    }
    const found = await ok(globTool, { pattern: "**/*.pdf" }, root)
    expect(bodyText(found).split("\n")).toEqual(names.slice(-100).reverse())
    expect(Option.getOrUndefined(found.details)).toMatchObject({ _tag: "search", matches: 100, truncated: true })
  })

  it("prunes top-level home media and system folders on home-wide searches, while allowing explicit searches inside them", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-tools-"))
    for (const folder of ["Music", "Movies", "Pictures", "Library", "Applications", "Public"]) {
      await mkdir(join(root, folder), { recursive: true })
    }
    await writeFile(join(root, "Pictures", "notes.txt"), "needle-in-pictures\n")
    await writeFile(join(root, "Music", "track.txt"), "needle-in-music\n")
    await mkdir(join(root, "Projects", "library"), { recursive: true })
    await writeFile(join(root, "Projects", "library", "notes.txt"), "needle-in-project\n")

    const homeGlob = await ok(globTool, { pattern: "**/*notes*" }, root)
    expect(bodyText(homeGlob)).toBe(join(root, "Projects", "library", "notes.txt"))

    const homeGrep = await ok(grepTool, { pattern: "needle" }, root)
    expect(bodyText(homeGrep)).toContain(join(root, "Projects", "library", "notes.txt"))
    expect(bodyText(homeGrep)).not.toContain("needle-in-pictures")
    expect(bodyText(homeGrep)).not.toContain("needle-in-music")

    // Explicit searches inside Pictures still work for glob (both path and ~/pattern) and grep (folder and single file).
    expect(bodyText(await ok(globTool, { pattern: "*.txt", path: "~/Pictures" }, root))).toBe(join(root, "Pictures", "notes.txt"))
    expect(bodyText(await ok(globTool, { pattern: "~/Pictures/*.txt" }, root))).toBe(join(root, "Pictures", "notes.txt"))
    expect(bodyText(await ok(grepTool, { pattern: "needle", path: "~/Pictures" }, root))).toContain("needle-in-pictures")
    expect(bodyText(await ok(grepTool, { pattern: "needle", path: "~/Pictures/notes.txt" }, root))).toContain("needle-in-pictures")

    if (process.platform !== "win32") {
      await chmod(join(root, "Music"), 0o000)
      await chmod(join(root, "Movies"), 0o000)
      try {
        // Pruned before opendir: no permission-denied warnings reported when searching home.
        const absent = await ok(grepTool, { pattern: "nothing-matches-this" }, root)
        expect(bodyText(absent)).toBe("")
      } finally {
        await chmod(join(root, "Music"), 0o755)
        await chmod(join(root, "Movies"), 0o755)
      }
    }
  })

  it("passes full long lines from read and grep to the shared capper without pre-cutting", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-tools-"))
    const longLine = `prefix_${"x".repeat(3_000)}_suffix`
    await writeFile(join(root, "long.txt"), `${longLine}\n`)

    // Within budget: full 3,000-char line reaches caller intact, no cut marker, no truncation, no spill.
    const readRaw = await ok(readTool, { path: "long.txt" }, root)
    const { content: withinBudget } = await Effect.runPromise(
      boundToolOutput(readRaw.content, { sessionDirectory: root, limitBytes: 10 * 1024, keep: "head" }).pipe(Effect.provide(BunContext.layer)),
    )
    expect(withinBudget).toHaveLength(1)
    expect(withinBudget[0]!._tag === "text" && withinBudget[0]!.text).toBe(`1: ${longLine}`)
    expect(withinBudget[0]!._tag === "text" && Option.isNone(withinBudget[0]!.truncated)).toBe(true)
    expect(withinBudget[0]!._tag === "text" && Option.isNone(withinBudget[0]!.saved)).toBe(true)

    // Over budget: shared capper marks preview truncated, omits baked cut prose, and saves exact full selected text to blobs/.
    const { content: overBudget } = await Effect.runPromise(
      boundToolOutput(readRaw.content, { sessionDirectory: root, limitBytes: 1_024, keep: "head" }).pipe(Effect.provide(BunContext.layer)),
    )
    expect(overBudget).toHaveLength(1)
    const overBlock = overBudget[0]!
    expect(overBlock._tag).toBe("text")
    if (overBlock._tag === "text") {
      expect(Option.getOrUndefined(overBlock.truncated)).toBe(true)
      expect(overBlock.text).not.toContain("[line cut")
      expect(new TextEncoder().encode(overBlock.text).length).toBeLessThanOrEqual(1_024)
      expect(Option.isSome(overBlock.saved)).toBe(true)
      const savedText = await readFile(join(root, "blobs", Option.getOrThrow(overBlock.saved).id), "utf8")
      expect(savedText).toBe(`1: ${longLine}`)
    }

    // Grep on a 1,000-char line: no 500-char pre-cut within budget, and spills cleanly over budget.
    const grepLine = `needle_${"y".repeat(1_000)}_tail`
    await writeFile(join(root, "log.txt"), `${grepLine}\n`)
    const grepRaw = await ok(grepTool, { pattern: "needle", path: root }, root)
    expect(bodyText(grepRaw)).toContain(grepLine)
    const { content: grepBounded } = await Effect.runPromise(
      boundToolOutput(grepRaw.content, { sessionDirectory: root, limitBytes: 256, keep: "head" }).pipe(Effect.provide(BunContext.layer)),
    )
    const grepBlock = grepBounded[0]!
    expect(grepBlock._tag === "text" && Option.getOrUndefined(grepBlock.truncated)).toBe(true)
    expect(grepBlock._tag === "text" && Option.isSome(grepBlock.saved)).toBe(true)
  })
})

describe.runIf(process.platform === "win32")("shell on Windows", () => {
  it("ends a process the command started through a parent that already exited", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-tools-"))
    const pidFile = join(root, "orphan.pid")
    await writeFile(join(root, "orphan.ps1"), `$PID | Set-Content -Path '${pidFile}'\nStart-Sleep 60\n`)
    await writeFile(join(root, "middle.ps1"), `Start-Process powershell -WindowStyle Hidden -ArgumentList '-NoProfile','-File','${join(root, "orphan.ps1")}'\n`)
    const ran = await ok(shellTool, { command: `& powershell -NoProfile -File '${join(root, "middle.ps1")}'; Start-Sleep 30`, timeoutSeconds: 8 }, root)
    expect(Option.getOrUndefined(ran.details)).toMatchObject({ _tag: "command", timedOut: true, timeoutMs: Option.some(8_000) })
    const pid = Number((await readFile(pidFile, "utf8")).trim())
    await new Promise((resolve) => setTimeout(resolve, 1000))
    expect(() => process.kill(pid, 0)).toThrow()
  }, 30_000)
})

describe("searches on a busy machine", () => {
  const readAfterExit = Layer.effect(CommandExecutor, Effect.map(CommandExecutor, (executor) =>
    makeExecutor((command) => executor.start(command).pipe(
      Effect.tap((process) => process.exitCode.pipe(Effect.zipRight(Effect.sleep("50 millis")))),
    )))).pipe(Layer.provideMerge(BunContext.layer))

  const runLate = <I>(tool: Tool<I>, input: I, root: string) =>
    Effect.runPromise(Effect.either(tool.execute(input, context(root))).pipe(Effect.provide(readAfterExit)))

  it("keeps matches and errors when ripgrep exits before its output is read", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-tools-"))
    await writeFile(join(root, "notes.txt"), "needle\n")
    const matches = await runLate(grepTool, { pattern: "needle" }, root)
    expect(Either.isRight(matches) && bodyText(matches.right)).toBe(`${join(root, "notes.txt")}:1: needle`)
    const found = await runLate(globTool, { pattern: "*.txt" }, root)
    expect(Either.isRight(found) && bodyText(found.right)).toBe(join(root, "notes.txt"))
    const bad = await runLate(grepTool, { pattern: "foo(" }, root)
    expect(Either.isLeft(bad) && failText(bad.left)).toContain("unclosed group")
  })

  it("only runs taskkill on a process that is still running", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-tools-"))
    const log = join(root, "taskkill.log")
    await writeFile(join(root, "taskkill"), `#!/bin/sh\necho "$2" >> '${log}'\n`, { mode: 0o755 })
    await writeFile(join(root, "taskkill.cmd"), `@echo %2>> "${log}"\r\n`)
    const platform = Object.getOwnPropertyDescriptor(process, "platform")!
    const path = process.env.PATH
    const start = (script: string) => Command.start(Command.make(process.execPath, "-e", script))
    try {
      Object.defineProperty(process, "platform", { ...platform, value: "win32" })
      process.env.PATH = `${root}${delimiter}${path}`
      const running = await Effect.runPromise(Effect.gen(function* () {
        const code = yield* Effect.scoped(Effect.flatMap(start("process.exit(2)"), (exited) => exited.exitCode))
        expect(code).toBe(2)
        return yield* Effect.scoped(Effect.map(start("setTimeout(() => {}, 1000)"), (process) => process.pid))
      }).pipe(Effect.provide(BunContext.layer)))
      expect((await readFile(log, "utf8")).split(/\s+/).filter(Boolean)).toEqual([String(running)])
    } finally {
      Object.defineProperty(process, "platform", platform)
      process.env.PATH = path
    }
  })
})

describe("output cuts and centralized capper", () => {
  it("show part of a line too long for the limit instead of nothing, with no baked cut marker", () => {
    const line = `{"items":[${"1,".repeat(40_000)}"end"]}`
    const tail = cutText(`start\n${line}`, 8 * 1024, "tail")
    expect(tail.cut).toBe(true)
    expect(tail.partial).toBe(true)
    expect(tail.text).not.toContain("[line cut]")
    expect(tail.text.endsWith(`"end"]}`)).toBe(true)
    expect(new TextEncoder().encode(tail.text).length).toBeLessThanOrEqual(8 * 1024)
    const head = cutText(`start\n${line}`, 8 * 1024, "head")
    expect(head.text.startsWith("start\n{\"items\":[1,1,")).toBe(true)
    expect(head.partial).toBe(true)
    expect(head.text).not.toContain("[line cut]")
    expect(new TextEncoder().encode(head.text).length).toBeLessThanOrEqual(8 * 1024)
    expect(cutText("start\nend", 5, "head")).toMatchObject({ text: "start", partial: false })
  })

  it("spills oversized text blocks to blobs/, leaves file blocks untouched, and preserves zero-budget text blocks in position", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-capper-"))
    const fileBlock: ContentBlock = {
      _tag: "file",
      file: {
        id: BlobId.make("img1"),
        mediaType: "image/png",
        bytes: 123,
        name: Option.some("chart.png"),
        width: Option.some(10),
        height: Option.some(10),
        durationMs: Option.none(),
        truncated: Option.none(),
      },
    }
    const big1 = Array.from({ length: 100 }, (_, i) => `block1 line ${i} ${"a".repeat(60)}`).join("\n")
    const big2 = "second text block that gets zero remaining budget"
    const { content: bounded } = await Effect.runPromise(
      boundToolOutput(
        [
          { _tag: "text", text: big1, saved: Option.none(), truncated: Option.none() },
          fileBlock,
          { _tag: "text", text: big2, saved: Option.none(), truncated: Option.none() },
        ],
        { sessionDirectory: root, limitBytes: 2048, keep: "head" },
      ).pipe(Effect.provide(BunContext.layer)),
    )
    expect(bounded).toHaveLength(3)
    // Block 0: cut + spilled to blobs/<id>
    expect(bounded[0]?._tag).toBe("text")
    if (bounded[0]?._tag === "text") {
      expect(new TextEncoder().encode(bounded[0].text).length).toBeLessThanOrEqual(2048)
      expect(Option.exists(bounded[0].truncated, Boolean)).toBe(true)
      expect(Option.isSome(bounded[0].saved)).toBe(true)
      if (Option.isSome(bounded[0].saved)) {
        expect(await readFile(join(root, "blobs", bounded[0].saved.value.id), "utf8")).toBe(big1)
      }
    }
    // Block 1: file block untouched in exact position
    expect(bounded[1]).toEqual(fileBlock)
    // Block 2: text block received remaining or zero budget and stays in exact position
    expect(bounded[2]?._tag).toBe("text")

    // Exact zero-budget test: first block consumes the entire budget
    const { content: exactZero } = await Effect.runPromise(
      boundToolOutput(
        [
          { _tag: "text", text: "a".repeat(100), saved: Option.none(), truncated: Option.none() },
          fileBlock,
          { _tag: "text", text: "overflow block", saved: Option.none(), truncated: Option.none() },
        ],
        { sessionDirectory: root, limitBytes: 100, keep: "head" },
      ).pipe(Effect.provide(BunContext.layer)),
    )
    expect(exactZero[1]).toEqual(fileBlock)
    expect(exactZero[2]?._tag).toBe("text")
    if (exactZero[2]?._tag === "text") {
      expect(exactZero[2].text).toBe("")
      expect(Option.exists(exactZero[2].truncated, Boolean)).toBe(true)
      expect(Option.isSome(exactZero[2].saved)).toBe(true)
      if (Option.isSome(exactZero[2].saved)) {
        expect(await readFile(join(root, "blobs", exactZero[2].saved.value.id), "utf8")).toBe("overflow block")
      }
    }
  })
})

describe("shell", () => {
  it("exposes timeoutSeconds in seconds with bounds 1..600 and rejects out-of-range or non-integer values", () => {
    const def = toolDefinition(shellTool, machineShell())
    expect(def.function.description).toContain("default 120 s")
    const properties = (def.function.parameters as { properties?: Record<string, Record<string, unknown>> }).properties ?? {}
    expect(properties.timeout).toBeUndefined()
    expect(properties.timeoutSeconds).toMatchObject({
      type: "integer",
      minimum: 1,
      maximum: 600,
      description: "Seconds before the command is stopped. Defaults to 120; at most 600.",
    })

    const decode = Schema.decodeUnknownEither(shellTool.input)
    expect(Either.isRight(decode({ command: "echo ok" }))).toBe(true)
    expect(Either.isRight(decode({ command: "echo ok", timeoutSeconds: 1 }))).toBe(true)
    expect(Either.isRight(decode({ command: "echo ok", timeoutSeconds: 600 }))).toBe(true)
    expect(Either.isLeft(decode({ command: "echo ok", timeoutSeconds: 0 }))).toBe(true)
    expect(Either.isLeft(decode({ command: "echo ok", timeoutSeconds: -1 }))).toBe(true)
    expect(Either.isLeft(decode({ command: "echo ok", timeoutSeconds: 601 }))).toBe(true)
    expect(Either.isLeft(decode({ command: "echo ok", timeoutSeconds: 120_000 }))).toBe(true)
    expect(Either.isLeft(decode({ command: "echo ok", timeoutSeconds: 1.5 }))).toBe(true)
  })

  it("returns structured command details, exit code, duration and timeoutMs, and stops a command at its timeout", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-tools-"))
    const ran = await ok(shellTool, { command: "echo hello; exit 3" }, root)
    expect(bodyText(ran)).toBe("hello")
    expect(Option.getOrUndefined(ran.details)).toMatchObject({
      _tag: "command",
      exitCode: Option.some(3),
      timedOut: false,
      timeoutMs: Option.some(120_000),
    })
    const slow = await ok(shellTool, { command: "sleep 30", timeoutSeconds: 1 }, root)
    expect(Option.getOrUndefined(slow.details)).toMatchObject({
      _tag: "command",
      timedOut: true,
      timeoutMs: Option.some(1_000),
    })
  }, 15_000)

  it.runIf(process.platform !== "win32")("shows output as a terminal leaves it, names a signal, refuses a file as workdir, and caps a flood's saved blob with truncated: true", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-tools-"))
    const drawn = await ok(shellTool, { command: "printf '\\033[31mred\\033[0m\\n'; for i in 1 2 3; do printf '\\r%d%%' $((i*33)); done; printf '\\ndone\\n'" }, root)
    expect(bodyText(drawn)).toBe("red\n99%\ndone")
    expect(firstSaved(drawn)).toBeUndefined()

    const classic = await ok(shellTool, { command: "printf 'id,name\\rr1,alice\\rr2,bob\\r'" }, root)
    expect(bodyText(classic)).toBe("r2,bob")
    const classicSaved = firstSaved(classic)
    expect(classicSaved).toBeDefined()
    expect(Option.isNone(classicSaved!.truncated)).toBe(true)
    expect(await readFile(join(root, ".session", "blobs", classicSaved!.id), "utf8")).toBe("id,name\rr1,alice\rr2,bob\r")

    const segv = await ok(shellTool, { command: "kill -SEGV $$" }, root)
    expect(Option.getOrUndefined(segv.details)).toMatchObject({ _tag: "command", signal: Option.some("SIGSEGV") })

    await writeFile(join(root, "notes.txt"), "x")
    const file = await run(shellTool, { command: "pwd", workdir: "notes.txt" }, root)
    expect(Either.isLeft(file) && failText(file.left)).toContain("is a file, not a folder")

    const started = Date.now()
    const flood = await ok(shellTool, { command: "yes", timeoutSeconds: 2 }, root)
    expect(Date.now() - started).toBeLessThan(15_000)
    const floodSaved = firstSaved(flood)
    expect(floodSaved).toBeDefined()
    expect(Option.exists(floodSaved!.truncated, Boolean)).toBe(true)
    expect(floodSaved!.bytes).toBe(64 * 1024 * 1024)
    expect((await stat(join(root, ".session", "blobs", floodSaved!.id))).size).toBe(64 * 1024 * 1024)
  }, 30_000)

  it.runIf(process.platform !== "win32")("returns once the shell exits, leaving a process it started in the background running and marking drained blob truncated", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-tools-"))
    const started = Date.now()
    const ran = await ok(shellTool, { command: "sleep 20 & echo started $!", timeoutSeconds: 10 }, root)
    expect(Date.now() - started).toBeLessThan(5_000)
    expect(Option.getOrUndefined(ran.details)).toMatchObject({ _tag: "command", exitCode: Option.some(0) })
    const saved = firstSaved(ran)
    // Pipe drain cutoff before EOF marks capture as incomplete (`saved.truncated === Some(true)`).
    expect(saved).toBeDefined()
    expect(Option.exists(saved!.truncated, Boolean)).toBe(true)
    const pid = Number(/started (\d+)/.exec(bodyText(ran))?.[1])
    expect(() => process.kill(pid, 0)).not.toThrow()
    process.kill(pid, "SIGKILL")
  }, 15_000)

  it.runIf(process.platform !== "win32")("ends a running command when the process running it is killed outright", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-tools-"))
    const runner = Bun.spawn([process.execPath, new URL("./fixtures/run-shell.ts", import.meta.url).pathname, root, "echo started $$; sleep 30"], { stdout: "pipe" })
    const reader = runner.stdout.getReader()
    let seen = ""
    while (!/started (\d+)/.test(seen)) seen += new TextDecoder().decode((await reader.read()).value)
    const pid = Number(/started (\d+)/.exec(seen)![1])
    expect(() => process.kill(pid, 0)).not.toThrow()
    runner.kill("SIGKILL")
    await Bun.sleep(2500)
    expect(() => process.kill(pid, 0)).toThrow()
  }, 15_000)
})

describe("uploads and mentions materialization", () => {
  it("stores every upload atomically in blobs/<id> (including text files in other encodings)", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-tools-"))
    const latin1 = Buffer.from([0x6e, 0x61, 0x6d, 0x65, 0x0a, 0x4a, 0x6f, 0x73, 0xe9, 0x0a])
    const { parts, createdBlobIds } = await Effect.runPromise(
      materializeMessage({
        sessionDirectory: root,
        homeDirectory: root,
        text: "",
        uploads: [{ type: "raw_text_file", data: latin1.toString("base64"), filename: "people.csv" }],
        mentions: [],
      }).pipe(Effect.provide(BunContext.layer)),
    )
    expect(createdBlobIds).toHaveLength(1)
    expect(parts[0]?._tag).toBe("file")
    if (parts[0]?._tag === "file") {
      expect(parts[0].file.name).toEqual(Option.some("people.csv"))
      expect(parts[0].file.bytes).toBe(10)
      expect(await readFile(join(root, "blobs", parts[0].file.id))).toEqual(latin1)
    }
  })

  it.runIf(process.platform !== "win32")("captures snapshots for text files, omits snapshots for pipes/large files, and deduplicates by resolved path + range", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-tools-"))
    await writeFile(join(root, "notes.txt"), "one\ntwo\nthree\nfour\n")
    Bun.spawnSync(["mkfifo", join(root, "events.pipe")])
    Bun.spawnSync(["truncate", "-s", "20M", join(root, "movie.mov")])
    const mentions = [
      { occurrenceId: "1", attachment: { type: "mention_file_range" as const, path: "notes.txt", startLine: 1, endLine: 2 }, placement: { _tag: "trailing" as const } },
      { occurrenceId: "2", attachment: { type: "mention_file_range" as const, path: "notes.txt", startLine: 3, endLine: 4 }, placement: { _tag: "trailing" as const } },
      { occurrenceId: "3", attachment: { type: "mention_file_range" as const, path: "notes.txt", startLine: 1, endLine: 2 }, placement: { _tag: "trailing" as const } },
      { occurrenceId: "4", attachment: { type: "mention_file" as const, path: "events.pipe" }, placement: { _tag: "trailing" as const } },
      { occurrenceId: "5", attachment: { type: "mention_file" as const, path: "movie.mov" }, placement: { _tag: "trailing" as const } },
    ]
    const { parts } = await Effect.runPromise(
      materializeMessage({
        sessionDirectory: join(root, ".session"),
        homeDirectory: root,
        text: "",
        uploads: [],
        mentions,
      }).pipe(Effect.provide(BunContext.layer)),
    )
    expect(parts).toHaveLength(5)
    // Different ranges of the same file BOTH get snapshots (dedup by path + range!)
    expect(parts[0]?._tag === "file_mention" && Option.isSome(parts[0].snapshot)).toBe(true)
    expect(parts[1]?._tag === "file_mention" && Option.isSome(parts[1].snapshot)).toBe(true)
    // Duplicate (path + range) keeps inline reference with snapshot: None
    expect(parts[2]?._tag === "file_mention" && Option.isNone(parts[2].snapshot)).toBe(true)
    // Pipe and oversized file have snapshot: None
    expect(parts[3]?._tag === "file_mention" && Option.isNone(parts[3].snapshot)).toBe(true)
    expect(parts[4]?._tag === "file_mention" && Option.isNone(parts[4].snapshot)).toBe(true)
  })
})

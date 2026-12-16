import { chmod, lstat, mkdir, mkdtemp, readdir, readFile, stat, symlink, writeFile } from "node:fs/promises"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { BunContext } from "@effect/platform-bun"
import { Effect, Either, Option } from "effect"
import { describe, expect, it } from "vitest"
import { ToolCallId } from "@magnitudedev/acn-protocol/schemas/identifier"
import { materializeMentions, materializeUploads } from "../src/attachments"
import { editTool } from "../src/tools/edit"
import { capResult, cutText } from "../src/tools/output"
import { readTool } from "../src/tools/read"
import { globTool, grepTool } from "../src/tools/search"
import { shellTool } from "../src/tools/shell"
import { machineShell } from "../src/tools/shell-select"
import type { Tool, ToolContext } from "../src/tools/tool"
import { writeTool } from "../src/tools/write"

const context = (root: string): ToolContext => ({
  callId: ToolCallId.make("call"),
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

const ok = async <I>(tool: Tool<I>, input: I, root: string) => {
  const result = await run(tool, input, root)
  if (Either.isLeft(result)) throw new Error(result.left.modelText)
  return result.right
}

describe("file tools", () => {
  it("writes, reads with line numbers and pages, and finds near misses", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-tools-"))
    const written = await ok(writeTool, { path: "notes/plan.md", content: "one\ntwo\nthree" }, root)
    expect(written.modelText).toBe(`Created ${join(root, "notes/plan.md")} (3 lines).`)
    const read = await ok(readTool, { path: "~/notes/plan.md", offset: 2, limit: 1 }, root)
    expect(read.modelText).toContain("2: two")
    expect(read.modelText).toContain("Continue reading with offset: 3")
    await writeFile(join(root, "notes", "résumé notes.md"), "Total(gross): 1840.75\n")
    const unaccented = await ok(readTool, { path: "~/notes/resumé notes.md" }, root)
    expect(unaccented.modelText).toContain("the one name there that differs only in accents")
    expect(unaccented.modelText).toContain("1: Total(gross): 1840.75")
    const missing = await run(readTool, { path: "notes/plans.md" }, root)
    expect(Either.isLeft(missing) && missing.left.modelText).toContain("plan.md")
    const listing = await ok(readTool, { path: root }, root)
    expect(listing.modelText).toContain("notes/")
  })

  it("edits exactly once, keeps CRLF, tolerates curly quotes, and refuses ambiguous matches", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-tools-"))
    const file = join(root, "letter.txt")
    await writeFile(file, "Dear Sam,\r\nIt’s ready.\r\nIt’s ready.\r\nBest\r\n")
    const ambiguous = await run(editTool, { path: file, oldString: "It's ready.", newString: "Done." }, root)
    expect(Either.isLeft(ambiguous) && ambiguous.left.modelText).toContain("appears 2 times")
    await ok(editTool, { path: file, oldString: "Dear Sam,\nIt's ready.", newString: "Dear Sam,\nIt is done." }, root)
    expect(await readFile(file, "utf8")).toBe("Dear Sam,\r\nIt is done.\r\nIt’s ready.\r\nBest\r\n")
    const miss = await run(editTool, { path: file, oldString: "Regards", newString: "x" }, root)
    expect(Either.isLeft(miss) && miss.left.modelText).toContain("was not found")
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
    expect(shown.modelText).toContain("1: café")
    expect(shown.modelText).toContain("not UTF-8: shown as Windows-1252")
    await ok(editTool, { path: latin, oldString: "crème brûlée,6.00", newString: "crème brûlée,6.50" }, root)
    expect(await readFile(latin)).toEqual(Buffer.from("café,3.50\r\ncrème brûlée,6.50\r\n\x81\r\n", "latin1"))
    const arrow = await run(editTool, { path: latin, oldString: "3.50", newString: "3.50 → 4.00" }, root)
    expect(Either.isLeft(arrow) && arrow.left.modelText).toContain("is stored as Windows-1252, which has no \"→\"")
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
    expect(found.modelText).toContain("budget-2026.csv")
    const matches = await ok(grepTool, { pattern: "rent" }, root)
    expect(matches.modelText).toContain("2 matches in 2 files")
    expect(matches.modelText).toContain(`${join(root, "todo.md")}:1: - pay rent`)
  })

  it("searches one file with its path on each match, and reports a bad pattern instead of no matches", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-tools-"))
    const log = join(root, "log.txt")
    await writeFile(log, "start\nat 10:30:00 ready\nat 11:00:00 ready\n")
    const matches = await ok(grepTool, { pattern: "ready", path: log }, root)
    expect(matches.modelText).toContain("2 matches in 1 file:")
    expect(matches.modelText).toContain(`${log}:2: at 10:30:00 ready`)
    const bad = await run(grepTool, { pattern: "foo(", path: root }, root)
    expect(Either.isLeft(bad) && bad.left.modelText).toContain("The search failed")
    expect(Either.isLeft(bad) && bad.left.modelText).toContain("put a backslash before")
    const none = await ok(grepTool, { pattern: "absent", path: root }, root)
    expect(none.modelText).toContain("No matches for absent")
  })

  it("reads UTF-16 and empty files, counts a final line break as ending the last line, and refuses a pipe", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-tools-"))
    await writeFile(join(root, "out.txt"), Buffer.concat([Buffer.from([0xff, 0xfe]), Buffer.from("héllo\r\nwörld\r\n", "utf16le")]))
    expect((await ok(readTool, { path: "out.txt" }, root)).modelText).toContain("(lines 1-2 of 2, UTF-16)\n1: héllo\n2: wörld")
    await writeFile(join(root, "empty.txt"), "")
    expect((await ok(readTool, { path: "empty.txt" }, root)).modelText).toBe(`${join(root, "empty.txt")} is empty.`)
    await writeFile(join(root, "two.txt"), "a\nb\n")
    expect((await ok(readTool, { path: "two.txt" }, root)).modelText).toBe(`${join(root, "two.txt")} (lines 1-2 of 2)\n1: a\n2: b`)
    expect((await ok(writeTool, { path: "three.txt", content: "a\nb\nc\n" }, root)).modelText).toContain("(3 lines)")
    if (process.platform !== "win32") {
      Bun.spawnSync(["mkfifo", join(root, "pipe")])
      const pipe = await run(readTool, { path: "pipe" }, root)
      expect(Either.isLeft(pipe) && pipe.left.modelText).toContain("is not a regular file")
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
      expect(Either.isLeft(edited) && edited.left.modelText).toContain("is read-only")
      const written = await run(writeTool, { path: locked, content: "lose\n" }, root)
      expect(Either.isLeft(written) && written.left.modelText).toContain("is read-only")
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
      expect(found.modelText).toContain(join(root, "app", "index.js"))
      expect(found.modelText).not.toContain("node_modules")
      expect(found.modelText).not.toContain(".git")
    }
  })

  it("finds files by name whatever their letter case, and hidden ones when the pattern names them", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-tools-"))
    await mkdir(join(root, "app", ".git"), { recursive: true })
    await writeFile(join(root, "Scan 2026.PDF"), "x")
    await writeFile(join(root, "app", ".env"), "KEY=1\n")
    await writeFile(join(root, "app", ".git", ".env"), "KEY=2\n")
    expect((await ok(globTool, { pattern: "**/*.pdf" }, root)).modelText).toContain("Scan 2026.PDF")
    const env = await ok(globTool, { pattern: "**/.env" }, root)
    expect(env.modelText).toContain(join(root, "app", ".env"))
    expect(env.modelText).not.toContain(".git")
  })

  it("finds files from a glob given as a full path, and says what a search that found nothing passed over", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-tools-"))
    await mkdir(join(root, "Documents"))
    await writeFile(join(root, "Documents", "lease.pdf"), "x")
    expect((await ok(globTool, { pattern: join(root, "Documents", "*.pdf") }, root)).modelText).toContain("1 file matches *.pdf")
    expect((await ok(globTool, { pattern: "~/Documents/*.pdf" }, root)).modelText).toContain(join(root, "Documents", "lease.pdf"))
    if (process.platform !== "win32") {
      await mkdir(join(root, "locked"))
      await chmod(join(root, "locked"), 0o000)
      const none = await ok(grepTool, { pattern: "absent", path: root }, root)
      await chmod(join(root, "locked"), 0o755)
      expect(none.modelText).toContain("No matches for absent")
      expect(none.modelText).toContain(`could not be opened, so they were not searched: ${join(root, "locked")} (permission denied)`)
    }
  })

  it("keeps grep's matches within the result's byte limit", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-tools-"))
    await writeFile(join(root, "log.txt"), Array.from({ length: 90 }, (_, index) => `error ${index} ${"x".repeat(400)}`).join("\n"))
    const limited = await Effect.runPromise(grepTool.execute({ pattern: "error" }, { ...context(root), limitBytes: 8 * 1024 }).pipe(Effect.provide(BunContext.layer)))
    expect(new TextEncoder().encode(limited.modelText).length).toBeLessThan(8 * 1024 + 200)
    expect(limited.modelText).toContain("[More matches; narrow the pattern, path or include]")
  })
})

describe.runIf(process.platform === "win32")("shell on Windows", () => {
  it("ends a process the command started through a parent that already exited", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-tools-"))
    const pidFile = join(root, "orphan.pid")
    await writeFile(join(root, "orphan.ps1"), `$PID | Set-Content -Path '${pidFile}'\nStart-Sleep 60\n`)
    await writeFile(join(root, "middle.ps1"), `Start-Process powershell -WindowStyle Hidden -ArgumentList '-NoProfile','-File','${join(root, "orphan.ps1")}'\n`)
    const ran = await ok(shellTool, { command: `& powershell -NoProfile -File '${join(root, "middle.ps1")}'; Start-Sleep 30`, timeout: 8000 }, root)
    expect(ran.modelText).toContain("timed out")
    const pid = Number((await readFile(pidFile, "utf8")).trim())
    await new Promise((resolve) => setTimeout(resolve, 1000))
    expect(() => process.kill(pid, 0)).toThrow()
  }, 30_000)
})

describe("output cuts", () => {
  it("show part of a line too long for the limit instead of nothing", () => {
    const line = `{"items":[${"1,".repeat(40_000)}"end"]}`
    const tail = cutText(`start\n${line}`, 8 * 1024, "tail")
    expect(tail.text.startsWith("[line cut] ...")).toBe(true)
    expect(tail.text.endsWith(`"end"]}`)).toBe(true)
    const head = cutText(`start\n${line}`, 8 * 1024, "head")
    expect(head.text.startsWith("start\n{\"items\":[1,1,")).toBe(true)
    expect(head.partial).toBe(true)
    expect(new TextEncoder().encode(head.text).length).toBeLessThanOrEqual(8 * 1024)
  })
})

describe("result backstop", () => {
  it("cuts any result to its limit at a line, saying how much was shown", () => {
    const text = Array.from({ length: 200 }, (_, index) => `line ${index} ${"é".repeat(50)}`).join("\n")
    const capped = capResult(text, 4096)
    expect(new TextEncoder().encode(capped).length).toBeLessThan(4096 + 100)
    expect(capped).toMatch(/\n\[Output cut: showing the first 4 KB of \d+ KB\]$/)
    expect(capped).not.toContain("�")
    expect(capResult("short", 4096)).toBe("short")
    expect(capResult("x".repeat(10_000), 4096).startsWith("x".repeat(4096))).toBe(true)
  })
})

describe("shell", () => {
  it("returns output, exit code and duration, and stops a command at its timeout", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-tools-"))
    const ran = await ok(shellTool, { command: "echo hello; exit 3" }, root)
    expect(ran.modelText).toContain("hello")
    expect(ran.modelText).toContain("[Exit code 3.")
    expect(ran.display._tag === "shell" && Option.getOrUndefined(ran.display.exitCode)).toBe(3)
    const slow = await ok(shellTool, { command: "sleep 30", timeout: 500 }, root)
    expect(slow.modelText).toContain("timed out")
  }, 15_000)

  it.runIf(process.platform !== "win32")("shows output as a terminal leaves it, names a signal, refuses a file as workdir, and caps a flood's saved copy", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-tools-"))
    const drawn = await ok(shellTool, { command: "printf '\\033[31mred\\033[0m\\n'; for i in 1 2 3; do printf '\\r%d%%' $((i*33)); done; printf '\\ndone\\n'" }, root)
    expect(drawn.modelText.startsWith("red\n99%\ndone\n[Exit code 0.")).toBe(true)
    expect(drawn.modelText).not.toContain("carriage returns")
    expect(Option.isNone(drawn.cut)).toBe(true)
    const classic = await ok(shellTool, { command: "printf 'id,name\\rr1,alice\\rr2,bob\\r'" }, root)
    expect(classic.modelText).toContain("Lines separated by lone carriage returns are shown as the last of them")
    // The user sees the output itself; the exit status and where the output is saved are told to the model only.
    expect([drawn.display._tag === "shell" && drawn.display.output, classic.display._tag === "shell" && classic.display.output])
      .toEqual([Option.some("red\n99%\ndone"), Option.some("r2,bob")])
    expect(Option.isSome(classic.cut) && await readFile(classic.cut.value.path, "utf8")).toBe("id,name\rr1,alice\rr2,bob\r")
    expect((await ok(shellTool, { command: "kill -SEGV $$" }, root)).modelText).toContain("[Ended by signal SIGSEGV.")
    await writeFile(join(root, "notes.txt"), "x")
    const file = await run(shellTool, { command: "pwd", workdir: "notes.txt" }, root)
    expect(Either.isLeft(file) && file.left.modelText).toContain("is a file, not a folder")
    const started = Date.now()
    const flood = await ok(shellTool, { command: "yes", timeout: 2000 }, root)
    expect(Date.now() - started).toBeLessThan(15_000)
    expect(flood.modelText).toContain("its first 64 MB are saved to")
    expect(Option.isSome(flood.cut) && (await stat(flood.cut.value.path)).size).toBe(64 * 1024 * 1024)
  }, 30_000)

  it.runIf(process.platform !== "win32")("returns once the shell exits, leaving a process it started in the background running", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-tools-"))
    const started = Date.now()
    const ran = await ok(shellTool, { command: "sleep 20 & echo started $!", timeout: 10_000 }, root)
    expect(Date.now() - started).toBeLessThan(5_000)
    expect(ran.modelText).toContain("[Exit code 0.")
    const pid = Number(/started (\d+)/.exec(ran.modelText)?.[1])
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

describe("uploads", () => {
  it("keeps a text file in another encoding as a saved file instead of refusing the message", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-tools-"))
    const latin1 = Buffer.from([0x6e, 0x61, 0x6d, 0x65, 0x0a, 0x4a, 0x6f, 0x73, 0xe9, 0x0a])
    const [attachment] = await Effect.runPromise(materializeUploads(root, [{ type: "raw_text_file", data: latin1.toString("base64"), filename: "people.csv" }]).pipe(Effect.provide(BunContext.layer)))
    expect(attachment).toMatchObject({ _tag: "file", name: "people.csv", bytes: 10 })
    expect(await readFile(join(root, "attachments", `${(attachment as { id: string }).id}.csv`))).toEqual(latin1)
  })
})

describe("mentions", () => {
  it.runIf(process.platform !== "win32")("include a text file's lines and only name a pipe or a large file", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-tools-"))
    await writeFile(join(root, "notes.txt"), "one\ntwo\n")
    Bun.spawnSync(["mkfifo", join(root, "events.pipe")])
    Bun.spawnSync(["truncate", "-s", "20M", join(root, "movie.mov")])
    const mention = (path: string) => ({ occurrenceId: path, attachment: { type: "mention_file" as const, path }, placement: { _tag: "inline" as const, start: 0, end: 1 } })
    const attachments = await Effect.runPromise(materializeMentions(join(root, ".session"), root, ["notes.txt", "events.pipe", "movie.mov"].map(mention)).pipe(Effect.provide(BunContext.layer)))
    expect(attachments[0]).toMatchObject({ _tag: "mentioned_file", content: "1: one\n2: two" })
    expect(attachments.slice(1).map((attachment) => attachment._tag)).toEqual(["mentioned_other", "mentioned_other"])
  })
})

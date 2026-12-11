import { mkdir, mkdtemp, readFile, rm, stat, writeFile } from "node:fs/promises"
import { tmpdir } from "node:os"
import { dirname, join } from "node:path"
import { BunFileSystem, BunPath } from "@effect/platform-bun"
import { Effect, Layer } from "effect"
import { afterEach, beforeEach, describe, expect, test } from "vitest"

import { makeGlobalStoragePaths, type GlobalStoragePaths } from "../paths/global-paths"
import type { StoredLogEntry } from "../types/log"
import { appendTracesSync } from "../traces/sync"
import { JSONL_FILE_MAX_BYTES, rotatedJsonLinesFile } from "./jsonl-rotation"
import { makeStorageIo } from "./storage"
import { appendSessionLogsSync, clearSessionLogSync } from "./sync"

const fill = (bytes: number) => Buffer.alloc(bytes, 0x61)

const logEntry = (msg: string): StoredLogEntry => ({ level: "INFO", timestamp: "2026-12-11T00:00:00.000Z", msg })

const writeFilledFile = async (filePath: string, bytes: number) => {
  await mkdir(dirname(filePath), { recursive: true })
  await writeFile(filePath, fill(bytes))
}

describe("JSONL diagnostics rotation", () => {
  let root: string
  let paths: GlobalStoragePaths

  beforeEach(async () => {
    root = await mkdtemp(join(tmpdir(), "magnitude-jsonl-rotation-"))
    paths = makeGlobalStoragePaths(root)
  })

  afterEach(async () => {
    await rm(root, { recursive: true, force: true })
  })

  test("a session log rotates once the next entry would pass the cap", async () => {
    const logFile = paths.sessionLogFile("session-1")
    await writeFilledFile(logFile, JSONL_FILE_MAX_BYTES - 16)

    appendSessionLogsSync(paths, "session-1", [logEntry("first entry after rotation")])

    expect(await readFile(logFile, "utf-8")).toBe(JSON.stringify(logEntry("first entry after rotation")) + "\n")
    expect((await stat(rotatedJsonLinesFile(logFile))).size).toBe(JSONL_FILE_MAX_BYTES - 16)
  })

  test("a second rotation replaces the previous copy instead of adding a third file", async () => {
    const logFile = paths.sessionLogFile("session-2")
    await writeFilledFile(logFile, JSONL_FILE_MAX_BYTES)
    appendSessionLogsSync(paths, "session-2", [logEntry("one")])

    await writeFilledFile(logFile, JSONL_FILE_MAX_BYTES - 4)
    appendSessionLogsSync(paths, "session-2", [logEntry("two")])

    expect((await stat(rotatedJsonLinesFile(logFile))).size).toBe(JSONL_FILE_MAX_BYTES - 4)
    expect(await readFile(logFile, "utf-8")).toBe(JSON.stringify(logEntry("two")) + "\n")
    await expect(stat(`${rotatedJsonLinesFile(logFile)}.1`)).rejects.toThrow()
  })

  test("clearing a session log removes the rotated copy too", async () => {
    const logFile = paths.sessionLogFile("session-4")
    await writeFilledFile(logFile, JSONL_FILE_MAX_BYTES)
    appendSessionLogsSync(paths, "session-4", [logEntry("after rotation")])
    await stat(rotatedJsonLinesFile(logFile))

    clearSessionLogSync(paths, "session-4")

    await expect(stat(logFile)).rejects.toThrow()
    await expect(stat(rotatedJsonLinesFile(logFile))).rejects.toThrow()
  })

  test("a log below the cap keeps every entry in one file", async () => {
    const logFile = paths.sessionLogFile("session-3")

    appendSessionLogsSync(paths, "session-3", [logEntry("one")])
    appendSessionLogsSync(paths, "session-3", [logEntry("two")])

    expect(await readFile(logFile, "utf-8")).toBe(
      JSON.stringify(logEntry("one")) + "\n" + JSON.stringify(logEntry("two")) + "\n"
    )
    await expect(stat(rotatedJsonLinesFile(logFile))).rejects.toThrow()
  })

  test("trace spans are capped the same way", async () => {
    const traceFile = paths.traceEventsFile("trace-1")
    await writeFilledFile(traceFile, JSONL_FILE_MAX_BYTES - 1)

    appendTracesSync(paths, "trace-1", [{ span: "root" }])

    expect(await readFile(traceFile, "utf-8")).toBe('{"span":"root"}\n')
    expect((await stat(rotatedJsonLinesFile(traceFile))).size).toBe(JSONL_FILE_MAX_BYTES - 1)
  })

  test("the async diagnostic append rotates the same way", async () => {
    const filePath = join(root, "logs.jsonl")
    await writeFilledFile(filePath, JSONL_FILE_MAX_BYTES - 4)

    await Effect.runPromise(
      Effect.gen(function* () {
        const io = yield* makeStorageIo()
        yield* io.appendDiagnosticJsonLines(filePath, [{ level: "info" }])
      }).pipe(Effect.provide(Layer.merge(BunFileSystem.layer, BunPath.layer)))
    )

    expect(await readFile(filePath, "utf-8")).toBe('{"level":"info"}\n')
    expect((await stat(rotatedJsonLinesFile(filePath))).size).toBe(JSONL_FILE_MAX_BYTES - 4)
  })
})

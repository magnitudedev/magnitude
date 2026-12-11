import { afterEach, describe, expect, test } from "bun:test"
import * as FileSystem from "@effect/platform/FileSystem"
import { NodeContext } from "@effect/platform-node"
import { Effect } from "effect"
import { mkdtempSync, rmSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { openLogFile } from "./log-file"

const tempDirs: Array<string> = []
const makeDir = () => {
  const dir = mkdtempSync(join(tmpdir(), "magnitude-log-test-"))
  tempDirs.push(dir)
  return dir
}

afterEach(() => {
  while (tempDirs.length > 0) rmSync(tempDirs.pop()!, { recursive: true, force: true })
})

describe("openLogFile", () => {
  test("creates nested directories, redacts secrets, and flushes queued writes on close", async () => {
    const dir = makeDir()
    const file = join(dir, "logs", "inference.log")

    await Effect.runPromise(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      yield* Effect.scoped(Effect.gen(function* () {
        const log = yield* openLogFile(file, 1024)
        yield* log.append("token=hf_abc123 authorization: bearer secret_xyz\n")
      }))
      const content = yield* fs.readFileString(file)
      expect(content).toBe("token=hf_*** authorization: bearer ***\n")
    }).pipe(Effect.provide(NodeContext.layer)))
  })

  test("rotates to .1 when exceeding maxBytes", async () => {
    const dir = makeDir()
    const file = join(dir, "service.log")

    await Effect.runPromise(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      yield* Effect.scoped(Effect.gen(function* () {
        const log = yield* openLogFile(file, 10)
        yield* log.append("123456\n")
        yield* log.append("abcdef\n")
      }))
      expect(yield* fs.readFileString(`${file}.1`)).toBe("123456\n")
      expect(yield* fs.readFileString(file)).toBe("abcdef\n")
    }).pipe(Effect.provide(NodeContext.layer)))
  })

  test("skips gracefully when parent path is a file (unwritable directory)", async () => {
    const dir = makeDir()
    const blocker = join(dir, "not-a-dir")
    writeFileSync(blocker, "x")
    const file = join(blocker, "inference.log")

    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const log = yield* openLogFile(file, 1024)
      yield* log.append("ignored line\n")
    })).pipe(Effect.provide(NodeContext.layer)))
  })

  test("survives locked .1 backup rename failure during rotation without emptying log", async () => {
    const dir = makeDir()
    const file = join(dir, "inference.log")

    const program = Effect.gen(function* () {
      const baseFs = yield* FileSystem.FileSystem
      let failRenameOnce = true
      const wrappedFs = FileSystem.make({
        ...baseFs,
        rename: (from, to) => failRenameOnce
          ? Effect.sync(() => { failRenameOnce = false }).pipe(Effect.zipRight(Effect.fail({ _tag: "SystemError" } as any)))
          : baseFs.rename(from, to),
      })
      yield* Effect.scoped(Effect.gen(function* () {
        const log = yield* openLogFile(file, 10)
        yield* log.append("123456\n")
        yield* Effect.sleep("20 millis")
        // Triggers rotation > 10 bytes while rename fails -> falls back to truncate
        yield* log.append("abcdef\n")
        yield* Effect.sleep("20 millis")
        // Subsequent writes must still succeed, never muted forever.
        yield* log.append("ghijkl\n")
      })).pipe(Effect.provideService(FileSystem.FileSystem, wrappedFs))

      const content = yield* baseFs.readFileString(file)
      expect(content).toContain("ghijkl")
    })

    await Effect.runPromise(program.pipe(Effect.provide(NodeContext.layer)))
  })

  test("recovers after transient open failure instead of returning permanent no-op", async () => {
    const dir = makeDir()
    const file = join(dir, "inference.log")

    const program = Effect.gen(function* () {
      const baseFs = yield* FileSystem.FileSystem
      let failFirstOpen = true
      const wrappedFs = FileSystem.make({
        ...baseFs,
        open: (p, opts) => {
          if (failFirstOpen && p === file) {
            failFirstOpen = false
            return Effect.fail({ _tag: "SystemError" } as any)
          }
          return baseFs.open(p, opts)
        },
      })
      yield* Effect.scoped(Effect.gen(function* () {
        const log = yield* openLogFile(file, 1024)
        yield* Effect.sleep("550 millis")
        yield* log.append("recovered line\n")
      })).pipe(Effect.provideService(FileSystem.FileSystem, wrappedFs))

      const content = yield* baseFs.readFileString(file)
      expect(content).toBe("recovered line\n")
    })

    await Effect.runPromise(program.pipe(Effect.provide(NodeContext.layer)))
  })

  test("caps file size and enters cooldown when both rename and truncate fail during rotation, then recovers", async () => {
    const dir = makeDir()
    const file = join(dir, "inference.log")

    const program = Effect.gen(function* () {
      const baseFs = yield* FileSystem.FileSystem
      let locked = true
      let openCount = 0
      const wrappedFs = FileSystem.make({
        ...baseFs,
        open: (p, opts) => {
          if (p === file) openCount += 1
          return baseFs.open(p, opts)
        },
        rename: (from, to) => locked
          ? Effect.fail({ _tag: "SystemError" } as any)
          : baseFs.rename(from, to),
        truncate: (p, len) => locked
          ? Effect.fail({ _tag: "SystemError" } as any)
          : baseFs.truncate(p, len),
      })
      yield* Effect.scoped(Effect.gen(function* () {
        const log = yield* openLogFile(file, 10)
        yield* log.append("12345678\n") // 9 bytes <= 10
        yield* Effect.sleep("20 millis")
        // Next writes would exceed maxBytes while both rename & truncate fail:
        // file must not grow past maxBytes and handle must not thrash open/close.
        for (let i = 0; i < 10; i++) {
          yield* log.append("overflow!!\n")
        }
        yield* Effect.sleep("50 millis")
        const sizeWhileLocked = Number((yield* baseFs.stat(file)).size)
        expect(sizeWhileLocked).toBe(9)
        expect(openCount).toBe(1)

        // Release lock and wait past REOPEN_COOLDOWN_MS (500ms); rotation must succeed and resume.
        locked = false
        yield* Effect.sleep("550 millis")
        yield* log.append("after\n")
        yield* Effect.sleep("30 millis")
      })).pipe(Effect.provideService(FileSystem.FileSystem, wrappedFs))

      const content = yield* baseFs.readFileString(file)
      expect(content.length).toBeLessThanOrEqual(10)
      expect(content).toContain("after")
    })

    await Effect.runPromise(program.pipe(Effect.provide(NodeContext.layer)))
  })

  test("does not append past maxBytes at startup when pre-existing file cannot rotate", async () => {
    const dir = makeDir()
    const file = join(dir, "inference.log")
    writeFileSync(file, "0123456789ab") // 12 bytes > maxBytes (10)

    const program = Effect.gen(function* () {
      const baseFs = yield* FileSystem.FileSystem
      const wrappedFs = FileSystem.make({
        ...baseFs,
        rename: () => Effect.fail({ _tag: "SystemError" } as any),
        truncate: () => Effect.fail({ _tag: "SystemError" } as any),
      })
      yield* Effect.scoped(Effect.gen(function* () {
        const log = yield* openLogFile(file, 10)
        yield* log.append("must-drop\n")
        yield* Effect.sleep("30 millis")
      })).pipe(Effect.provideService(FileSystem.FileSystem, wrappedFs))

      expect(yield* baseFs.readFileString(file)).toBe("0123456789ab")
    })

    await Effect.runPromise(program.pipe(Effect.provide(NodeContext.layer)))
  })
})

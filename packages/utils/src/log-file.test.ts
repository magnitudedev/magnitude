import { afterEach, describe, expect, test } from "bun:test"
import * as FileSystem from "@effect/platform/FileSystem"
import * as Path from "@effect/platform/Path"
import { NodeContext } from "@effect/platform-node"
import { Effect, Layer } from "effect"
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
      const layer = Layer.mergeAll(Layer.succeed(FileSystem.FileSystem, wrappedFs), Path.layer)
      yield* Effect.scoped(Effect.gen(function* () {
        const log = yield* openLogFile(file, 10)
        yield* log.append("123456\n")
        yield* Effect.sleep("20 millis")
        // Triggers rotation > 10 bytes while rename fails -> falls back to truncate
        yield* log.append("abcdef\n")
        yield* Effect.sleep("20 millis")
        // Subsequent writes must still succeed, never muted forever.
        yield* log.append("ghijkl\n")
      })).pipe(Effect.provide(layer))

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
      const layer = Layer.mergeAll(Layer.succeed(FileSystem.FileSystem, wrappedFs), Path.layer)
      yield* Effect.scoped(Effect.gen(function* () {
        const log = yield* openLogFile(file, 1024)
        yield* Effect.sleep("550 millis")
        yield* log.append("recovered line\n")
      })).pipe(Effect.provide(layer))

      const content = yield* baseFs.readFileString(file)
      expect(content).toBe("recovered line\n")
    })

    await Effect.runPromise(program.pipe(Effect.provide(NodeContext.layer)))
  })
})

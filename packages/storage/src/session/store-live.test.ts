import { existsSync } from "node:fs"
import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { BunContext } from "@effect/platform-bun"
import { DateTime, Effect, Exit, Layer, Option, Stream } from "effect"
import { describe, expect, it } from "vitest"
import { MessageId, SessionId } from "@magnitudedev/acn-protocol/schemas/identifier"
import { emptySessionConfig } from "@magnitudedev/acn-protocol/schemas/transcript"
import { GlobalStorage, makeGlobalStorage } from "../services/global-storage"
import { BunSqliteDriverLayer } from "../sqlite/bun"
import { SessionStore } from "./store"
import { SessionStoreLive } from "./store-live"

const makeLayer = (root: string) =>
  SessionStoreLive.pipe(
    Layer.provide(
      Layer.mergeAll(
        Layer.succeed(GlobalStorage, makeGlobalStorage({ root })),
        BunSqliteDriverLayer,
        BunContext.layer,
      ),
    ),
  )

describe("SessionStoreLive path containment", () => {
  it("refuses traversal sessionIds without modifying or deleting files outside sessionsRoot", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-session-store-"))
    try {
      const sentinelDir = join(root, "important")
      const sentinelFile = join(sentinelDir, "keep.txt")
      await mkdir(sentinelDir, { recursive: true })
      await writeFile(sentinelFile, "do-not-delete")

      await Effect.runPromise(
        Effect.scoped(
          Effect.gen(function* () {
            const store = yield* SessionStore
            for (const bad of ["..", ".", "../important", "a/b", "C:evil"]) {
              const forged = bad as SessionId
              expect(() => store.directory(forged), `directory(${bad})`).toThrow()

              const deleteExit = yield* Effect.exit(store.delete(forged))
              expect(Exit.isFailure(deleteExit), `delete(${bad})`).toBe(true)

              const recordExit = yield* Effect.exit(store.record(forged))
              expect(Exit.isFailure(recordExit), `record(${bad})`).toBe(true)

              const readExit = yield* Effect.exit(Stream.runDrain(store.session(forged).read))
              expect(Exit.isFailure(readExit), `read(${bad})`).toBe(true)

              const commitExit = yield* Effect.exit(store.session(forged).commit([], emptySessionConfig))
              expect(Exit.isFailure(commitExit), `commit(${bad})`).toBe(true)
            }
          }),
        ).pipe(Effect.provide(makeLayer(root))),
      )

      expect(existsSync(sentinelFile)).toBe(true)
      expect(existsSync(join(root, "important", "events.sqlite"))).toBe(false)
    } finally {
      await rm(root, { recursive: true, force: true })
    }
  })

  it("lists valid sessions while skipping stray unsafe directory names", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-session-page-"))
    try {
      const sessionsRoot = join(root, "sessions")
      await mkdir(sessionsRoot, { recursive: true })
      if (process.platform !== "win32") {
        await mkdir(join(sessionsRoot, "stray:folder"), { recursive: true })
      }

      const validId = SessionId.make("valid-session")
      const page = await Effect.runPromise(
        Effect.scoped(
          Effect.gen(function* () {
            const store = yield* SessionStore
            yield* store.session(validId).commit(
              [{
                _tag: "message_sent",
                time: DateTime.unsafeMake(1700000000000),
                messageId: MessageId.make("m1"),
                parts: [{ _tag: "text", text: "Hello" }],
              }],
              emptySessionConfig,
            )
            return yield* store.page({ offset: 0, limit: 10 })
          }),
        ).pipe(Effect.provide(makeLayer(root))),
      )

      expect(page.map((record) => record.id)).toEqual([validId])
      expect(Option.isSome(Option.fromNullable(page[0]))).toBe(true)
    } finally {
      await rm(root, { recursive: true, force: true })
    }
  })
})

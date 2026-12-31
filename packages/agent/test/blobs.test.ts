import { existsSync } from "node:fs"
import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { Path } from "@effect/platform/Path"
import { BunContext } from "@effect/platform-bun"
import { Effect } from "effect"
import { describe, expect, it } from "vitest"
import { BlobId } from "@magnitudedev/acn-protocol/schemas/identifier"
import { blobFilePath } from "../src/blobs"

describe("blob path containment", () => {
  it("resolves legitimate blob IDs inside blobs/ and rejects traversal segments", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-blob-path-"))
    try {
      const outside = join(root, "secret.txt")
      await mkdir(join(root, "blobs"), { recursive: true })
      await writeFile(outside, "secret")

      await Effect.runPromise(
        Effect.gen(function* () {
          const path = yield* Path
          expect(blobFilePath(path, root, BlobId.make("blob-1"))).toBe(join(root, "blobs", "blob-1"))

          for (const bad of ["", ".", "..", "../secret.txt", "..\\secret.txt", "a/b", "/etc/passwd", "C:evil", "bad\0id"]) {
            expect(() => blobFilePath(path, root, bad as BlobId), `blobFilePath(${bad})`).toThrow()
          }
        }).pipe(Effect.provide(BunContext.layer)),
      )

      expect(existsSync(outside)).toBe(true)
    } finally {
      await rm(root, { recursive: true, force: true })
    }
  })
})

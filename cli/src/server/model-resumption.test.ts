import { BunContext } from "@effect/platform-bun"
import type { ModelId } from "@magnitudedev/sdk"
import { Effect } from "effect"
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { afterEach, describe, expect, it } from "vitest"
import { recordResidentModels, resumeResidentModels } from "./model-resumption"

const directories: string[] = []
afterEach(() => { for (const directory of directories.splice(0)) rmSync(directory, { recursive: true, force: true }) })
const stateDirectory = () => { const directory = mkdtempSync(join(tmpdir(), "model-resumption-")); directories.push(directory); return directory }
const modelId = (value: string) => value as ModelId

describe("loading models again across updates and Headless <-> Desktop handoffs", () => {
  it("does nothing when no models were recorded", async () => {
    const lines: string[] = []
    await Effect.runPromise(resumeResidentModels("http://127.0.0.1:1", stateDirectory(), line => Effect.sync(() => { lines.push(line) })).pipe(Effect.provide(BunContext.layer)))
    expect(lines).toEqual([])
  })
  it("removes a record left by an update that never restarted without loading its models", async () => {
    const directory = stateDirectory()
    const file = join(directory, "models-after-update.json")
    writeFileSync(file, JSON.stringify({ recordedAt: Date.now() - 60 * 60_000, models: ["lfm3-1.7b:gguf:q4-qat"] }))
    const lines: string[] = []
    await Effect.runPromise(resumeResidentModels("http://127.0.0.1:1", directory, line => Effect.sync(() => { lines.push(line) })).pipe(Effect.provide(BunContext.layer)))
    expect(existsSync(file)).toBe(false)
    expect(lines).toEqual([])
  })
  it("keeps the last record while the desktop app does not answer", async () => {
    const directory = stateDirectory()
    const file = join(directory, "models-after-update.json")
    const record = JSON.stringify({ recordedAt: Date.now(), after: "Desktop", models: ["lfm3-1.7b:gguf:q4-qat"] })
    writeFileSync(file, record)
    const result = await Effect.runPromise(recordResidentModels("http://127.0.0.1:1", directory, "Desktop").pipe(Effect.either, Effect.provide(BunContext.layer)))
    expect(result._tag).toBe("Left")
    expect(readFileSync(file, "utf8")).toBe(record)
  })
  it("preserves resident models across Headless -> Desktop takeover even if background polling observes empty Desktop startup", async () => {
    const directory = stateDirectory()
    const resident = modelId("local:qwen3.8-4b-distill-heretic-q6_k:3c0854ca2d93")
    // 1. Headless records its resident models before yielding to Desktop.
    await Effect.runPromise(recordResidentModels("http://127.0.0.1:1", directory, "Headless", {
      readModels: () => Effect.succeed([resident]),
    }).pipe(Effect.provide(BunContext.layer)))

    // 2. Waiting `magnitude serve` polls Desktop before Desktop finishes resuming — must NOT clobber the pending Headless handoff!
    await Effect.runPromise(recordResidentModels("http://127.0.0.1:1", directory, "Desktop", {
      preservePendingHandoff: true,
      readModels: () => Effect.succeed([]),
    }).pipe(Effect.provide(BunContext.layer)))

    // 3. Desktop becomes Ready and resumes the Headless handoff record.
    const loaded: ModelId[] = []
    const lines: string[] = []
    await Effect.runPromise(resumeResidentModels(
      "http://127.0.0.1:1",
      directory,
      line => Effect.sync(() => { lines.push(line) }),
      {
        reasons: ["Headless", "Update", "Restart"],
        loadModel: (_endpoint, id) => Effect.sync(() => { loaded.push(id) }),
      },
    ).pipe(Effect.provide(BunContext.layer)))

    expect(loaded).toEqual([resident])
    expect(lines).toEqual([`Loading ${resident} again after taking over from the background server.`])
    expect(existsSync(join(directory, "models-after-update.json"))).toBe(false)
  })
  it("resumes Desktop models when Headless takes back over, without auto-reloading after an explicit standalone Desktop quit", async () => {
    const resident = modelId("local:lfm3-1.7b-q4_qat:deadbeef1234")

    // Case A: Desktop quits -> Headless resumes.
    const dirA = stateDirectory()
    await Effect.runPromise(recordResidentModels("http://127.0.0.1:1", dirA, "Desktop", {
      readModels: () => Effect.succeed([resident]),
    }).pipe(Effect.provide(BunContext.layer)))
    const loadedHeadless: ModelId[] = []
    await Effect.runPromise(resumeResidentModels("http://127.0.0.1:1", dirA, () => Effect.void, {
      loadModel: (_endpoint, id) => Effect.sync(() => { loadedHeadless.push(id) }),
    }).pipe(Effect.provide(BunContext.layer)))
    expect(loadedHeadless).toEqual([resident])

    // Case B: Desktop quits standalone -> Desktop reopens -> skips `"Desktop"` record and cleans it up.
    const dirB = stateDirectory()
    await Effect.runPromise(recordResidentModels("http://127.0.0.1:1", dirB, "Desktop", {
      readModels: () => Effect.succeed([resident]),
    }).pipe(Effect.provide(BunContext.layer)))
    const loadedDesktop: ModelId[] = []
    await Effect.runPromise(resumeResidentModels("http://127.0.0.1:1", dirB, () => Effect.void, {
      reasons: ["Headless", "Update", "Restart"],
      loadModel: (_endpoint, id) => Effect.sync(() => { loadedDesktop.push(id) }),
    }).pipe(Effect.provide(BunContext.layer)))
    expect(loadedDesktop).toEqual([])
    expect(existsSync(join(dirB, "models-after-update.json"))).toBe(false)
  })
})

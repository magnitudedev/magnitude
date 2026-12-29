import { NodeContext } from "@effect/platform-node"
import { Effect } from "effect"
import { mkdtemp, mkdir, readFile, rm, writeFile } from "node:fs/promises"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { expect, it } from "vitest"
import { makeAppearancePreferences, makeUiZoomPreferences } from "@magnitudedev/daemon-management/desktop-native"
import { DEFAULT_UI_ZOOM, UI_ZOOM_LEVELS } from "@magnitudedev/sdk/desktop-host"

it("defaults to 100% and persists uiZoom without replacing other configuration", async () => {
  const directory = await mkdtemp(join(tmpdir(), "magnitude-zoom-"))
  const make = () => Effect.runPromise(makeUiZoomPreferences(directory).pipe(Effect.provide(NodeContext.layer)))
  try {
    const preferences = await make()
    expect(await Effect.runPromise(preferences.read)).toBe(DEFAULT_UI_ZOOM)
    const path = join(directory, "config.json")
    await writeFile(path, JSON.stringify({ appearance: "dark", chatFontSize: "large", extra: { value: 42 } }))
    for (const uiZoom of UI_ZOOM_LEVELS) {
      await Effect.runPromise(preferences.write(uiZoom))
      expect(await Effect.runPromise((await make()).read)).toBe(uiZoom)
      expect(JSON.parse(await readFile(path, "utf8"))).toMatchObject({
        uiZoom,
        appearance: "dark",
        chatFontSize: "large",
        extra: { value: 42 },
      })
    }
    const appearance = await Effect.runPromise(makeAppearancePreferences(directory).pipe(Effect.provide(NodeContext.layer)))
    await Effect.runPromise(appearance.write("light"))
    expect(await Effect.runPromise(preferences.read)).toBe(UI_ZOOM_LEVELS[UI_ZOOM_LEVELS.length - 1])
  } finally {
    await rm(directory, { recursive: true, force: true })
  }
})

it("snaps hand-edited numeric zoom values on read and reports invalid settings without modifying config.json", async () => {
  const directory = await mkdtemp(join(tmpdir(), "magnitude-zoom-"))
  const path = join(directory, "config.json")
  try {
    const preferences = await Effect.runPromise(makeUiZoomPreferences(directory).pipe(Effect.provide(NodeContext.layer)))
    await writeFile(path, JSON.stringify({ uiZoom: 1.24 }))
    expect(await Effect.runPromise(preferences.read)).toBe(1.2)

    for (const contents of ['{"uiZoom":"invalid"}', '{"uiZoom":0}', '{"uiZoom":-1}', "broken"]) {
      await writeFile(path, contents)
      expect((await Effect.runPromise(preferences.read.pipe(Effect.either)))._tag).toBe("Left")
      expect(await readFile(path, "utf8")).toBe(contents)
    }
    await rm(path)
    await mkdir(path)
    expect((await Effect.runPromise(preferences.write(1.2).pipe(Effect.either)))._tag).toBe("Left")
  } finally {
    await rm(directory, { recursive: true, force: true })
  }
})

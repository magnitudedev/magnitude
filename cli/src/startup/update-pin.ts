import { BunContext } from "@effect/platform-bun"
import { FileSystem } from "@effect/platform"
import { isValidVersion } from "@magnitudedev/release"
import { isPrePinVersion } from "@magnitudedev/daemon-management/application-update"
import { makeUpdatePreferences } from "@magnitudedev/daemon-management/desktop-native"
import { Effect, Option } from "effect"
import { join } from "node:path"
import { desktopDataDirectory } from "../server/application"

const discardPreparedChannelUpdate = (dataDirectory: string) => Effect.gen(function* () {
  const fs = yield* FileSystem.FileSystem
  const updatesDirectory = join(dataDirectory, "updates")
  const metadata = join(updatesDirectory, "update.json")
  if (!(yield* fs.exists(metadata))) return
  const text = yield* fs.readFileString(metadata).pipe(Effect.orElseSucceed(() => ""))
  try {
    const parsed = JSON.parse(text) as { explicit?: boolean }
    if (parsed.explicit === true) return
  } catch {}
  yield* fs.remove(metadata, { force: true }).pipe(Effect.ignore)
  for (const name of yield* fs.readDirectory(updatesDirectory).pipe(Effect.orElseSucceed(() => [] as string[]))) {
    if (name.startsWith("magnitude.")) yield* fs.remove(join(updatesDirectory, name), { force: true }).pipe(Effect.ignore)
  }
})

export const runSetUpdatePin = (version: string) => Effect.runPromise(Effect.gen(function* () {
  if (!isValidVersion(version)) {
    process.stderr.write(`Invalid version: ${version}\n`)
    process.exitCode = 1
    return
  }
  const preferences = yield* makeUpdatePreferences(desktopDataDirectory)
  yield* preferences.writePinnedVersion(Option.some(version), { disableAutoDownload: isPrePinVersion(version) })
  yield* discardPreparedChannelUpdate(desktopDataDirectory)
}).pipe(
  Effect.provide(BunContext.layer),
  Effect.catchAll(error => Effect.sync(() => {
    process.stderr.write(`${error.message}\n`)
    process.exitCode = 1
  })),
))

export const runClearUpdatePin = () => Effect.runPromise(Effect.gen(function* () {
  const preferences = yield* makeUpdatePreferences(desktopDataDirectory)
  yield* preferences.writePinnedVersion(Option.none())
}).pipe(
  Effect.provide(BunContext.layer),
  Effect.catchAll(error => Effect.sync(() => {
    process.stderr.write(`${error.message}\n`)
    process.exitCode = 1
  })),
))

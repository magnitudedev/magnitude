import { FileSystem } from "@effect/platform"
import { BunContext } from "@effect/platform-bun"
import { Deferred, Effect, Fiber, Option } from "effect"
import { join } from "node:path"
import { fileURLToPath } from "node:url"
import { describe, expect, it } from "vitest"
import { BunSqliteDriverLayer } from "@magnitudedev/storage/sqlite/bun"
import { runHeadlessApplication } from "./headless-application"
import { nativeHostLayer } from "./index"
import { MacUpdateAdmission, nativeMacUpdateAdmission } from "./mac-update-lease"

const addon = fileURLToPath(new URL(`../../dist/native/darwin-${process.arch}/desktop-host.node`, import.meta.url))

describe.skipIf(process.platform !== "darwin")("Installed macOS headless admission", () => {
  it("retains shared installation admission before update initialization and releases it on cancellation", () => Effect.runPromise(
    Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const admission = yield* MacUpdateAdmission
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-headless-admission-" })
      const bundle = join(root, "Magnitude.app")
      const resourcesDirectory = join(bundle, "Contents/Resources")
      yield* fs.makeDirectory(resourcesDirectory, { recursive: true })
      yield* fs.copyFile(addon, join(resourcesDirectory, "desktop-host.node"))
      yield* fs.writeFileString(join(bundle, "Contents/Info.plist"),
        '<?xml version="1.0"?><plist version="1.0"><dict><key>CFBundleIdentifier</key><string>dev.magnitude.admission-fixture</string></dict></plist>')
      const initialized = yield* Deferred.make<void>()
      const options = {
        runtime: { _tag: "Installed" as const, resourcesDirectory, layout: "Desktop" as const },
        profile: { dataDirectory: join(root, "data"), isolated: true, port: 11101, endpoint: "http://127.0.0.1:11101", sharedControl: false },
        stateDirectory: join(root, "state"), home: root, environment: {}, stop: Effect.never,
        observe: () => Effect.void,
        initializeUpdates: Deferred.succeed(initialized, undefined).pipe(Effect.zipRight(Effect.never)),
      }
      yield* Effect.scoped(Effect.gen(function* () {
        expect(Option.isSome(yield* admission.exclusive(bundle))).toBe(true)
        expect(yield* runHeadlessApplication(options).pipe(Effect.isFailure)).toBe(true)
        expect(yield* Deferred.isDone(initialized)).toBe(false)
      }))
      const owner = yield* runHeadlessApplication(options).pipe(Effect.forkScoped)
      yield* Deferred.await(initialized).pipe(Effect.timeout("10 seconds"))
      expect(Option.isNone(yield* admission.exclusive(bundle))).toBe(true)
      yield* Fiber.interrupt(owner)
      expect(Option.isSome(yield* admission.exclusive(bundle))).toBe(true)
    })).pipe(Effect.provide([nativeHostLayer(addon), nativeMacUpdateAdmission(addon), BunContext.layer, BunSqliteDriverLayer]))
  ))

  it("admits headless startup with updates disabled when the installation parent is non-writable", () => Effect.runPromise(
    Effect.scoped(Effect.gen(function* () {
      if (process.getuid?.() === 0) return
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "mag-ro-" })
      const parent = join(root, "Applications")
      const bundle = join(parent, "Magnitude.app")
      const resourcesDirectory = join(bundle, "Contents/Resources")
      yield* fs.makeDirectory(resourcesDirectory, { recursive: true })
      yield* fs.copyFile(addon, join(resourcesDirectory, "desktop-host.node"))
      yield* fs.writeFileString(join(bundle, "Contents/Info.plist"),
        '<?xml version="1.0"?><plist version="1.0"><dict><key>CFBundleIdentifier</key><string>dev.magnitude.admission-readonly-fixture</string></dict></plist>')
      yield* fs.chmod(parent, 0o555)
      yield* Effect.addFinalizer(() => fs.chmod(parent, 0o755).pipe(Effect.ignore))
      const initialized = yield* Deferred.make<void>()
      const stop = yield* Deferred.make<void>()
      const stopped = yield* Deferred.make<void>()
      const options = {
        runtime: { _tag: "Installed" as const, resourcesDirectory, layout: "Desktop" as const },
        profile: { dataDirectory: join(root, "d"), isolated: true, port: 11102, endpoint: "http://127.0.0.1:11102", sharedControl: false },
        stateDirectory: join(root, "s"), home: root, environment: {},
        stop: Deferred.await(stop),
        stopping: () => Deferred.succeed(stopped, undefined).pipe(Effect.asVoid),
        observe: () => Deferred.succeed(stop, undefined).pipe(Effect.asVoid),
        initializeUpdates: Deferred.succeed(initialized, undefined).pipe(Effect.zipRight(Effect.never)),
      }
      const outcome = yield* runHeadlessApplication(options)
      expect(outcome).toBe("Requested")
      expect(yield* Deferred.isDone(stopped)).toBe(true)
      expect(yield* Deferred.isDone(initialized)).toBe(false)
    })).pipe(Effect.provide([nativeHostLayer(addon), nativeMacUpdateAdmission(addon), BunContext.layer, BunSqliteDriverLayer]))
  ))
})

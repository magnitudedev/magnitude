import { Command, CommandExecutor, FileSystem } from "@effect/platform"
import { BunContext } from "@effect/platform-bun"
import { Effect, Layer, Option, Scope, Stream } from "effect"
import { existsSync } from "node:fs"
import { createRequire } from "node:module"
import { join } from "node:path"
import { fileURLToPath } from "node:url"
import { describe, expect, it } from "vitest"
import {
  acquireMacApplicationInstallationLease,
  MacUpdateAdmission,
  MacUpdateAdmissionFailed,
  nativeMacUpdateAdmission,
} from "./mac-update-lease"

const addon = fileURLToPath(new URL(`../../dist/native/darwin-${process.arch}/desktop-host.node`, import.meta.url))
const run = <A, E>(effect: Effect.Effect<A, E, FileSystem.FileSystem | CommandExecutor.CommandExecutor | MacUpdateAdmission | Scope.Scope>) =>
  Effect.runPromise(effect.pipe(Effect.scoped, Effect.provide([nativeMacUpdateAdmission(addon), BunContext.layer])))
const fixture = Effect.gen(function* () {
  const fs = yield* FileSystem.FileSystem
  const admission = yield* MacUpdateAdmission
  const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-update-admission-" })
  const bundle = join(root, "Magnitude.app")
  const lock = join(root, ".Magnitude.app.installation.lock")
  yield* fs.makeDirectory(bundle)
  return { fs, admission, root, bundle, lock }
})

describe.skipIf(process.platform !== "darwin")("macOS installation admission", () => {
  it("admits fresh installation exclusively and reuses its lock after publication", () => run(Effect.gen(function* () {
    const { admission, bundle, fs, lock } = yield* fixture
    yield* fs.remove(bundle, { recursive: true })
    expect(yield* admission.shared(bundle).pipe(Effect.isFailure)).toBe(true)
    yield* Effect.scoped(Effect.gen(function* () {
      const lease = Option.getOrThrow(yield* admission.exclusive(bundle))
      expect(Option.isNone(yield* admission.exclusive(bundle))).toBe(true)
      yield* fs.makeDirectory(bundle)
      yield* lease.validate
      expect(Option.isNone(yield* admission.shared(bundle))).toBe(true)
    }))
    const identity = (yield* fs.stat(lock)).ino
    expect(Option.isSome(yield* admission.shared(bundle))).toBe(true)
    expect((yield* fs.stat(lock)).ino).toEqual(identity)
  })))

  it("admits multiple readers and excludes replacement until every reader retires", () => run(Effect.gen(function* () {
    const { admission, bundle, fs, lock } = yield* fixture
    yield* Effect.scoped(Effect.gen(function* () {
      expect(Option.isSome(yield* admission.shared(bundle))).toBe(true)
      expect(Option.isSome(yield* admission.shared(bundle))).toBe(true)
      expect(Option.isNone(yield* admission.exclusive(bundle))).toBe(true)
    }))
    const identity = (yield* fs.stat(lock)).ino
    const exclusive = Option.getOrThrow(yield* admission.exclusive(bundle))
    yield* exclusive.validate
    expect(Option.isNone(yield* admission.shared(bundle))).toBe(true)
    expect(Option.isNone(yield* admission.exclusive(bundle))).toBe(true)
    expect((yield* fs.stat(lock)).ino).toEqual(identity)
  })))

  it("excludes a separate process and releases admission after its death", () => run(Effect.gen(function* () {
    const { admission, bundle, fs, lock } = yield* fixture
    const child = yield* Command.make(process.execPath,
      fileURLToPath(new URL("./fixtures/mac-update-lease.cjs", import.meta.url)), addon, bundle, "Shared").pipe(Command.start)
    const ready = yield* child.stdout.pipe(Stream.decodeText(), Stream.splitLines, Stream.take(1), Stream.runHead,
      Effect.timeout("10 seconds"))
    expect(Option.getOrThrow(ready)).toBe("ready")
    const identity = (yield* fs.stat(lock)).ino
    expect(Option.isNone(yield* admission.exclusive(bundle))).toBe(true)
    yield* child.kill("SIGKILL")
    expect(String(yield* child.exitCode.pipe(Effect.flip))).toContain("SIGKILL")
    expect(Option.isSome(yield* admission.exclusive(bundle))).toBe(true)
    expect((yield* fs.stat(lock)).ino).toEqual(identity)
  })))

  it("retains exclusive admission across installer exec and closes it before the replacement owner", () => run(Effect.gen(function* () {
    const fs = yield* FileSystem.FileSystem
    const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-update-continuation-" })
    const text = yield* Command.make(process.execPath,
      fileURLToPath(new URL("./fixtures/mac-update-continuation.cjs", import.meta.url)), addon, root).pipe(Command.string, Effect.timeout("10 seconds"))
    const result = JSON.parse(text)
    expect(result.original).toBe(result.installer)
    expect(result.installer).toBe(result.replacement)
  })))

  it("restores close-on-exec behavior after failed continuation and refuses invalid adoption", () => run(Effect.gen(function* () {
    const { admission, bundle } = yield* fixture
    yield* Effect.scoped(Effect.gen(function* () {
      const lease = Option.getOrThrow(yield* admission.exclusive(bundle))
      for (let attempt = 0; attempt < 2; attempt++) {
        expect(yield* lease.replaceProcess("/absent/magnitude", [], {}).pipe(Effect.isFailure)).toBe(true)
        yield* lease.validate
      }
    }))
    expect(Option.isSome(yield* admission.exclusive(bundle))).toBe(true)
    for (const descriptor of [-1, 0, 1, 2, 3.5, NaN, Infinity, 2147483648]) {
      expect(yield* admission.adopt(bundle, descriptor).pipe(Effect.isFailure)).toBe(true)
    }
  })))

  it("keeps the same lock after replacing the bundle", () => run(Effect.gen(function* () {
    const { fs, admission, root, bundle, lock } = yield* fixture
    const retained = Option.getOrThrow(yield* admission.exclusive(bundle))
    const identity = (yield* fs.stat(lock)).ino
    yield* fs.rename(bundle, join(root, "previous.app"))
    yield* fs.makeDirectory(bundle)
    yield* retained.validate
    expect(Option.isNone(yield* admission.shared(bundle))).toBe(true)
    expect((yield* fs.stat(lock)).ino).toEqual(identity)
  })))

  it("detects replacement of a held lock or parent", () => run(Effect.gen(function* () {
    const { fs, admission, bundle, lock, root } = yield* fixture
    const retained = Option.getOrThrow(yield* admission.exclusive(bundle))
    yield* fs.rename(lock, `${lock}.retained`)
    yield* fs.writeFileString(lock, "", { mode: 0o644 })
    expect(yield* retained.validate.pipe(Effect.isFailure)).toBe(true)
    yield* fs.remove(lock)
    yield* fs.rename(`${lock}.retained`, lock)
    yield* retained.validate
    // The scoped root remains in place for cleanup; only its child parent is substituted.
    const child = join(root, "child")
    yield* fs.makeDirectory(join(child, "Magnitude.app"), { recursive: true })
    const nested = Option.getOrThrow(yield* admission.shared(join(child, "Magnitude.app")))
    yield* fs.rename(child, `${child}.retained`)
    yield* fs.makeDirectory(child)
    expect(yield* nested.validate.pipe(Effect.isFailure)).toBe(true)
  })))

  it("refuses unsafe lock files without rewriting them", () => run(Effect.gen(function* () {
    const { fs, admission, bundle, lock, root } = yield* fixture
    yield* fs.writeFileString(lock, "retained", { mode: 0o644 })
    expect(yield* admission.shared(bundle).pipe(Effect.isFailure)).toBe(true)
    expect(yield* fs.readFileString(lock)).toBe("retained")
    yield* fs.writeFileString(lock, "")
    yield* fs.chmod(lock, 0o666)
    expect(yield* admission.shared(bundle).pipe(Effect.isFailure)).toBe(true)
    yield* fs.chmod(lock, 0o644)
    yield* fs.link(lock, join(root, "linked"))
    expect(yield* admission.shared(bundle).pipe(Effect.isFailure)).toBe(true)
    yield* fs.remove(lock)
    yield* fs.symlink("linked", lock)
    expect(yield* admission.shared(bundle).pipe(Effect.isFailure)).toBe(true)
    expect(yield* fs.readLink(lock)).toBe("linked")
  })))

  it("rejects extended grants even when mode bits remain read-only for other users", () => run(Effect.gen(function* () {
    const { fs, admission, bundle, lock } = yield* fixture
    yield* Effect.scoped(admission.shared(bundle))
    expect(yield* Command.make("/bin/chmod", "+a", "everyone allow write", lock).pipe(Command.exitCode)).toBe(0)
    expect((yield* fs.stat(lock)).mode & 0o777).toBe(0o644)
    expect(yield* admission.exclusive(bundle).pipe(Effect.isFailure)).toBe(true)
  })))

  it("rejects unsafe bundle paths and requires exact native release capabilities", () => run(Effect.gen(function* () {
    const { fs, admission, bundle, root } = yield* fixture
    yield* fs.symlink(bundle, join(root, "alias.app"))
    for (const path of [join(root, "alias.app"), `${bundle}\0suffix`, root + "/..", bundle + "/"]) {
      expect(yield* admission.shared(path).pipe(Effect.isFailure)).toBe(true)
    }
    yield* Effect.sync(() => {
      const native = createRequire(import.meta.url)(addon)
      const acquired = native.acquireMacUpdateLease(bundle, false)
      expect(acquired).not.toBeNull()
      expect(acquired.writable).toBe(true)
      expect(acquired.reason).toBeNull()
      const retained = acquired.lease
      expect(() => native.releaseMacUpdateLease({})).toThrow()
      expect(() => native.releaseMacUpdateLease(Object.create(retained))).toThrow()
      native.releaseMacUpdateLease(retained)
      native.releaseMacUpdateLease(retained)
      expect(() => native.validateMacUpdateLease(retained)).toThrow()
    })
  })))

  it("degrades cleanly to read-only for shared launch of an unowned bundle without a lock, while refusing exclusive locks", () => run(Effect.gen(function* () {
    const { admission, bundle } = yield* fixture
    expect(yield* acquireMacApplicationInstallationLease(bundle)).toEqual({ _tag: "Writable" })

    const unownedBundle = "/System/Applications/Calculator.app"
    if (process.getuid?.() !== 0 && existsSync(unownedBundle)) {
      const shared = yield* admission.shared(unownedBundle)
      expect(Option.isSome(shared)).toBe(true)
      expect(Option.getOrThrow(shared).status).toEqual({ _tag: "ReadOnly", reason: "NotOwner" })
      yield* Option.getOrThrow(shared).validate
      expect(yield* acquireMacApplicationInstallationLease(unownedBundle)).toEqual({ _tag: "ReadOnly", reason: "NotOwner" })
      expect(yield* admission.exclusive(unownedBundle).pipe(Effect.isFailure)).toBe(true)
    }
  })))

  it("admits shared launch as ReadOnly (NotWritable) for a user-owned bundle in a non-writable parent without a lock, while refusing exclusive locks", () => run(Effect.gen(function* () {
    if (process.getuid?.() === 0) return
    const { fs, admission, root } = yield* fixture
    const parent = join(root, "readonly-parent")
    const bundle = join(parent, "Magnitude.app")
    yield* fs.makeDirectory(bundle, { recursive: true })
    yield* fs.chmod(parent, 0o555)
    yield* Effect.addFinalizer(() => fs.chmod(parent, 0o755).pipe(Effect.ignore))

    const shared = yield* admission.shared(bundle)
    expect(Option.isSome(shared)).toBe(true)
    expect(Option.getOrThrow(shared).status).toEqual({ _tag: "ReadOnly", reason: "NotWritable" })
    yield* Option.getOrThrow(shared).validate
    expect(yield* acquireMacApplicationInstallationLease(bundle)).toEqual({ _tag: "ReadOnly", reason: "NotWritable" })
    expect(yield* admission.exclusive(bundle).pipe(Effect.isFailure)).toBe(true)
  })))

  it("retains the shared flock and reports ReadOnly (NotWritable) when a lock exists in a non-writable parent", () => run(Effect.gen(function* () {
    if (process.getuid?.() === 0) return
    const { fs, admission, root } = yield* fixture
    const parent = join(root, "locked-readonly-parent")
    const bundle = join(parent, "Magnitude.app")
    yield* fs.makeDirectory(bundle, { recursive: true })
    yield* Effect.scoped(admission.shared(bundle))
    yield* fs.chmod(parent, 0o555)
    yield* Effect.addFinalizer(() => fs.chmod(parent, 0o755).pipe(Effect.ignore))

    yield* Effect.scoped(Effect.gen(function* () {
      const shared = Option.getOrThrow(yield* admission.shared(bundle))
      expect(shared.status).toEqual({ _tag: "ReadOnly", reason: "NotWritable" })
      yield* shared.validate
      // The shared flock must remain held so a concurrent exclusive updater is blocked as Busy.
      expect(Option.isNone(yield* admission.exclusive(bundle))).toBe(true)
      yield* fs.chmod(parent, 0o755)
      expect(Option.isNone(yield* admission.exclusive(bundle))).toBe(true)
      yield* fs.chmod(parent, 0o555)
    }))
    // Once the shared lease closes, an exclusive updater can acquire the lock.
    yield* fs.chmod(parent, 0o755)
    expect(Option.isSome(yield* admission.exclusive(bundle))).toBe(true)
  })))

  it("degrades shared launch to ReadOnly (UnsafeLocation) in a world-writable parent, while refusing exclusive locks", () => run(Effect.gen(function* () {
    const { fs, admission, root } = yield* fixture
    const parent = join(root, "world-writable-parent")
    const bundle = join(parent, "Magnitude.app")
    yield* fs.makeDirectory(bundle, { recursive: true })
    yield* fs.chmod(parent, 0o777)
    yield* Effect.addFinalizer(() => fs.chmod(parent, 0o755).pipe(Effect.ignore))

    const shared = yield* admission.shared(bundle)
    expect(Option.isSome(shared)).toBe(true)
    expect(Option.getOrThrow(shared).status).toEqual({ _tag: "ReadOnly", reason: "UnsafeLocation" })
    yield* Option.getOrThrow(shared).validate
    expect(yield* acquireMacApplicationInstallationLease(bundle)).toEqual({ _tag: "ReadOnly", reason: "UnsafeLocation" })
    expect(yield* admission.exclusive(bundle).pipe(Effect.isFailure)).toBe(true)
  })))

  it("keeps exclusive locks blocking shared startup admission with MacUpdateInstallationBusy", () => run(Effect.gen(function* () {
    const { admission, bundle } = yield* fixture
    yield* Effect.scoped(Effect.gen(function* () {
      expect(Option.isSome(yield* admission.exclusive(bundle))).toBe(true)
      expect(Option.isNone(yield* admission.shared(bundle))).toBe(true)
      const failure = yield* acquireMacApplicationInstallationLease(bundle).pipe(Effect.flip)
      expect(failure._tag).toBe("MacUpdateInstallationBusy")
    }))
  })))
})

describe("acquireMacApplicationInstallationLease", () => {
  it("returns Writable or ReadOnly status, degrades non-busy admission failures, and fails with Busy when locked exclusively", async () => {
    const withShared = (shared: MacUpdateAdmission["shared"]) =>
      Effect.runPromise(acquireMacApplicationInstallationLease("/Applications/Magnitude.app").pipe(
        Effect.scoped,
        Effect.provide(Layer.succeed(MacUpdateAdmission, {
          shared,
          exclusive: () => Effect.die("unused"),
          adopt: () => Effect.die("unused"),
        })),
        Effect.either,
      ))
    expect(await withShared(() => Effect.succeed(Option.some({ status: { _tag: "Writable" }, validate: Effect.void }))))
      .toMatchObject({ _tag: "Right", right: { _tag: "Writable" } })
    expect(await withShared(() => Effect.succeed(Option.some({ status: { _tag: "ReadOnly", reason: "NotWritable" }, validate: Effect.void }))))
      .toMatchObject({ _tag: "Right", right: { _tag: "ReadOnly", reason: "NotWritable" } })
    expect(await withShared(() => Effect.fail(new MacUpdateAdmissionFailed())))
      .toMatchObject({ _tag: "Right", right: { _tag: "ReadOnly", reason: "AdmissionUnavailable" } })
    expect(await withShared(() => Effect.succeed(Option.some({ status: { _tag: "Writable" }, validate: Effect.fail(new MacUpdateAdmissionFailed()) }))))
      .toMatchObject({ _tag: "Right", right: { _tag: "ReadOnly", reason: "AdmissionUnavailable" } })
    const busy = await withShared(() => Effect.succeed(Option.none()))
    expect(busy._tag).toBe("Left")
    if (busy._tag === "Left") expect(busy.left._tag).toBe("MacUpdateInstallationBusy")
  })
})

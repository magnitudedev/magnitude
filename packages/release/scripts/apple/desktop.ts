import * as FileSystem from "@effect/platform/FileSystem"
import { Config, Duration, Effect, Option, Schedule, Schema } from "effect"
import { sign, walk } from "@electron/osx-sign"
import { basename, dirname, join, resolve } from "node:path"
import { fileURLToPath } from "node:url"
import { ReleaseArtifactSchema } from "../../src/contracts"
import { sha256File } from "../../src/macos-app"
import { ACN_EXECUTABLE_NAME } from "../../src/executables"
import { appleRequirement } from "../../src/trust"
import { desktopInstaller, desktopUpdateArchive } from "../../src/targets"
import * as Command from "@effect/platform/Command"
import { AppleDistributionFailed, appleCommand, appleSigning, withCodesignLock } from "./signing"
import { notarizeAppleUnit } from "./distribution"
import { verifyAppleDeploymentTarget } from "../build/common"

const resources = resolve(dirname(fileURLToPath(import.meta.url)), "../../resources/macos")

// APFS, Spotlight (mds_stores), XProtect and DiskArbitration can briefly hold a staging folder or
// disk image busy during hdiutil operations on macOS runners. Retry only those transient busy
// failures with exponential backoff, removing any partial output DMG between attempts.
const transientHdiutilBusy = /resource busy|temporarily unavailable/i
const hdiutilRetries = 5
const hdiutilRetryBase = Duration.seconds(2)

export const isTransientHdiutilBusy = (error: AppleDistributionFailed) =>
  transientHdiutilBusy.test(error.message)

export const retryHdiutilBusy = <A, R>(
  run: Effect.Effect<A, AppleDistributionFailed, R>,
  options?: {
    readonly cleanupOutput?: string
    readonly retries?: number
    readonly baseDelay?: Duration.DurationInput
  },
): Effect.Effect<A, AppleDistributionFailed, R | FileSystem.FileSystem> => Effect.gen(function* () {
  const fs = yield* FileSystem.FileSystem
  const retries = options?.retries ?? hdiutilRetries
  const baseDelay = options?.baseDelay ?? hdiutilRetryBase
  const cleanupPaths = options?.cleanupOutput
    ? (options.cleanupOutput.endsWith(".dmg") ? [options.cleanupOutput] : [options.cleanupOutput, `${options.cleanupOutput}.dmg`])
    : []
  let attempt = 0
  return yield* run.pipe(
    Effect.tapError(error => {
      if (!isTransientHdiutilBusy(error)) return Effect.void
      attempt += 1
      return Effect.gen(function* () {
        for (const path of cleanupPaths) {
          yield* fs.remove(path, { force: true }).pipe(
            Effect.tapError(removeError => Effect.logWarning(`Could not remove partial disk image ${path}: ${String(removeError)}`)),
            Effect.ignore,
          )
        }
        if (attempt <= retries) {
          yield* Effect.logWarning(`hdiutil reported a transient busy error; retrying (${attempt}/${retries}): ${error.message}`)
        }
      })
    }),
    Effect.retry({
      schedule: Schedule.exponential(baseDelay).pipe(Schedule.intersect(Schedule.recurs(retries))),
      while: isTransientHdiutilBusy,
    }),
  )
})

export const attachDesktopDmg = (image: string, mount: string, mode: "-readonly" | "-readwrite") => Effect.gen(function* () {
  const plist = yield* retryHdiutilBusy(
    appleCommand("/usr/bin/hdiutil", "attach", "-plist", mode, "-nobrowse", "-mountpoint", mount, image),
  )
  const json = yield* Command.make("/usr/bin/plutil", "-convert", "json", "-o", "-", "-").pipe(
    Command.feed(plist), Command.string,
  )
  const attached = yield* Schema.decodeUnknown(Schema.parseJson(Schema.Struct({
    "system-entities": Schema.Array(Schema.Struct({ "dev-entry": Schema.String })),
  })))(json)
  const device = attached["system-entities"].find(entity => /^\/dev\/disk\d+$/.test(entity["dev-entry"]))
  if (!device) return yield* new AppleDistributionFailed({ message: "Mounted disk image did not report a whole-disk device" })
  return device["dev-entry"]
})

// Finder can retain a newly mounted image briefly after its window closes, for longer than 20 s
// on the Intel runners. Retry only a busy volume; never force-detach an image that may still be writing.
export const detachDesktopDmg = (device: string) => appleCommand("/usr/bin/hdiutil", "detach", device).pipe(
  Effect.retry({
    schedule: Schedule.spaced("2 seconds"),
    times: 30,
    while: error => error.message.includes("hdiutil exited 16:") && isTransientHdiutilBusy(error),
  }),
)

/** Lay out the installer around the sealed app without changing its contents. */
export const packageDesktopDmg = (app: string, output: string) => Effect.scoped(Effect.gen(function* () {
  const fs = yield* FileSystem.FileSystem
  const stage = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-dmg-" })
  const contents = join(stage, "contents")
  yield* fs.makeDirectory(join(contents, ".background"), { recursive: true })
  yield* appleCommand("/usr/bin/ditto", app, join(contents, "Magnitude.app"))
  yield* fs.symlink("/Applications", join(contents, "Applications"))
  // Spotlight indexing the mounted writable image holds it busy at detach.
  yield* fs.writeFileString(join(contents, ".metadata_never_index"), "")
  yield* appleCommand("/usr/bin/tiffutil", "-cathidpicheck", join(resources, "dmg-background.png"), join(resources, "dmg-background@2x.png"), "-out", join(contents, ".background/background.tiff"))
  const writable = join(stage, "installer.dmg")
  const mount = join(stage, "mounted")
  yield* fs.makeDirectory(mount)
  yield* retryHdiutilBusy(
    appleCommand("/usr/bin/hdiutil", "create", "-volname", "Install Magnitude", "-srcfolder", contents, "-format", "UDRW", writable),
    { cleanupOutput: writable },
  )
  yield* Effect.scoped(Effect.gen(function* () {
    yield* Effect.acquireRelease(
      attachDesktopDmg(writable, mount, "-readwrite"),
      device => detachDesktopDmg(device).pipe(Effect.orDie),
    )
    yield* appleCommand("/usr/bin/osascript", join(resources, "dmg-layout.applescript"), mount).pipe(
      Effect.timeoutFail({ duration: "45 seconds", onTimeout: () => new AppleDistributionFailed({ message: "Finder did not finish configuring the installer layout" }) }),
    )
    if (!(yield* fs.exists(join(mount, ".DS_Store")))) {
      return yield* new AppleDistributionFailed({ message: "Finder did not save the installer layout" })
    }
  }))
  yield* retryHdiutilBusy(
    appleCommand("/usr/bin/hdiutil", "convert", writable, "-format", "UDZO", "-o", output),
    { cleanupOutput: output },
  )
  yield* retryHdiutilBusy(appleCommand("/usr/bin/hdiutil", "verify", output))
}))

export const validateDesktopDistribution = (options: {
  readonly image: string
  readonly updateArchive: string
  readonly version: string
  readonly revision: number
  readonly rpcVersion: number
  readonly inferenceInstallation: string
  /** Skip launching the Electron lifecycle test (e.g. cross-compiling darwin-x64 on Apple Silicon; apple-consumer runs it natively). */
  readonly skipLifecycle?: boolean
}) => Effect.scoped(Effect.gen(function* () {
  const fs = yield* FileSystem.FileSystem
  const signing = yield* appleSigning
  const mount = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-dmg-consumer-" })
  yield* Effect.acquireRelease(
    attachDesktopDmg(options.image, mount, "-readonly"),
    device => detachDesktopDmg(device).pipe(Effect.orDie),
  )
  const extracted = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-update-consumer-" })
  yield* appleCommand("/usr/bin/ditto", "-x", "-k", options.updateArchive, extracted)
  // Both distributions must carry the same signed app, including framework symlinks.
  yield* appleCommand("/usr/bin/diff", "-qr", join(mount, "Magnitude.app"), join(extracted, "Magnitude.app"))
  // A mounted DMG is read-only; the installed app needs a writable sibling for its native lease.
  const installed = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-dmg-installed-consumer-" })
  const installedApp = join(installed, "Magnitude.app")
  yield* appleCommand("/usr/bin/ditto", join(mount, "Magnitude.app"), installedApp)
  yield* appleCommand("/usr/bin/diff", "-qr", join(mount, "Magnitude.app"), installedApp)
  for (const app of [installedApp, join(extracted, "Magnitude.app")]) {
    yield* appleCommand("/usr/bin/codesign", "--verify", "--deep", "--strict", "-R", `=${appleRequirement("dev.magnitude.desktop", signing.team)}`, app)
    if (signing.mode === "developer-id") yield* appleCommand("/usr/bin/xcrun", "stapler", "validate", app)
    const version = yield* appleCommand(join(app, "Contents/Resources", ACN_EXECUTABLE_NAME), "version")
    if (version.trim() !== options.version) return yield* new AppleDistributionFailed({ message: "Desktop contains a different service release" })
  }
  // `diff -qr` above proves the DMG copy and extracted update archive are byte-for-byte identical,
  // so running the full Electron lifecycle once covers both distributions.
  if (!options.skipLifecycle) {
    const code = yield* Command.make(process.env.MAGNITUDE_TEST_NODE ?? "node", resolve(import.meta.dirname, "../../../../desktop/src/fixtures/packaged-lifecycle.mjs")).pipe(
      Command.env({ MAGNITUDE_TEST_DESKTOP_EXECUTABLE: join(installedApp, "Contents/MacOS/Magnitude"), MAGNITUDE_ICN_PATH: options.inferenceInstallation,
        MAGNITUDE_TEST_EXPECT_VERSION: options.version, MAGNITUDE_TEST_EXPECT_REVISION: String(options.revision), MAGNITUDE_TEST_EXPECT_RPC_VERSION: String(options.rpcVersion),
      }),
      Command.stdout("inherit"), Command.stderr("inherit"), Command.exitCode,
      Effect.timeout("12 minutes"),
    )
    if (code !== 0) return yield* new AppleDistributionFailed({ message: `Desktop lifecycle acceptance exited ${code}` })
  }
}))

/** Archive the already signed/stapled app; never sign again after installer creation. */
export const buildDesktopUpdateArchive = (options: {
  readonly app: string
  readonly output: string
  readonly host: "darwin-arm64" | "darwin-x64"
}) => Effect.gen(function* () {
  const fs = yield* FileSystem.FileSystem
  yield* fs.makeDirectory(options.output, { recursive: true })
  const filename = desktopUpdateArchive(options.host)
  const output = join(options.output, filename)
  yield* appleCommand("/usr/bin/ditto", "-c", "-k", "--sequesterRsrc", "--keepParent", options.app, output)
  const artifact = yield* Schema.decodeUnknown(ReleaseArtifactSchema)({
    id: `desktop-update-${options.host}`, kind: "desktop", host: options.host,
    filename, bytes: Number((yield* fs.stat(output)).size), sha256: yield* sha256File(output),
  })
  yield* fs.writeFileString(join(options.output, `${artifact.id}.artifact.json`),
    yield* Schema.encode(Schema.parseJson(ReleaseArtifactSchema))(artifact), { flag: "wx", mode: 0o600 })
  return artifact
})

/** Preserve Electron's nested framework layout; its service needs Bun's distinct JIT profile. */
export const signDesktopApplication = (app: string) => withCodesignLock(Effect.gen(function* () {
  const signing = yield* appleSigning
  const keychain = yield* Config.string("APPLE_RELEASE_KEYCHAIN").pipe(Config.withDefault(""))
  yield* Effect.tryPromise({
    try: () => sign({
      app, platform: "darwin", identity: signing.identity,
      identityValidation: signing.mode === "developer-id",
      ...(keychain ? { keychain } : {}),
      preAutoEntitlements: false, preEmbedProvisioningProfile: false,
      optionsForFile: file => ({
        hardenedRuntime: signing.mode === "developer-id",
        ...(signing.mode === "adhoc" ? { timestamp: "none" } : {}),
        entitlements: join(resources, file.endsWith(`/${ACN_EXECUTABLE_NAME}`) || file.endsWith("/resources/magnitude") || file.endsWith("/Resources/magnitude")
          ? "bun.entitlements.plist"
          : (/\.(node|dylib|framework)$/.test(file) || file.endsWith("/magnitude-command") || file.endsWith("/magnitude-extract")) ? "library.entitlements.plist" : "electron.entitlements.plist"),
      }),
    }),
    catch: error => new AppleDistributionFailed({ message: `Could not sign desktop application: ${String(error)}` }),
  })
  yield* appleCommand("/usr/bin/codesign", "--verify", "--deep", "--strict", app)
}))

/** A DMG is an explicit desktop installation, never an engine-acquisition archive. */
export const buildDesktopDmg = (options: {
  readonly app: string
  readonly output: string
  readonly host: "darwin-arm64" | "darwin-x64"
}) => Effect.scoped(Effect.gen(function* () {
  const fs = yield* FileSystem.FileSystem
  const signing = yield* appleSigning
  const nativePaths = yield* Effect.tryPromise({ try: () => walk(options.app), catch: error => new AppleDistributionFailed({ message: `Could not inspect desktop native files: ${String(error)}` }) })
  // The signing walk also returns non-Mach-O binary resources, including icons.
  const nativeFiles = yield* Effect.filter(nativePaths, file => Effect.gen(function* () {
    if ((yield* fs.stat(file)).type !== "File") return false
    return (yield* appleCommand("/usr/bin/file", "-b", file)).includes("Mach-O")
  }))
  yield* Effect.tryPromise({ try: () => verifyAppleDeploymentTarget(options.host, nativeFiles), catch: error => new AppleDistributionFailed({ message: String(error) }) })
  yield* signDesktopApplication(options.app)
  const notarization = yield* notarizeAppleUnit("desktop", options.output, [options.app])
  if (signing.mode === "developer-id") {
    yield* appleCommand("/usr/bin/xcrun", "stapler", "staple", options.app)
    yield* appleCommand("/usr/bin/xcrun", "stapler", "validate", options.app)
  }
  yield* fs.makeDirectory(options.output, { recursive: true })
  const filename = desktopInstaller(options.host)
  const output = join(options.output, filename)
  yield* packageDesktopDmg(options.app, output)
  const info = yield* fs.stat(output)
  const artifact = yield* Schema.decodeUnknown(ReleaseArtifactSchema)({
    id: `desktop-${options.host}`, kind: "desktop", host: options.host,
    filename: basename(output), bytes: Number(info.size), sha256: yield* sha256File(output),
  })
  yield* fs.writeFileString(join(options.output, `desktop-${options.host}.artifact.json`),
    yield* Schema.encode(Schema.parseJson(ReleaseArtifactSchema))(artifact), { flag: "wx", mode: 0o600 })
  const updateArtifact = yield* buildDesktopUpdateArchive(options)
  return { artifact, updateArtifact, notarization, stapled: Option.isSome(notarization) }
}))

import { Command, CommandExecutor, FileSystem } from "@effect/platform"
import { Context, Effect, Option, Schedule, Schema, Stream } from "effect"
import { createHash, type KeyObject } from "node:crypto"
import { existsSync } from "node:fs"
import { join } from "node:path"
import { LINUX_DESKTOP_PACKAGE_NAME } from "@magnitudedev/release/executables"
import { linuxPackageArchitecture, linuxPackageVersion, pacmanPackageIdentity, type LinuxPackageArch, type LinuxPackageFormat } from "@magnitudedev/release/linux-package"
import { acceptsUpdateRelease, UpdateRelease, verifyUpdateRelease, type UpdateFailureReason } from "@magnitudedev/release/hosted-update"
import { GuardedCommand } from "@magnitudedev/utils/guarded-command"

export const LinuxPackageUpdate = Schema.Struct({
  release: UpdateRelease,
  packagePath: Schema.NonEmptyString,
})
/** Failures the privileged installer classifies itself; authorization failures belong to sudo or Polkit. */
export const LinuxPackageFailureReason = Schema.Literal("verify", "install")
export class LinuxPackageUpdateFailed extends Schema.TaggedError<LinuxPackageUpdateFailed>()("LinuxPackageUpdateFailed", {
  reason: LinuxPackageFailureReason,
  message: Schema.String,
}) {}
/** Exit statuses of `_install-application-update`, distinct from sudo (1) and pkexec (126, 127). */
export const linuxPackageUpdateExitCode = { verify: 3, install: 4 } as const
export const linuxUpdateFailureReason = (code: number): Exclude<UpdateFailureReason, "startup"> =>
  code === linuxPackageUpdateExitCode.verify ? "verify" : code === linuxPackageUpdateExitCode.install ? "install"
  : code === 1 || code === 126 || code === 127 ? "authorization" : "install"
/**
 * How long apt and pacman wait for the lock that unattended-upgrades or another package run holds, so
 * routine contention delays an update instead of failing it. dnf waits for its lock by itself.
 */
const lockTimeoutSeconds = 300
/**
 * pacman has no lock timeout, and its lock is the existence of `db.lck`, so there is nothing to block on.
 * A lock that outlasts the wait may be stale; pacman then refuses it and names the file to remove.
 */
export const waitForPacmanLock = Effect.gen(function* () {
  const database = (yield* Command.string(Command.make("/usr/bin/pacman-conf", "DBPath"))).trim()
  if (!database) return
  const lock = join("/", database, "db.lck")
  if (!existsSync(lock)) return
  yield* Effect.sync(() => { process.stderr.write(`Waiting up to 5 minutes for another pacman transaction to release ${lock}...\n`) })
  yield* Effect.sync(() => existsSync(lock)).pipe(
    Effect.repeat({ while: held => held, times: lockTimeoutSeconds, schedule: Schedule.spaced("1 second") }))
}).pipe(Effect.ignore)
export const verifyLinuxPackageIdentity = (
  archive: string,
  target: { readonly package: LinuxPackageFormat; readonly arch: LinuxPackageArch },
  version: string,
) => Effect.gen(function* () {
  const output = yield* Command.string(target.package === "deb"
    ? Command.make("/usr/bin/dpkg-deb", "--show", "--showformat=${Package}\t${Version}\t${Architecture}", archive)
    : target.package === "rpm" ? Command.make("/usr/bin/rpm", "-qp", "--qf", "%{NAME}\t%{VERSION}-%{RELEASE}\t%{ARCH}", archive)
    : Command.make("/usr/bin/bsdtar", "-xOf", archive, ".PKGINFO"))
  const identity = (target.package === "pacman" ? pacmanPackageIdentity(output) : output).trim().split("\t")
  const versionPrefix = `${linuxPackageVersion(target.package, version)}-`
  return identity.length === 3
    && identity[0] === LINUX_DESKTOP_PACKAGE_NAME
    && identity[2] === linuxPackageArchitecture(target.package, target.arch)
    && identity[1]!.startsWith(versionPrefix)
    && /^[1-9][0-9]*$/.test(identity[1]!.slice(versionPrefix.length))
})
export interface LinuxPackageInstaller {
  readonly install: (request: typeof LinuxPackageUpdate.Type) => Effect.Effect<void, LinuxPackageUpdateFailed>
}
export const LinuxPackageInstaller = Context.GenericTag<LinuxPackageInstaller>("@magnitudedev/daemon-management/LinuxPackageInstaller")

/** The privileged CLI composition root supplies installed, root-owned publisher trust. */
export const makeLinuxPackageInstaller = (options: {
  readonly trustedPublishers: ReadonlyMap<string, KeyObject>
  readonly currentVersion: string
  readonly package: LinuxPackageFormat
  readonly callerUid: number
}) => Effect.gen(function* () {
  const fs = yield* FileSystem.FileSystem
  const executor = yield* CommandExecutor.CommandExecutor
  const guarded = yield* GuardedCommand
  return LinuxPackageInstaller.of({ install: request => Effect.scoped(Effect.gen(function* () {
    if (process.platform !== "linux" || process.getuid?.() !== 0 || !Number.isSafeInteger(options.callerUid) || options.callerUid <= 0) {
      return yield* new LinuxPackageUpdateFailed({ reason: "install", message: "Package installation requires system authorization from your desktop session." })
    }
    if (process.arch !== "arm64" && process.arch !== "x64") {
      return yield* new LinuxPackageUpdateFailed({ reason: "verify", message: "Unsupported package architecture." })
    }
    const target = { os: "linux" as const, arch: process.arch, package: options.package }
    const release = yield* verifyUpdateRelease(request.release, target, options.trustedPublishers)
    if (!acceptsUpdateRelease(release, options.currentVersion)) {
      return yield* new LinuxPackageUpdateFailed({ reason: "verify", message: "This package is not a newer Magnitude release for this machine." })
    }
    const source = yield* fs.stat(request.packagePath)
    if (source.type !== "File" || Number(source.size) !== release.bytes || Option.getOrUndefined(source.uid) !== options.callerUid) {
      return yield* new LinuxPackageUpdateFailed({ reason: "verify", message: "The downloaded update is missing or has changed." })
    }
    // Copy before verification so an unprivileged writer cannot change the bytes installed as root.
    const directory = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-package-update-" })
    yield* fs.chmod(directory, 0o700)
    const archive = join(directory, `magnitude.${target.package}`)
    let copied = 0
    const digest = createHash("sha256")
    yield* fs.stream(request.packagePath).pipe(Stream.tap(bytes => Effect.gen(function* () {
      copied += bytes.length
      if (copied > release.bytes) return yield* new LinuxPackageUpdateFailed({ reason: "verify", message: "The downloaded update grew during preparation." })
      digest.update(bytes)
    })), Stream.run(fs.sink(archive, { flag: "wx", mode: 0o600 })))
    yield* fs.chmod(archive, 0o400)
    if (Number((yield* fs.stat(archive)).size) !== release.bytes) {
      return yield* new LinuxPackageUpdateFailed({ reason: "verify", message: "The downloaded update size changed during preparation." })
    }
    if (digest.digest("hex") !== release.sha256) {
      return yield* new LinuxPackageUpdateFailed({ reason: "verify", message: "The downloaded update failed publisher verification." })
    }
    const validIdentity = yield* verifyLinuxPackageIdentity(archive, target, release.version).pipe(
      Effect.provideService(CommandExecutor.CommandExecutor, executor))
    if (!validIdentity) {
      return yield* new LinuxPackageUpdateFailed({ reason: "verify", message: "The package identity does not match the signed Magnitude release." })
    }
    const environment = Object.fromEntries(Object.entries(process.env).filter((entry): entry is [string, string] => entry[1] !== undefined))
    const result = yield* (target.package === "deb"
      ? guarded.run("/usr/bin/apt-get", ["install", "--yes", "--no-remove", "-o", `DPkg::Lock::Timeout=${lockTimeoutSeconds}`, "--", archive], { ...environment, DEBIAN_FRONTEND: "noninteractive", NEEDRESTART_MODE: "l" })
      : target.package === "rpm" ? guarded.run("/usr/bin/dnf", ["--assumeyes", "install", archive], environment)
      : waitForPacmanLock.pipe(Effect.provideService(CommandExecutor.CommandExecutor, executor),
        Effect.zipRight(guarded.run("/usr/bin/pacman", ["--upgrade", "--noconfirm", "--", archive], environment))))
    yield* Effect.sync(() => { process.stdout.write(result.stdout); process.stderr.write(result.stderr) })
    if (result.code !== 0) return yield* new LinuxPackageUpdateFailed({ reason: "install", message: "The system package manager could not install Magnitude. Check its installation details before retrying." })
  })).pipe(Effect.mapError(error => error instanceof LinuxPackageUpdateFailed ? error
    : new LinuxPackageUpdateFailed({ reason: "verify", message: "The signed application package could not be verified or installed." }))) })
})

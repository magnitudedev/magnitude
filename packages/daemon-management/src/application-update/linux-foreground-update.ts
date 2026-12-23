import { Command } from "@effect/platform"
import { Effect, Option, Schema } from "effect"
import { join } from "node:path"
import { isNewerVersion } from "@magnitudedev/release"
import { LINUX_DESKTOP_PACKAGE_NAME } from "@magnitudedev/release/executables"
import { linuxPackageArchitecture, linuxPackageVersion, pacmanPackageIdentity, type LinuxPackageFormat } from "@magnitudedev/release/linux-package"
import { PreparedUpdateStore } from "../desktop-native/prepared-update"
import { linuxUpdateFailureReason, waitForPacmanLock } from "../desktop-native/linux-update-package"
import { TerminalCommand } from "../desktop-native/terminal-command"
import { ApplicationUpdateFailed, linuxDesktopDowngradeRefusal } from "./application-update"

const installedCli = "/usr/lib/magnitude-desktop/resources/magnitude"
const ForegroundFailureReason = Schema.Literal("authorization", "verify", "install")
/** `Server` is the system service installing on its own when idle; it never prompts, and `update install` is refused there. */
export type LinuxUpdateInvoker = "Terminal" | "Unattended" | "Server"
const ForegroundInvoker = Schema.Literal("Terminal", "Unattended", "Server")
const terminalMessage: Record<typeof ForegroundFailureReason.Type, string> = {
  authorization: "System authorization was refused or unavailable. Retry `magnitude update install` from a terminal.",
  verify: "The downloaded update failed verification. Run `magnitude update download` to download it again.",
  install: "The package manager could not install the update. Check the package manager status before retrying `magnitude update install`.",
}
const serverMessage: Record<typeof ForegroundFailureReason.Type, string> = {
  authorization: "The server's permission to run the update installer was refused. Stop the server and run `magnitude update install` as an administrator.",
  verify: "The downloaded update failed verification. Run `magnitude update download` to download it again.",
  install: "The package manager could not install the update. Check the package manager status, then run `magnitude update download` to retry; the server installs it once it is idle.",
}
class LinuxForegroundUpdateFailed extends Schema.TaggedError<LinuxForegroundUpdateFailed>()("LinuxForegroundUpdateFailed", {
  reason: ForegroundFailureReason,
  invoker: ForegroundInvoker,
}) {
  get message() { return (this.invoker === "Server" ? serverMessage : terminalMessage)[this.reason] }
}

const packageFormatOf = (archive: string): Option.Option<LinuxPackageFormat> =>
  archive.endsWith(".deb") ? Option.some("deb")
    : archive.endsWith(".rpm") ? Option.some("rpm")
    : archive.endsWith(".pacman") ? Option.some("pacman")
    : Option.none()

const verifyLinuxPackageIdentity = (archive: string, pkg: LinuxPackageFormat, expectedVersion: string) => Effect.gen(function* () {
  if (process.arch !== "arm64" && process.arch !== "x64") return false
  const query = pkg === "deb"
    ? Command.make("/usr/bin/dpkg-deb", "--show", "--showformat=${Package}\t${Version}\t${Architecture}", archive)
    : pkg === "rpm" ? Command.make("/usr/bin/rpm", "-qp", "--qf", "%{NAME}\t%{VERSION}-%{RELEASE}\t%{ARCH}", archive)
    : Command.make("/usr/bin/bsdtar", "-xOf", archive, ".PKGINFO")
  const output = yield* Command.string(query).pipe(Effect.timeout("15 seconds"))
  const identity = (pkg === "pacman" ? pacmanPackageIdentity(output) : output).trim().split("\t")
  const arch = linuxPackageArchitecture(pkg, process.arch)
  const versionPrefix = `${linuxPackageVersion(pkg, expectedVersion)}-`
  return identity.length === 3
    && identity[0] === LINUX_DESKTOP_PACKAGE_NAME
    && identity[2] === arch
    && identity[1]!.startsWith(versionPrefix)
    && /^[1-9][0-9]*$/.test(identity[1]!.slice(versionPrefix.length))
})

const downgradeCommandFor = (pkg: LinuxPackageFormat, archive: string): readonly string[] => {
  switch (pkg) {
    case "deb": return ["/usr/bin/env", "DEBIAN_FRONTEND=noninteractive", "NEEDRESTART_MODE=l", "/usr/bin/apt-get", "install", "--yes", "--no-remove", "--allow-downgrades", "-o", "DPkg::Lock::Timeout=300", "--", archive]
    case "rpm": return ["/usr/bin/dnf", "--assumeyes", "downgrade", archive]
    case "pacman": return ["/usr/bin/pacman", "--upgrade", "--noconfirm", "--", archive]
  }
}

/** Caller retains maintenance and installation admission, with no running service or shared installation lease. */
export const completeLinuxForegroundUpdate = (dataDirectory: string, invoker: LinuxUpdateInvoker, currentVersion?: string) => Effect.gen(function* () {
  const failed = (reason: typeof ForegroundFailureReason.Type) => new LinuxForegroundUpdateFailed({ reason, invoker })
  const store = yield* PreparedUpdateStore
  const pending = yield* store.read
  if (Option.isNone(pending)) return yield* new ApplicationUpdateFailed({ message: "There is no prepared application update to install." })
  const release = pending.value.release
  const archive = yield* store.verify(release).pipe(Effect.tapError(error => store.recordFailure(release, "verify", error.message)))
  const baseVersion = currentVersion ?? Option.getOrUndefined(pending.value.from)
  const isDowngrade = pending.value.explicit && baseVersion !== undefined && !isNewerVersion(release.version, baseVersion)
  if (isDowngrade) {
    // Passwordless Polkit / sudoers rules authorize `_install-application-update` strictly for forward upgrades.
    // Explicit downgrades must run interactively with normal admin sudo in a terminal.
    if (invoker !== "Terminal") {
      return yield* new ApplicationUpdateFailed({ message: linuxDesktopDowngradeRefusal(release.version) })
    }
    const pkg = packageFormatOf(archive)
    if (Option.isNone(pkg)) return yield* failed("verify")
    const validIdentity = yield* verifyLinuxPackageIdentity(archive, pkg.value, release.version).pipe(
      Effect.catchAll(() => Effect.succeed(false)),
    )
    if (!validIdentity) {
      const error = failed("verify")
      yield* store.recordFailure(release, "verify", error.message)
      return yield* error
    }
    yield* store.recordAttempt(release)
    return yield* Effect.gen(function* () {
      if (pkg.value === "pacman") yield* waitForPacmanLock
      const status = yield* (yield* TerminalCommand).run("/usr/bin/sudo", ["--", ...downgradeCommandFor(pkg.value, archive)], { stdin: "lifetime" }).pipe(
        Effect.mapError(() => failed("authorization")),
      )
      if (status !== 0) return yield* failed(status === 1 ? "authorization" : "install")
      const version = (yield* Command.make(installedCli, "--version").pipe(Command.string, Effect.timeout("10 seconds"),
        Effect.mapError(() => failed("install")))).trim()
      if (version !== release.version) return yield* failed("install")
      yield* store.complete(release)
      return version
    }).pipe(
      Effect.tapError(error => error._tag === "LinuxForegroundUpdateFailed" ? store.recordFailure(release, error.reason, error.message) : Effect.void),
      Effect.mapError(error => new ApplicationUpdateFailed({ message: error.message })),
    )
  }
  yield* store.recordAttempt(release)
  return yield* Effect.gen(function* () {
    // In this terminal's session, so sudo can ask for the password here; the installer watches stdin for our exit.
    const status = yield* (yield* TerminalCommand).run("/usr/bin/sudo", [...(invoker === "Terminal" ? [] : ["-n"]), "--", installedCli,
      "_install-application-update", join(dataDirectory, "updates", "update.json"), "--parent-stdin"], { stdin: "lifetime" }).pipe(
      Effect.mapError(() => failed("authorization")))
    if (status !== 0) return yield* failed(linuxUpdateFailureReason(status))
    const version = (yield* Command.make(installedCli, "--version").pipe(Command.string, Effect.timeout("10 seconds"),
      Effect.mapError(() => failed("install")))).trim()
    if (version !== release.version) return yield* failed("install")
    yield* store.complete(release)
    return version
  }).pipe(Effect.tapError(error => error._tag === "LinuxForegroundUpdateFailed" ? store.recordFailure(release, error.reason, error.message) : Effect.void),
    Effect.mapError(error => new ApplicationUpdateFailed({ message: error.message })))
}).pipe(Effect.mapError(error => new ApplicationUpdateFailed({ message: error.message })))

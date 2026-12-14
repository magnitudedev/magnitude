import * as Command from "@effect/platform/Command"
import * as FileSystem from "@effect/platform/FileSystem"
import { Effect, Option, Schema } from "effect"
import { availableParallelism } from "node:os"
import { basename, dirname, join, resolve } from "node:path"
import { fileURLToPath } from "node:url"
import { DesktopBuildFailed } from "./desktop"
import { LINUX_DESKTOP_PACKAGE_NAME } from "../../src/executables"
import { ReleaseArtifactSchema } from "../../src/contracts"
import { sha256File } from "../../src/macos-app"
import { LINUX_GLIBC_MINIMUM, LinuxPackageFormat, linuxPackageArchitecture, linuxPackageVersion, pacmanPackageIdentity } from "../../src/linux-package"
import { linuxDesktopInstaller } from "../../src/targets"
import { refreshDesktopDatabase, reloadSystemd, removeServerGrant, renderLinuxMaintainerScripts, renderPacmanInstallScript, writeConvertedServerUnit } from "./linux-maintainer-scripts"
import { verifyLinuxElfDirectory } from "./linux-elf"
import { linuxPolkitActions, linuxSystemFiles } from "./linux-system-files"

const root = resolve(dirname(fileURLToPath(import.meta.url)), "../../../..")
const PackageFields = {
    name: Schema.Literal(LINUX_DESKTOP_PACKAGE_NAME),
    productName: Schema.Literal("Magnitude"),
    genericName: Schema.String,
    description: Schema.String,
    productDescription: Schema.String,
    maintainer: Schema.String,
    homepage: Schema.String,
    bin: Schema.Literal("launch"),
    revision: Schema.String,
    icon: Schema.Record({ key: Schema.String, value: Schema.String }),
    categories: Schema.Array(Schema.String),
    desktopTemplate: Schema.String,
    version: Schema.String,
}
const DebianOptions = Schema.Struct({ options: Schema.Struct({ ...PackageFields, compression: Schema.Literal("none"), depends: Schema.Array(Schema.String), scripts: Schema.Record({ key: Schema.String, value: Schema.String }) }) })
const RpmOptions = Schema.Struct({ options: Schema.Struct({ ...PackageFields, requires: Schema.Array(Schema.String), license: Schema.String, specTemplate: Schema.String }) })

export const linuxDesktopEntry = `[Desktop Entry]\nName=Magnitude\nComment=Discover and run local models\nExec=${LINUX_DESKTOP_PACKAGE_NAME}\nIcon=${LINUX_DESKTOP_PACKAGE_NAME}\nType=Application\nTerminal=false\nStartupNotify=true\nStartupWMClass=${LINUX_DESKTOP_PACKAGE_NAME}\nCategories=Development;\n`
const packageDescription = "Discover and run local models"
const packageMaintainer = "Magnitude <founders@magnitude.dev>"
const packageHomepage = "https://magnitude.dev"
const applicationIcon = join(root, "assets/brand/application-icon.png")
const pacmanHookPath = "usr/share/libalpm/hooks/zz-magnitude-desktop.hook"
const pacmanBeginScriptPath = `usr/share/libalpm/scripts/${LINUX_DESKTOP_PACKAGE_NAME}-installation-begin`
// Libraries the payload links against, plus flock, pkexec, xdg-open and the updater's bsdtar.
const pacmanDepends = ["alsa-lib", "at-spi2-core", "cairo", "dbus", "expat", "glib2", `glibc>=${LINUX_GLIBC_MINIMUM}`, "gtk3", "libarchive", "libcups",
  "libgcc", "libnotify", "libsecret", "libx11", "libxcb", "libxcomposite", "libxdamage", "libxext", "libxfixes", "libxkbcommon",
  "libxrandr", "mesa", "nspr", "nss", "pango", "polkit", "systemd-libs", "util-linux", "xdg-utils"]

const electronTrashHelpers = "kde-cli-tools | kde-runtime | trash-cli | libglib2.0-bin | gvfs"

/**
 * Electron's installer lists KDE's trash helper first among equivalent alternatives, and apt installs
 * the first one, pulling a KDE stack onto headless servers. GLib's `gio` is the lightest, so it goes first.
 */
export const preferLightTrashHelper = (control: string) => control.includes(`, ${electronTrashHelpers}`)
  ? Effect.succeed(control.replace(`, ${electronTrashHelpers}`, ", libglib2.0-bin | gvfs | trash-cli | kde-cli-tools | kde-runtime"))
  : Effect.fail(new DesktopBuildFailed({ message: "Debian package metadata no longer lists Electron's trash helpers as expected" }))

/** Directory modes are explicit so the builder's umask never reaches the package. */
const installLinuxSystemFiles = (tree: string) => Effect.gen(function* () {
  const fs = yield* FileSystem.FileSystem
  for (const file of linuxSystemFiles) {
    yield* fs.makeDirectory(dirname(join(tree, file.path)), { recursive: true })
    for (let directory = dirname(file.path); directory !== "."; directory = dirname(directory)) {
      yield* fs.chmod(join(tree, directory), 0o755)
    }
    yield* fs.copyFile(file.source, join(tree, file.path))
    yield* fs.chmod(join(tree, file.path), file.mode)
  }
})

export const validateLinuxPayloadPermissions = (format: LinuxPackageFormat, listing: string) => Effect.gen(function* () {
  const prefix = `/usr/lib/${LINUX_DESKTOP_PACKAGE_NAME}`
  const rows = listing.split("\n").filter(line => format === "deb" ? line.includes(` .${prefix}/`)
    : format === "pacman" ? line.includes(` ${prefix.slice(1)}/`)
    : line.startsWith(`${prefix}/`) || line.startsWith(`${prefix} `))
  if (rows.length === 0 || rows.some(line => {
    if (format === "deb") {
      const [mode, owner] = line.trim().split(/\s+/)
      return owner !== "root/root" || !mode || (mode[0] !== "l" && (mode[5] === "w" || mode[8] === "w"))
    }
    if (format === "pacman") {
      const [mode, , owner, group] = line.trim().split(/\s+/)
      return owner !== "root" || group !== "root" || !mode || (mode[0] !== "l" && (mode[5] === "w" || mode[8] === "w"))
    }
    const [, rawMode, owner, group] = line.split(" ")
    const mode = Number.parseInt(rawMode ?? "", 8)
    return owner !== "root" || group !== "root" || !Number.isFinite(mode)
      || ((mode & 0o170000) !== 0o120000 && (mode & 0o022) !== 0)
  })) return yield* new DesktopBuildFailed({ message: "Linux application payload must be root-owned without group or other write access" })
})

const symbolicMode = (mode: string) => mode.length !== 10 ? -1 : [...mode.slice(1)].reduce((bits, flag, index) =>
  bits | (flag === "-" ? 0 : 1 << (8 - index)), 0)

/** Every package ships the same root-owned system files, and never a sudoers rule. */
export const validateLinuxSystemFiles = (paths: readonly string[], entry: (path: string) => Option.Option<{ readonly mode: number; readonly owner: string }>) => Effect.gen(function* () {
  if (paths.some(path => path === "usr/lib/.build-id" || path.startsWith("usr/lib/.build-id/"))) {
    return yield* new DesktopBuildFailed({ message: "Linux installer must not contain global build-ID links that can conflict with other applications" })
  }
  if (paths.some(path => path === "etc/sudoers.d" || path.startsWith("etc/sudoers.d/") || path === "etc/sudoers")) {
    return yield* new DesktopBuildFailed({ message: "Linux installer must not contain a sudoers rule" })
  }
  for (const file of linuxSystemFiles) {
    const found = entry(file.path)
    if (Option.isNone(found) || found.value.owner !== "root/root" || found.value.mode !== file.mode) {
      return yield* new DesktopBuildFailed({ message: `Linux installer must contain root-owned /${file.path}` })
    }
  }
})

/**
 * A password-free Polkit action may name only its own wrapper. Polkit before 0.106 ignores argument
 * annotations, so the program path is the action's whole restriction.
 */
export const validateLinuxPolkitPolicy = (policy: string, wrapper: string) => Effect.gen(function* () {
  const annotations = [...policy.matchAll(/<annotate\s+key="([^"]*)"\s*>([^<]*)<\/annotate>/g)].map(([, key, value]) => `${key}=${value}`)
  if ((policy.match(/<action\b/g) ?? []).length !== 1 || (policy.match(/<annotate\b/g) ?? []).length !== 1 || annotations.length !== 1
    || annotations[0] !== `org.freedesktop.policykit.exec.path=${wrapper}`) {
    return yield* new DesktopBuildFailed({ message: `A Linux Polkit action must name only ${wrapper}` })
  }
})

/** Effective file modes recorded by an mtree manifest, keyed by path without the leading `./`. */
export const mtreeFileModes = (mtree: string) => {
  const modes = new Map<string, number>()
  let defaults = new Map<string, string>()
  for (const line of mtree.split("\n")) {
    const [path, ...keywords] = line.trim().split(/\s+/)
    if (!path || path.startsWith("#")) continue
    if (path === "/unset") {
      for (const keyword of keywords) defaults.delete(keyword)
      continue
    }
    const values = new Map(keywords.map(keyword => [keyword.slice(0, keyword.indexOf("=")), keyword.slice(keyword.indexOf("=") + 1)] as const))
    if (path === "/set") {
      defaults = new Map([...defaults, ...values])
      continue
    }
    const mode = values.get("mode") ?? defaults.get("mode")
    if (mode !== undefined) modes.set(path.replace(/^\.\//, ""), Number.parseInt(mode, 8))
  }
  return modes
}

/**
 * Pacman writes the installed `.INSTALL` itself with mode 0644 and `pacman -Qkk` compares it with
 * the package mtree, so package metadata must be 0644 root:root in both the archive and its mtree.
 */
export const validatePacmanMetadataModes = (entries: ReadonlyMap<string, string>, mtree: string) => Effect.gen(function* () {
  const recorded = mtreeFileModes(mtree)
  if (![".PKGINFO", ".INSTALL", ".MTREE"].every(path => entries.get(path) === "-rw-r--r-- root root")
    || ![".PKGINFO", ".INSTALL"].every(path => recorded.get(path) === 0o644)) {
    return yield* new DesktopBuildFailed({ message: "Pacman package metadata must be root-owned mode 0644 in the archive and its file manifest" })
  }
})

export const validateLinuxDesktopInstaller = (options: {
  readonly file: string
  readonly format: LinuxPackageFormat
  readonly arch: "arm64" | "x64"
  readonly version: string
  readonly revision: number
}) => Effect.gen(function* () {
  const arch = linuxPackageArchitecture(options.format, options.arch)
  const identity = options.format === "pacman"
    ? pacmanPackageIdentity(yield* Command.make("bsdtar", "-xOf", options.file, ".PKGINFO").pipe(Command.string))
    : yield* (options.format === "deb"
      ? Command.make("dpkg-deb", "--show", "--showformat=${Package}\t${Version}\t${Architecture}", options.file)
      : Command.make("rpm", "-qp", "--qf", "%{NAME}\t%{VERSION}-%{RELEASE}\t%{ARCH}", options.file)).pipe(Command.string)
  const expected = `${LINUX_DESKTOP_PACKAGE_NAME}\t${linuxPackageVersion(options.format, options.version)}-${options.revision}\t${arch}`
  if (identity.trim() !== expected) return yield* new DesktopBuildFailed({ message: "Linux desktop package identity does not match its release target" })
  if (options.format === "pacman") {
    const listing = yield* Command.make("bsdtar", "-tvf", options.file).pipe(Command.env({ LC_ALL: "C" }), Command.string)
    yield* validateLinuxPayloadPermissions("pacman", listing)
    const entries = new Map(listing.split("\n").map(line => {
      const [mode, , owner, group] = line.trim().split(/\s+/)
      return [line.slice(line.lastIndexOf(" ") + 1), `${mode} ${owner} ${group}`] as const
    }))
    if (entries.get(`usr/lib/${LINUX_DESKTOP_PACKAGE_NAME}/chrome-sandbox`) !== "-rwsr-xr-x root root") {
      return yield* new DesktopBuildFailed({ message: "Pacman installer must contain a root-owned mode-04755 Chromium sandbox helper" })
    }
    if (![".PKGINFO", ".MTREE", ".INSTALL", pacmanHookPath, pacmanBeginScriptPath].every(path => entries.has(path))) {
      return yield* new DesktopBuildFailed({ message: "Pacman installer is missing its metadata or installation admission hook" })
    }
    yield* validateLinuxSystemFiles([...entries.keys()].map(path => path.replace(/\/$/, "")), path => Option.fromNullable(entries.get(path)).pipe(Option.map(row => {
      const [mode, owner, group] = row.split(" ")
      return { mode: symbolicMode(mode ?? ""), owner: `${owner}/${group}` }
    })))
    const mtree = yield* Command.make("bsdtar", "-xOf", options.file, ".MTREE").pipe(
      Command.pipeTo(Command.make("gzip", "-dc")), Command.string)
    yield* validatePacmanMetadataModes(entries, mtree)
    return
  }
  if (options.format === "deb") {
    const listing = yield* Command.make("dpkg-deb", "--contents", options.file).pipe(Command.env({ LC_ALL: "C" }), Command.string)
    yield* validateLinuxPayloadPermissions("deb", listing)
    const sandbox = listing.split("\n").find(line => line.endsWith(` ./usr/lib/${LINUX_DESKTOP_PACKAGE_NAME}/chrome-sandbox`))
    if (sandbox === undefined || !/^-rwsr-xr-x\s+root\/root\s/.test(sandbox)) {
      return yield* new DesktopBuildFailed({ message: "Debian installer must contain a root-owned mode-04755 Chromium sandbox helper" })
    }
    const paths = listing.split("\n").flatMap(line => /\s\.\/(\S.*?)\/?(?: -> .*)?$/.exec(line)?.[1] ?? [])
    yield* validateLinuxSystemFiles(paths, path => Option.fromNullable(listing.split("\n").find(line => line.endsWith(` ./${path}`))).pipe(Option.map(line => {
      const [mode, owner] = line.trim().split(/\s+/)
      return { mode: symbolicMode(mode ?? ""), owner: owner ?? "" }
    })))
  } else {
    const listing = yield* Command.make("rpm", "-qp", "--qf", "[%{FILENAMES} %{FILEMODES:octal} %{FILEUSERNAME} %{FILEGROUPNAME}\n]", options.file).pipe(Command.string)
    yield* validateLinuxPayloadPermissions("rpm", listing)
    if (!listing.split("\n").includes(`/usr/lib/${LINUX_DESKTOP_PACKAGE_NAME}/chrome-sandbox 104755 root root`)) {
      return yield* new DesktopBuildFailed({ message: "RPM installer must contain a root-owned mode-04755 Chromium sandbox helper" })
    }
    const systemListing = yield* Command.make("rpm", "-qp", "--qf", "[%{FILENAMES} %{FILEMODES:octal} %{FILEUSERNAME} %{FILEGROUPNAME}\n]", options.file).pipe(Command.string)
    const paths = systemListing.split("\n").map(line => line.slice(1, line.indexOf(" ")))
    yield* validateLinuxSystemFiles(paths, path => Option.fromNullable(systemListing.split("\n").find(line => line.startsWith(`/${path} `))).pipe(Option.map(line => {
      const [, mode, owner, group] = line.split(" ")
      return { mode: Number.parseInt(mode ?? "", 8) & 0o7777, owner: `${owner}/${group}` }
    })))
  }
})

interface LinuxInstallerOptions {
  readonly format: LinuxPackageFormat
  readonly version: string
  readonly app: string
  readonly output: string
  readonly arch: "arm64" | "x64"
  readonly revision: number
}

/** Dpkg and rpm packages are produced by electron-installer from the staged payload. */
const buildElectronInstaller = (options: LinuxInstallerOptions & { readonly format: "deb" | "rpm" }, stage: string, payload: string, begin: string, end: string) => Effect.gen(function* () {
  const fs = yield* FileSystem.FileSystem
  const config = join(stage, "options.json")
  const scripts: Record<string, string> = {}
  for (const [name, body] of Object.entries(renderLinuxMaintainerScripts(begin, end))) {
    scripts[name] = join(stage, name)
    yield* fs.writeFileString(scripts[name]!, `#!/bin/sh\nset -eu\n${body}`)
    yield* fs.chmod(scripts[name]!, 0o755)
  }
  const specTemplate = join(stage, "desktop.spec.ejs")
  const spec = yield* fs.readFileString(join(root, "packages/release/resources/linux/desktop.spec.ejs"))
  yield* fs.writeFileString(specTemplate, spec.replaceAll("@MAGNITUDE_INSTALL_BEGIN@", begin).replaceAll("@MAGNITUDE_INSTALL_END@", end).replaceAll("@MAGNITUDE_REMOVE_SERVER_GRANT@", removeServerGrant)
    .replaceAll("@MAGNITUDE_CONVERT_SERVER_UNIT@", writeConvertedServerUnit).replaceAll("@MAGNITUDE_RELOAD_SYSTEMD@", reloadSystemd).replaceAll("@MAGNITUDE_REFRESH_DESKTOP_DATABASE@", refreshDesktopDatabase)
    .replaceAll("@MAGNITUDE_SYSTEM_INSTALL@", linuxSystemFiles.map(file => `install -D -m ${file.mode.toString(8).padStart(4, "0")} '${file.source}' '%{buildroot}/${file.path}'`).join("\n"))
    .replaceAll("@MAGNITUDE_SYSTEM_FILES@", linuxSystemFiles.map(file => `%attr(${file.mode.toString(8).padStart(4, "0")},root,root) /${file.path}`).join("\n")))
  const desktopTemplate = join(stage, "magnitude.desktop.ejs")
  yield* fs.writeFileString(desktopTemplate, linuxDesktopEntry)
  const metadata = {
    name: LINUX_DESKTOP_PACKAGE_NAME, productName: "Magnitude", genericName: "Local inference",
    description: packageDescription,
    productDescription: "Magnitude provides curated model discovery, local inference, and configuration for external agent harnesses.",
    maintainer: packageMaintainer, homepage: packageHomepage,
    bin: "launch", revision: String(options.revision),
    icon: { "256x256": applicationIcon },
    categories: ["Development"], desktopTemplate,
    version: linuxPackageVersion(options.format, options.version),
  } as const
  yield* fs.writeFileString(config, options.format === "deb"
    ? yield* Schema.encode(Schema.parseJson(DebianOptions))({ options: { ...metadata, compression: "none", depends: [`libc6 (>= ${LINUX_GLIBC_MINIMUM})`, "libasound2t64 | libasound2", "util-linux", "pkexec"], scripts } })
    : yield* Schema.encode(Schema.parseJson(RpmOptions))({ options: { ...metadata, requires: [`glibc >= ${LINUX_GLIBC_MINIMUM}`, "alsa-lib", "util-linux", "polkit"], license: "Apache-2.0", specTemplate } }))
  const destination = join(stage, "packages")
  const tool = options.format === "deb" ? "electron-installer-debian" : "electron-installer-redhat"
  const cli = join(dirname(fileURLToPath(import.meta.resolve(tool))), "cli.js")
  // The installer uses fs.chmod for the setuid sandbox. Bun 1.3.14 drops those
  // special mode bits on Linux; run this native packaging boundary under Node.
  const code = yield* Command.make("node", cli, "--src", payload, "--dest", destination,
    "--arch", linuxPackageArchitecture(options.format, options.arch), "--config", config).pipe(
    Command.stdout("inherit"), Command.stderr("inherit"), Command.exitCode,
  )
  if (code !== 0) return yield* new DesktopBuildFailed({ message: `${options.format} desktop packaging exited ${code}` })
  const packages = (yield* fs.readDirectory(destination)).filter(path => path.endsWith(`.${options.format}`))
  if (packages.length !== 1) return yield* new DesktopBuildFailed({ message: `${options.format} desktop packaging did not produce exactly one installer` })
  const filename = linuxDesktopInstaller(options.arch === "arm64" ? "linux-arm64-gnu" : "linux-x64-gnu", options.format, options.version, options.revision)
  // Package metadata uses '~' for prerelease ordering; GitHub rewrites it in asset names.
  if (packages[0] !== filename.replace(options.version, metadata.version)) {
    return yield* new DesktopBuildFailed({ message: "Linux desktop installer filename does not match its release target" })
  }
  const candidate = join(destination, packages[0]!)
  if (options.format === "deb") {
    // Both public executables are package-owned; maintainer scripts never edit user PATHs.
    const contents = join(stage, "debian-contents")
    const extracted = yield* Command.make("dpkg-deb", "--raw-extract", candidate, contents).pipe(Command.exitCode)
    if (extracted !== 0) return yield* new DesktopBuildFailed({ message: "Could not prepare the bundled CLI package entry" })
    const control = join(contents, "DEBIAN/control")
    yield* fs.writeFileString(control, yield* preferLightTrashHelper(yield* fs.readFileString(control)))
    yield* fs.symlink(`../lib/${LINUX_DESKTOP_PACKAGE_NAME}/resources/magnitude`, join(contents, "usr/bin/magnitude"))
    yield* installLinuxSystemFiles(contents)
    // Copied Electron directories can retain the builder's group-writable mode.
    // Normalize the final package tree, including directories created by the installer.
    const application = join(contents, "usr/lib", LINUX_DESKTOP_PACKAGE_NAME)
    for (const [type, mode] of [["d", "0755"], ["f", "go-w"]] as const) {
      const normalized = yield* Command.make("find", application, "-type", type, "-exec", "chmod", mode, "{}", "+").pipe(Command.exitCode)
      if (normalized !== 0) return yield* new DesktopBuildFailed({ message: "Could not protect the Debian application payload" })
    }
    // Compress only the final package; Ubuntu's default zstd level 19 is needlessly slow.
    const rebuilt = yield* Command.make("dpkg-deb", "--root-owner-group", "-Zzstd", "-z9", "--build", contents, candidate).pipe(Command.exitCode)
    if (rebuilt !== 0) return yield* new DesktopBuildFailed({ message: "Could not package the bundled CLI entry" })
  }
  return candidate
})

/**
 * Pacman packages are a zstd tar of the installed tree with .PKGINFO, .INSTALL and a gzipped
 * mtree, assembled as makepkg does. Bsdtar records root ownership without fakeroot, so any Linux
 * build host can produce them.
 */
const buildPacmanPackage = (options: LinuxInstallerOptions, stage: string, payload: string, begin: string, end: string) => Effect.gen(function* () {
  const fs = yield* FileSystem.FileSystem
  const tree = join(stage, "pacman")
  const run = (failure: string, ...args: readonly [string, ...string[]]) => Command.make(...args).pipe(Command.workingDirectory(tree),
    Command.env({ LC_ALL: "C" }), Command.stderr("inherit"), Command.exitCode,
    Effect.flatMap(code => code === 0 ? Effect.void : new DesktopBuildFailed({ message: failure })))
  const pkgver = `${linuxPackageVersion("pacman", options.version)}-${options.revision}`
  if (!/^[A-Za-z0-9._+]+-[1-9][0-9]*$/.test(pkgver)) return yield* new DesktopBuildFailed({ message: "Release version cannot be represented as a pacman package version" })
  yield* fs.makeDirectory(join(tree, "usr/lib"), { recursive: true })
  yield* fs.rename(payload, join(tree, "usr/lib", LINUX_DESKTOP_PACKAGE_NAME))
  yield* fs.makeDirectory(join(tree, "usr/bin"))
  yield* fs.symlink(`../lib/${LINUX_DESKTOP_PACKAGE_NAME}/launch`, join(tree, "usr/bin", LINUX_DESKTOP_PACKAGE_NAME))
  yield* fs.symlink(`../lib/${LINUX_DESKTOP_PACKAGE_NAME}/resources/magnitude`, join(tree, "usr/bin/magnitude"))
  yield* fs.makeDirectory(join(tree, "usr/share/applications"), { recursive: true })
  yield* fs.writeFileString(join(tree, "usr/share/applications", `${LINUX_DESKTOP_PACKAGE_NAME}.desktop`), linuxDesktopEntry)
  yield* fs.makeDirectory(join(tree, "usr/share/icons/hicolor/256x256/apps"), { recursive: true })
  yield* fs.copyFile(applicationIcon, join(tree, "usr/share/icons/hicolor/256x256/apps", `${LINUX_DESKTOP_PACKAGE_NAME}.png`))
  yield* fs.makeDirectory(join(tree, "usr/share/libalpm/hooks"), { recursive: true })
  yield* fs.copyFile(join(root, "packages/release/resources/linux/zz-magnitude-desktop.hook"), join(tree, pacmanHookPath))
  yield* fs.makeDirectory(join(tree, "usr/share/libalpm/scripts"))
  yield* fs.writeFileString(join(tree, pacmanBeginScriptPath), `#!/bin/sh\nset -eu\n${begin}`)
  yield* fs.writeFileString(join(tree, ".INSTALL"), renderPacmanInstallScript(begin, end))
  // Files keep the builder's umask until normalized; only the hook script and the sandbox helper need special modes.
  yield* run("Could not protect the pacman package tree", "find", "usr", "-type", "d", "-exec", "chmod", "0755", "{}", "+")
  yield* run("Could not protect the pacman package tree", "find", "usr", "-type", "f", "-exec", "chmod", "go-w", "{}", "+")
  yield* fs.chmod(join(tree, pacmanBeginScriptPath), 0o755)
  yield* installLinuxSystemFiles(tree)
  yield* fs.chmod(join(tree, "usr/lib", LINUX_DESKTOP_PACKAGE_NAME, "chrome-sandbox"), 0o4755)
  // The tree has an etc only when a system file installs there; bsdtar fails on a missing path.
  const roots = (yield* fs.exists(join(tree, "etc"))) ? ["etc", "usr"] as const : ["usr"] as const
  const size = yield* Command.make("du", "-sbc", ...roots).pipe(Command.workingDirectory(tree), Command.string)
  const info = [
    "# Generated by Magnitude release packaging",
    `pkgname = ${LINUX_DESKTOP_PACKAGE_NAME}`, `pkgbase = ${LINUX_DESKTOP_PACKAGE_NAME}`, "xdata = pkgtype=pkg",
    `pkgver = ${pkgver}`, `pkgdesc = ${packageDescription}`, `url = ${packageHomepage}`,
    `builddate = ${Math.floor(Date.now() / 1000)}`, `packager = ${packageMaintainer}`,
    `size = ${Number.parseInt(size.trim().split("\n").at(-1) ?? "", 10)}`, `arch = ${linuxPackageArchitecture("pacman", options.arch)}`, "license = Apache-2.0",
    ...pacmanDepends.map(name => `depend = ${name}`),
  ]
  yield* fs.writeFileString(join(tree, ".PKGINFO"), `${info.join("\n")}\n`)
  // The manifest records these modes, and pacman -Qkk checks the installed .INSTALL against it.
  for (const metadata of [".INSTALL", ".PKGINFO"]) yield* fs.chmod(join(tree, metadata), 0o644)
  const owner = ["--uid", "0", "--gid", "0", "--uname", "root", "--gname", "root"] as const
  yield* run("Could not record the pacman package file manifest", "bsdtar", "-czf", ".MTREE", "--format=mtree",
    "--options=!all,use-set,type,uid,gid,mode,time,size,md5,sha256,link", ...owner, ".PKGINFO", ".INSTALL", ...roots)
  yield* fs.chmod(join(tree, ".MTREE"), 0o644)
  const candidate = join(stage, linuxDesktopInstaller(options.arch === "arm64" ? "linux-arm64-gnu" : "linux-x64-gnu", "pacman", options.version, options.revision))
  const threads = Math.max(1, availableParallelism())
  yield* run("Could not create the pacman package", "bsdtar", "-cf", candidate, "--zstd",
    `--options=zstd:compression-level=9,zstd:threads=${threads}`,
    ...owner, ".MTREE", ".PKGINFO", ".INSTALL", ...roots)
  return candidate
})

/** Package an already assembled, matched app/service. Publication requires native consumer acceptance. */
export const buildLinuxDesktopInstaller = (options: LinuxInstallerOptions) => Effect.scoped(Effect.gen(function* () {
  const fs = yield* FileSystem.FileSystem
  for (const action of linuxPolkitActions) yield* validateLinuxPolkitPolicy(yield* fs.readFileString(action.policy), action.wrapper)
  const stage = yield* fs.makeTempDirectoryScoped({ prefix: `magnitude-desktop-${options.format}-` })
  const payload = join(stage, "application")
  yield* fs.copy(resolve(options.app), payload)
  // The package's glibc floor holds only while no payload binary needs a newer symbol version.
  yield* Effect.tryPromise({
    try: () => verifyLinuxElfDirectory(options.arch === "arm64" ? "linux-arm64-gnu" : "linux-x64-gnu", payload),
    catch: cause => new DesktopBuildFailed({ message: cause instanceof Error ? cause.message : String(cause) }),
  })
  yield* fs.writeFileString(join(payload, "resources/update-package.json"), yield* Schema.encode(Schema.parseJson(Schema.Struct({ format: LinuxPackageFormat })))({ format: options.format }))
  yield* fs.copyFile(join(root, "packages/release/resources/linux/launch.sh"), join(payload, "launch"))
  yield* fs.chmod(join(payload, "launch"), 0o755)
  const begin = yield* fs.readFileString(join(root, "packages/release/resources/linux/installation-begin.sh"))
  const end = yield* fs.readFileString(join(root, "packages/release/resources/linux/installation-end.sh"))
  const { format } = options
  const candidate = format === "pacman"
    ? yield* buildPacmanPackage(options, stage, payload, begin, end)
    : yield* buildElectronInstaller({ ...options, format }, stage, payload, begin, end)
  const filename = linuxDesktopInstaller(options.arch === "arm64" ? "linux-arm64-gnu" : "linux-x64-gnu", options.format, options.version, options.revision)
  yield* validateLinuxDesktopInstaller({ ...options, file: candidate })
  yield* fs.makeDirectory(options.output, { recursive: true })
  const output = resolve(options.output, filename)
  yield* fs.copyFile(candidate, output)
  const artifact = yield* Schema.decodeUnknown(ReleaseArtifactSchema)({
    id: `desktop-linux-${options.arch}-gnu-${options.format}`,
    kind: "desktop", host: `linux-${options.arch}-gnu`,
    filename: basename(output), bytes: Number((yield* fs.stat(output)).size),
    sha256: yield* sha256File(output),
  })
  yield* fs.writeFileString(join(options.output, `${artifact.id}.artifact.json`),
    yield* Schema.encode(Schema.parseJson(ReleaseArtifactSchema))(artifact), { flag: "wx", mode: 0o600 })
  return { output, artifact }
})).pipe(Effect.mapError(error => error instanceof DesktopBuildFailed ? error : new DesktopBuildFailed({ message: String(error) })))

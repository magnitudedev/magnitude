import { FetchHttpClient } from "@effect/platform"
import { BunContext } from "@effect/platform-bun"
import { Effect, Option, Schema, Stream } from "effect"
import * as Command from "@effect/platform/Command"
import * as FileSystem from "@effect/platform/FileSystem"
import { IcnInstallationDeclaration } from "@magnitudedev/icn-protocol"
import { NodeArchiveExtractor } from "../packages/release/src/archive"
import { currentHost, type HostId } from "@magnitudedev/release/targets"
import { linuxPackageFormats } from "@magnitudedev/release/linux-package"
import { sha256File } from "@magnitudedev/release/macos-app"
import { validateDesktopDistribution } from "../packages/release/scripts/apple/desktop"
import { validateLinuxDesktopInstaller } from "../packages/release/scripts/build/desktop-linux"
import { verifyLinuxElfArchives } from "../packages/release/scripts/build/linux-elf"
import {
  mkdtemp,
  readdir,
  readFile,
  rm,
} from "node:fs/promises"
import { tmpdir } from "node:os"
import { resolve } from "node:path"
import { releaseUrl, installArtifact, selectArtifact } from "@magnitudedev/release/acquisition"
import { ReleaseManifestSchema, validateReleaseManifest, type ReleaseManifest } from "@magnitudedev/release/contracts"

class CandidateAcceptanceFailed extends Schema.TaggedError<CandidateAcceptanceFailed>()("CandidateAcceptanceFailed", { message: Schema.String }) {}

const parseAcceptanceArgs = (argv: readonly string[]): {
  readonly candidate: string
  readonly manifestOnly: boolean
} => {
  let manifestOnly = false
  const positional: string[] = []
  for (const arg of argv) {
    if (arg === "--manifest-only") {
      manifestOnly = true
    } else if (arg.startsWith("-")) {
      throw new Error(`Unknown acceptance flag: ${arg}`)
    } else {
      positional.push(arg)
    }
  }
  if (positional.length > 1) {
    throw new Error("usage: accept-release-candidate.ts [candidate-directory] [--manifest-only]")
  }
  return {
    candidate: resolve(positional[0] ?? "release-candidate"),
    manifestOnly,
  }
}

const { candidate, manifestOnly } = parseAcceptanceArgs(process.argv.slice(2))
// Script entry points use Promises; subprocess lifetime remains Effect-owned.
const run = (
  command: readonly string[],
  options: {
    readonly cwd?: string
    readonly env?: Readonly<Record<string, string | undefined>>
    readonly timeout?: "5 minutes" | "25 minutes"
    readonly output?: "inherit"
  } = {},
): Promise<string> => Effect.runPromise(Effect.scoped(Effect.gen(function* () {
  const executable = command[0]
  if (!executable) return yield* new CandidateAcceptanceFailed({ message: "Empty acceptance command" })
  const environment = Object.fromEntries(Object.entries(options.env ?? {}).filter((entry): entry is [string, string] => entry[1] !== undefined))
  const configured = Command.make(executable, ...command.slice(1)).pipe(
    Command.workingDirectory(options.cwd ?? process.cwd()), Command.env(environment),
  )
  const child = yield* (options.output === "inherit"
    ? configured.pipe(Command.stdout("inherit"), Command.stderr("inherit"), Command.start)
    : configured.pipe(Command.start))
  if (options.output === "inherit") {
    const code = yield* child.exitCode
    if (code !== 0) return yield* new CandidateAcceptanceFailed({ message: `${executable} failed with exit ${code}; see acceptance.log for complete output` })
    return ""
  }
  const read = (stream: typeof child.stdout) => stream.pipe(Stream.decodeText(), Stream.runFold("", (previous, chunk) => previous + chunk))
  const [code, stdout, stderr] = yield* Effect.all([child.exitCode, read(child.stdout), read(child.stderr)], { concurrency: "unbounded" })
  // Report both streams: a process may log to stderr while its failure is on stdout.
  if (code !== 0) return yield* new CandidateAcceptanceFailed({
    message: `${executable} failed with exit ${code}\n--- stdout ---\n${stdout.trim()}\n--- stderr ---\n${stderr.trim()}`,
  })
  return stdout
})).pipe(Effect.timeout(options.timeout ?? "5 minutes"), Effect.provide(BunContext.layer)))

const manifest = await Effect.runPromise(Schema.decodeUnknown(Schema.parseJson(ReleaseManifestSchema))(
  await readFile(resolve(candidate, "magnitude-release.json"), "utf8"),
).pipe(Effect.flatMap(validateReleaseManifest)))

const verifyCandidateArtifacts = (
  candidateDirectory: string,
  releaseManifest: ReleaseManifest,
) => Effect.gen(function* () {
  const fs = yield* FileSystem.FileSystem
  const expectedFiles = new Set([
    "magnitude-release.json",
    ...releaseManifest.artifacts.map((artifact) => artifact.filename),
  ])
  const actualFiles = new Set(yield* Effect.tryPromise({
    try: () => readdir(candidateDirectory),
    catch: (error) => new CandidateAcceptanceFailed({ message: `Unable to list candidate directory: ${String(error)}` }),
  }))
  if (actualFiles.size !== expectedFiles.size || [...actualFiles].some((name) => !expectedFiles.has(name))) {
    return yield* new CandidateAcceptanceFailed({ message: "Candidate directory files do not match magnitude-release.json" })
  }
  yield* Effect.forEach(releaseManifest.artifacts, (artifact) => Effect.gen(function* () {
    const filePath = resolve(candidateDirectory, artifact.filename)
    const info = yield* fs.stat(filePath)
    if (Number(info.size) !== artifact.bytes || (yield* sha256File(filePath)) !== artifact.sha256) {
      return yield* new CandidateAcceptanceFailed({ message: `Candidate artifact ${artifact.id} differs from magnitude-release.json` })
    }
  }), { concurrency: "unbounded", discard: true })

  const hosts = [...new Set(releaseManifest.artifacts.map((artifact) => Option.getOrThrow(artifact.host)))]
  for (const host of hosts) {
    yield* selectArtifact(releaseManifest, "icn-base", host)
  }

  if (process.platform === "linux") {
    const linuxDesktopInstallers = releaseManifest.artifacts.flatMap((artifact) => {
      if (artifact.kind !== "desktop") return []
      const host = Option.getOrThrow(artifact.host)
      if (host !== "linux-arm64-gnu" && host !== "linux-x64-gnu") return []
      const arch: "arm64" | "x64" = host === "linux-arm64-gnu" ? "arm64" : "x64"
      const format = linuxPackageFormats(arch).find((value) => artifact.id === `desktop-${host}-${value}`)
      return format === undefined ? [] : [{ artifact, arch, format }]
    })
    yield* Effect.forEach(linuxDesktopInstallers, ({ artifact, arch, format }) =>
      validateLinuxDesktopInstaller({
        file: resolve(candidateDirectory, artifact.filename),
        format,
        arch,
        version: releaseManifest.version,
        revision: releaseManifest.acnRevision,
      }), { concurrency: "unbounded", discard: true })

    const byId = new Map(releaseManifest.artifacts.map((artifact) => [artifact.id, artifact]))
    const linuxHosts = hosts.filter((host): host is Extract<HostId, "linux-arm64-gnu" | "linux-x64-gnu"> =>
      host === "linux-arm64-gnu" || host === "linux-x64-gnu")
    yield* Effect.forEach(linuxHosts, (host) => Effect.gen(function* () {
      const archiveIds = [`cli-${host}`, `acn-${host}`, `icn-base-${host}`, `cli-only-${host}`]
      const archivePaths: string[] = []
      for (const id of archiveIds) {
        const artifact = byId.get(id)
        if (!artifact) {
          return yield* new CandidateAcceptanceFailed({ message: `Candidate manifest is missing ${id}` })
        }
        archivePaths.push(resolve(candidateDirectory, artifact.filename))
      }
      yield* Effect.tryPromise({
        try: () => verifyLinuxElfArchives(host, archivePaths),
        catch: (error) => new CandidateAcceptanceFailed({ message: `Linux ELF verification failed for ${host}: ${String(error)}` }),
      })
    }), { concurrency: "unbounded", discard: true })
  }
}).pipe(Effect.provide(BunContext.layer))

await Effect.runPromise(verifyCandidateArtifacts(candidate, manifest))
if (manifestOnly) {
  console.log("Release candidate manifest and artifact integrity verified (--manifest-only)")
  process.exit(0)
}

const routes = new Map(
  [
    "magnitude-release.json",
    ...manifest.artifacts.map((artifact) => artifact.filename),
  ].map((name) => [
    new URL(releaseUrl("http://release.invalid", manifest.version, name)).pathname,
    name,
  ]),
)
const server = Bun.serve({
  port: 0,
  hostname: "127.0.0.1",
  async fetch(request) {
    const name = routes.get(new URL(request.url).pathname)
    if (!name) return new Response("missing", { status: 404 })
    try {
      return new Response(await readFile(resolve(candidate, name)))
    } catch {
      return new Response("missing", { status: 404 })
    }
  },
})
const baseUrl = `http://127.0.0.1:${server.port}`
const diagnosticParent = process.env.MAGNITUDE_CANDIDATE_DIAGNOSTICS ?? tmpdir()
const root = await mkdtemp(resolve(tmpdir(), "magnitude-candidate-"))
const headlessRoot = await mkdtemp(process.platform === "win32" ? resolve(tmpdir(), "mag-candidate-headless-") : "/tmp/mag-candidate-headless-")
const diagnosticRoot = await mkdtemp(resolve(diagnosticParent, "mag-candidate-headless-")).catch(async error => {
  console.warn(`Could not retain candidate diagnostics under ${diagnosticParent}: ${String(error)}`)
  return mkdtemp(resolve(tmpdir(), "mag-candidate-diagnostics-"))
})
const dataDir = resolve(root, "home-bootstrap", ".magnitude")
let desktopApplication = "/usr/bin/magnitude-desktop"
let cliExecutable = "/usr/bin/magnitude"
const environment = (home: string) => ({
  ...process.env,
  HOME: home,
  USERPROFILE: home,
  MAGNITUDE_DESKTOP_PATH: desktopApplication,
  MAGNITUDE_RELEASE_BASE_URL: baseUrl,
})

/** Candidate acceptance launches the sealed desktop; it never owns a standalone daemon. */
const acceptBootstrap = Effect.scoped(Effect.gen(function* () {
  const fs = yield* FileSystem.FileSystem
  const host = currentHost()
  const linux = host === "linux-arm64-gnu" || host === "linux-x64-gnu"
  if (!linux && host !== "darwin-arm64" && host !== "darwin-x64") return yield* new CandidateAcceptanceFailed({
    message: "Candidate desktop installer acceptance is not implemented for this host yet",
  })
  const desktops = manifest.artifacts.filter(value => value.kind === "desktop" && Option.getOrUndefined(value.host) === host &&
    (value.id === (linux ? `desktop-${host}-deb` : `desktop-${host}`)))
  if (desktops.length !== 1) return yield* new CandidateAcceptanceFailed({ message: "Candidate must contain exactly one selected desktop installer" })
  const desktop = desktops[0]!
  const image = resolve(candidate, desktop.filename)
  const info = yield* fs.stat(image)
  if (Number(info.size) !== desktop.bytes || (yield* sha256File(image)) !== desktop.sha256) {
    return yield* new CandidateAcceptanceFailed({ message: "Desktop installer differs from the candidate manifest" })
  }
  const inference = yield* selectArtifact(manifest, "icn-base", host)
  const installation = yield* installArtifact(baseUrl, manifest.version, inference, resolve(dataDir, "inference"))
  const declaration = resolve(installation, "installation.json")
  yield* fs.writeFileString(declaration, yield* Schema.encode(Schema.parseJson(IcnInstallationDeclaration))({
    schemaVersion: 1, nativeBuild: Option.getOrThrow(inference.nativeBuild),
  }))
  if (linux) {
    yield* validateLinuxDesktopInstaller({ file: image, format: "deb", arch: host === "linux-arm64-gnu" ? "arm64" : "x64",
      version: manifest.version, revision: manifest.acnRevision })
    // Linux candidate acceptance runs on a disposable consumer with native package installation.
    const installed = yield* Command.make("sudo", "apt-get", "install", "-y", "--reinstall", "--no-install-recommends", image).pipe(
      Command.stdout("inherit"), Command.stderr("inherit"), Command.exitCode,
    )
    if (installed !== 0) return yield* new CandidateAcceptanceFailed({ message: "Candidate DEB installation failed" })
    const code = yield* Command.make("xvfb-run", "-a", "dbus-run-session", "--", process.env.MAGNITUDE_TEST_NODE ?? "node",
      resolve(import.meta.dir, "../desktop/src/fixtures/linux-installed-lifecycle.mjs")).pipe(
      Command.env({ MAGNITUDE_TEST_CLI_EXECUTABLE: cliExecutable, MAGNITUDE_TEST_INFERENCE_INSTALLATION: declaration }),
      Command.stdout("inherit"), Command.stderr("inherit"), Command.exitCode, Effect.timeout("3 minutes"),
    )
    if (code !== 0) return yield* new CandidateAcceptanceFailed({ message: "Candidate Linux desktop lifecycle failed" })
  } else {
    const updates = manifest.artifacts.filter(value => value.kind === "desktop" && Option.getOrUndefined(value.host) === host && value.id === `desktop-update-${host}`)
    if (updates.length !== 1) return yield* new CandidateAcceptanceFailed({ message: "Candidate must contain exactly one Mac update archive" })
    const update = updates[0]!
    const updateArchive = resolve(candidate, update.filename)
    if (Number((yield* fs.stat(updateArchive)).size) !== update.bytes || (yield* sha256File(updateArchive)) !== update.sha256) {
      return yield* new CandidateAcceptanceFailed({ message: "Desktop update archive differs from the candidate manifest" })
    }
    yield* validateDesktopDistribution({ image, updateArchive, version: manifest.version, revision: manifest.acnRevision,
      rpcVersion: manifest.rpc.version, inferenceInstallation: declaration })
    const desktopRoot = resolve(root, "desktop")
    yield* Command.make("/usr/bin/ditto", "-x", "-k", updateArchive, desktopRoot).pipe(Command.string)
    desktopApplication = resolve(desktopRoot, "Magnitude.app")
    cliExecutable = resolve(desktopApplication, "Contents/Resources/magnitude")
  }
})).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, NodeArchiveExtractor]))

const invoke = async (
  command: readonly string[],
  directory: string,
  home: string,
): Promise<void> => {
  const output = (await run(command, {
    cwd: directory,
    env: environment(home),
  })).trim()
  if (output !== manifest.version) {
    throw new Error(`${command[0]} returned ${output}; expected ${manifest.version}`)
  }
}

let accepted = false
try {
  await Effect.runPromise(acceptBootstrap)
  const headlessEnvironment = {
    ...environment(resolve(headlessRoot, "home")),
    MAGNITUDE_INSTALLED_ACCEPTANCE_OUTPUT: diagnosticRoot,
    MAGNITUDE_INSTALLED_ACCEPTANCE_PROFILE: resolve(headlessRoot, "profile"),
    MAGNITUDE_INSTALLED_ACCEPTANCE_RESULT: resolve(headlessRoot, "result.json"),
    MAGNITUDE_INSTALLED_ACCEPTANCE_CLI: cliExecutable,
    MAGNITUDE_INSTALLED_ACCEPTANCE_ADDON: process.platform === "darwin"
      ? resolve(desktopApplication, "Contents/Resources/desktop-host.node")
      : "/usr/lib/magnitude-desktop/resources/desktop-host.node",
    MAGNITUDE_INSTALLED_ACCEPTANCE_VERSION: manifest.version,
    MAGNITUDE_ICN_PATH: "",
  }
  await run([process.execPath, resolve(import.meta.dir, "../packages/release/scripts/acceptance/test-installed-headless.ts")], {
    cwd: root,
    env: headlessEnvironment,
    timeout: "25 minutes",
    output: "inherit",
  })
  await Effect.runPromise(Schema.decodeUnknown(Schema.parseJson(Schema.Struct({ engineAcquired: Schema.Literal(true), rankingReady: Schema.Literal(true) })))(
    await readFile(resolve(headlessRoot, "result.json"), "utf8"),
  ))
  console.log("Installed desktop acquired ICN into an empty profile and reached headless readiness")
  await invoke([cliExecutable, "--version"], root, resolve(root, "home-cli"))
  server.stop(true)
  await run([process.execPath, resolve(import.meta.dir, "../packages/release/scripts/acceptance/test-installed-headless.ts")], {
    cwd: root,
    env: { ...headlessEnvironment, MAGNITUDE_RELEASE_BASE_URL: "http://127.0.0.1:1", MAGNITUDE_INSTALLED_ACCEPTANCE_OFFLINE: "true" },
    timeout: "25 minutes",
    output: "inherit",
  })
  await Effect.runPromise(Schema.decodeUnknown(Schema.parseJson(Schema.Struct({ offlineCachedStart: Schema.Literal(true), rankingReady: Schema.Literal(true) })))(
    await readFile(resolve(headlessRoot, "result.json"), "utf8"),
  ))
  await invoke([cliExecutable, "--version"], root, resolve(root, "home-cli"))
  console.log("Installed service and bundled CLI work with the candidate artifact endpoint stopped")
  accepted = true
} finally {
  server.stop(true)
  if (accepted) {
    for (const path of [headlessRoot, root, diagnosticRoot]) {
      await rm(path, { recursive: true, force: true }).catch(error => {
        console.warn(`Could not remove candidate temporary directory ${path}: ${String(error)}`)
      })
    }
  } else {
    console.error(`Candidate diagnostics preserved at ${diagnosticRoot}; runtime state at ${headlessRoot} and ${root}`)
  }
}

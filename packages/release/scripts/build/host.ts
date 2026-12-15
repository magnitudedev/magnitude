import { acnExecutableRelativePath } from "../../src/macos-app"
import { buildMacApp } from "../apple/build-app"
import { buildDesktopApplication, DesktopBuildFailed } from "./desktop"
import { stageCliOnlyPayload } from "./cli-only"
import { buildLinuxDesktopInstaller } from "./desktop-linux"
import { linuxPackageFormats } from "../../src/linux-package"
import { buildWindowsDesktopInstaller } from "./desktop-windows"
import { verifyWindowsPeBinary } from "./windows-pe"
import { signWindowsCode, windowsSigning } from "./windows-signing"
import { BunContext } from "@effect/platform-bun"
import { buildDesktopDmg, validateDesktopDistribution } from "../apple/desktop"
import { appleSigning, signAppleCode, appleCommand, verifyNotaryCredentials } from "../apple/signing"
import { runAppleBuild } from "../apple/compile-bun"
import { notarizeAppleUnit, regularAppleFiles, writeAppleReceipt } from "../apple/distribution"
import {
  access,
  chmod,
  mkdir,
  mkdtemp,
  readdir,
  readFile,
  rm,
  writeFile,
} from "node:fs/promises"
import { tmpdir } from "node:os"
import { basename, dirname, resolve } from "node:path"
import { Effect, Option, Schedule, Schema } from "effect"
import { IcnInstallationDeclaration } from "@magnitudedev/icn-protocol"
import {
  type ReleaseArtifact,
} from "../../src/contracts"
import {
  acnArchive,
  desktopInstaller,
  desktopUpdateArchive,
  cliArchive,
  cliOnlyArchive,
  cliOnlyPayloadPaths,
  currentHost,
  hostById,
  icnBaseArchive,
  type HostId,
  type ReleaseHost,
} from "../../src/targets"
import { buildAcnBinary } from "./acn"
import { desktopBuildEnvironment } from "./desktop-distribution"
import { buildCliBinary } from "./cli"
import {
  buildArchive,
  type ArchiveSource,
  run,
  verifyAppleDeploymentTarget,
  verifyOwnedLoaderPaths,
} from "./common"
import { buildInferenceBinary, type InferenceBuild } from "../../../../inference/scripts/compile"
import { smokeInstallation } from "../../../../inference/scripts/smoke"
import { ACN_COORDINATION_REVISION } from "@magnitudedev/version"
import { MAGNITUDE_RPC_VERSION } from "@magnitudedev/acn-protocol"
import { appleRequirement } from "../../src/trust"
import { ACN_EXECUTABLE_NAME } from "../../src/executables"
import {
  INFERENCE_PLANNER_BUNDLE,
  inferenceExecutablePath,
  inferenceRequiredPaths,
} from "../../src/inference-installation"

const PROJECT_ROOT = resolve(import.meta.dirname, "../../../..")

export const canExecuteHost = (host: ReleaseHost, arch: string = process.arch): boolean =>
  !(host.id === "windows-arm64-msvc" && arch !== "arm64")

export const smokeHostArchives = async (
  host: ReleaseHost,
  cliArchivePath: string,
  acnArchivePath: string,
  icnArchivePath: string,
  icnArtifact: ReleaseArtifact,
  cliOnlyArchivePath: string,
  options?: { readonly skipDesktopLifecycle?: boolean; readonly skipExecution?: boolean },
): Promise<void> => {
  const root = await mkdtemp(resolve(tmpdir(), `magnitude-${host.id}-`))
  try {
    const [cliRoot, acnRoot, icnRoot, cliOnlyRoot] = ["cli", "acn", "icn", "cli-only"].map((name) =>
      resolve(root, name)
    ) as [string, string, string, string]
    await Promise.all([cliRoot, acnRoot, icnRoot, cliOnlyRoot].map((directory) =>
      mkdir(directory, { recursive: true, mode: 0o700 })
    ))
    await run(["tar", "-xzf", cliArchivePath, "-C", cliRoot])
    await run(["tar", "-xzf", acnArchivePath, "-C", acnRoot])
    await run(["tar", "-xzf", icnArchivePath, "-C", icnRoot])
    await run(["tar", "-xzf", cliOnlyArchivePath, "-C", cliOnlyRoot])

    const packageJson = JSON.parse(
      await readFile(resolve(PROJECT_ROOT, "packages/launcher/package.json"), "utf8"),
    ) as { readonly version?: string }
    const version = packageJson.version
    if (!version) throw new Error("CLI package has no version")
    const extension = host.executableExtension

    // Static verification always runs, including when cross-compiling windows-arm64-msvc on x64.
    const cliOnlyFiles = (await readdir(cliOnlyRoot)).sort()
    if (JSON.stringify(cliOnlyFiles) !== JSON.stringify(cliOnlyPayloadPaths(host.id))) throw new Error(`${host.id} CLI-only archive has the wrong files`)
    await Promise.all([
      access(resolve(cliRoot, `bin/magnitude-cli${extension}`)),
      access(resolve(acnRoot, acnExecutableRelativePath(host.id))),
      ...inferenceRequiredPaths(host).map((path) => access(resolve(icnRoot, path))),
    ])

    if (host.id.startsWith("windows-")) {
      const expectedArchitecture = host.id === "windows-arm64-msvc" ? "arm64" : "x64"
      const requireSigned = (await Effect.runPromise(windowsSigning)).mode === "artifact-signing"
      await verifyWindowsPeBinary(resolve(cliRoot, "bin/magnitude-cli.exe"), {
        expectedArchitecture,
        requireSigned,
        requireEmbeddedSigned: requireSigned,
        requireVersionInfo: true,
        requireManifest: true,
        expectedOriginalFilename: "magnitude-cli.exe",
      })
      await verifyWindowsPeBinary(resolve(acnRoot, acnExecutableRelativePath(host.id)), {
        expectedArchitecture,
        requireSigned,
        requireEmbeddedSigned: requireSigned,
        requireVersionInfo: true,
        requireManifest: true,
        expectedOriginalFilename: `${ACN_EXECUTABLE_NAME}.exe`,
      })
      await verifyWindowsPeBinary(resolve(cliOnlyRoot, "magnitude-launcher.exe"), {
        expectedArchitecture,
        requireSigned,
        requireVersionInfo: true,
        requireManifest: true,
        expectedOriginalFilename: "magnitude-launcher.exe",
      })
      await verifyWindowsPeBinary(resolve(cliOnlyRoot, "desktop-host.node"), {
        expectedArchitecture,
        requireSigned,
        requireVersionInfo: true,
        expectedOriginalFilename: "desktop-host.node",
      })
      await verifyWindowsPeBinary(resolve(icnRoot, inferenceExecutablePath(host)), {
        expectedArchitecture,
        requireSigned,
        requireVersionInfo: true,
        requireManifest: true,
        expectedOriginalFilename: "magnitude-inference.exe",
      })
    }

    const executeRuntimeChecks = options?.skipExecution !== undefined
      ? !options.skipExecution
      : canExecuteHost(host)

    if (executeRuntimeChecks) {
      if (
        (await run([
          resolve(cliRoot, `bin/magnitude-cli${extension}`),
          "--version",
        ])).trim() !== version
      ) throw new Error(`${host.id} CLI archive returned the wrong version`)
      if (
        (await run([
          resolve(acnRoot, acnExecutableRelativePath(host.id)),
          "version",
        ])).trim() !== version
      ) throw new Error(`${host.id} ACN archive returned the wrong version`)
      if ((await run([resolve(cliOnlyRoot, `magnitude${extension}`), "--version"])).trim() !== version) throw new Error(`${host.id} CLI-only CLI returned the wrong version`)
      if ((await run([resolve(cliOnlyRoot, `${ACN_EXECUTABLE_NAME}${extension}`), "version"])).trim() !== version) throw new Error(`${host.id} CLI-only service returned the wrong version`)
      if (
        Number((await run([
          resolve(acnRoot, acnExecutableRelativePath(host.id)),
          "coordination-revision",
        ])).trim()) !== ACN_COORDINATION_REVISION
      ) throw new Error(`${host.id} ACN archive returned the wrong coordination revision`)
      if (!(await run([
        resolve(acnRoot, acnExecutableRelativePath(host.id)),
        "doctor",
      ])).includes("ripgrep")) {
        throw new Error(`${host.id} ACN archive has no working embedded ripgrep`)
      }

      const declaration = resolve(icnRoot, "installation.json")
      await writeFile(declaration, `${Schema.encodeSync(
        Schema.parseJson(IcnInstallationDeclaration),
      )({
        schemaVersion: 1,
        nativeBuild: Option.getOrThrow(icnArtifact.nativeBuild),
      })}\n`)
      await smokeInstallation(declaration)
      if (host.id.startsWith("darwin-")) {
        await runAppleBuild(validateDesktopDistribution({
          image: resolve(dirname(acnArchivePath), desktopInstaller(Schema.decodeUnknownSync(Schema.Literal("darwin-arm64", "darwin-x64"))(host.id))),
          updateArchive: resolve(dirname(acnArchivePath), desktopUpdateArchive(Schema.decodeUnknownSync(Schema.Literal("darwin-arm64", "darwin-x64"))(host.id))),
          version, revision: ACN_COORDINATION_REVISION, rpcVersion: MAGNITUDE_RPC_VERSION, inferenceInstallation: declaration,
          skipLifecycle: options?.skipDesktopLifecycle,
        }))
        await run([resolve(cliRoot, "bin/magnitude-cli"), "native-runtime-check"])
        const app = resolve(acnRoot, "Magnitude.app")
        const signing = await runAppleBuild(appleSigning)
        await run(["/usr/bin/codesign", "--verify", "--deep", "--strict", "-R", `=${appleRequirement("dev.magnitude.service", signing.team)}`, app])
        await run(["/usr/bin/codesign", "--verify", "--strict", "-R", `=${appleRequirement("dev.magnitude.cli", signing.team)}`, resolve(cliRoot, "bin/magnitude-cli")])
        for (const [file, identifier] of [["magnitude", "dev.magnitude.cli"], [ACN_EXECUTABLE_NAME, "dev.magnitude.service"], ["desktop-host.node", "dev.magnitude.desktop-host"], ["magnitude-command", "dev.magnitude.command"]] as const) {
          await run(["/usr/bin/codesign", "--verify", "--strict", "-R", `=${appleRequirement(identifier, signing.team)}`, resolve(cliOnlyRoot, file)])
        }
        if (signing.mode === "developer-id") await runAppleBuild(appleCommand("/usr/bin/xcrun", "stapler", "validate", app))
      }
    }
  } finally {
    await Effect.runPromise(Effect.tryPromise(() => rm(root, { recursive: true, force: true })).pipe(
      Effect.retry({ times: 6, schedule: Schedule.spaced("500 millis"), while: error => process.platform === "win32" &&
        Schema.is(Schema.Struct({ code: Schema.Literal("EPERM", "EBUSY", "ENOTEMPTY") }))(error.cause) }),
    ))
  }
}

/** The one inference artifact of a host: the service, its app-local/runtime libraries and the planner inputs. */
export const inferenceArchiveSources = (
  host: ReleaseHost,
  inference: InferenceBuild,
  plannerBundle: string,
): readonly ArchiveSource[] => {
  const sources: readonly ArchiveSource[] = [
    { path: inferenceExecutablePath(host), source: inference.binary, mode: 0o755 },
    ...inference.executableLibraries.map((source) => ({ path: `bin/${basename(source)}`, source, mode: 0o755 })),
    { path: INFERENCE_PLANNER_BUNDLE, source: plannerBundle, mode: 0o644 },
    ...inference.runtimeLibraries.map((source) => ({ path: `runtime/${basename(source)}`, source, mode: 0o755 })),
    ...inference.runtimeNotices.map((source) => ({ path: `runtime/${basename(source)}`, source, mode: 0o644 })),
  ]
  const paths = new Set(sources.map((source) => source.path))
  if (paths.size !== sources.length) throw new Error(`${host.id} inference artifact has duplicate files`)
  const missing = inferenceRequiredPaths(host).filter((path) => !paths.has(path))
  if (missing.length > 0) throw new Error(`${host.id} inference artifact is missing ${missing.join(", ")}`)
  return sources
}

export const parseHostBuildArgs = (argv: readonly string[]): {
  readonly hostId: HostId
  readonly catalogRoot: string
  readonly outputRoot: string
  readonly skipDesktopLifecycle: boolean
} => {
  let skipDesktopLifecycle = false
  const positional: string[] = []
  for (const arg of argv) {
    if (arg === "--skip-desktop-lifecycle") {
      skipDesktopLifecycle = true
    } else if (arg.startsWith("-")) {
      throw new Error(`Unknown host build flag: ${arg}`)
    } else {
      positional.push(arg)
    }
  }
  const hostId = (positional[0] as HostId | undefined) ?? currentHost()
  return {
    hostId,
    catalogRoot: resolve(positional[1] ?? "inference/target/catalog-inputs"),
    outputRoot: resolve(positional[2] ?? `release/${hostId}`),
    skipDesktopLifecycle,
  }
}

export const buildHostArtifacts = async (
  hostId: HostId,
  catalogRoot: string,
  outputRoot: string,
  options?: { readonly skipDesktopLifecycle?: boolean },
): Promise<void> => {
  const host = hostById(hostId)
  // Resolved before compiling so a missing or malformed publisher identity fails immediately.
  const desktopEnvironment = await Effect.runPromise(desktopBuildEnvironment(host.id))
  if (host.id.startsWith("darwin-")) await runAppleBuild(verifyNotaryCredentials)
  const output = resolve(outputRoot)
  await rm(output, { recursive: true, force: true })
  await mkdir(output, { recursive: true, mode: 0o700 })

  await run([
    "bun",
    "run",
    resolve(PROJECT_ROOT, "packages/version/scripts/generate-version.ts"),
  ], { cwd: PROJECT_ROOT })
  const version = Schema.decodeUnknownSync(Schema.parseJson(Schema.Struct({ version: Schema.NonEmptyString })))(
    await readFile(resolve(PROJECT_ROOT, "packages/launcher/package.json"), "utf8"),
  ).version

  const cliArchivePath = resolve(output, cliArchive(host.id))
  const acnArchivePath = resolve(output, acnArchive(host.id))
  const icnArchivePath = resolve(output, icnBaseArchive(host.id))
  const cliOnlyArchivePath = resolve(output, cliOnlyArchive(host.id))
  const plannerBundlePath = resolve(catalogRoot, "model-planner-inputs.bundle")

  // Track A (Rust inference) and Track B (JS CLI -> ACN -> Desktop + OS packaging) have disjoint inputs
  // and build directories, so overlapping them hides JS/Desktop/notarization behind Cargo compilation.
  const inferenceTrack = (async () => {
    const inference = await buildInferenceBinary({ host, profile: "release", diagnostics: "all" })
    await verifyOwnedLoaderPaths({
      host: host.id,
      executable: inference.binary,
      runtime: inference.runtimeLibraries,
    })
    await verifyAppleDeploymentTarget(host.id, [inference.binary])
    if (host.id.startsWith("darwin-")) {
      await runAppleBuild(signAppleCode(inference.binary, `dev.magnitude.inference.${basename(inference.binary)}`, "native"))
    }
    await chmod(inference.binary, 0o755)
    const icnNotary = host.id.startsWith("darwin-")
      ? await runAppleBuild(notarizeAppleUnit("inference", output, [inference.binary]))
      : Option.none()
    const icnArtifact = host.id.startsWith("windows-")
      ? undefined
      : await buildArchive(
        icnArchivePath,
        resolve(output, `icn-base-${host.id}.artifact.json`),
        {
          id: `icn-base-${host.id}`,
          kind: "icn-base",
          host: Option.some(host.id),
          nativeBuild: Option.some(inference.identity.native_build),
        },
        inferenceArchiveSources(host, inference, plannerBundlePath),
      )
    return { inference, icnNotary, icnArtifact }
  })()

  const platformTrack = (async () => {
    const cli = await buildCliBinary(host.bunTarget)
    const acn = await buildAcnBinary(host.bunTarget)
    await run(["bun", "run", "build"], { cwd: resolve(PROJECT_ROOT, "desktop"), env: desktopEnvironment })
    await verifyAppleDeploymentTarget(host.id, [cli, acn])
    if (host.id.startsWith("darwin-")) {
      for (const kind of ["cli", "acn"]) {
        const embedded = await runAppleBuild(regularAppleFiles(resolve(PROJECT_ROOT, "bin/apple-inputs", kind)))
        await verifyAppleDeploymentTarget(host.id, embedded.map((file) => file.source))
      }
    }
    await chmod(cli, 0o755)
    await chmod(acn, 0o755)

    const buildCliArtifact = () => buildArchive(
      cliArchivePath,
      resolve(output, `cli-${host.id}.artifact.json`),
      {
        id: `cli-${host.id}`,
        kind: "cli",
        host: Option.some(host.id),
        nativeBuild: Option.none(),
      },
      [{
        path: `bin/magnitude-cli${host.executableExtension}`,
        source: cli,
        mode: 0o755,
      }],
    )
    const buildCliOnlyArtifact = (sources: readonly ArchiveSource[]) => buildArchive(
      cliOnlyArchivePath,
      resolve(output, `cli-only-${host.id}.artifact.json`),
      {
        id: `cli-only-${host.id}`,
        kind: "desktop",
        host: Option.some(host.id),
        nativeBuild: Option.none(),
      },
      sources,
    )
    const buildAcnArtifact = (sources: readonly ArchiveSource[]) => buildArchive(
      acnArchivePath,
      resolve(output, `acn-${host.id}.artifact.json`),
      {
        id: `acn-${host.id}`,
        kind: "acn",
        host: Option.some(host.id),
        nativeBuild: Option.none(),
      },
      sources,
    )

    if (host.id.startsWith("darwin-")) {
      const darwinHost = Schema.decodeUnknownSync(Schema.Literal("darwin-arm64", "darwin-x64"))(host.id)
      const arch = darwinHost === "darwin-arm64" ? "arm64" : "x64"
      // Run all 4 Apple packaging + notarization tracks concurrently (local codesign calls are serialized via withCodesignLock).
      const [cliResult, appResult, desktopResult, cliOnlyResult] = await Promise.all([
        (async () => {
          const notarization = await runAppleBuild(notarizeAppleUnit("cli", output, [cli, resolve(PROJECT_ROOT, "bin/apple-inputs/cli")]))
          const artifact = await buildCliArtifact()
          return { artifact, notarization }
        })(),
        (async () => {
          const appRoot = resolve(output, ".app-build")
          const app = await runAppleBuild(buildMacApp(appRoot, acn, version, ACN_COORDINATION_REVISION))
          const notarization = await runAppleBuild(notarizeAppleUnit("app", output, [app, resolve(PROJECT_ROOT, "bin/apple-inputs/acn")]))
          if ((await runAppleBuild(appleSigning)).mode === "developer-id") {
            await runAppleBuild(appleCommand("/usr/bin/xcrun", "stapler", "staple", app))
            await runAppleBuild(appleCommand("/usr/bin/xcrun", "stapler", "validate", app))
          }
          const acnSources = (await runAppleBuild(regularAppleFiles(app))).map((file) => ({ ...file, path: `Magnitude.app/${file.path}` }))
          const artifact = await buildAcnArtifact(acnSources)
          return { artifact, notarization }
        })(),
        (async () => {
          const packages = await runAppleBuild(buildDesktopApplication({
            service: acn, cli, outputDirectory: resolve(output, ".desktop-build"),
            version, revision: ACN_COORDINATION_REVISION, target: { platform: "darwin", arch },
          }))
          if (packages.length !== 1) throw new Error("Desktop packaging did not produce exactly one host application")
          return runAppleBuild(buildDesktopDmg({ app: resolve(packages[0]!, "Magnitude.app"), output, host: darwinHost }))
        })(),
        (async () => {
          const cliOnly = await runAppleBuild(stageCliOnlyPayload({ host, cli, service: acn, stage: resolve(output, ".cli-only"), output }))
          await verifyAppleDeploymentTarget(host.id, cliOnly.sources.filter((source) => source.mode === 0o755).map((source) => source.source))
          const artifact = await buildCliOnlyArtifact(cliOnly.sources)
          return { artifact, notarization: cliOnly.notarization }
        })(),
      ])
      return {
        cliArtifact: cliResult.artifact,
        acnArtifact: appResult.artifact,
        cliOnlyArtifact: cliOnlyResult.artifact,
        desktopArtifacts: [desktopResult.artifact, desktopResult.updateArtifact] as readonly ReleaseArtifact[],
        cliNotary: cliResult.notarization,
        appNotary: appResult.notarization,
        desktopNotary: desktopResult.notarization,
        cliOnlyNotary: cliOnlyResult.notarization,
      }
    }

    if (host.id.startsWith("linux-")) {
      const arch = host.id === "linux-arm64-gnu" ? "arm64" : "x64"
      const [desktopArtifacts, cliArtifact, acnArtifact, cliOnlyArtifact] = await Promise.all([
        Effect.runPromise(Effect.gen(function* () {
          const applications = yield* buildDesktopApplication({
            service: acn, cli, outputDirectory: resolve(output, ".desktop-build"),
            version, revision: ACN_COORDINATION_REVISION, target: { platform: "linux", arch },
          })
          if (applications.length !== 1) return yield* new DesktopBuildFailed({ message: "Desktop packaging did not produce exactly one Linux application" })
          const installers = yield* Effect.forEach(
            linuxPackageFormats(arch),
            (format) => buildLinuxDesktopInstaller({
              app: applications[0]!, output, arch, format, version, revision: ACN_COORDINATION_REVISION,
            }),
            { concurrency: "unbounded" },
          )
          return installers.map((installer) => installer.artifact)
        }).pipe(Effect.provide(BunContext.layer))),
        buildCliArtifact(),
        buildAcnArtifact([{ path: `bin/${ACN_EXECUTABLE_NAME}${host.executableExtension}`, source: acn, mode: 0o755 }]),
        (async () => {
          const cliOnly = await runAppleBuild(stageCliOnlyPayload({ host, cli, service: acn, stage: resolve(output, ".cli-only"), output }))
          return buildCliOnlyArtifact(cliOnly.sources)
        })(),
      ])
      return {
        cliArtifact,
        acnArtifact,
        cliOnlyArtifact,
        desktopArtifacts,
        cliNotary: Option.none(),
        appNotary: Option.none(),
        desktopNotary: Option.none(),
        cliOnlyNotary: Option.none(),
      }
    }

    if (host.id === "windows-arm64-msvc" || host.id === "windows-x64-msvc") {
      const windowsHost = host.id
      const arch = windowsHost === "windows-arm64-msvc" ? "arm64" : "x64"
      // NVIDIA's NVRTC and Microsoft's CRT are redistributed unmodified.
      await Effect.runPromise(Effect.forEach([cli, acn], file => signWindowsCode(file), { discard: true }).pipe(Effect.provide(BunContext.layer)))
      const guard = resolve(output, ".desktop-build", "MagnitudeInstallGuard.dll")
      await run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
        resolve(PROJECT_ROOT, "packages/release/scripts/build/windows-installer.ps1"), "-Output", guard])
      const installer = await Effect.runPromise(Effect.gen(function* () {
        const applications = yield* buildDesktopApplication({
          service: acn, cli, outputDirectory: resolve(output, ".desktop-build", "application"),
          version, revision: ACN_COORDINATION_REVISION, target: { platform: "win32", arch },
        })
        if (applications.length !== 1) return yield* new DesktopBuildFailed({ message: "Desktop packaging did not produce exactly one Windows application" })
        return yield* buildWindowsDesktopInstaller({
          app: applications[0]!, guard, makensis: "makensis.exe", version,
          revision: ACN_COORDINATION_REVISION, output, host: windowsHost,
        })
      }).pipe(Effect.provide(BunContext.layer)))
      const cliOnly = await runAppleBuild(stageCliOnlyPayload({ host, cli, service: acn, stage: resolve(output, ".cli-only"), output }))
      const [cliArtifact, acnArtifact, cliOnlyArtifact] = await Promise.all([
        buildCliArtifact(),
        buildAcnArtifact([{ path: `bin/${ACN_EXECUTABLE_NAME}${host.executableExtension}`, source: acn, mode: 0o755 }]),
        buildCliOnlyArtifact(cliOnly.sources),
      ])
      return {
        cliArtifact,
        acnArtifact,
        cliOnlyArtifact,
        desktopArtifacts: [installer.artifact] as readonly ReleaseArtifact[],
        cliNotary: Option.none(),
        appNotary: Option.none(),
        desktopNotary: Option.none(),
        cliOnlyNotary: Option.none(),
      }
    }

    throw new Error(`Unsupported release host ${host.id}`)
  })()

  const [inferenceResult, platformResult] = await Promise.all([inferenceTrack, platformTrack])
  let icnArtifact = inferenceResult.icnArtifact
  if (icnArtifact === undefined) {
    // Sign Windows inference binary after Track B finishes so signtool never runs concurrently.
    await Effect.runPromise(signWindowsCode(inferenceResult.inference.binary).pipe(Effect.provide(BunContext.layer)))
    icnArtifact = await buildArchive(
      icnArchivePath,
      resolve(output, `icn-base-${host.id}.artifact.json`),
      {
        id: `icn-base-${host.id}`,
        kind: "icn-base",
        host: Option.some(host.id),
        nativeBuild: Option.some(inferenceResult.inference.identity.native_build),
      },
      inferenceArchiveSources(host, inferenceResult.inference, plannerBundlePath),
    )
  }

  await smokeHostArchives(
    host,
    cliArchivePath,
    acnArchivePath,
    icnArchivePath,
    icnArtifact,
    cliOnlyArchivePath,
    { skipDesktopLifecycle: options?.skipDesktopLifecycle },
  )
  if (host.id.startsWith("darwin-")) {
    await runAppleBuild(writeAppleReceipt(
      output,
      [
        platformResult.cliArtifact,
        platformResult.acnArtifact,
        icnArtifact,
        platformResult.cliOnlyArtifact,
        ...platformResult.desktopArtifacts,
      ],
      [
        platformResult.cliNotary,
        inferenceResult.icnNotary,
        platformResult.appNotary,
        platformResult.desktopNotary,
        platformResult.cliOnlyNotary,
      ],
      true,
    ))
    await rm(resolve(output, ".app-build"), { recursive: true, force: true })
  }
  await rm(resolve(output, ".desktop-build"), { recursive: true, force: true })
  await rm(resolve(output, ".cli-only"), { recursive: true, force: true })
}

if (import.meta.main) {
  const parsed = parseHostBuildArgs(process.argv.slice(2))
  await buildHostArtifacts(
    parsed.hostId,
    parsed.catalogRoot,
    parsed.outputRoot,
    { skipDesktopLifecycle: parsed.skipDesktopLifecycle },
  )
}

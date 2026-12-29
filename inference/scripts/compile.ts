import * as Command from "@effect/platform/Command"
import * as CommandExecutor from "@effect/platform/CommandExecutor"
import * as FileSystem from "@effect/platform/FileSystem"
import * as Path from "@effect/platform/Path"
import { BunContext } from "@effect/platform-bun"
import { IcnBinaryIdentity } from "@magnitudedev/icn-protocol"
import { ICN_EXECUTABLE_NAME } from "@magnitudedev/release/executables"
import { releaseBuildEnvironment, type ReleaseHost } from "@magnitudedev/release/targets"
import { Effect, Option, Schema, Stream } from "effect"
import { createHash } from "node:crypto"
import { delimiter, dirname, resolve } from "node:path"
import { fileURLToPath } from "node:url"
import { stageNvrtc } from "../../packages/release/scripts/build/nvrtc"
import { collectWindowsRuntime } from "../../packages/release/scripts/build/windows-runtime"

export const INFERENCE_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "..")
const NVRTC_CACHE = resolve(INFERENCE_ROOT, "target/nvrtc")

/**
 * `release` is the clean, locked, baseline-CPU build of the host's release target;
 * `development` is an incremental debug build for this machine sharing the workspace target directory.
 */
export type InferenceBuildProfile = "release" | "development"

export interface BuildInferenceInput {
  readonly host: ReleaseHost
  readonly profile: InferenceBuildProfile
  /** Print successful compiler diagnostics, or retain them only for a failed build. */
  readonly diagnostics: "all" | "errors"
}

/** The service binary and the files of its installation's `bin/` and `runtime/` directories. */
export interface InferenceBuild {
  readonly binary: string
  readonly identity: IcnBinaryIdentity
  /**
   * Libraries placed beside the service executable in `bin/`: the app-local MSVC CRT closure on
   * Windows, which must live in the executable's directory so the Windows PE loader binds it
   * ahead of any older copy in `C:\Windows\System32` (`PATH` is searched after `System32`).
   */
  readonly executableLibraries: readonly string[]
  /** Libraries placed in `runtime/`: NVRTC on CUDA hosts. */
  readonly runtimeLibraries: readonly string[]
  /** License notices of redistributed runtime libraries (NVRTC). */
  readonly runtimeNotices: readonly string[]
}

export class InferenceBuildFailed extends Schema.TaggedError<InferenceBuildFailed>()("InferenceBuildFailed", {
  message: Schema.String,
}) {}

const CargoMessage = Schema.Struct({
  reason: Schema.String,
  package_id: Schema.optionalWith(Schema.String, { as: "Option", exact: true }),
  out_dir: Schema.optionalWith(Schema.String, { as: "Option", exact: true }),
  env: Schema.optionalWith(Schema.Array(Schema.Tuple(Schema.String, Schema.String)), { as: "Option", exact: true }),
  executable: Schema.optionalWith(Schema.NullOr(Schema.String), { as: "Option", exact: true }),
  target: Schema.optionalWith(Schema.Struct({ name: Schema.String }), { as: "Option", exact: true }),
  message: Schema.optionalWith(
    Schema.Struct({ rendered: Schema.optionalWith(Schema.NullOr(Schema.String), { as: "Option", exact: true }) }),
    { as: "Option", exact: true },
  ),
})
type CargoMessage = typeof CargoMessage.Type
const decodeCargoMessage = Schema.decodeUnknown(Schema.parseJson(CargoMessage))

const ServiceBuildMetadata = Schema.Struct({
  version: Schema.NonEmptyString,
  api_version: Schema.Number.pipe(Schema.int(), Schema.greaterThanOrEqualTo(1)),
  capabilities: Schema.Array(Schema.String).pipe(Schema.minItems(1)),
  target: Schema.NonEmptyString,
  profile: Schema.NonEmptyString,
  rustc: Schema.NonEmptyString,
})
const decodeServiceBuildMetadata = Schema.decodeUnknown(Schema.parseJson(ServiceBuildMetadata))

const renderedDiagnostic = (message: CargoMessage): Option.Option<string> =>
  message.reason === "compiler-message"
    ? message.message.pipe(Option.flatMap((value) => value.rendered), Option.flatMap(Option.fromNullable))
    : Option.none()

/** The executables Cargo reports for `name`. */
export const cargoExecutables = (messages: readonly CargoMessage[], name: string): readonly string[] =>
  messages.flatMap((message) =>
    message.reason === "compiler-artifact" && Option.exists(message.target, (target) => target.name === name)
      ? message.executable.pipe(Option.flatMap(Option.fromNullable), Option.toArray)
      : [])

/** Decodes Cargo's JSON message stream, forwarding rendered diagnostics as they arrive. */
export const readCargoMessages = (
  lines: Stream.Stream<string, InferenceBuildFailed>,
  writeDiagnostic: (rendered: string) => Effect.Effect<void>,
): Effect.Effect<{ readonly messages: readonly CargoMessage[]; readonly diagnostics: readonly string[] }, InferenceBuildFailed> =>
  lines.pipe(
    Stream.filter((line) => line.trim().length > 0),
    Stream.mapEffect((line) => decodeCargoMessage(line).pipe(
      Effect.mapError(() => new InferenceBuildFailed({ message: `Cargo emitted a malformed message: ${line.slice(0, 200)}` })),
    )),
    Stream.tap((message) => Option.match(renderedDiagnostic(message), { onNone: () => Effect.void, onSome: writeDiagnostic })),
    Stream.runCollect,
    Effect.map((chunk) => {
      const messages = [...chunk]
      return { messages, diagnostics: messages.flatMap((message) => Option.toArray(renderedDiagnostic(message))) }
    }),
  )

const writeStderr = (text: string) => Effect.sync(() => { process.stderr.write(text) })

const runCargoBuild = (
  arguments_: readonly string[],
  /** Added to the inherited environment. */
  environment: Readonly<Record<string, string>>,
  diagnostics: BuildInferenceInput["diagnostics"],
): Effect.Effect<readonly CargoMessage[], InferenceBuildFailed, CommandExecutor.CommandExecutor> =>
  Effect.scoped(Effect.gen(function* () {
    const child = yield* Command.make("cargo", ...arguments_).pipe(
      Command.workingDirectory(INFERENCE_ROOT),
      Command.env(environment),
      Command.start,
    )
    const [cargo, stderr, exitCode] = yield* Effect.all([
      readCargoMessages(
        child.stdout.pipe(Stream.decodeText(), Stream.splitLines, Stream.mapError(() => new InferenceBuildFailed({ message: "Cargo output failed" }))),
        (rendered) => diagnostics === "all" ? writeStderr(rendered) : Effect.void,
      ),
      child.stderr.pipe(
        Stream.decodeText(),
        Stream.tap((text) => diagnostics === "all" ? writeStderr(text) : Effect.void),
        Stream.runFold("", (all, text) => all + text),
      ),
      child.exitCode,
    ], { concurrency: "unbounded" })
    if (exitCode !== 0) {
      return yield* new InferenceBuildFailed({
        message: `cargo build failed with exit ${exitCode}:\n${[stderr, ...cargo.diagnostics].join("\n").trim().slice(-8_000)}`,
      })
    }
    return cargo.messages
  })).pipe(Effect.mapError((cause) =>
    cause instanceof InferenceBuildFailed ? cause : new InferenceBuildFailed({ message: `cargo build failed: ${String(cause)}` })))

const cargoPackageName = (packageId: string): string => {
  const hashIndex = packageId.indexOf("#")
  if (hashIndex !== -1) {
    const fragment = packageId.slice(hashIndex + 1)
    const atIndex = fragment.indexOf("@")
    if (atIndex !== -1) return fragment.slice(0, atIndex)
    const pathPart = packageId.slice(0, hashIndex)
    const slashIndex = Math.max(pathPart.lastIndexOf("/"), pathPart.lastIndexOf("\\"))
    return slashIndex === -1 ? pathPart : pathPart.slice(slashIndex + 1)
  }
  const spaceIndex = packageId.indexOf(" ")
  return spaceIndex === -1 ? packageId : packageId.slice(0, spaceIndex)
}

const buildScriptMessage = (messages: readonly CargoMessage[], packageName: string): Effect.Effect<CargoMessage, InferenceBuildFailed> => {
  const matches = messages.filter(
    (message) =>
      message.reason === "build-script-executed" &&
      Option.exists(message.package_id, (id) => cargoPackageName(id) === packageName),
  )
  if (matches.length !== 1) {
    return Effect.fail(new InferenceBuildFailed({
      message: `Cargo reported ${matches.length} build-script-executed records for ${packageName}`,
    }))
  }
  return Effect.succeed(matches[0]!)
}

/** Matches `magnitude_executor::combine_build_identity`. */
const combineBuildIdentity = (rustBuild: string, kernelIdentity: string): string => {
  const plusIndex = rustBuild.indexOf("+")
  const version = plusIndex === -1 ? rustBuild : rustBuild.slice(0, plusIndex)
  const hash = createHash("sha256")
    .update(rustBuild)
    .update(Buffer.from([0]))
    .update(kernelIdentity)
    .digest()
    .subarray(0, 12)
    .toString("hex")
  return `${version}+src.${hash}`
}

const readBuildIdentity = (messages: readonly CargoMessage[]) =>
  Effect.gen(function* () {
    const fs = yield* FileSystem.FileSystem

    const serverScript = yield* buildScriptMessage(messages, "magnitude-service-server")
    const serverOutDir = yield* Option.match(serverScript.out_dir, {
      onNone: () => Effect.fail(new InferenceBuildFailed({ message: "magnitude-service-server build script reported no out_dir" })),
      onSome: Effect.succeed,
    })
    const metadataPath = resolve(serverOutDir, "icn-build-metadata.json")
    const metadataRaw = yield* fs.readFileString(metadataPath).pipe(
      Effect.mapError((cause) => new InferenceBuildFailed({ message: `failed to read ${metadataPath}: ${String(cause)}` })),
    )
    const metadata = yield* decodeServiceBuildMetadata(metadataRaw).pipe(
      Effect.mapError((cause) => new InferenceBuildFailed({ message: `invalid build metadata in ${metadataPath}: ${String(cause)}` })),
    )

    const engineScript = yield* buildScriptMessage(messages, "magnitude-engine")
    const engineRustBuild = yield* engineScript.env.pipe(
      Option.flatMap((entries) => {
        const found = entries.find(([key]) => key === "MAGNITUDE_ENGINE_RUST_BUILD")
        return found ? Option.some(found[1]) : Option.none()
      }),
      Option.match({
        onNone: () => Effect.fail(new InferenceBuildFailed({ message: "magnitude-engine build script did not emit MAGNITUDE_ENGINE_RUST_BUILD" })),
        onSome: Effect.succeed,
      }),
    )

    const bundleScript = yield* buildScriptMessage(messages, "magnitude-kernels-bundle")
    const bundleOutDir = yield* Option.match(bundleScript.out_dir, {
      onNone: () => Effect.fail(new InferenceBuildFailed({ message: "magnitude-kernels-bundle build script reported no out_dir" })),
      onSome: Effect.succeed,
    })
    const kernelsRsPath = resolve(bundleOutDir, "kernels.rs")
    const kernelsRs = yield* fs.readFileString(kernelsRsPath).pipe(
      Effect.mapError((cause) => new InferenceBuildFailed({ message: `failed to read ${kernelsRsPath}: ${String(cause)}` })),
    )
    const kernelIdentityMatch = /pub fn identity\(\) -> &'static str \{\s*"([^"]+)"\s*\}/.exec(kernelsRs)
    if (!kernelIdentityMatch?.[1]) {
      return yield* new InferenceBuildFailed({ message: `unable to extract kernel bundle identity from ${kernelsRsPath}` })
    }

    return yield* Schema.decodeUnknown(IcnBinaryIdentity)({
      ...metadata,
      native_build: combineBuildIdentity(engineRustBuild, kernelIdentityMatch[1]),
    }).pipe(
      Effect.mapError((cause) => new InferenceBuildFailed({ message: `assembled build identity is invalid: ${String(cause)}` })),
    )
  })

const sameIdentity = (a: IcnBinaryIdentity, b: IcnBinaryIdentity): boolean =>
  a.version === b.version &&
  a.api_version === b.api_version &&
  a.native_build === b.native_build &&
  a.target === b.target &&
  a.profile === b.profile &&
  a.rustc === b.rustc &&
  a.capabilities.length === b.capabilities.length &&
  a.capabilities.every((value, index) => value === b.capabilities[index])

const canExecuteTarget = (host: ReleaseHost): boolean => {
  const targetOs = host.id.startsWith("darwin-")
    ? "darwin"
    : host.id.startsWith("linux-")
      ? "linux"
      : "win32"
  if (process.platform !== targetOs) return false
  const targetArch = host.rustTarget.startsWith("aarch64-") ? "arm64" : "x64"
  if (process.arch === targetArch) return true
  // Apple Silicon runs x64 binaries under Rosetta 2 (used by darwin-x64 release builds).
  return process.platform === "darwin" && process.arch === "arm64" && targetArch === "x64"
}

const readIdentity = (binary: string) =>
  Command.make(binary, "version", "--json").pipe(
    Command.env({ LD_LIBRARY_PATH: "", DYLD_LIBRARY_PATH: "" }),
    Command.string,
    Effect.flatMap(Schema.decodeUnknown(Schema.parseJson(IcnBinaryIdentity))),
    Effect.mapError((cause) => new InferenceBuildFailed({ message: `the identity probe of ${binary} failed: ${String(cause)}` })),
  )

const windowsRedistArch = (host: ReleaseHost): "arm64" | "x64" =>
  host.rustTarget.startsWith("aarch64-") ? "arm64" : "x64"

const windowsRuntime = (host: ReleaseHost, files: readonly string[]) => Effect.gen(function* () {
  const redistributable = process.env.VCToolsRedistDir
  if (!redistributable) {
    return yield* new InferenceBuildFailed({ message: "Windows builds require the Visual Studio compiler environment (VCToolsRedistDir)" })
  }
  const arch = windowsRedistArch(host)
  // Seismic loads nvcuda.dll and vulkan-1.dll at runtime; neither may be an import.
  return yield* collectWindowsRuntime({
    files,
    redistributable: resolve(redistributable, arch, "Microsoft.VC143.CRT"),
  }).pipe(Effect.mapError((cause) => new InferenceBuildFailed({ message: `Windows runtime closure failed: ${cause.message}` })))
})

const hasExecutableOnPath = (name: string) => Effect.gen(function* () {
  const fs = yield* FileSystem.FileSystem
  for (const directory of (process.env.PATH ?? "").split(delimiter).filter(Boolean)) {
    if (yield* fs.exists(resolve(directory, name))) return true
  }
  return false
})

export const linuxReleaseRustflags = (
  hostId: string,
  hasLld: boolean,
): readonly string[] => {
  if (!hostId.startsWith("linux-")) return []
  // Linux release binaries strip DWARF at link time anyway while keeping .symtab function names
  // and .eh_frame unwinding; skipping debuginfo emission avoids generating and caching ~1 GiB of
  // discarded DWARF across every crate, while strip=debuginfo still trims prebuilt C/stdlib units.
  const flags = ["-C", "debuginfo=0", "-C", "strip=debuginfo"]
  // Do not use lld on Linux ARM64: upstream LLVM #138254 mis-relaxes GCC-emitted AArch64
  // ADRP+LDR GOT loads (e.g. aws-lc-sys OPENSSL_armcap_P), causing deterministic SIGILL.
  // GNU ld.bfd (via build-essential) is unaffected; Linux x64 keeps lld.
  if (hasLld && !hostId.startsWith("linux-arm64")) {
    flags.push("-C", "link-arg=-fuse-ld=lld")
  }
  return flags
}

export const buildInference = ({
  host,
  profile,
  diagnostics,
}: BuildInferenceInput): Effect.Effect<InferenceBuild, InferenceBuildFailed, CommandExecutor.CommandExecutor | FileSystem.FileSystem | Path.Path> =>
  Effect.gen(function* () {
    const fs = yield* FileSystem.FileSystem
    const release = profile === "release"
    const targetDirectory = resolve(INFERENCE_ROOT, "target", `release-${host.id}`)
    if (release) {
      yield* fs.remove(targetDirectory, { recursive: true, force: true }).pipe(
        Effect.mapError((cause) => new InferenceBuildFailed({ message: `unable to clean ${targetDirectory}: ${String(cause)}` })),
      )
    }
    const hasLld = release && host.id.startsWith("linux-")
      && (yield* hasExecutableOnPath("ld.lld").pipe(Effect.orElseSucceed(() => false)))
    const releaseRustflags = linuxReleaseRustflags(host.id, hasLld)
    const messages = yield* runCargoBuild([
      "build",
      ...(release ? ["--release", "--locked", "--target", host.rustTarget] : []),
      "-p",
      "magnitude-service-server",
      "--bin",
      ICN_EXECUTABLE_NAME,
      "--message-format",
      "json-render-diagnostics",
    ], release
      ? {
        ...releaseBuildEnvironment(host),
        CARGO_TARGET_DIR: targetDirectory,
        // Override ambient configuration so it cannot raise the CPU baseline (no `target-cpu`).
        // The server's build script owns the Linux `../runtime` rpath; on Linux we strip DWARF and select lld when available.
        CARGO_ENCODED_RUSTFLAGS: releaseRustflags.join("\x1f"),
      }
      : {}, diagnostics)
    const executables = cargoExecutables(messages, ICN_EXECUTABLE_NAME)
    if (executables.length !== 1) {
      return yield* new InferenceBuildFailed({ message: `Cargo reported ${executables.length} ${ICN_EXECUTABLE_NAME} executables` })
    }
    const binary = executables[0]!
    const buildIdentity = yield* readBuildIdentity(messages)
    let identity = buildIdentity
    if (canExecuteTarget(host)) {
      const probedIdentity = yield* readIdentity(binary)
      if (!sameIdentity(probedIdentity, buildIdentity)) {
        const encodeIdentity = Schema.encode(Schema.parseJson(IcnBinaryIdentity))
        const artifactJson = yield* encodeIdentity(buildIdentity).pipe(Effect.orElseSucceed(() => String(buildIdentity)))
        const binaryJson = yield* encodeIdentity(probedIdentity).pipe(Effect.orElseSucceed(() => String(probedIdentity)))
        return yield* new InferenceBuildFailed({
          message: `build-artifact identity drifted from ${binary} version --json:\n  artifact: ${artifactJson}\n  binary:   ${binaryJson}`,
        })
      }
      identity = probedIdentity
    }
    const nvrtc = yield* Option.match(host.nvrtc, {
      onNone: () => Effect.succeed({ libraries: [], notices: [] }),
      onSome: (redistributable) => stageNvrtc(redistributable, NVRTC_CACHE).pipe(
        Effect.map((staged) => ({ libraries: staged.libraries, notices: [staged.license] })),
        Effect.mapError((cause) => new InferenceBuildFailed({ message: cause.message })),
      ),
    })
    const crt = host.id.startsWith("windows-")
      ? yield* windowsRuntime(host, [binary, ...nvrtc.libraries])
      : []
    return {
      binary,
      identity,
      executableLibraries: crt,
      runtimeLibraries: nvrtc.libraries,
      runtimeNotices: nvrtc.notices,
    }
  })

/** Promise entry point for the release build scripts. */
export const buildInferenceBinary = (input: BuildInferenceInput): Promise<InferenceBuild> =>
  Effect.runPromise(buildInference(input).pipe(Effect.provide(BunContext.layer)))

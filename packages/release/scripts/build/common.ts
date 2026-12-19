import { createHash } from "node:crypto"
import { createReadStream, createWriteStream } from "node:fs"
import {
  mkdir,
  rm,
  stat,
  writeFile,
} from "node:fs/promises"
import { basename, dirname } from "node:path"
import { fileURLToPath } from "node:url"
import { pipeline } from "node:stream/promises"
import { createGzip } from "node:zlib"
import { Effect, Schema } from "effect"
import { pack } from "tar-stream"
import {
  ReleaseArtifactSchema,
  type ReleaseArtifact,
} from "../../src/contracts"
import {
  MACOS_DEPLOYMENT_TARGET,
  type HostId,
} from "../../src/targets"

export interface ArchiveSource {
  readonly path: string
  readonly source: string
  readonly mode: number
}

const normalizedArchivePath = (value: string): string => {
  const segments = value.split("/")
  if (
    value.length === 0 ||
    value.includes("\\") ||
    value.startsWith("/") ||
    segments.some((segment) => segment === "" || segment === "." || segment === "..")
  ) {
    throw new Error(`invalid release archive path ${value}`)
  }
  return value
}

export const fileSha256 = async (file: string): Promise<string> => {
  const hash = createHash("sha256")
  for await (const chunk of Bun.file(file).stream()) hash.update(chunk)
  return hash.digest("hex")
}

class BuildCommandFailed extends Schema.TaggedError<BuildCommandFailed>()("BuildCommandFailed", { message: Schema.String }) {}

/** Canonical legal company name stamped into Windows PE VersionInfo and installer metadata. */
export const windowsCompanyName = (): string => {
  const configured = process.env.MAGNITUDE_WINDOWS_PUBLISHER?.trim()
  return configured && configured.length > 0 ? configured : "Magnitude AI Inc."
}

/**
 * Runtime flags baked into every standalone Bun executable (`magnitude-service` and `magnitude-cli`)
 * so corporate/enterprise root CAs installed in the OS trust store (Windows Root Store, macOS
 * Keychain, Linux system CA bundle) are honored additively alongside Bun's bundled Mozilla CAs.
 */
export const BUN_COMPILE_EXEC_ARGV = ["--use-system-ca"] as const

export const bunCompileExecArgvFlag = (): string =>
  `--compile-exec-argv=${BUN_COMPILE_EXEC_ARGV.join(" ")}`

/**
 * Bun arguments that name a Windows executable as Magnitude's instead of Bun's. Bun writes version
 * resources and icons only when compiling on Windows. The version is read when compiling because
 * release builds stamp the generated version file after this module loads.
 */
export const windowsExecutableResources = async (platform: string, description: string): Promise<ReadonlyArray<string>> => {
  if (platform !== "windows" || process.platform !== "win32") return []
  const generated = await Bun.file(new URL("../../../version/src/version.generated.ts", import.meta.url)).text()
  const version = /export const MAGNITUDE_VERSION = "([0-9]+)\.([0-9]+)\.([0-9]+)/.exec(generated)
  if (!version) throw new Error("The generated Magnitude version has no numeric release version")
  const company = windowsCompanyName()
  const icon = fileURLToPath(new URL("../../resources/windows/Magnitude.ico", import.meta.url))
  return [
    `--windows-icon=${icon}`,
    "--windows-title=Magnitude",
    `--windows-publisher=${company}`,
    `--windows-description=${description}`,
    `--windows-version=${version.slice(1, 4).join(".")}.0`,
    `--windows-copyright=Copyright (c) ${company}`,
  ]
}

const detectWindowsPeProcessorArchitecture = async (executable: string): Promise<"amd64" | "arm64"> => {
  try {
    const header = new Uint8Array(await Bun.file(executable).slice(0, 4096).arrayBuffer())
    if (header.length >= 0x40 && header[0] === 0x4d && header[1] === 0x5a) {
      const view = new DataView(header.buffer, header.byteOffset, header.byteLength)
      const peOff = view.getUint32(0x3c, true)
      if (peOff >= 0x40 && peOff + 6 <= header.length && view.getUint32(peOff, true) === 0x00004550) {
        if (view.getUint16(peOff + 4, true) === 0xaa64) return "arm64"
      }
    }
  } catch {
    // Fall back to amd64 if the binary header cannot be inspected.
  }
  return "amd64"
}

/**
 * Stamp complete Windows PE `VS_VERSION_INFO` (`InternalName`, `OriginalFilename`, legal publisher)
 * and a Windows 10/11 `asInvoker` `RT_MANIFEST` onto a Bun-compiled executable before signing.
 * Bun's own `--windows-*` flags leave `InternalName=bun`, blank `OriginalFilename`, and no manifest.
 */
export const patchWindowsExecutableMetadata = async (
  platform: string,
  executable: string,
  metadata: {
    readonly description: string
    readonly internalName: string
    readonly originalFilename: string
    readonly arch?: string
  },
): Promise<void> => {
  if (platform !== "windows" || process.platform !== "win32") return
  const generated = await Bun.file(new URL("../../../version/src/version.generated.ts", import.meta.url)).text()
  const version = /export const MAGNITUDE_VERSION = "([^"]+)"/.exec(generated)?.[1]
  if (!version) throw new Error("The generated Magnitude version has no release version")
  const processorArchitecture: "amd64" | "arm64" = metadata.arch !== undefined
    ? (metadata.arch === "arm64" ? "arm64" : "amd64")
    : await detectWindowsPeProcessorArchitecture(executable)
  const script = fileURLToPath(new URL("../../../daemon-management/scripts/windows-version-resource.ps1", import.meta.url))
  await run([
    "powershell.exe",
    "-NoProfile",
    "-ExecutionPolicy",
    "Bypass",
    "-File",
    script,
    "-PatchExecutable",
    executable,
    "-FileDescription",
    metadata.description,
    "-InternalName",
    metadata.internalName,
    "-OriginalFilename",
    metadata.originalFilename,
    "-Version",
    version,
    "-CompanyName",
    windowsCompanyName(),
    "-ProcessorArchitecture",
    processorArchitecture,
    "-EmbedManifest",
  ])
}

export const run = (
  command: readonly string[],
  options: {
    readonly cwd?: string
    readonly env?: Readonly<Record<string, string | undefined>>
  } = {},
): Promise<string> => Effect.runPromise(Effect.scoped(Effect.gen(function* () {
  const child = yield* Effect.acquireRelease(Effect.try(() => Bun.spawn([...command], {
    cwd: options.cwd,
    env: options.env,
    stdin: "ignore",
    stdout: "pipe",
    stderr: "pipe",
  })), child => Effect.promise(async () => { await child[Symbol.asyncDispose]() }))
  const [code, stdout, stderr] = yield* Effect.tryPromise(() => Promise.all([
    child.exited,
    new Response(child.stdout).text(),
    new Response(child.stderr).text(),
  ]))
  if (code !== 0) {
    return yield* new BuildCommandFailed({ message: `${command[0]} failed with exit ${code}: ${[stdout.trim(), stderr.trim()].filter(Boolean).join("\n").slice(-4_000)}` })
  }
  return stdout
})))

const compareVersions = (left: string, right: string): number => {
  const leftParts = left.split(".").map(Number)
  const rightParts = right.split(".").map(Number)
  for (let index = 0; index < Math.max(leftParts.length, rightParts.length); index += 1) {
    const difference = (leftParts[index] ?? 0) - (rightParts[index] ?? 0)
    if (difference !== 0) return difference
  }
  return 0
}

export const verifyAppleDeploymentTarget = async (
  host: HostId,
  files: readonly string[],
): Promise<void> => {
  if (!host.startsWith("darwin-")) return
  const architecture = host === "darwin-arm64" ? "arm64" : "x86_64"
  for (const file of files) {
    const report = await run([
      "vtool",
      "-arch",
      architecture,
      "-show-build",
      file,
    ])
    const platform = report.match(/^\s*platform\s+(\S+)\s*$/m)?.[1]
    const minimum = platform === "MACOS"
      ? report.match(/^\s*minos\s+(\d+(?:\.\d+){1,2})\s*$/m)?.[1]
      : platform === undefined
        ? report.match(/\bcmd\s+LC_VERSION_MIN_MACOSX\s+cmdsize\s+\d+\s+version\s+(\d+(?:\.\d+){1,2})\b/)?.[1]
        : undefined
    if (minimum === undefined) {
      throw new Error(`${basename(file)} has no macOS deployment target`)
    }
    if (compareVersions(minimum, MACOS_DEPLOYMENT_TARGET) > 0) {
      throw new Error(
        `${basename(file)} requires macOS ${minimum}; release floor is macOS ${MACOS_DEPLOYMENT_TARGET}`,
      )
    }
  }
}

export interface OwnedLoaderPathInputs {
  readonly host: HostId
  readonly executable: string
  readonly runtime: readonly string[]
}

/**
 * Linux executables resolve owned libraries from exactly `$ORIGIN/../runtime`; Apple executables
 * own no libraries and carry no rpath. Redistributed runtime libraries may carry no rpath, or one
 * that addresses only this installation's runtime directory.
 */
export const verifyOwnedLoaderPaths = async ({
  host,
  executable,
  runtime,
}: OwnedLoaderPathInputs): Promise<void> => {
  if (host.startsWith("windows-")) return

  const inspect = async (file: string): Promise<readonly string[]> => {
    if (host.startsWith("linux-")) {
      const dynamic = await run(["readelf", "-d", file])
      return [...dynamic.matchAll(
        /\((?:RUNPATH|RPATH)\).*\[([^\]]+)\]/g,
      )].flatMap((match) => match[1]!.split(":"))
    }
    const commands = await run(["otool", "-l", file])
    return [...commands.matchAll(
      /LC_RPATH[\s\S]*?\n\s*path ([^ ]+) \(offset/g,
    )].map((match) => match[1]!)
  }

  const expectedExecutable = host.startsWith("linux-")
    ? ["$ORIGIN/../runtime"]
    : []
  const expectedLibrary = host.startsWith("linux-")
    ? ["$ORIGIN", "$ORIGIN/../runtime"]
    : ["@loader_path", "@loader_path/../runtime"]
  const verify = async (
    file: string,
    allowed: readonly string[],
    exact: boolean,
  ): Promise<void> => {
    const actual = await inspect(file)
    if (
      actual.some((path) => !allowed.includes(path)) ||
      (exact && (
        actual.length !== allowed.length ||
        allowed.some((path) => !actual.includes(path))
      ))
    ) {
      throw new Error(
        `${basename(file)} has loader paths ${JSON.stringify(actual)}; allowed ${JSON.stringify(allowed)}`,
      )
    }
  }

  await verify(executable, expectedExecutable, true)
  await Promise.all(
    runtime.map((library) => verify(library, expectedLibrary, false)),
  )
}

export const buildArchive = async (
  archive: string,
  descriptor: string,
  draft: Omit<ReleaseArtifact, "filename" | "bytes" | "sha256">,
  sources: readonly ArchiveSource[],
): Promise<ReleaseArtifact> => {
  const paths = sources.map((source) => normalizedArchivePath(source.path))
  if (paths.length === 0 || new Set(paths).size !== paths.length) {
    throw new Error(`${draft.id} contains duplicate or no archive files`)
  }
  const orderedSources = sources
    .map((source, index) => ({ source, path: paths[index]! }))
    .sort((left, right) => left.path.localeCompare(right.path))
  await mkdir(dirname(archive), { recursive: true, mode: 0o700 })
  const tar = pack()
  const writeArchive = pipeline(
    tar,
    createGzip(),
    createWriteStream(archive, { mode: 0o600 }),
  )
  try {
    for (const { source, path } of orderedSources) {
      const sourceInfo = await stat(source.source)
      if (!sourceInfo.isFile()) {
        throw new Error(`${draft.id} archive source ${source.source} is not a file`)
      }
      const entry = tar.entry({
        name: path,
        type: "file",
        size: sourceInfo.size,
        mode: source.mode,
        mtime: new Date(0),
        uid: 0,
        gid: 0,
      })
      await pipeline(createReadStream(source.source), entry)
    }
    tar.finalize()
    await writeArchive
    const info = await stat(archive)
    const artifact = Schema.validateSync(ReleaseArtifactSchema)({
      ...draft,
      filename: basename(archive),
      bytes: Number(info.size),
      sha256: await fileSha256(archive),
    })
    await writeFile(
      descriptor,
      `${JSON.stringify(Schema.encodeSync(ReleaseArtifactSchema)(artifact), null, 2)}\n`,
      { flag: "wx", mode: 0o600 },
    )
    return artifact
  } catch (cause) {
    tar.destroy(cause instanceof Error ? cause : new Error(String(cause)))
    await writeArchive.catch(() => undefined)
    await rm(archive, { force: true })
    throw cause
  }
}

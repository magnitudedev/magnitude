import { MACOS_APP_NAME, MACOS_REQUIRED_FILES } from "../src/macos-app"
import { createHash } from "node:crypto"
import {
  copyFile,
  mkdir,
  readdir,
  readFile,
  rm,
  stat,
  writeFile,
} from "node:fs/promises"
import { basename, resolve } from "node:path"
import { Effect, Option, Schema } from "effect"
import { BunContext } from "@effect/platform-bun"
import { validateLinuxDesktopInstaller } from "./build/desktop-linux"
import { linuxPackageFormats } from "../src/linux-package"
import {
  releaseTag,
  ReleaseArtifactSchema,
  ReleaseManifestSchema,
  type ReleaseArtifact,
} from "../src/contracts"
import { ACN_COORDINATION_REVISION } from "@magnitudedev/version"
import releasePlan from "../release-plan.json"
import {
  acnArchive,
  cliArchive,
  cliOnlyArchive,
  cliOnlyPayloadPaths,
  desktopInstaller,
  desktopUpdateArchive,
  hostById,
  linuxDesktopInstaller,
  windowsDesktopInstaller,
  icnBaseArchive,
  releaseHosts,
} from "../src/targets"
import { fileSha256, run } from "./build/common"
import { verifyLinuxElfArchives } from "./build/linux-elf"
import { ACN_EXECUTABLE_NAME } from "../src/executables"
import {
  INFERENCE_PLANNER_BUNDLE,
  inferenceRequiredPaths,
  isInferenceInstallationPath,
} from "../src/inference-installation"

const PROJECT_ROOT = resolve(import.meta.dir, "../../..")
const input = resolve(process.argv[2] ?? "release-artifacts")
const output = resolve(process.argv[3] ?? "release-candidate")

const parseScope = (arguments_: readonly string[]): { readonly hostId?: string; readonly dockerOnly: boolean } => {
  if (arguments_.length === 0) return { dockerOnly: false }
  if (arguments_.length === 2 && arguments_[0] === "--host") {
    return { hostId: arguments_[1], dockerOnly: false }
  }
  if (arguments_.length === 3 && arguments_[0] === "--host" && arguments_[2] === "--docker") {
    return { hostId: arguments_[1], dockerOnly: true }
  }
  throw new Error("usage: assemble.ts [input] [output] [--host <host-id> [--docker]]")
}

const { hostId: scopedHostId, dockerOnly } = parseScope(process.argv.slice(4))
const scopedHost = scopedHostId === undefined
  ? undefined
  : releaseHosts.find((host) => host.id === scopedHostId)
if (scopedHostId !== undefined && scopedHost === undefined) {
  throw new Error(`unknown release host ${scopedHostId}`)
}
const candidateHosts = scopedHost === undefined ? releaseHosts : [scopedHost]

const files = async (root: string): Promise<readonly string[]> => {
  const found: string[] = []
  const visit = async (directory: string): Promise<void> => {
    for (const entry of await readdir(directory, { withFileTypes: true })) {
      const path = resolve(directory, entry.name)
      if (entry.isDirectory()) await visit(path)
      else if (entry.isFile()) found.push(path)
    }
  }
  await visit(root)
  return found.sort()
}

const required = (name: string, fallback?: string): string => {
  const value = process.env[name]?.trim() || fallback
  if (!value) throw new Error(`${name} is required`)
  return value
}

const packageJson = Schema.decodeUnknownSync(Schema.parseJson(Schema.Struct({ version: Schema.NonEmptyString })))(
  await readFile(resolve(PROJECT_ROOT, "packages/launcher/package.json"), "utf8"),
)
const version = required("MAGNITUDE_RELEASE_VERSION", packageJson.version)
if (packageJson.version !== version) throw new Error("package version differs from the release version")

const expectedArtifacts = new Map<string, string>(
  dockerOnly
    ? candidateHosts.flatMap((host) => [
        [`icn-base-${host.id}`, icnBaseArchive(host.id)] as const,
        [`cli-only-${host.id}`, cliOnlyArchive(host.id)] as const,
      ])
    : candidateHosts.flatMap((host) => [
        [`cli-${host.id}`, cliArchive(host.id)] as const,
        [`acn-${host.id}`, acnArchive(host.id)] as const,
        [`icn-base-${host.id}`, icnBaseArchive(host.id)] as const,
        [`cli-only-${host.id}`, cliOnlyArchive(host.id)] as const,
        ...(host.id === "darwin-arm64" || host.id === "darwin-x64" ? [[`desktop-${host.id}`, desktopInstaller(host.id)] as const, [`desktop-update-${host.id}`, desktopUpdateArchive(host.id)] as const] : []),
        ...(host.id === "linux-arm64-gnu" || host.id === "linux-x64-gnu"
          ? linuxPackageFormats(host.id === "linux-arm64-gnu" ? "arm64" : "x64").map(format => [`desktop-${host.id}-${format}`, linuxDesktopInstaller(host.id as "linux-arm64-gnu" | "linux-x64-gnu", format, version, ACN_COORDINATION_REVISION)] as const)
          : []),
        ...(host.id === "windows-arm64-msvc" || host.id === "windows-x64-msvc" ? [[`desktop-${host.id}`, windowsDesktopInstaller(host.id, version)] as const] : []),
      ]),
)

const archiveListing = async (archive: string): Promise<readonly string[]> =>
  (await run(["tar", "-tzf", archive]))
    .split("\n")
    .filter((entry) => entry.length > 0)
    .sort()

const validateLayout = async (
  artifact: ReleaseArtifact,
  archive: string,
): Promise<void> => {
  if (artifact.kind === "desktop") {
    const host = Option.getOrThrow(artifact.host)
    if (artifact.id === `cli-only-${host}`) {
      // The payload runs from one directory, so its files are exactly the archive's root entries.
      if (JSON.stringify(await archiveListing(archive)) !== JSON.stringify(cliOnlyPayloadPaths(host))) throw new Error(`${artifact.id} has an invalid CLI-only payload layout`)
      return
    }
    if (host === "windows-arm64-msvc" || host === "windows-x64-msvc") {
      // Native Windows consumption validates the installer and its final payload.
      // Assembly only checks the container; a renamed arbitrary file is not an installer.
      const header = new Uint8Array(await Bun.file(archive).slice(0, 64).arrayBuffer())
      if (header.length !== 64 || header[0] !== 0x4d || header[1] !== 0x5a) throw new Error(`${artifact.id} is not a Windows executable`)
      const offset = new DataView(header.buffer).getUint32(60, true)
      const pe = new Uint8Array(await Bun.file(archive).slice(offset, offset + 4).arrayBuffer())
      if (offset < 64 || pe.length !== 4 || pe[0] !== 0x50 || pe[1] !== 0x45 || pe[2] !== 0 || pe[3] !== 0) throw new Error(`${artifact.id} has no PE header`)
      return
    }
    if (host === "linux-arm64-gnu" || host === "linux-x64-gnu") {
      const format = linuxPackageFormats(host === "linux-arm64-gnu" ? "arm64" : "x64").find(format => artifact.id === `desktop-${host}-${format}`)
      if (format === undefined) throw new Error(`Unexpected Linux desktop artifact ${artifact.id}`)
      await Effect.runPromise(validateLinuxDesktopInstaller({
        file: archive, format, arch: host === "linux-arm64-gnu" ? "arm64" : "x64", version, revision: ACN_COORDINATION_REVISION,
      }).pipe(Effect.provide(BunContext.layer)))
      return
    }
    if (host !== "darwin-arm64" && host !== "darwin-x64") throw new Error(`Unsupported desktop artifact host ${host}`)
    if (artifact.id === `desktop-update-${host}`) {
      // Native Apple consumers extract and verify the sealed app and execute its lifecycle.
      const signature = new Uint8Array(await Bun.file(archive).slice(0, 4).arrayBuffer())
      if (signature.length !== 4 || ![0x50, 0x4b, 0x03, 0x04].every((byte, index) => signature[index] === byte)) throw new Error(`${artifact.id} is not a ZIP archive`)
      return
    }
    // DMG contents are mounted and executed by the Apple producer and independent consumer.
    // This cross-platform assembly host verifies the immutable image bytes, not a tar layout.
    const file = Bun.file(archive)
    if (file.size < 512 || await file.slice(file.size - 512, file.size - 508).text() !== "koly") throw new Error(`${artifact.id} is not a UDIF disk image`)
    return
  }
  const listing = await archiveListing(archive)
  const host = Option.getOrThrow(artifact.host)
  const extension = host.startsWith("windows-") ? ".exe" : ""
  if (artifact.kind === "acn" && host.startsWith("darwin-")) {
    if (MACOS_REQUIRED_FILES.some((file) => !listing.includes(`${MACOS_APP_NAME}/${file}`)) ||
        listing.some((file) => !file.startsWith(`${MACOS_APP_NAME}/Contents/`) || file.split("/").some((part) => part === ".." || part === "." || part === ""))) {
      throw new Error(`${artifact.id} has an invalid app bundle layout`)
    }
    return
  }
  if (artifact.kind === "cli" || artifact.kind === "acn") {
    const expected = [artifact.kind === "cli"
      ? `bin/magnitude-cli${extension}`
      : `bin/${ACN_EXECUTABLE_NAME}${extension}`]
    if (JSON.stringify(listing) !== JSON.stringify(expected)) {
      throw new Error(`${artifact.id} has an invalid executable archive layout`)
    }
    return
  }
  if (listing.some((entry) =>
    entry.startsWith("/") ||
    entry.includes("\\") ||
    entry.split("/").some((part) => part === "" || part === "." || part === "..")
  )) {
    throw new Error(`${artifact.id} contains an unsafe archive path`)
  }
  // The one inference artifact of the host: every backend is compiled into the executable and
  // NVRTC is the only accelerator payload, in `runtime/` on CUDA hosts.
  for (const requiredPath of inferenceRequiredPaths(hostById(host))) {
    if (!listing.includes(requiredPath)) {
      throw new Error(`${artifact.id} is missing ${requiredPath}`)
    }
  }
  if (listing.some((entry) => !isInferenceInstallationPath(entry))) {
    throw new Error(`${artifact.id} contains an unexpected path`)
  }
}

const archiveEntry = async (
  archive: string,
  entry: string,
): Promise<Buffer> => {
  const child = Bun.spawn(["tar", "-xOf", archive, entry], {
    stdin: "ignore",
    stdout: "pipe",
    stderr: "pipe",
  })
  const [code, bytes, stderr] = await Promise.all([
    child.exited,
    new Response(child.stdout).arrayBuffer().then((value) => Buffer.from(value)),
    new Response(child.stderr).text(),
  ])
  if (code !== 0) {
    throw new Error(`unable to read ${entry} from ${basename(archive)}: ${stderr}`)
  }
  return bytes
}

const allFiles = await files(input)
const descriptorFiles = allFiles.filter((file) => file.endsWith(".artifact.json"))
const artifacts = await Promise.all(descriptorFiles.map(async (file) =>
  Schema.decodeUnknownSync(Schema.parseJson(ReleaseArtifactSchema))(
    await readFile(file, "utf8"),
  )
))
if (artifacts.length !== expectedArtifacts.size) {
  throw new Error(
    `candidate has ${artifacts.length} artifacts; expected ${expectedArtifacts.size}`,
  )
}
const byId = new Map(artifacts.map((artifact) => [artifact.id, artifact]))
if (byId.size !== artifacts.length) throw new Error("candidate artifact IDs are not unique")

const verifiedArchives = await Promise.all(
  [...expectedArtifacts].map(async ([id, filename]) => {
    const artifact = byId.get(id)
    if (!artifact || artifact.filename !== filename) {
      throw new Error(`${id} is missing or has the wrong filename`)
    }
    const matches = allFiles.filter((file) => basename(file) === filename)
    if (matches.length !== 1) {
      throw new Error(`${id} has ${matches.length} matching files`)
    }
    const archive = matches[0]!
    const [info, sha256] = await Promise.all([stat(archive), fileSha256(archive)])
    if (Number(info.size) !== artifact.bytes || sha256 !== artifact.sha256) {
      throw new Error(`${id} bytes differ from its descriptor`)
    }
    await validateLayout(artifact, archive)
    return [id, archive] as const
  }),
)
const archiveById = new Map<string, string>(verifiedArchives)

const plannerDigests = await Promise.all(
  candidateHosts.map(async (host) => {
    const base = byId.get(`icn-base-${host.id}`)!
    const archive = archiveById.get(base.id)!
    const bundle = await archiveEntry(archive, INFERENCE_PLANNER_BUNDLE)
    return { id: base.id, digest: createHash("sha256").update(bundle).digest("hex") }
  }),
)
const expectedPlannerDigest = plannerDigests[0]?.digest
for (const entry of plannerDigests) {
  if (entry.digest !== expectedPlannerDigest) {
    throw new Error(`${entry.id} contains a different planner bundle`)
  }
}

// Docker candidate assembly runs on lean Ubuntu 24.04 runners without binutils; full ELF
// compatibility is verified on every Linux archive by linux-consumer and final assembly.
if (!dockerOnly) {
  await Promise.all(
    candidateHosts
      .filter((candidate) => candidate.id.startsWith("linux-"))
      .map((host) =>
        verifyLinuxElfArchives(host.id, [
          archiveById.get(`cli-${host.id}`)!,
          archiveById.get(`acn-${host.id}`)!,
          archiveById.get(`icn-base-${host.id}`)!,
          archiveById.get(`cli-only-${host.id}`)!,
        ]),
      ),
  )
}

const sourceCommit = required("MAGNITUDE_SOURCE_COMMIT")
if (!/^[a-f0-9]{40}$/.test(sourceCommit)) {
  throw new Error("MAGNITUDE_SOURCE_COMMIT must be a full lowercase commit SHA")
}
const manifest = Schema.decodeUnknownSync(ReleaseManifestSchema)({
  schemaVersion: 2,
  version,
  acnRevision: ACN_COORDINATION_REVISION,
  tag: releaseTag(version),
  sourceCommit,
  rpc: releasePlan.rpc,
  plugins: [],
  artifacts: artifacts
    .slice()
    .sort((left, right) => left.id.localeCompare(right.id))
    .map((artifact) => Schema.encodeSync(ReleaseArtifactSchema)(artifact)),
})
const manifestBytes = new TextEncoder().encode(
  `${JSON.stringify(Schema.encodeSync(ReleaseManifestSchema)(manifest), null, 2)}\n`,
)

await rm(output, { recursive: true, force: true })
await mkdir(output, { recursive: true, mode: 0o700 })
await writeFile(resolve(output, "magnitude-release.json"), manifestBytes)
await Promise.all(
  artifacts.map((artifact) =>
    copyFile(archiveById.get(artifact.id)!, resolve(output, artifact.filename)),
  ),
)

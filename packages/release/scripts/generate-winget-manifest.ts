import { mkdir, writeFile } from "node:fs/promises"
import { join, resolve } from "node:path"
import { renderWingetManifests } from "./build/winget-manifest"

const parseArg = (flag: string): string | undefined => {
  const index = process.argv.indexOf(flag)
  return index === -1 ? undefined : process.argv[index + 1]
}

const version = parseArg("--version") ?? process.env.MAGNITUDE_RELEASE_VERSION
const installerSha256 = parseArg("--sha256") ?? process.env.MAGNITUDE_WINDOWS_INSTALLER_SHA256
const arm64InstallerSha256 = parseArg("--arm64-sha256") ?? process.env.MAGNITUDE_WINDOWS_ARM64_INSTALLER_SHA256
const releaseDate = parseArg("--date") ?? new Date().toISOString().slice(0, 10)
const outputRoot = resolve(parseArg("--out") ?? "dist/winget")

if (!version || !installerSha256) {
  console.error("Usage: bun run packages/release/scripts/generate-winget-manifest.ts --version <semver> --sha256 <64-hex> [--arm64-sha256 <64-hex>] [--date YYYY-MM-DD] [--out <dir>]")
  process.exit(1)
}

const manifest = renderWingetManifests({
  version,
  installerSha256,
  ...(arm64InstallerSha256 ? { arm64InstallerSha256 } : {}),
  releaseDate,
})
const targetDir = join(outputRoot, manifest.directory)
await mkdir(targetDir, { recursive: true })
for (const [name, content] of Object.entries(manifest.files)) {
  await writeFile(join(targetDir, name), content, "utf8")
}
console.log(`Wrote WinGet manifests to ${targetDir}`)

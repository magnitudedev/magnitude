import { mkdir, readFile, writeFile } from "node:fs/promises"
import { join, resolve } from "node:path"
import { Schema } from "effect"
import { ReleaseManifestSchema } from "../src/contracts"
import { homebrewCaskInputFromManifest, renderHomebrewCask } from "./build/homebrew-cask"

const parseArg = (flag: string): string | undefined => {
  const index = process.argv.indexOf(flag)
  return index === -1 ? undefined : process.argv[index + 1]
}

const manifestPath = parseArg("--manifest")
const outputRoot = resolve(parseArg("--out") ?? "dist/homebrew-cask")
const repository = parseArg("--repository")

let caskInput
if (manifestPath) {
  const raw = await readFile(resolve(manifestPath), "utf8")
  const manifest = Schema.decodeUnknownSync(Schema.parseJson(ReleaseManifestSchema))(raw)
  caskInput = homebrewCaskInputFromManifest(manifest, repository)
} else {
  const version = parseArg("--version") ?? process.env.MAGNITUDE_RELEASE_VERSION
  const arm64Sha256 = parseArg("--arm64-sha256") ?? process.env.MAGNITUDE_MACOS_ARM64_DMG_SHA256
  const x64Sha256 = parseArg("--x64-sha256") ?? process.env.MAGNITUDE_MACOS_X64_DMG_SHA256
  if (!version || !arm64Sha256 || !x64Sha256) {
    console.error(
      "Usage: bun run packages/release/scripts/generate-homebrew-cask.ts " +
        "(--manifest <magnitude-release.json> | --version <semver> --arm64-sha256 <64-hex> --x64-sha256 <64-hex>) " +
        "[--repository <owner/repo>] [--out <dir>]",
    )
    process.exit(1)
  }
  caskInput = {
    version,
    arm64Sha256,
    x64Sha256,
    ...(repository ? { repository } : {}),
  }
}

const cask = renderHomebrewCask(caskInput)
const targetDir = join(outputRoot, cask.directory)
await mkdir(targetDir, { recursive: true })
const targetPath = join(targetDir, cask.filename)
await writeFile(targetPath, cask.content, "utf8")
console.log(`Wrote Homebrew cask to ${targetPath}`)

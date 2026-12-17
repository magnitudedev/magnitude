import { Schema } from "effect"
import { prerelease as semverPrerelease, valid as validSemver } from "semver"
import { CLI_PACKAGE_NAME, type ReleaseManifest } from "../../src/contracts"
import { MACOS_APP_NAME } from "../../src/macos-app"
import { desktopInstaller, MACOS_DEPLOYMENT_TARGET } from "../../src/targets"

export const HOMEBREW_CASK_TOKEN = "magnitude" as const
export const HOMEBREW_CASK_DIRECTORY = "Casks/m" as const
export const HOMEBREW_CASK_FILENAME = `${HOMEBREW_CASK_TOKEN}.rb` as const
export const MACOS_DESKTOP_BUNDLE_ID = "dev.magnitude.desktop" as const

const MACOS_CODENAME_BY_TARGET: Readonly<Record<string, string>> = {
  "14.0": "sonoma",
  "15.0": "sequoia",
  "26.0": "tahoe",
}

export const homebrewMacosCodename = (target: string = MACOS_DEPLOYMENT_TARGET): string => {
  const codename = MACOS_CODENAME_BY_TARGET[target]
  if (!codename) {
    throw new Error(`No Homebrew macOS codename mapped for deployment target ${target}`)
  }
  return codename
}

const Sha256Hex = Schema.String.pipe(Schema.pattern(/^[0-9a-fA-F]{64}$/))

export const HomebrewCaskInput = Schema.Struct({
  version: Schema.String.pipe(
    Schema.filter(
      (value) =>
        validSemver(value) !== null &&
        semverPrerelease(value) === null &&
        /^[0-9]/.test(value) &&
        value.trim() === value,
      {
        message: () => "Expected a canonical stable semver version (Homebrew casks track stable releases)",
      },
    ),
  ),
  arm64Sha256: Sha256Hex,
  x64Sha256: Sha256Hex,
  repository: Schema.optionalWith(
    Schema.String.pipe(Schema.pattern(/^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/)),
    { default: () => "magnitudedev/magnitude" },
  ),
})

export type HomebrewCaskInputEncoded = typeof HomebrewCaskInput.Encoded

export interface HomebrewCaskFile {
  readonly directory: string
  readonly filename: string
  readonly path: string
  readonly content: string
}

const escapeRegex = (value: string): string =>
  value.replace(/[.*+?^${}()|[\]\\/]/g, "\\$&")

/** Extract the macOS arm64/x64 DMG checksums and version from a release manifest. */
export const homebrewCaskInputFromManifest = (
  manifest: ReleaseManifest,
  repository?: string,
): HomebrewCaskInputEncoded => {
  const arm64Filename = desktopInstaller("darwin-arm64")
  const x64Filename = desktopInstaller("darwin-x64")
  const arm64 = manifest.artifacts.find((artifact) => artifact.filename === arm64Filename)
  const x64 = manifest.artifacts.find((artifact) => artifact.filename === x64Filename)
  if (!arm64) throw new Error(`Release manifest ${manifest.version} is missing ${arm64Filename}`)
  if (!x64) throw new Error(`Release manifest ${manifest.version} is missing ${x64Filename}`)
  return {
    version: manifest.version,
    arm64Sha256: arm64.sha256,
    x64Sha256: x64.sha256,
    ...(repository ? { repository } : {}),
  }
}

/** Render the official `Homebrew/homebrew-cask` recipe (`Casks/m/magnitude.rb`) for a stable release. */
export const renderHomebrewCask = (raw: HomebrewCaskInputEncoded): HomebrewCaskFile => {
  const input = Schema.decodeUnknownSync(HomebrewCaskInput)(raw)
  const arm64Filename = desktopInstaller("darwin-arm64")
  const x64Filename = desktopInstaller("darwin-x64")
  const expectedPrefix = "magnitude-desktop-darwin-"
  if (arm64Filename !== `${expectedPrefix}arm64.dmg` || x64Filename !== `${expectedPrefix}x64.dmg`) {
    throw new Error(`Unexpected macOS desktop DMG naming: ${arm64Filename}, ${x64Filename}`)
  }

  const encodedTagPrefix = encodeURIComponent(`${CLI_PACKAGE_NAME}@`)
  const tagRegexPrefix = escapeRegex(`${CLI_PACKAGE_NAME}@`)
  const macosCodename = homebrewMacosCodename(MACOS_DEPLOYMENT_TARGET)
  const arm64Sha256 = input.arm64Sha256.toLowerCase()
  const x64Sha256 = input.x64Sha256.toLowerCase()

  const content = [
    `cask "${HOMEBREW_CASK_TOKEN}" do`,
    '  arch arm: "arm64", intel: "x64"',
    "",
    `  version "${input.version}"`,
    `  sha256 arm:   "${arm64Sha256}",`,
    `         intel: "${x64Sha256}"`,
    "",
    `  url "https://github.com/${input.repository}/releases/download/${encodedTagPrefix}#{version}/${expectedPrefix}#{arch}.dmg",`,
    `      verified: "github.com/${input.repository}/"`,
    '  name "Magnitude"',
    '  desc "Open-source local AI inference engine"',
    '  homepage "https://magnitude.dev/"',
    "",
    "  livecheck do",
    "    url :url",
    `    regex(/^${tagRegexPrefix}v?(\\d+(?:\\.\\d+)+)$/i)`,
    "    strategy :github_latest",
    "  end",
    "",
    "  no_autobump! because: :bumped_by_upstream",
    "",
    "  auto_updates true",
    `  depends_on macos: ">= :${macosCodename}"`,
    "",
    `  app "${MACOS_APP_NAME}"`,
    `  binary "#{appdir}/${MACOS_APP_NAME}/Contents/Resources/magnitude"`,
    "",
    `  uninstall quit: "${MACOS_DESKTOP_BUNDLE_ID}"`,
    "",
    "  zap trash: [",
    '    "~/.magnitude",',
    '    "~/Library/Application Support/Magnitude",',
    `    "~/Library/Caches/${MACOS_DESKTOP_BUNDLE_ID}",`,
    `    "~/Library/Preferences/${MACOS_DESKTOP_BUNDLE_ID}.plist",`,
    `    "~/Library/Saved Application State/${MACOS_DESKTOP_BUNDLE_ID}.savedState",`,
    "  ]",
    "end",
    "",
  ].join("\n")

  return {
    directory: HOMEBREW_CASK_DIRECTORY,
    filename: HOMEBREW_CASK_FILENAME,
    path: `${HOMEBREW_CASK_DIRECTORY}/${HOMEBREW_CASK_FILENAME}`,
    content,
  }
}

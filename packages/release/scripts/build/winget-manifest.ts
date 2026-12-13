import { Schema } from "effect"
import { valid as validSemver } from "semver"
import { windowsDesktopInstaller } from "../../src/targets"

export const WINGET_PACKAGE_ID = "MagnitudeAI.Magnitude" as const
export const WINGET_PUBLISHER = "Magnitude AI Inc." as const
export const WINGET_MANIFEST_VERSION = "1.6.0" as const

export const WingetManifestInput = Schema.Struct({
  version: Schema.String.pipe(
    Schema.filter(value => validSemver(value) !== null && /^[0-9]/.test(value) && value.trim() === value, {
      message: () => "Expected a canonical semver version",
    }),
  ),
  installerSha256: Schema.String.pipe(Schema.pattern(/^[0-9a-fA-F]{64}$/)),
  arm64InstallerSha256: Schema.optional(Schema.String.pipe(Schema.pattern(/^[0-9a-fA-F]{64}$/))),
  releaseDate: Schema.String.pipe(Schema.pattern(/^\d{4}-\d{2}-\d{2}$/)),
  repository: Schema.optionalWith(Schema.String.pipe(Schema.pattern(/^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/)), {
    default: () => "magnitudedev/magnitude",
  }),
  publisher: Schema.optionalWith(Schema.NonEmptyString, { default: () => WINGET_PUBLISHER }),
})

export type WingetManifestInputEncoded = typeof WingetManifestInput.Encoded

export interface WingetManifestFiles {
  readonly directory: string
  readonly files: Readonly<Record<string, string>>
}

const yamlString = (value: string): string =>
  /[:#[\]{}&*!|>'"%@`]/.test(value) ? JSON.stringify(value) : value

/** Render the official three-file Microsoft `winget-pkgs` 1.6.0 manifest set for a release. */
export const renderWingetManifests = (raw: WingetManifestInputEncoded): WingetManifestFiles => {
  const input = Schema.decodeUnknownSync(WingetManifestInput)(raw)
  const tag = `@magnitudedev/cli@${input.version}`
  const encodedTag = encodeURIComponent(tag)
  const installerFile = windowsDesktopInstaller("windows-x64-msvc", input.version)
  const installerUrl = `https://github.com/${input.repository}/releases/download/${encodedTag}/${installerFile}`
  const arm64InstallerFile = windowsDesktopInstaller("windows-arm64-msvc", input.version)
  const arm64InstallerUrl = `https://github.com/${input.repository}/releases/download/${encodedTag}/${arm64InstallerFile}`
  const releaseNotesUrl = `https://github.com/${input.repository}/releases/tag/${encodedTag}`
  const sha256 = input.installerSha256.toUpperCase()
  const arm64Sha256 = input.arm64InstallerSha256?.toUpperCase()
  const directory = `manifests/m/MagnitudeAI/Magnitude/${input.version}`

  const versionYaml = [
    `# yaml-language-server: $schema=https://aka.ms/winget-manifest.version.${WINGET_MANIFEST_VERSION}.schema.json`,
    `PackageIdentifier: ${WINGET_PACKAGE_ID}`,
    `PackageVersion: ${input.version}`,
    "DefaultLocale: en-US",
    "ManifestType: version",
    `ManifestVersion: ${WINGET_MANIFEST_VERSION}`,
    "",
  ].join("\n")

  const installerYaml = [
    `# yaml-language-server: $schema=https://aka.ms/winget-manifest.installer.${WINGET_MANIFEST_VERSION}.schema.json`,
    `PackageIdentifier: ${WINGET_PACKAGE_ID}`,
    `PackageVersion: ${input.version}`,
    "Platform:",
    "- Windows.Desktop",
    "MinimumOSVersion: 10.0.17763.0",
    "InstallerType: nullsoft",
    "Scope: user",
    "InstallModes:",
    "- interactive",
    "- silent",
    "InstallerSwitches:",
    "  Silent: /S",
    "  SilentWithProgress: /S",
    "UpgradeBehavior: install",
    "Commands:",
    "- magnitude",
    `ReleaseDate: ${input.releaseDate}`,
    "AppsAndFeaturesEntries:",
    "- DisplayName: Magnitude",
    `  Publisher: ${yamlString(input.publisher)}`,
    `  DisplayVersion: ${input.version}`,
    "  ProductCode: MagnitudeDesktop",
    "Installers:",
    "- Architecture: x64",
    `  InstallerUrl: ${installerUrl}`,
    `  InstallerSha256: ${sha256}`,
    ...(arm64Sha256 === undefined
      ? []
      : [
        "- Architecture: arm64",
        `  InstallerUrl: ${arm64InstallerUrl}`,
        `  InstallerSha256: ${arm64Sha256}`,
      ]),
    "ManifestType: installer",
    `ManifestVersion: ${WINGET_MANIFEST_VERSION}`,
    "",
  ].join("\n")

  const localeYaml = [
    `# yaml-language-server: $schema=https://aka.ms/winget-manifest.defaultLocale.${WINGET_MANIFEST_VERSION}.schema.json`,
    `PackageIdentifier: ${WINGET_PACKAGE_ID}`,
    `PackageVersion: ${input.version}`,
    "PackageLocale: en-US",
    `Publisher: ${yamlString(input.publisher)}`,
    "PublisherUrl: https://magnitude.dev",
    `PublisherSupportUrl: https://github.com/${input.repository}/issues`,
    "PackageName: Magnitude",
    "PackageUrl: https://magnitude.dev",
    "License: Apache-2.0",
    `LicenseUrl: https://github.com/${input.repository}/blob/main/LICENSE`,
    `Copyright: Copyright (c) ${input.publisher}`,
    "ShortDescription: Discover and run local AI models with native GPU acceleration and agent harness integration.",
    "Moniker: magnitude",
    "Tags:",
    "- ai",
    "- llm",
    "- local-ai",
    "- inference",
    "- cli",
    `ReleaseNotesUrl: ${releaseNotesUrl}`,
    "ManifestType: defaultLocale",
    `ManifestVersion: ${WINGET_MANIFEST_VERSION}`,
    "",
  ].join("\n")

  return {
    directory,
    files: {
      [`${WINGET_PACKAGE_ID}.yaml`]: versionYaml,
      [`${WINGET_PACKAGE_ID}.installer.yaml`]: installerYaml,
      [`${WINGET_PACKAGE_ID}.locale.en-US.yaml`]: localeYaml,
    },
  }
}

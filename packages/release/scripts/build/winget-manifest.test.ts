import { describe, expect, it } from "vitest"
import { renderWingetManifests, WINGET_PACKAGE_ID } from "./winget-manifest"

describe("WinGet manifest generation", () => {
  const sha = "b9dcf29ccb5f79eb22e7b19d697db4775ce079011055fbe223b40be1cf22d73f"

  it("renders a valid 3-file winget-pkgs 1.6.0 manifest set with uppercase SHA-256 and user-scope NSIS metadata", () => {
    const rendered = renderWingetManifests({
      version: "0.3.19",
      installerSha256: sha,
      releaseDate: "2026-12-06",
    })
    expect(rendered.directory).toBe("manifests/m/MagnitudeAI/Magnitude/0.3.19")
    expect(Object.keys(rendered.files).sort()).toEqual([
      `${WINGET_PACKAGE_ID}.installer.yaml`,
      `${WINGET_PACKAGE_ID}.locale.en-US.yaml`,
      `${WINGET_PACKAGE_ID}.yaml`,
    ])

    const installer = rendered.files[`${WINGET_PACKAGE_ID}.installer.yaml`]!
    expect(installer).toContain("InstallerType: nullsoft")
    expect(installer).toContain("Scope: user")
    expect(installer).toContain("Silent: /S")
    expect(installer).toContain(`InstallerSha256: ${sha.toUpperCase()}`)
    expect(installer).toContain(
      "InstallerUrl: https://github.com/magnitudedev/magnitude/releases/download/%40magnitudedev%2Fcli%400.3.19/magnitude-desktop-windows-x64-0.3.19.exe",
    )
    expect(installer).toContain("Publisher: Magnitude AI Inc.")
    expect(installer).toContain("ProductCode: MagnitudeDesktop")

    const locale = rendered.files[`${WINGET_PACKAGE_ID}.locale.en-US.yaml`]!
    expect(locale).toContain("Publisher: Magnitude AI Inc.")
    expect(locale).toContain("License: Apache-2.0")
  })

  it("includes an ARM64 installer entry when arm64InstallerSha256 is supplied", () => {
    const arm64Sha = "c".repeat(64)
    const rendered = renderWingetManifests({
      version: "0.3.19",
      installerSha256: sha,
      arm64InstallerSha256: arm64Sha,
      releaseDate: "2026-12-06",
    })
    const installer = rendered.files[`${WINGET_PACKAGE_ID}.installer.yaml`]!
    expect(installer).toContain("- Architecture: x64")
    expect(installer).toContain("- Architecture: arm64")
    expect(installer).toContain(
      "InstallerUrl: https://github.com/magnitudedev/magnitude/releases/download/%40magnitudedev%2Fcli%400.3.19/magnitude-desktop-windows-arm64-0.3.19.exe",
    )
    expect(installer).toContain(`InstallerSha256: ${arm64Sha.toUpperCase()}`)
  })

  it("rejects malformed versions, hashes, and dates", () => {
    expect(() => renderWingetManifests({ version: "v0.3.19", installerSha256: sha, releaseDate: "2026-12-06" })).toThrow()
    expect(() => renderWingetManifests({ version: "0.3.19", installerSha256: "short", releaseDate: "2026-12-06" })).toThrow()
    expect(() => renderWingetManifests({ version: "0.3.19", installerSha256: sha, releaseDate: "12/06/2026" })).toThrow()
  })
})

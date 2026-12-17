import { describe, expect, it } from "vitest"
import { Option } from "effect"
import type { ReleaseManifest } from "../../src/contracts"
import {
  HOMEBREW_CASK_DIRECTORY,
  HOMEBREW_CASK_FILENAME,
  HOMEBREW_CASK_TOKEN,
  homebrewCaskInputFromManifest,
  homebrewMacosCodename,
  renderHomebrewCask,
} from "./homebrew-cask"

describe("Homebrew cask generation", () => {
  const arm64Sha = "4c492015c63479ca08be1b0b4acb3b02e353976ea367e59fafa10691b84a97ac"
  const x64Sha = "06b50019be991892763afc4d56243422509760d19602ef067f1170a821c0b55d"

  it("renders a valid Homebrew/homebrew-cask recipe with arm64/x64 DMGs, CLI binary link, and auto_updates", () => {
    const rendered = renderHomebrewCask({
      version: "0.3.37",
      arm64Sha256: arm64Sha.toUpperCase(),
      x64Sha256: x64Sha.toUpperCase(),
    })

    expect(rendered.directory).toBe(HOMEBREW_CASK_DIRECTORY)
    expect(rendered.filename).toBe(HOMEBREW_CASK_FILENAME)
    expect(rendered.path).toBe(`Casks/m/${HOMEBREW_CASK_TOKEN}.rb`)

    expect(rendered.content).toContain('cask "magnitude" do')
    expect(rendered.content).toContain('arch arm: "arm64", intel: "x64"')
    expect(rendered.content).toContain('version "0.3.37"')
    expect(rendered.content).toContain(`sha256 arm:   "${arm64Sha}",`)
    expect(rendered.content).toContain(`       intel: "${x64Sha}"`)
    expect(rendered.content).toContain(
      'url "https://github.com/magnitudedev/magnitude/releases/download/%40magnitudedev%2Fcli%40#{version}/magnitude-desktop-darwin-#{arch}.dmg",',
    )
    expect(rendered.content).toContain('verified: "github.com/magnitudedev/magnitude/"')
    expect(rendered.content).toContain("regex(/^@magnitudedev\\/cli@v?(\\d+(?:\\.\\d+)+)$/i)")
    expect(rendered.content).toContain("strategy :github_latest")
    expect(rendered.content).toContain("no_autobump! because: :bumped_by_upstream")
    expect(rendered.content).toContain("auto_updates true")
    expect(rendered.content).toContain('depends_on macos: ">= :sequoia"')
    expect(rendered.content).toContain('app "Magnitude.app"')
    expect(rendered.content).toContain('binary "#{appdir}/Magnitude.app/Contents/Resources/magnitude"')
    expect(rendered.content).toContain('uninstall quit: "dev.magnitude.desktop"')
    expect(rendered.content).toContain('"~/.magnitude",')
    expect(rendered.content).toContain('"~/Library/Application Support/Magnitude",')
  })

  it("extracts version and DMG checksums from a release manifest", () => {
    const manifest: ReleaseManifest = {
      schemaVersion: 2,
      version: "0.3.37",
      acnRevision: 108,
      tag: "@magnitudedev/cli@0.3.37",
      sourceCommit: "a".repeat(40),
      rpc: { version: 28, fingerprint: "b".repeat(64) },
      plugins: [],
      artifacts: [
        {
          id: "desktop-darwin-arm64",
          kind: "desktop",
          host: Option.some("darwin-arm64"),
          filename: "magnitude-desktop-darwin-arm64.dmg",
          bytes: 123_456,
          sha256: arm64Sha,
          nativeBuild: Option.none(),
        },
        {
          id: "desktop-darwin-x64",
          kind: "desktop",
          host: Option.some("darwin-x64"),
          filename: "magnitude-desktop-darwin-x64.dmg",
          bytes: 123_456,
          sha256: x64Sha,
          nativeBuild: Option.none(),
        },
      ],
    }

    const input = homebrewCaskInputFromManifest(manifest)
    expect(input).toEqual({
      version: "0.3.37",
      arm64Sha256: arm64Sha,
      x64Sha256: x64Sha,
    })
  })

  it("rejects prereleases, malformed versions, invalid hashes, and unknown macOS targets", () => {
    expect(() => renderHomebrewCask({ version: "0.3.37-alpha.1", arm64Sha256: arm64Sha, x64Sha256: x64Sha })).toThrow()
    expect(() => renderHomebrewCask({ version: "v0.3.37", arm64Sha256: arm64Sha, x64Sha256: x64Sha })).toThrow()
    expect(() => renderHomebrewCask({ version: "0.3.37", arm64Sha256: "short", x64Sha256: x64Sha })).toThrow()
    expect(() => renderHomebrewCask({ version: "0.3.37", arm64Sha256: arm64Sha, x64Sha256: "short" })).toThrow()
    expect(() => homebrewMacosCodename("99.0")).toThrow()
  })
})

import { describe, expect, it } from "vitest"
import { buildReleaseMatrices } from "./matrix"

describe("release build and consumer matrices", () => {
  it("cross-compiles darwin-x64 on Blacksmith Apple Silicon and validates it on native Intel", () => {
    const matrices = buildReleaseMatrices()
    const darwinX64Build = matrices.appleBuildHosts.include.find((entry) => entry.id === "darwin-x64")
    const darwinX64Consumer = matrices.appleHosts.include.find((entry) => entry.id === "darwin-x64")
    expect(darwinX64Build).toEqual({
      id: "darwin-x64",
      runner: "blacksmith-12vcpu-macos-15",
      rustTarget: "x86_64-apple-darwin",
    })
    expect(darwinX64Consumer).toEqual({
      id: "darwin-x64",
      runner: "macos-15-large",
    })
  })

  it("cross-compiles windows-arm64-msvc on Blacksmith x64 Windows and validates it on native windows-11-arm", () => {
    const matrices = buildReleaseMatrices()
    const winArm64Build = matrices.windowsBuildHosts.include.find((entry) => entry.id === "windows-arm64-msvc")
    const winArm64Consumer = matrices.windowsHosts.include.find((entry) => entry.id === "windows-arm64-msvc")
    expect(winArm64Build).toEqual({
      id: "windows-arm64-msvc",
      runner: "blacksmith-16vcpu-windows-2025",
      rustTarget: "aarch64-pc-windows-msvc",
    })
    expect(winArm64Consumer).toEqual({
      id: "windows-arm64-msvc",
      runner: "windows-11-arm",
    })
  })

  it("partitions all hosts cleanly across OS-scoped build and consumer matrices", () => {
    const matrices = buildReleaseMatrices()
    const splitBuildIds = [
      ...matrices.linuxBuildHosts.include,
      ...matrices.appleBuildHosts.include,
      ...matrices.windowsBuildHosts.include,
    ].map((entry) => entry.id).sort()
    const allBuildIds = matrices.hosts.include.map((entry) => entry.id).sort()
    expect(splitBuildIds).toEqual(allBuildIds)

    const splitConsumerIds = [
      ...matrices.linuxHosts.include,
      ...matrices.appleHosts.include,
      ...matrices.windowsHosts.include,
    ].map((entry) => entry.id).sort()
    expect(splitConsumerIds).toEqual(allBuildIds)
  })
})

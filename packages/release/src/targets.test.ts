import { Option } from "effect"
import { describe, expect, it } from "vitest"
import {
  acnArchive,
  cliArchive,
  cliOnlyArchive,
  cliOnlyPayloadPaths,
  hostById,
  icnBaseArchive,
  MACOS_DEPLOYMENT_TARGET,
  releaseBuildEnvironment,
  releaseHosts,
  windowsDesktopInstaller,
} from "./targets"

describe("release targets", () => {
  it("defines windows-arm64-msvc with cross-compile builder, native consumer, and CUDA 13.5 NVRTC pin", () => {
    const host = hostById("windows-arm64-msvc")
    expect(host).toMatchObject({
      id: "windows-arm64-msvc",
      runner: "blacksmith-16vcpu-windows-2025",
      consumerRunner: "windows-11-arm",
      bunTarget: "bun-windows-arm64",
      rustTarget: "aarch64-pc-windows-msvc",
      executableExtension: ".exe",
    })
    const nvrtc = Option.getOrThrow(host.nvrtc)
    expect(nvrtc).toEqual({
      version: "13.5.79",
      url: "https://developer.download.nvidia.com/compute/cuda/redist/cuda_nvrtc/windows-arm64/cuda_nvrtc-windows-arm64-13.5.79-archive.zip",
      bytes: 341_604_748,
      sha256: "30fd6443caeac6cc5e826b5efe14ccdce1136528b10214c8c946bd54e33fe1ec",
      libraries: [
        { member: "cuda_nvrtc-windows-arm64-13.5.79-archive/bin/arm64/nvrtc64_130_0.dll", name: "nvrtc64_130_0.dll" },
        { member: "cuda_nvrtc-windows-arm64-13.5.79-archive/bin/arm64/nvrtc-builtins64_135.dll", name: "nvrtc-builtins64_135.dll" },
      ],
      license: { member: "cuda_nvrtc-windows-arm64-13.5.79-archive/LICENSE", name: "NVRTC-LICENSE.txt" },
    })
    expect(releaseHosts.map((candidate) => candidate.id)).toContain("windows-arm64-msvc")
  })

  it("names Windows desktop installers and archive files distinctly per architecture", () => {
    expect(windowsDesktopInstaller("windows-x64-msvc", "1.2.3")).toBe("magnitude-desktop-windows-x64-1.2.3.exe")
    expect(windowsDesktopInstaller("windows-arm64-msvc", "1.2.3")).toBe("magnitude-desktop-windows-arm64-1.2.3.exe")
    expect(cliArchive("windows-arm64-msvc")).toBe("magnitude-cli-windows-arm64-msvc.tar.gz")
    expect(acnArchive("windows-arm64-msvc")).toBe("magnitude-acn-windows-arm64-msvc.tar.gz")
    expect(icnBaseArchive("windows-arm64-msvc")).toBe("magnitude-icn-base-windows-arm64-msvc.tar.gz")
    expect(cliOnlyArchive("windows-arm64-msvc")).toBe("magnitude-cli-only-windows-arm64-msvc.tar.gz")
    expect(cliOnlyPayloadPaths("windows-arm64-msvc")).toEqual(cliOnlyPayloadPaths("windows-x64-msvc"))
    expect(cliOnlyPayloadPaths("windows-arm64-msvc")).toContain("magnitude.exe")
    expect(cliOnlyPayloadPaths("windows-arm64-msvc")).toContain("magnitude-launcher.exe")
  })

  it("sets MSVC mutex ABI compatibility in releaseBuildEnvironment for Windows hosts", () => {
    expect(releaseBuildEnvironment(hostById("windows-x64-msvc"))).toEqual({
      CL: "/D_DISABLE_CONSTEXPR_MUTEX_CONSTRUCTOR",
    })
    expect(releaseBuildEnvironment(hostById("windows-arm64-msvc"))).toEqual({
      CL: "/D_DISABLE_CONSTEXPR_MUTEX_CONSTRUCTOR",
    })
    expect(releaseBuildEnvironment(hostById("darwin-arm64"))).toEqual({
      MACOSX_DEPLOYMENT_TARGET: MACOS_DEPLOYMENT_TARGET,
      CMAKE_OSX_DEPLOYMENT_TARGET: MACOS_DEPLOYMENT_TARGET,
    })
    expect(releaseBuildEnvironment(hostById("linux-x64-gnu"))).toEqual({})
  })
})

import { resolve } from "node:path"
import { describe, expect, it } from "vitest"
import { hostById } from "../../src/targets"
import { canExecuteHost, inferenceArchiveSources, parseHostBuildArgs } from "./host"

describe("parseHostBuildArgs", () => {
  it("parses positional arguments and defaults skipDesktopLifecycle to false", () => {
    expect(parseHostBuildArgs(["darwin-x64", "catalog-inputs", "release/darwin-x64"])).toEqual({
      hostId: "darwin-x64",
      catalogRoot: resolve("catalog-inputs"),
      outputRoot: resolve("release/darwin-x64"),
      skipDesktopLifecycle: false,
    })
    expect(parseHostBuildArgs(["windows-arm64-msvc", "catalog-inputs", "release/windows-arm64-msvc"])).toEqual({
      hostId: "windows-arm64-msvc",
      catalogRoot: resolve("catalog-inputs"),
      outputRoot: resolve("release/windows-arm64-msvc"),
      skipDesktopLifecycle: false,
    })
  })

  it("supports --skip-desktop-lifecycle in any position", () => {
    expect(parseHostBuildArgs(["darwin-x64", "catalog-inputs", "release/darwin-x64", "--skip-desktop-lifecycle"])).toEqual({
      hostId: "darwin-x64",
      catalogRoot: resolve("catalog-inputs"),
      outputRoot: resolve("release/darwin-x64"),
      skipDesktopLifecycle: true,
    })
    expect(parseHostBuildArgs(["--skip-desktop-lifecycle", "darwin-arm64"])).toEqual({
      hostId: "darwin-arm64",
      catalogRoot: resolve("inference/target/catalog-inputs"),
      outputRoot: resolve("release/darwin-arm64"),
      skipDesktopLifecycle: true,
    })
  })

  it("rejects unknown flags", () => {
    expect(() => parseHostBuildArgs(["darwin-x64", "--bogus"])).toThrow("Unknown host build flag: --bogus")
  })
})

describe("canExecuteHost", () => {
  it("skips execution for windows-arm64-msvc when cross-compiling on x64 and enables it on arm64", () => {
    expect(canExecuteHost(hostById("windows-arm64-msvc"), "x64")).toBe(false)
    expect(canExecuteHost(hostById("windows-arm64-msvc"), "arm64")).toBe(true)
    expect(canExecuteHost(hostById("windows-x64-msvc"), "x64")).toBe(true)
    expect(canExecuteHost(hostById("darwin-x64"), "arm64")).toBe(true)
  })
})

describe("inferenceArchiveSources", () => {
  it("places Windows app-local CRT DLLs in bin/ beside magnitude-inference.exe and keeps NVRTC in runtime/", () => {
    const sources = inferenceArchiveSources(
      hostById("windows-x64-msvc"),
      {
        binary: "/build/magnitude-inference.exe",
        identity: {
          version: "0.3.35",
          api_version: 1,
          native_build: "test-build",
          target: "x86_64-pc-windows-msvc",
          profile: "release",
          rustc: "rustc 1.85.0",
          capabilities: ["model_load_control"],
        },
        executableLibraries: [
          "/redist/msvcp140.dll",
          "/redist/vcruntime140.dll",
          "/redist/vcruntime140_1.dll",
        ],
        runtimeLibraries: [
          "/nvrtc/nvrtc64_120_0.dll",
          "/nvrtc/nvrtc-builtins64_129.dll",
        ],
        runtimeNotices: ["/nvrtc/NVRTC-LICENSE.txt"],
      },
      "/catalog/model-planner-inputs.bundle",
    )
    expect(sources.map((entry) => entry.path)).toEqual([
      "bin/magnitude-inference.exe",
      "bin/msvcp140.dll",
      "bin/vcruntime140.dll",
      "bin/vcruntime140_1.dll",
      "catalog/model-planner-inputs.bundle",
      "runtime/nvrtc64_120_0.dll",
      "runtime/nvrtc-builtins64_129.dll",
      "runtime/NVRTC-LICENSE.txt",
    ])
  })
})

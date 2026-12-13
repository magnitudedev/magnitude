import { resolve } from "node:path"
import { describe, expect, it } from "vitest"
import { hostById } from "../../src/targets"
import { canExecuteHost, parseHostBuildArgs } from "./host"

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

import { resolve } from "node:path"
import { describe, expect, it } from "vitest"
import { parseHostBuildArgs } from "./host"

describe("parseHostBuildArgs", () => {
  it("parses positional arguments and defaults skipDesktopLifecycle to false", () => {
    expect(parseHostBuildArgs(["darwin-x64", "catalog-inputs", "release/darwin-x64"])).toEqual({
      hostId: "darwin-x64",
      catalogRoot: resolve("catalog-inputs"),
      outputRoot: resolve("release/darwin-x64"),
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

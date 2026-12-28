import { describe, expect, it } from "vitest"
import { installationLoaderEnvironment, installationNativePath } from "./installation-environment.js"

describe("ICN installation loader environment", () => {
  it("clears ambient Unix library search paths", () => {
    expect(installationLoaderEnvironment("/runtime", "linux", { PATH: "/ambient" }))
      .toEqual({ LD_LIBRARY_PATH: "" })
    expect(installationLoaderEnvironment("/runtime", "darwin", { PATH: "/ambient" }))
      .toEqual({ DYLD_LIBRARY_PATH: "" })
  })

  it("prepends the owned runtime directory on Windows while reusing the inherited Path key casing", () => {
    expect(installationLoaderEnvironment("C:\\runtime", "win32", { Path: "C:\\Windows" }))
      .toEqual({ Path: "\\\\?\\C:\\runtime;C:\\Windows" })
    expect(installationLoaderEnvironment("C:\\runtime", "win32", { PATH: "C:\\Windows" }))
      .toEqual({ PATH: "\\\\?\\C:\\runtime;C:\\Windows" })
    expect(installationLoaderEnvironment("C:\\runtime", "win32", { Path: "" }))
      .toEqual({ Path: "\\\\?\\C:\\runtime" })
    expect(installationLoaderEnvironment("C:\\runtime", "win32", {}))
      .toEqual({ PATH: "\\\\?\\C:\\runtime" })
  })

  it("updates every pre-existing Windows Path casing using last-entry-wins value", () => {
    const inherited = { Path: "C:\\Windows", PATH: "C:\\Tools;C:\\Windows" }
    expect(installationLoaderEnvironment("C:\\runtime", "win32", inherited))
      .toEqual({
        Path: "\\\\?\\C:\\runtime;C:\\Tools;C:\\Windows",
        PATH: "\\\\?\\C:\\runtime;C:\\Tools;C:\\Windows",
      })
  })

  it("preserves extended local and network executable paths without changing Unix paths", () => {
    expect(installationNativePath("C:\\models\\inference.exe", "win32")).toBe("\\\\?\\C:\\models\\inference.exe")
    expect(installationNativePath("\\\\server\\models\\inference.exe", "win32")).toBe("\\\\?\\UNC\\server\\models\\inference.exe")
    expect(installationNativePath("\\\\?\\C:\\models\\inference.exe", "win32")).toBe("\\\\?\\C:\\models\\inference.exe")
    expect(installationNativePath("/models/inference", "linux")).toBe("/models/inference")
  })
})

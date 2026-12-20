import { BunContext } from "@effect/platform-bun"
import { Effect, Option } from "effect"
import { chmodSync, mkdirSync, mkdtempSync, writeFileSync } from "node:fs"
import { homedir, tmpdir } from "node:os"
import { dirname, join } from "node:path"
import { afterEach, describe, expect, it, vi } from "vitest"
import * as executable from "../executable"
import { harnessConnectionPaths } from "../paths"
import { findClineDesktopInstallation, makeClineConnector } from "./cline"

const touch = (file: string, isExecutable = false) => {
  mkdirSync(dirname(file), { recursive: true })
  writeFileSync(file, "")
  if (isExecutable) chmodSync(file, 0o755)
}

const restrictTo = (root: string) => {
  const real = executable.isExecutableFile
  vi.spyOn(executable, "isExecutableFile").mockImplementation((path, platform) =>
    path.startsWith(root) && real(path, platform),
  )
}

afterEach(() => {
  vi.restoreAllMocks()
})

describe("findClineDesktopInstallation", () => {
  it("detects Cline Windows desktop GUI binaries and prefers bundled cline-cli.exe sidecar", () => {
    const home = mkdtempSync(join(tmpdir(), "magnitude-cline-win-"))
    const localAppData = join(home, "AppData", "Local")
    const cargoGui = join(localAppData, "Cline", "cline-app.exe")
    touch(cargoGui)

    expect(
      findClineDesktopInstallation({ platform: "win32", environment: { LOCALAPPDATA: localAppData }, home }),
    ).toEqual({ executable: cargoGui, probeVersion: false })

    const productGui = join(localAppData, "Cline", "Cline.exe")
    touch(productGui)

    expect(
      findClineDesktopInstallation({ platform: "win32", environment: { LOCALAPPDATA: localAppData }, home }),
    ).toEqual({ executable: productGui, probeVersion: false })

    const sidecar = join(localAppData, "Cline", "cline-cli.exe")
    touch(sidecar)

    expect(
      findClineDesktopInstallation({ platform: "win32", environment: { LOCALAPPDATA: localAppData }, home }),
    ).toEqual({ executable: sidecar, probeVersion: true })
  })

  it("detects Cline Windows desktop installs across Programs, ProgramFiles, Beta/Nightly, and fallback LOCALAPPDATA", () => {
    const home = mkdtempSync(join(tmpdir(), "magnitude-cline-win-roots-"))
    const programFiles = join(home, "Program Files")
    const nightlyGui = join(programFiles, "Cline Nightly", "Cline.exe")
    touch(nightlyGui)

    expect(
      findClineDesktopInstallation({ platform: "win32", environment: { ProgramFiles: programFiles }, home }),
    ).toEqual({ executable: nightlyGui, probeVersion: false })

    const betaGui = join(home, "AppData", "Local", "Programs", "Cline Beta", "cline-app.exe")
    touch(betaGui)

    expect(
      findClineDesktopInstallation({ platform: "win32", environment: { ProgramFiles: programFiles }, home }),
    ).toEqual({ executable: betaGui, probeVersion: false })
  })

  it("detects Cline macOS app bundle GUI binaries and prefers cline-cli sidecar", () => {
    const home = mkdtempSync(join(tmpdir(), "magnitude-cline-mac-"))
    restrictTo(home)
    const productGui = join(home, "Applications", "Cline.app", "Contents", "MacOS", "Cline")
    touch(productGui, true)

    expect(
      findClineDesktopInstallation({ platform: "darwin", environment: {}, home }),
    ).toEqual({ executable: productGui, probeVersion: false })

    const cargoGui = join(home, "Applications", "Cline.app", "Contents", "MacOS", "cline-app")
    touch(cargoGui, true)

    expect(
      findClineDesktopInstallation({ platform: "darwin", environment: {}, home }),
    ).toEqual({ executable: cargoGui, probeVersion: false })

    const sidecar = join(home, "Applications", "Cline.app", "Contents", "MacOS", "cline-cli")
    touch(sidecar, true)

    expect(
      findClineDesktopInstallation({ platform: "darwin", environment: {}, home }),
    ).toEqual({ executable: sidecar, probeVersion: true })
  })

  it("detects Cline Linux packages and returns undefined when absent", () => {
    const home = mkdtempSync(join(tmpdir(), "magnitude-cline-linux-"))
    const present = new Set<string>()
    vi.spyOn(executable, "isExecutableFile").mockImplementation((path) => present.has(path))

    expect(findClineDesktopInstallation({ platform: "linux", environment: {}, home })).toBeUndefined()

    present.add("/usr/bin/cline-app")
    expect(findClineDesktopInstallation({ platform: "linux", environment: {}, home })).toEqual({
      executable: "/usr/bin/cline-app",
      probeVersion: false,
    })

    present.add("/usr/bin/cline-cli")
    expect(findClineDesktopInstallation({ platform: "linux", environment: {}, home })).toEqual({
      executable: "/usr/bin/cline-cli",
      probeVersion: true,
    })
  })
})

describe("makeClineConnector fallback detection", () => {
  it("returns Option.some when Cline Desktop is detected via fallback with an empty PATH", async () => {
    const home = mkdtempSync(join(tmpdir(), "magnitude-cline-detect-"))
    const expected = process.platform === "win32"
      ? join(process.env.LOCALAPPDATA?.trim() || join(homedir(), "AppData", "Local"), "Cline", "cline-cli.exe")
      : process.platform === "darwin"
        ? "/Applications/Cline.app/Contents/MacOS/cline-cli"
        : "/usr/bin/cline-cli"
    vi.spyOn(executable, "isExecutableFile").mockImplementation((path) => path === expected)

    const connector = makeClineConnector(harnessConnectionPaths(home))
    const detected = await Effect.runPromise(connector.detect("").pipe(Effect.provide(BunContext.layer)))

    expect(detected).toEqual(Option.some({ executable: expected }))
  })

  it("returns Option.none when neither PATH nor desktop fallback finds Cline", async () => {
    const home = mkdtempSync(join(tmpdir(), "magnitude-cline-absent-"))
    vi.spyOn(executable, "isExecutableFile").mockReturnValue(false)

    const connector = makeClineConnector(harnessConnectionPaths(home))
    const detected = await Effect.runPromise(connector.detect("").pipe(Effect.provide(BunContext.layer)))

    expect(detected).toEqual(Option.none())
  })
})

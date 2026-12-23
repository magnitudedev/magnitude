import { BunContext } from "@effect/platform-bun"
import { Effect, Option } from "effect"
import { chmodSync, mkdirSync, mkdtempSync, writeFileSync } from "node:fs"
import { homedir, tmpdir } from "node:os"
import { dirname, join } from "node:path"
import { afterEach, describe, expect, it, vi } from "vitest"
import * as executable from "../executable"
import { harnessConnectionPaths } from "../paths"
import { WINDOWS_UNINSTALL_REGISTRY_ROOTS } from "../windows-uninstall-registry"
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

  it("detects cline-cli.exe on searchPath and respects CLINE_DESKTOP_CLI_BIN / CLINE_BIN_PATH overrides", () => {
    const root = mkdtempSync(join(tmpdir(), "magnitude-cline-overrides-"))
    const binDir = join(root, "path-bin")
    const pathCli = join(binDir, "cline-cli.exe")
    const binOverride = join(root, "custom", "cline-bin.exe")
    const desktopOverride = join(root, "custom", "cline-desktop-cli.exe")
    touch(pathCli)
    touch(binOverride)
    touch(desktopOverride)

    const runRegQuery = vi.fn(() => undefined)

    expect(
      findClineDesktopInstallation({
        searchPath: binDir,
        platform: "win32",
        environment: { pathext: ".EXE;.CMD" },
        home: root,
        runRegQuery,
      }),
    ).toEqual({ executable: pathCli, probeVersion: true })
    expect(runRegQuery).not.toHaveBeenCalled()

    expect(
      findClineDesktopInstallation({
        searchPath: binDir,
        platform: "win32",
        environment: { cline_bin_path: binOverride },
        home: root,
        runRegQuery,
      }),
    ).toEqual({ executable: binOverride, probeVersion: true })
    expect(runRegQuery).not.toHaveBeenCalled()

    expect(
      findClineDesktopInstallation({
        searchPath: binDir,
        platform: "win32",
        environment: { CLINE_DESKTOP_CLI_BIN: desktopOverride, CLINE_BIN_PATH: binOverride },
        home: root,
        runRegQuery,
      }),
    ).toEqual({ executable: desktopOverride, probeVersion: true })
    expect(runRegQuery).not.toHaveBeenCalled()
  })

  it("detects Cline Dev, Cline Desktop, code-sidecar.exe, ProgramFiles(x86), and mixed-case Windows env vars", () => {
    const home = mkdtempSync(join(tmpdir(), "magnitude-cline-win-extra-"))
    const localAppData = join(home, "AppData", "Local")
    const programFilesX86 = join(home, "Program Files (x86)")
    const x86Desktop = join(programFilesX86, "Cline Desktop", "Cline.exe")
    touch(x86Desktop)

    const runRegQuery = vi.fn(() => undefined)

    expect(
      findClineDesktopInstallation({
        platform: "win32",
        environment: { LocalAppData: localAppData, "programfiles(x86)": programFilesX86 },
        home,
        runRegQuery,
      }),
    ).toEqual({ executable: x86Desktop, probeVersion: false })
    expect(runRegQuery).not.toHaveBeenCalled()

    const devSidecar = join(localAppData, "Cline Dev", "code-sidecar.exe")
    touch(devSidecar)

    expect(
      findClineDesktopInstallation({
        platform: "win32",
        environment: { LocalAppData: localAppData, "programfiles(x86)": programFilesX86 },
        home,
        runRegQuery,
      }),
    ).toEqual({ executable: devSidecar, probeVersion: true })
    expect(runRegQuery).not.toHaveBeenCalled()
  })

  it("falls back to Windows Uninstall Registry InstallLocation and DisplayIcon only when static/PATH miss", () => {
    const home = mkdtempSync(join(tmpdir(), "magnitude-cline-win-reg-"))
    const present = new Set<string>(["D:\\Cline\\Cline.exe", "E:\\Decline\\Cline.exe"])
    vi.spyOn(executable, "isExecutableFile").mockImplementation((path) => present.has(path))

    const runRegQuery = vi.fn((root: string) => {
      if (root === WINDOWS_UNINSTALL_REGISTRY_ROOTS[0]) {
        return [
          "HKEY_CURRENT_USER\\Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\Decline",
          "    DisplayName    REG_SZ    Decline",
          "    InstallLocation    REG_SZ    E:\\Decline",
          "",
          "HKEY_CURRENT_USER\\Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\Cline",
          "    DisplayName    REG_SZ    Cline",
          "    InstallLocation    REG_SZ    D:\\Cline",
        ].join("\r\n")
      }
      return undefined
    })

    expect(
      findClineDesktopInstallation({ platform: "win32", environment: {}, home, runRegQuery }),
    ).toEqual({ executable: "D:\\Cline\\Cline.exe", probeVersion: false })
    expect(runRegQuery).toHaveBeenCalledTimes(3)

    // Prefers bundled cline-cli.exe inside the registry InstallLocation
    present.add("D:\\Cline\\cline-cli.exe")
    expect(
      findClineDesktopInstallation({ platform: "win32", environment: {}, home, runRegQuery }),
    ).toEqual({ executable: "D:\\Cline\\cline-cli.exe", probeVersion: true })

    // Resolves DisplayIcon when InstallLocation is absent
    present.clear()
    present.add("F:\\CustomCline\\Cline.exe")
    const iconOnlyRunner = vi.fn((root: string) => {
      if (root === WINDOWS_UNINSTALL_REGISTRY_ROOTS[1]) {
        return [
          "HKEY_LOCAL_MACHINE\\Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\ClineDesktop",
          "    DisplayName    REG_SZ    Cline Desktop",
          "    DisplayIcon    REG_SZ    \"F:\\CustomCline\\Cline.exe\",0",
        ].join("\r\n")
      }
      return undefined
    })

    expect(
      findClineDesktopInstallation({ platform: "win32", environment: {}, home, runRegQuery: iconOnlyRunner }),
    ).toEqual({ executable: "F:\\CustomCline\\Cline.exe", probeVersion: false })
  })
})

describe("makeClineConnector fallback detection", () => {
  it("detects cline-cli on searchPath through connector.detect", async () => {
    const home = mkdtempSync(join(tmpdir(), "magnitude-cline-path-detect-"))
    const binDir = join(home, "bin")
    const cli = join(binDir, process.platform === "win32" ? "cline-cli.exe" : "cline-cli")
    touch(cli, true)

    const connector = makeClineConnector(harnessConnectionPaths(home))
    const detected = await Effect.runPromise(connector.detect(binDir).pipe(Effect.provide(BunContext.layer)))

    expect(detected).toEqual(Option.some({ executable: cli }))
  })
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

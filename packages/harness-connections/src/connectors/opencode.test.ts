import { BunContext } from "@effect/platform-bun"
import { Effect, Option } from "effect"
import { chmodSync, mkdirSync, mkdtempSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { dirname, join } from "node:path"
import { afterEach, describe, expect, it, vi } from "vitest"
import * as executable from "../executable"
import { harnessConnectionPaths } from "../paths"
import { WINDOWS_UNINSTALL_REGISTRY_ROOTS } from "../windows-uninstall-registry"
import { findOpenCodeDesktopInstallation, makeOpenCodeConnector } from "./opencode"

const touch = (file: string, executable = false) => {
  mkdirSync(dirname(file), { recursive: true })
  writeFileSync(file, "")
  if (executable) chmodSync(file, 0o755)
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

describe("findOpenCodeDesktopInstallation", () => {
  it("detects OpenCode Windows desktop app in LOCALAPPDATA without probing GUI --version", () => {
    const home = mkdtempSync(join(tmpdir(), "magnitude-opencode-win-"))
    const localAppData = join(home, "AppData", "Local")
    const gui = join(localAppData, "OpenCode", "OpenCode.exe")
    touch(gui)

    expect(
      findOpenCodeDesktopInstallation({ platform: "win32", environment: { LOCALAPPDATA: localAppData }, home }),
    ).toEqual({ executable: gui, probeVersion: false })
  })

  it("prefers bundled opencode-cli.exe sidecar over GUI OpenCode.exe on Windows", () => {
    const home = mkdtempSync(join(tmpdir(), "magnitude-opencode-win-sidecar-"))
    const localAppData = join(home, "AppData", "Local")
    const gui = join(localAppData, "OpenCode", "OpenCode.exe")
    const cli = join(localAppData, "OpenCode", "opencode-cli.exe")
    touch(gui)
    touch(cli)

    expect(
      findOpenCodeDesktopInstallation({ platform: "win32", environment: { LOCALAPPDATA: localAppData }, home }),
    ).toEqual({ executable: cli, probeVersion: true })
  })

  it("detects OpenCode Windows desktop app under Programs\\@opencode-aidesktop and ProgramFiles", () => {
    const home = mkdtempSync(join(tmpdir(), "magnitude-opencode-win-programs-"))
    const localAppData = join(home, "AppData", "Local")
    const programFiles = join(home, "Program Files")
    const programFilesGui = join(programFiles, "OpenCode", "OpenCode.exe")
    touch(programFilesGui)

    expect(
      findOpenCodeDesktopInstallation({
        platform: "win32",
        environment: { LOCALAPPDATA: localAppData, ProgramFiles: programFiles },
        home,
      }),
    ).toEqual({ executable: programFilesGui, probeVersion: false })

    const desktopGui = join(localAppData, "Programs", "@opencode-aidesktop", "OpenCode.exe")
    touch(desktopGui)

    expect(
      findOpenCodeDesktopInstallation({
        platform: "win32",
        environment: { LOCALAPPDATA: localAppData, ProgramFiles: programFiles },
        home,
      }),
    ).toEqual({ executable: desktopGui, probeVersion: false })
  })

  it("detects standalone ~/.opencode/bin/opencode.exe on Windows", () => {
    const home = mkdtempSync(join(tmpdir(), "magnitude-opencode-win-bin-"))
    const cli = join(home, ".opencode", "bin", "opencode.exe")
    touch(cli)

    expect(
      findOpenCodeDesktopInstallation({
        platform: "win32",
        environment: { LOCALAPPDATA: join(home, "AppData", "Local") },
        home,
      }),
    ).toEqual({ executable: cli, probeVersion: true })
  })

  it("detects OpenCode macOS app bundle sidecar and GUI fallback in ~/Applications", () => {
    const home = mkdtempSync(join(tmpdir(), "magnitude-opencode-mac-"))
    restrictTo(home)
    const gui = join(home, "Applications", "OpenCode.app", "Contents", "MacOS", "OpenCode")
    touch(gui, true)

    expect(
      findOpenCodeDesktopInstallation({ platform: "darwin", environment: {}, home }),
    ).toEqual({ executable: gui, probeVersion: false })

    const cli = join(home, "Applications", "OpenCode.app", "Contents", "MacOS", "opencode-cli")
    touch(cli, true)

    expect(
      findOpenCodeDesktopInstallation({ platform: "darwin", environment: {}, home }),
    ).toEqual({ executable: cli, probeVersion: true })
  })

  it("detects standalone ~/.opencode/bin/opencode on Linux and returns undefined when absent", () => {
    const home = mkdtempSync(join(tmpdir(), "magnitude-opencode-linux-"))
    restrictTo(home)
    expect(findOpenCodeDesktopInstallation({ platform: "linux", environment: {}, home })).toBeUndefined()

    const cli = join(home, ".opencode", "bin", "opencode")
    touch(cli, true)
    expect(findOpenCodeDesktopInstallation({ platform: "linux", environment: {}, home })).toEqual({
      executable: cli,
      probeVersion: true,
    })
  })

  it("detects OpenCode Windows Rune v2 installs under ai.opencode.desktop with opencode-desktop.exe", () => {
    const home = mkdtempSync(join(tmpdir(), "magnitude-opencode-win-rune-"))
    const localAppData = join(home, "AppData", "Local")
    const runeGui = join(localAppData, "ai.opencode.desktop", "opencode-desktop.exe")
    touch(runeGui)

    expect(
      findOpenCodeDesktopInstallation({ platform: "win32", environment: { LOCALAPPDATA: localAppData }, home }),
    ).toEqual({ executable: runeGui, probeVersion: false })

    const programsRuneGui = join(localAppData, "Programs", "ai.opencode.desktop", "opencode-desktop.exe")
    touch(programsRuneGui)

    expect(
      findOpenCodeDesktopInstallation({ platform: "win32", environment: { LOCALAPPDATA: localAppData }, home }),
    ).toEqual({ executable: programsRuneGui, probeVersion: false })
  })

  it("detects OpenCode Windows Electron installs under Programs\\@opencodedesktop and resources\\opencode-cli.exe", () => {
    const home = mkdtempSync(join(tmpdir(), "magnitude-opencode-win-electron-"))
    const localAppData = join(home, "AppData", "Local")
    const electronGui = join(localAppData, "Programs", "@opencodedesktop", "OpenCode.exe")
    touch(electronGui)

    expect(
      findOpenCodeDesktopInstallation({ platform: "win32", environment: { LOCALAPPDATA: localAppData }, home }),
    ).toEqual({ executable: electronGui, probeVersion: false })

    const resourcesCli = join(localAppData, "Programs", "@opencodedesktop", "resources", "opencode-cli.exe")
    touch(resourcesCli)

    expect(
      findOpenCodeDesktopInstallation({ platform: "win32", environment: { LOCALAPPDATA: localAppData }, home }),
    ).toEqual({ executable: resourcesCli, probeVersion: true })
  })

  it("detects OpenCode Windows Dev and Rune Beta variants", () => {
    const home = mkdtempSync(join(tmpdir(), "magnitude-opencode-win-variants-"))
    const localAppData = join(home, "AppData", "Local")
    const betaGui = join(localAppData, "OpenCode (Rune) Beta", "opencode-desktop.exe")
    touch(betaGui)

    expect(
      findOpenCodeDesktopInstallation({ platform: "win32", environment: { LOCALAPPDATA: localAppData }, home }),
    ).toEqual({ executable: betaGui, probeVersion: false })

    const devGui = join(localAppData, "Programs", "OpenCode Dev", "OpenCode Dev.exe")
    touch(devGui)

    expect(
      findOpenCodeDesktopInstallation({ platform: "win32", environment: { LOCALAPPDATA: localAppData }, home }),
    ).toEqual({ executable: devGui, probeVersion: false })
  })

  it("detects OpenCode macOS Dev/Rune bundles and Contents/Resources/opencode-cli sidecar", () => {
    const home = mkdtempSync(join(tmpdir(), "magnitude-opencode-mac-variants-"))
    restrictTo(home)
    const devGui = join(home, "Applications", "OpenCode Dev.app", "Contents", "MacOS", "OpenCode Dev")
    touch(devGui, true)

    expect(
      findOpenCodeDesktopInstallation({ platform: "darwin", environment: {}, home }),
    ).toEqual({ executable: devGui, probeVersion: false })

    const resourcesCli = join(home, "Applications", "OpenCode Dev.app", "Contents", "Resources", "opencode-cli")
    touch(resourcesCli, true)

    expect(
      findOpenCodeDesktopInstallation({ platform: "darwin", environment: {}, home }),
    ).toEqual({ executable: resourcesCli, probeVersion: true })
  })

  it("detects OpenCode Linux /usr/share sidecars and Rune/Dev GUI binaries", () => {
    const home = mkdtempSync(join(tmpdir(), "magnitude-opencode-linux-share-"))
    const present = new Set<string>(["/usr/bin/opencode-rune"])
    vi.spyOn(executable, "isExecutableFile").mockImplementation((path) => present.has(path))

    expect(findOpenCodeDesktopInstallation({ platform: "linux", environment: {}, home })).toEqual({
      executable: "/usr/bin/opencode-rune",
      probeVersion: false,
    })

    present.add("/usr/share/opencode/opencode-cli")
    expect(findOpenCodeDesktopInstallation({ platform: "linux", environment: {}, home })).toEqual({
      executable: "/usr/share/opencode/opencode-cli",
      probeVersion: true,
    })
  })

  it("detects opencode-cli / opencode-cli.exe on searchPath without querying the Windows registry", () => {
    const root = mkdtempSync(join(tmpdir(), "magnitude-opencode-path-cli-"))
    const binDir = join(root, "bin")
    const winCli = join(binDir, "opencode-cli.exe")
    touch(winCli)
    const runRegQuery = vi.fn(() => undefined)

    expect(
      findOpenCodeDesktopInstallation({
        searchPath: binDir,
        platform: "win32",
        environment: { pathext: ".EXE;.CMD" },
        home: root,
        runRegQuery,
      }),
    ).toEqual({ executable: winCli, probeVersion: true })
    expect(runRegQuery).not.toHaveBeenCalled()

    const posixCli = join(binDir, "opencode-cli")
    touch(posixCli, true)
    expect(
      findOpenCodeDesktopInstallation({
        searchPath: binDir,
        platform: "darwin",
        environment: {},
        home: root,
      }),
    ).toEqual({ executable: posixCli, probeVersion: true })
  })

  it("detects OpenCode Beta, ProgramFiles(x86), and mixed-case Windows env vars without registry lookup", () => {
    const home = mkdtempSync(join(tmpdir(), "magnitude-opencode-win-beta-x86-"))
    const localAppData = join(home, "AppData", "Local")
    const programFilesX86 = join(home, "Program Files (x86)")
    const x86Gui = join(programFilesX86, "OpenCode", "OpenCode.exe")
    touch(x86Gui)
    const runRegQuery = vi.fn(() => undefined)

    expect(
      findOpenCodeDesktopInstallation({
        platform: "win32",
        environment: { LocalAppData: localAppData, "PROGRAMFILES(X86)": programFilesX86 },
        home,
        runRegQuery,
      }),
    ).toEqual({ executable: x86Gui, probeVersion: false })
    expect(runRegQuery).not.toHaveBeenCalled()

    const betaGui = join(localAppData, "Programs", "OpenCode Beta", "OpenCode Beta.exe")
    touch(betaGui)

    expect(
      findOpenCodeDesktopInstallation({
        platform: "win32",
        environment: { LocalAppData: localAppData, "PROGRAMFILES(X86)": programFilesX86 },
        home,
        runRegQuery,
      }),
    ).toEqual({ executable: betaGui, probeVersion: false })
    expect(runRegQuery).not.toHaveBeenCalled()
  })

  it("falls back to Windows Uninstall Registry InstallLocation and DisplayIcon when static/PATH miss", () => {
    const home = mkdtempSync(join(tmpdir(), "magnitude-opencode-win-reg-"))
    const present = new Set<string>(["D:\\OpenCode\\OpenCode.exe", "E:\\OpenCodecs\\OpenCode.exe"])
    vi.spyOn(executable, "isExecutableFile").mockImplementation((path) => present.has(path))

    const runRegQuery = vi.fn((root: string) => {
      if (root === WINDOWS_UNINSTALL_REGISTRY_ROOTS[0]) {
        return [
          "HKEY_CURRENT_USER\\Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\OpenCodecs",
          "    DisplayName    REG_SZ    OpenCodecs",
          "    InstallLocation    REG_SZ    E:\\OpenCodecs",
          "",
          "HKEY_CURRENT_USER\\Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\OpenCode",
          "    DisplayName    REG_SZ    OpenCode",
          "    InstallLocation    REG_SZ    D:\\OpenCode",
        ].join("\r\n")
      }
      return undefined
    })

    expect(
      findOpenCodeDesktopInstallation({ platform: "win32", environment: {}, home, runRegQuery }),
    ).toEqual({ executable: "D:\\OpenCode\\OpenCode.exe", probeVersion: false })
    expect(runRegQuery).toHaveBeenCalledTimes(3)

    // Prefers resources\opencode-cli.exe inside the registry InstallLocation
    present.add("D:\\OpenCode\\resources\\opencode-cli.exe")
    expect(
      findOpenCodeDesktopInstallation({ platform: "win32", environment: {}, home, runRegQuery }),
    ).toEqual({ executable: "D:\\OpenCode\\resources\\opencode-cli.exe", probeVersion: true })

    // Resolves DisplayIcon when InstallLocation is absent
    present.clear()
    present.add("F:\\CustomOpenCode\\opencode-desktop.exe")
    const iconOnlyRunner = vi.fn((root: string) => {
      if (root === WINDOWS_UNINSTALL_REGISTRY_ROOTS[2]) {
        return [
          "HKEY_LOCAL_MACHINE\\Software\\WOW6432Node\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\ai.opencode.desktop",
          "    DisplayName    REG_SZ    OpenCode Beta",
          "    DisplayIcon    REG_SZ    \"F:\\CustomOpenCode\\opencode-desktop.exe\",0",
        ].join("\r\n")
      }
      return undefined
    })

    expect(
      findOpenCodeDesktopInstallation({ platform: "win32", environment: {}, home, runRegQuery: iconOnlyRunner }),
    ).toEqual({ executable: "F:\\CustomOpenCode\\opencode-desktop.exe", probeVersion: false })
  })
})

describe("makeOpenCodeConnector fallback detection", () => {
  it("detects opencode-cli on searchPath through connector.detect and probes its version", async () => {
    const home = mkdtempSync(join(tmpdir(), "magnitude-opencode-connector-path-"))
    const binDir = join(home, "bin")
    const cli = join(binDir, process.platform === "win32" ? "opencode-cli.cmd" : "opencode-cli")
    mkdirSync(dirname(cli), { recursive: true })
    writeFileSync(cli, process.platform === "win32" ? "@echo off\r\necho 1.2.3\r\n" : "#!/bin/sh\necho 1.2.3\n")
    if (process.platform !== "win32") chmodSync(cli, 0o755)

    const connector = makeOpenCodeConnector(harnessConnectionPaths(home))
    const detected = await Effect.runPromise(connector.detect(binDir).pipe(Effect.provide(BunContext.layer)))

    expect(Option.isSome(detected)).toBe(true)
    const installation = Option.getOrThrow(detected)
    expect(installation.version).toBe("1.2.3")
    expect(process.platform === "win32" ? installation.executable.toLowerCase() : installation.executable).toBe(
      process.platform === "win32" ? cli.toLowerCase() : cli,
    )
  })
})

import { chmodSync, mkdirSync, mkdtempSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { dirname, join } from "node:path"
import { afterEach, describe, expect, it, vi } from "vitest"
import * as executable from "../executable"
import { findOpenCodeDesktopInstallation } from "./opencode"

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
})

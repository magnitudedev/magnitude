import { afterEach, describe, expect, it, vi } from "vitest"
import {
  WINDOWS_UNINSTALL_REGISTRY_ROOTS,
  WINDOWS_UNINSTALL_REGISTRY_TTL_MS,
  findWindowsUninstallInstallations,
  parseUninstallDisplayIconPath,
  parseUninstallInstallLocation,
  parseWindowsUninstallOutput,
  queryWindowsUninstallEntries,
  resetWindowsUninstallRegistryCache,
} from "./windows-uninstall-registry"

afterEach(() => {
  resetWindowsUninstallRegistryCache()
  vi.restoreAllMocks()
})

describe("parseWindowsUninstallOutput", () => {
  it("parses HKCU, HKLM, and WOW6432Node uninstall subkeys and values", () => {
    const sample = [
      "",
      "HKEY_CURRENT_USER\\Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\Cline",
      "    DisplayName    REG_SZ    Cline",
      "    DisplayIcon    REG_SZ    D:\\Cline\\Cline.exe,0",
      "    InstallLocation    REG_SZ    D:\\Cline\\",
      "    Publisher    REG_SZ    Cline Bot Inc.",
      "",
      "HKEY_LOCAL_MACHINE\\Software\\WOW6432Node\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\ai.opencode.desktop",
      "    DisplayName    REG_SZ    OpenCode",
      "    DisplayIcon    REG_EXPAND_SZ    \"%LOCALAPPDATA%\\CustomOpenCode\\OpenCode.exe\",-1",
      "    InstallLocation    REG_SZ    ",
      "",
      "HKEY_LOCAL_MACHINE\\Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\EmptyKey",
      "    EstimatedSize    REG_DWORD    0x1234",
      "",
    ].join("\r\n")

    expect(parseWindowsUninstallOutput(sample)).toEqual([
      {
        keyPath: "HKEY_CURRENT_USER\\Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\Cline",
        subkeyName: "Cline",
        displayName: "Cline",
        displayIcon: "D:\\Cline\\Cline.exe,0",
        installLocation: "D:\\Cline\\",
        publisher: "Cline Bot Inc.",
      },
      {
        keyPath: "HKEY_LOCAL_MACHINE\\Software\\WOW6432Node\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\ai.opencode.desktop",
        subkeyName: "ai.opencode.desktop",
        displayName: "OpenCode",
        displayIcon: "\"%LOCALAPPDATA%\\CustomOpenCode\\OpenCode.exe\",-1",
      },
    ])
  })
})

describe("uninstall path parsing", () => {
  it("normalizes InstallLocation quotes, trailing slashes, and Windows env vars", () => {
    expect(parseUninstallInstallLocation("\"D:\\Cline\\\"", {})).toBe("D:\\Cline")
    expect(
      parseUninstallInstallLocation("%LocalAppData%\\Custom\\Cline\\", { LOCALAPPDATA: "C:\\Users\\Ada\\AppData\\Local" }),
    ).toBe("C:\\Users\\Ada\\AppData\\Local\\Custom\\Cline")
    expect(parseUninstallInstallLocation("   ", {})).toBeUndefined()
  })

  it("extracts DisplayIcon paths with quotes, icon indexes, and Windows env vars", () => {
    expect(parseUninstallDisplayIconPath("D:\\Cline\\Cline.exe,0", {})).toBe("D:\\Cline\\Cline.exe")
    expect(parseUninstallDisplayIconPath("\"D:\\My Apps\\Cline\\Cline.exe\",-101", {})).toBe("D:\\My Apps\\Cline\\Cline.exe")
    expect(
      parseUninstallDisplayIconPath("\"%ProgramFiles%\\OpenCode\\OpenCode.exe\",0", { PROGRAMFILES: "C:\\Program Files" }),
    ).toBe("C:\\Program Files\\OpenCode\\OpenCode.exe")
  })
})

describe("queryWindowsUninstallEntries", () => {
  it("never queries reg.exe on non-Windows platforms", () => {
    const runRegQuery = vi.fn(() => "")
    expect(queryWindowsUninstallEntries({ platform: "darwin", runRegQuery })).toEqual([])
    expect(queryWindowsUninstallEntries({ platform: "linux", runRegQuery })).toEqual([])
    expect(runRegQuery).not.toHaveBeenCalled()
  })

  it("caches results (including empty results) for the TTL and refreshes after expiry", () => {
    let clock = 1_000
    let version = 1
    const runRegQuery = vi.fn((root: string) => {
      if (root !== WINDOWS_UNINSTALL_REGISTRY_ROOTS[0]) return undefined
      if (version === 1) return ""
      return [
        "HKEY_CURRENT_USER\\Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\Cline",
        "    DisplayName    REG_SZ    Cline",
        "    InstallLocation    REG_SZ    D:\\Cline",
      ].join("\r\n")
    })

    // Initial empty result is cached across all 3 roots
    expect(queryWindowsUninstallEntries({ platform: "win32", runRegQuery, now: () => clock, useCache: true })).toEqual([])
    expect(runRegQuery).toHaveBeenCalledTimes(3)

    // Still cached within TTL even if underlying registry changes
    version = 2
    clock += WINDOWS_UNINSTALL_REGISTRY_TTL_MS - 1
    expect(queryWindowsUninstallEntries({ platform: "win32", runRegQuery, now: () => clock, useCache: true })).toEqual([])
    expect(runRegQuery).toHaveBeenCalledTimes(3)

    // Refreshes once TTL expires
    clock += 1
    const refreshed = queryWindowsUninstallEntries({ platform: "win32", runRegQuery, now: () => clock, useCache: true })
    expect(refreshed).toHaveLength(1)
    expect(refreshed[0]?.installLocation).toBe("D:\\Cline")
    expect(runRegQuery).toHaveBeenCalledTimes(6)
  })
})

describe("findWindowsUninstallInstallations", () => {
  it("deduplicates install roots across InstallLocation and DisplayIcon and excludes uninstaller icons", () => {
    const runRegQuery = vi.fn((root: string) => {
      if (root === WINDOWS_UNINSTALL_REGISTRY_ROOTS[0]) {
        return [
          "HKEY_CURRENT_USER\\Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\Cline",
          "    DisplayName    REG_SZ    Cline",
          "    InstallLocation    REG_SZ    D:\\Cline\\",
          "    DisplayIcon    REG_SZ    d:\\cline\\Cline.exe,0",
        ].join("\r\n")
      }
      if (root === WINDOWS_UNINSTALL_REGISTRY_ROOTS[2]) {
        return [
          "HKEY_LOCAL_MACHINE\\Software\\WOW6432Node\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\Cline2",
          "    DisplayName    REG_SZ    Cline Desktop",
          "    DisplayIcon    REG_SZ    \"E:\\Tools\\Cline\\uninstall.exe\",0",
        ].join("\r\n")
      }
      return undefined
    })

    const result = findWindowsUninstallInstallations(
      (entry) => entry.displayName?.startsWith("Cline") ?? false,
      { platform: "win32", runRegQuery },
    )

    expect(result).toEqual({
      installRoots: ["D:\\Cline", "E:\\Tools\\Cline"],
      displayIconExecutables: ["d:\\cline\\Cline.exe"],
    })
  })
})

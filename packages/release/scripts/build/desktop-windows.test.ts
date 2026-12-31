import { describe, expect, it } from "vitest"
import { Cause, ConfigProvider, Effect, Exit, Schema } from "effect"
import * as FileSystem from "@effect/platform/FileSystem"
import * as NodeContext from "@effect/platform-node/NodeContext"
import { readFileSync } from "node:fs"
import { join } from "node:path"
import { WindowsInstallerInput, WindowsPayloadPath, buildWindowsDesktopInstaller, renderWindowsInstaller, renderWindowsInstallationInventory } from "./desktop-windows"
const template = "@PAYLOAD_FILES@\n@REMOVE_FILES@\n@REMOVE_DIRECTORIES@"
const input: typeof WindowsInstallerInput.Encoded = {
  version: "1.2.3-alpha.1", revision: 36, files: ["Magnitude.exe", "resources/app.asar"],
}
describe("Windows installer file contract", () => {
  it.each(["../outside", "/absolute", "a//b", "a/./b", "C:/outside", "a\\b", "CON.txt", "x/LPT1", "file.", "file ", "a\nfile", "a:file"])('rejects unsafe name %j', path => {
    expect(Schema.decodeUnknownEither(WindowsPayloadPath)(path)._tag).toBe("Left")
  })
  it.each([
    ["a", "A"], ["a", "a/b"], ["Resources/a", "resources/b"], ["Uninstall Magnitude.exe"], ["Uninstall Magnitude.exe/child"],
    ["resources/installation-files.txt"], ["resources"],
  ])("rejects case/ownership collisions %j", async (...files) => {
    await expect(Effect.runPromise(renderWindowsInstaller(template, { ...input, files: files as [string, ...string[]] }))).rejects.toThrow()
  })
  it("uses one payload list for extraction and handle-relative removal", async () => {
    const result = await Effect.runPromise(renderWindowsInstaller(template, input))
    expect(result).toContain('File "/oname=app.asar" "payload\\resources\\app.asar"')
    expect(result).toContain('RemovePayload(w "resources\\app.asar", i 0)')
    expect(result).toContain('RemovePayload(w "resources", i 1)')
    expect(result).toContain('VIProductVersion "1.2.3.36"')
    expect(result).toContain('VIAddVersionKey "CompanyName" "Magnitude AI Inc."')
    expect(result).toContain('VIAddVersionKey "OriginalFilename" "magnitude-desktop-windows-x64-1.2.3-alpha.1.exe"')
    expect(result).toContain('!define MAGNITUDE_VERSION "1.2.3-alpha.1"')
    expect(result).toContain('!define MAGNITUDE_PUBLISHER "Magnitude AI Inc."')
    expect(result).not.toContain('Delete "$INSTDIR')
  })
  it("renders the ARM64 installer OriginalFilename when host is windows-arm64-msvc", async () => {
    const result = await Effect.runPromise(renderWindowsInstaller(template, { ...input, host: "windows-arm64-msvc" }))
    expect(result).toContain('VIAddVersionKey "OriginalFilename" "magnitude-desktop-windows-arm64-1.2.3-alpha.1.exe"')
  })
  it("records the exact owned payload and generated records with directories in removal order", async () => {
    const inventory = await Effect.runPromise(renderWindowsInstallationInventory({ ...input, files: ["Magnitude.exe", "resources/nested/model.txt"] }))
    expect(inventory.split("\n")).toEqual([
      "magnitude-installation-v1", input.version,
      "F\tMagnitude.exe", "F\tUninstall Magnitude.exe", "F\tresources\\installation-files.txt", "F\tresources\\nested\\model.txt",
      "D\tresources\\nested", "D\tresources", "",
    ])
  })
  it("escapes both NSIS quoting contexts and interpolation", async () => {
    const result = await Effect.runPromise(renderWindowsInstaller(template, { ...input, files: ["resources/O'Brien$.txt"] }))
    expect(result).toContain("O$\\'Brien$$.txt")
    expect(result).not.toContain("O'Brien$.txt")
  })
  it.each(["01.2.3", "1.2.3\n!system bad", "v1.2.3", "65536.2.3"])("rejects invalid native release version %j", async version => {
    await expect(Effect.runPromise(renderWindowsInstaller(template, { ...input, version }))).rejects.toThrow()
  })
  it("refuses missing or duplicated template sections", async () => {
    await expect(Effect.runPromise(renderWindowsInstaller(template + "@REMOVE_FILES@", input))).rejects.toThrow()
    await expect(Effect.runPromise(renderWindowsInstaller("@PAYLOAD_FILES@", input))).rejects.toThrow()
  })
})

describe("Windows installer link registration", () => {
  const script = Effect.runSync(renderWindowsInstaller(readFileSync(join(import.meta.dirname, "../../resources/windows/desktop.nsi"), "utf8"), input))
  const install = script.slice(script.indexOf('Section "Magnitude"'), script.indexOf("SectionEnd"))
  const uninstall = script.slice(script.indexOf('Section "Uninstall"'))
  it("registers no magnitude:// handler, and removes an earlier version's only while it names this installation", () => {
    expect(script).not.toContain('WriteRegStr HKCU "${PROTOCOLKEY}"')
    const registration = install.slice(install.indexOf("installed:"))
    expect(registration).toContain(`\${If} $9 == '"$INSTDIR\\Magnitude.exe" "%1"'\n    DeleteRegKey HKCU "\${PROTOCOLKEY}"`)
    expect(uninstall).not.toContain("PROTOCOLKEY")
  })
})

describe("Windows installer stage", () => {
  const installerTemplate = readFileSync(join(import.meta.dirname, "../../resources/windows/desktop.nsi"), "utf8")
  // Windows checkouts can use CRLF while the expected installer text uses LF.
  const normalizeNewlines = (text: string) => text.replace(/\r\n/g, "\n")
  const renderLocalizedScript = (source: string) => normalizeNewlines(Effect.runSync(renderWindowsInstaller(source, input)))
  const localizedScript = renderLocalizedScript(installerTemplate)
  it("keeps localized installer output identical for LF and CRLF template checkouts", () => {
    const lfTemplate = normalizeNewlines(installerTemplate)
    expect(renderLocalizedScript(lfTemplate.replace(/\n/g, "\r\n"))).toBe(renderLocalizedScript(lfTemplate))
  })
  const english = new Map([...localizedScript.matchAll(/^LangString (\w+) \$\{LANG_ENGLISH\} "([^"]*)"$/gm)].map(match => [match[1]!, match[2]!]))
  const korean = new Map([...localizedScript.matchAll(/^LangString (\w+) \$\{LANG_KOREAN\} "([^"]*)"$/gm)].map(match => [match[1]!, match[2]!]))
  // Check the same English branch contents as before localization, not just the catalog declarations.
  const script = localizedScript.replace(/\$\((\w+)\)/g, (ref, id: string) => english.get(id) ?? ref)
  it("ships complete English and Korean installer messages with identical runtime variables", () => {
    expect(localizedScript).toContain('!insertmacro MUI_LANGUAGE "English"\n!insertmacro MUI_LANGUAGE "Korean"')
    expect([...korean.keys()]).toEqual([...english.keys()])
    expect(english.size).toBe(35)
    const variables = (value: string) => [...value.matchAll(/\$(?:ExitCode|INSTDIR|[0-9]|\\[rn])/g)].map(match => match[0]).sort()
    for (const [id, original] of english) {
      const localized = korean.get(id)!
      expect(localized, id).toMatch(/[가-힣]/)
      expect(localized, id).not.toContain("\uFFFD")
      expect(variables(localized), id).toEqual(variables(original))
      expect(localizedScript, id).toContain("$(" + id + ")")
    }
  })
  const install = script.slice(script.indexOf('Section "Magnitude"'), script.indexOf("SectionEnd"))
  it("checks native architecture unconditionally before acquiring ownership", () => {
    const onInit = script.slice(script.indexOf("Function .onInit"), script.indexOf("FunctionEnd", script.indexOf("Function .onInit")))
    const archCheck = onInit.indexOf('::CheckNativeArchitecture(w "${TARGET_ARCH}")')
    const lease = onInit.indexOf("!insertmacro Lease")
    expect(archCheck).toBeGreaterThan(-1)
    expect(lease).toBeGreaterThan(archCheck)
    expect(onInit.slice(0, archCheck)).not.toContain('${If} "${TARGET_ARCH}" == "arm64"')
    expect(onInit).toContain("Download the Windows ARM64 installer instead.")
    expect(onInit).toContain("Download the Windows x64 installer instead.")
  })
  it("checks free disk space before creating a stage and preserves custom exit codes on failure", () => {
    const check = install.indexOf('::CheckDiskSpace(w "$INSTDIR", i $0)')
    const stage = install.indexOf("::CreateStage(")
    expect(check).toBeGreaterThan(-1)
    expect(stage).toBeGreaterThan(check)
    const onInstFailed = script.slice(script.indexOf("Function .onInstFailed"), script.indexOf("FunctionEnd", script.indexOf("Function .onInstFailed")))
    expect(onInstFailed).toContain("SetErrorLevel $ExitCode")
  })
  it("logs installer steps and maps distinct diagnostic exit codes across failure branches", () => {
    expect(script).toContain('::LogInstallEvent(w "$INSTDIR", w "${MAGNITUDE_VERSION}", w "${STEP}", i ${CODE})')
    expect(script).toContain('::GetLastInstallDetail(w .r7, i 512)')
    expect(script).toContain('::ResolveRegisteredInstallLocation(w "${REGKEY}", w .r8, i 1024)')
    expect(script).toContain('::RetireStaleRegistration(w "${REGKEY}", w "$SMPROGRAMS\\Magnitude.lnk")')
    expect(script).toContain('!insertmacro LogStep "InstallStart" 0')
    expect(script).toContain('!insertmacro LogStep "InstallSucceeded" 0')
    expect(script).toContain('!insertmacro FailStep "ValidateOwnedInstallation" $0 $ExitCode')
    expect(script).toContain('!insertmacro LogStep "HoldOwnership" $0')
    expect(script).toContain('!insertmacro LogStep "AcquireRemovalExecutable" $0')
    expect(script).toContain("StrCpy $ExitCode 13")
    expect(script).toContain("StrCpy $ExitCode 50")
    expect(script).toContain("StrCpy $ExitCode 80")
  })
  it("branches Lease failure dialogs by error code and always appends diagnostic detail", () => {
    const lease = script.slice(script.indexOf("!macro Lease"), script.indexOf("!macroend", script.indexOf("!macro Lease")))
    expect(lease).toContain('!insertmacro LogStep "HoldOwnership" $0')
    expect(lease).toContain("!insertmacro FormatDetail $6")
    const lockBranch = lease.slice(lease.indexOf("${If} $0 == 32"), lease.indexOf("${ElseIf} $0 == 5"))
    const accessBranch = lease.slice(lease.indexOf("${ElseIf} $0 == 5"), lease.indexOf("${Else}"))
    const fallbackBranch = lease.slice(lease.indexOf("${Else}"))
    expect(lockBranch).toContain("Close Magnitude using Quit from its tray menu")
    expect(lockBranch).toContain("(code $0).$6")
    expect(accessBranch).not.toContain("Close Magnitude using Quit from its tray menu")
    expect(accessBranch).toContain("Windows denied access to Magnitude's state folder (code $0).")
    expect(accessBranch).toContain(".$6")
    expect(fallbackBranch).not.toContain("Close Magnitude using Quit from its tray menu")
    expect(fallbackBranch).toContain("Installation access could not be acquired (code $0).")
    expect(fallbackBranch).toContain(".$6")
  })
  it("removes the stage after a fresh install moves the payload out", () => {
    const fresh = install.slice(install.indexOf('::CommitStage(w "$INSTDIR")'))
    expect(fresh.slice(0, fresh.indexOf("ClearErrors"))).toContain("Call CleanupStage")
  })
  it("removes the stage after a committed update, and keeps it while previous files remain for a retry", () => {
    const finish = install.slice(install.indexOf("FinishReplacement"), install.indexOf("Goto installed"))
    expect(finish).toMatch(/\$\{If\} \$0 != 0[^]*StrCpy \$Stage ""\s*\$\{Else\}\s*Call CleanupStage\s*\$\{EndIf\}/)
  })
  it("keeps the stage through an update over an installed version until the previous files are retired", () => {
    const update = install.slice(install.indexOf('${If} $PreviousVersion != ""'), install.indexOf('::CommitStage(w "$INSTDIR")'))
    const begin = update.indexOf("::BeginReplacement(")
    const finish = update.indexOf("::FinishReplacement(")
    expect(begin).toBeGreaterThan(-1)
    expect(finish).toBeGreaterThan(begin)
    expect(update.indexOf("Call CleanupStage")).toBeGreaterThan(finish)
    expect(update.match(/Call CleanupStage/g)).toHaveLength(1)
  })
  it("restores the previous installation before an update failure clears the stage", () => {
    const failure = install.slice(install.indexOf("replacementRegistrationFailed:"), install.indexOf("registrationFailed:", install.indexOf("replacementRegistrationFailed:") + 1))
    expect(failure.indexOf("::RollbackReplacement(")).toBeGreaterThan(-1)
    expect(failure.indexOf("Call CleanupStage")).toBeGreaterThan(failure.indexOf("::RollbackReplacement("))
  })
  it("sets MUI installer/uninstaller icons, DPI awareness, and DisplayIcon on both fresh install and upgrade", () => {
    expect(script).toContain("ManifestDPIAware true")
    expect(script).toContain('!define MUI_ICON "Magnitude.ico"')
    expect(script).toContain('!define MUI_UNICON "Magnitude.ico"')
    expect(script).not.toMatch(/^\s*(Icon|UninstallIcon)\s+/m)
    const update = install.slice(install.indexOf('${If} $PreviousVersion != ""'), install.indexOf('::CommitStage(w "$INSTDIR")'))
    const fresh = install.slice(install.indexOf('::CommitStage(w "$INSTDIR")'), install.indexOf("replacementRegistrationFailed:"))
    expect(update).toContain('WriteRegStr HKCU "${REGKEY}" "DisplayIcon" "$INSTDIR\\Magnitude.exe,0"')
    expect(update.indexOf('"DisplayIcon"')).toBeLessThan(update.indexOf('"DisplayVersion"'))
    expect(fresh).toContain('WriteRegStr HKCU "${REGKEY}" "DisplayIcon" "$INSTDIR\\Magnitude.exe,0"')
  })
})

describe("Windows installer source boundary", () => {
  it.each(["redirected payload", "x64 helper"] as const)("rejects %s before compiler execution", async scenario => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const fixture = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-installer-input-" })
      const app = join(fixture, "app")
      yield* fs.makeDirectory(join(app, "resources"), { recursive: true })
      for (const name of ["Magnitude.exe", "resources/app.asar", "resources/magnitude.exe", "resources/magnitude-launcher.exe", "resources/magnitude-service.exe", "resources/desktop-host.node", "resources/Magnitude-LICENSE.txt"]) {
        yield* fs.writeFileString(join(app, name), "fixture")
      }
      const guard = join(fixture, "guard.dll")
      const bytes = new Uint8Array(96)
      const header = new DataView(bytes.buffer)
      header.setUint16(0, 0x5a4d, true)
      header.setUint32(60, 64, true)
      header.setUint32(64, 0x4550, true)
      header.setUint16(68, 0x8664, true)
      header.setUint16(86, 0x2000, true)
      yield* fs.writeFile(guard, bytes)
      if (scenario === "redirected payload") {
        const outside = join(fixture, "outside.txt")
        yield* fs.writeFileString(outside, "outside payload")
        yield* fs.symlink(outside, join(app, "redirected.txt"))
      }
      const output = join(fixture, "output")
      const result = yield* Effect.exit(buildWindowsDesktopInstaller({
        app, guard, makensis: join(fixture, "compiler-must-not-run"), output, version: "1.2.3", revision: 1,
      }))
      expect(Exit.isFailure(result)).toBe(true)
      if (Exit.isFailure(result)) expect(Cause.pretty(result.cause)).toContain(scenario === "redirected payload" ? "redirected path" : "x86 PE DLL")
      expect(yield* fs.exists(output)).toBe(false)
      if (scenario === "redirected payload") expect(yield* fs.readFileString(join(fixture, "outside.txt"))).toBe("outside payload")
    })).pipe(Effect.provide(NodeContext.layer), Effect.withConfigProvider(ConfigProvider.fromMap(new Map([
      ["MAGNITUDE_WINDOWS_DISTRIBUTION", "artifact-signing"],
    ])))))
  })
})

import { FetchHttpClient } from "@effect/platform"
import * as FileSystem from "@effect/platform/FileSystem"
import { BunContext } from "@effect/platform-bun"
import { HarnessIdSchema, ProviderModelIdSchema, ReasoningEffortSchema } from "@magnitudedev/sdk"
import { BunSqliteDriverLayer } from "@magnitudedev/storage/sqlite/bun"
import { Effect, Option } from "effect"
import { chmodSync, mkdirSync, mkdtempSync, writeFileSync } from "node:fs"
import { homedir, tmpdir } from "node:os"
import { dirname, join } from "node:path"
import { parseDocument } from "yaml"
import { afterEach, describe, expect, it, vi } from "vitest"
import * as executable from "../executable"
import { harnessConnectionPaths } from "../paths"
import { hermesLocalModelId, hermesProviderConfig, makeHarnessConnectionService } from "../service"
import { findHermesDesktopInstallation, makeHermesConnector } from "./hermes"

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

describe("findHermesDesktopInstallation", () => {
  it("detects Hermes Desktop macOS Hermes Agent.app GUI and prefers bundled agent-payload CLI", () => {
    const home = mkdtempSync(join(tmpdir(), "magnitude-hermes-mac-"))
    restrictTo(home)
    const gui = join(home, "Applications", "Hermes Agent.app", "Contents", "MacOS", "Hermes Agent")
    touch(gui, true)

    expect(
      findHermesDesktopInstallation({ platform: "darwin", environment: {}, home }),
    ).toEqual({ executable: gui, probeVersion: false })

    const bundledCli = join(home, "Applications", "Hermes Agent.app", "Contents", "Resources", "agent-payload", "bin", "hermes")
    touch(bundledCli, true)

    expect(
      findHermesDesktopInstallation({ platform: "darwin", environment: {}, home }),
    ).toEqual({ executable: bundledCli, probeVersion: true })
  })

  it("detects macOS source-built Hermes.app, Canary bundles, and ~/.local/bin or HERMES_HOME launchers, while ignoring Hermes Light", () => {
    const home = mkdtempSync(join(tmpdir(), "magnitude-hermes-mac-variants-"))
    restrictTo(home)

    const lightGui = join(home, "Applications", "Hermes Light.app", "Contents", "MacOS", "Hermes Light")
    touch(lightGui, true)
    expect(findHermesDesktopInstallation({ platform: "darwin", environment: {}, home })).toBeUndefined()

    const canaryGui = join(home, "Applications", "Hermes Agent Canary.app", "Contents", "MacOS", "Hermes Agent Canary")
    touch(canaryGui, true)
    expect(findHermesDesktopInstallation({ platform: "darwin", environment: {}, home })).toEqual({
      executable: canaryGui,
      probeVersion: false,
    })

    const sourceGui = join(home, "Applications", "Hermes.app", "Contents", "MacOS", "Hermes")
    touch(sourceGui, true)
    expect(findHermesDesktopInstallation({ platform: "darwin", environment: {}, home })).toEqual({
      executable: sourceGui,
      probeVersion: false,
    })

    const customHome = join(home, "custom-hermes")
    const customCli = join(customHome, "bin", "hermes")
    touch(customCli, true)
    expect(findHermesDesktopInstallation({ platform: "darwin", environment: {}, home, hermesHome: customHome })).toEqual({
      executable: customCli,
      probeVersion: true,
    })

    const localBin = join(home, ".local", "bin", "hermes")
    touch(localBin, true)
    expect(findHermesDesktopInstallation({ platform: "darwin", environment: {}, home })).toEqual({
      executable: localBin,
      probeVersion: true,
    })
  })

  it("detects Hermes Desktop Windows MSIX AppExecutionAliases (Store & Sideload), source unpacked GUI, and CLI launchers", () => {
    const home = mkdtempSync(join(tmpdir(), "magnitude-hermes-win-"))
    const localAppData = join(home, "AppData", "Local")

    const unpackedGui = join(localAppData, "hermes", "hermes-agent", "apps", "desktop", "release", "win-unpacked", "Hermes.exe")
    touch(unpackedGui)
    expect(
      findHermesDesktopInstallation({ platform: "win32", environment: { LOCALAPPDATA: localAppData }, home }),
    ).toEqual({ executable: unpackedGui, probeVersion: false })

    const storeScopedAlias = join(localAppData, "Microsoft", "WindowsApps", "NousResearchInc.HermesAgent_8wekyb3d8bbwe", "hermes.exe")
    touch(storeScopedAlias)
    expect(
      findHermesDesktopInstallation({ platform: "win32", environment: { LOCALAPPDATA: localAppData }, home }),
    ).toEqual({ executable: storeScopedAlias, probeVersion: true })

    const topLevelAlias = join(localAppData, "Microsoft", "WindowsApps", "hermes.exe")
    touch(topLevelAlias)
    expect(
      findHermesDesktopInstallation({ platform: "win32", environment: { LOCALAPPDATA: localAppData }, home }),
    ).toEqual({ executable: topLevelAlias, probeVersion: true })

    const cliCmd = join(localAppData, "hermes", "bin", "hermes.cmd")
    touch(cliCmd)
    expect(
      findHermesDesktopInstallation({ platform: "win32", environment: { LOCALAPPDATA: localAppData }, home }),
    ).toEqual({ executable: cliCmd, probeVersion: true })
  })

  it("detects Windows sideload MSIX canary aliases, legacy ~/.hermes/bin, and Electron install roots", () => {
    const home = mkdtempSync(join(tmpdir(), "magnitude-hermes-win-variants-"))
    const localAppData = join(home, "AppData", "Local")
    const programFiles = join(home, "Program Files")

    const electronGui = join(programFiles, "Hermes Agent", "Hermes Agent.exe")
    touch(electronGui)
    expect(
      findHermesDesktopInstallation({ platform: "win32", environment: { LOCALAPPDATA: localAppData, ProgramFiles: programFiles }, home }),
    ).toEqual({ executable: electronGui, probeVersion: false })

    const sideloadCanary = join(localAppData, "Microsoft", "WindowsApps", "NousResearch.HermesBundledCanary_1234567890abc", "hermes-canary.exe")
    touch(sideloadCanary)
    expect(
      findHermesDesktopInstallation({ platform: "win32", environment: { LOCALAPPDATA: localAppData, ProgramFiles: programFiles }, home }),
    ).toEqual({ executable: sideloadCanary, probeVersion: true })

    const legacyCli = join(home, ".hermes", "bin", "hermes.exe")
    touch(legacyCli)
    expect(
      findHermesDesktopInstallation({ platform: "win32", environment: { LOCALAPPDATA: localAppData, ProgramFiles: programFiles }, home }),
    ).toEqual({ executable: legacyCli, probeVersion: true })
  })

  it("detects Linux Hermes Desktop unpacked AppImage payloads (ignoring partial extractions), ~/.local/bin, and /opt packages", () => {
    const home = mkdtempSync(join(tmpdir(), "magnitude-hermes-linux-"))
    restrictTo(home)
    expect(findHermesDesktopInstallation({ platform: "linux", environment: {}, home })).toBeUndefined()

    const partialPayload = join(home, ".local", "share", "hermes", "bundles", ".partial-123", "agent-payload", "bin", "hermes")
    touch(partialPayload, true)
    expect(findHermesDesktopInstallation({ platform: "linux", environment: {}, home })).toBeUndefined()

    const unpackedPayload = join(home, ".local", "share", "hermes", "bundles", "1.0.8-abc123456789-20261220", "agent-payload", "bin", "hermes")
    touch(unpackedPayload, true)
    expect(findHermesDesktopInstallation({ platform: "linux", environment: {}, home })).toEqual({
      executable: unpackedPayload,
      probeVersion: true,
    })

    const localBin = join(home, ".local", "bin", "hermes")
    touch(localBin, true)
    expect(findHermesDesktopInstallation({ platform: "linux", environment: {}, home })).toEqual({
      executable: localBin,
      probeVersion: true,
    })

    const present = new Set<string>(["/opt/Hermes Agent/Hermes Agent"])
    vi.spyOn(executable, "isExecutableFile").mockImplementation((path) => present.has(path))
    expect(findHermesDesktopInstallation({ platform: "linux", environment: {}, home })).toEqual({
      executable: "/opt/Hermes Agent/Hermes Agent",
      probeVersion: false,
    })
  })
})

describe("makeHermesConnector fallback detection and connection", () => {
  it("detects Hermes Desktop via fallback when PATH is empty and connects/disconnects config.yaml end-to-end", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const home = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-hermes-detect-" })
      const expected = process.platform === "win32"
        ? join(process.env.LOCALAPPDATA?.trim() || join(homedir(), "AppData", "Local"), "Microsoft", "WindowsApps", "hermes.exe")
        : process.platform === "darwin"
          ? "/Applications/Hermes Agent.app/Contents/Resources/agent-payload/bin/hermes"
          : join(homedir(), ".local", "bin", "hermes")
      vi.spyOn(executable, "isExecutableFile").mockImplementation((path) => path === expected)

      const paths = harnessConnectionPaths(home)
      const connector = makeHermesConnector(paths)
      const detected = yield* connector.detect("")
      expect(detected).toEqual(Option.some({ executable: expected }))

      const modelId = ProviderModelIdSchema.make("local/qwen-3")
      const high = ReasoningEffortSchema.make("high")
      const testModels = [{
        id: modelId,
        name: "Qwen 3",
        description: "Test local model",
        contextWindow: 32_768,
        maxOutputTokens: 16_384,
        capabilities: {
          vision: false,
          tools: true,
          structuredOutput: true,
          reasoning: { supported: true, efforts: [high], defaultEffort: high },
        },
      }] as const

      yield* fs.makeDirectory(dirname(paths.hermes), { recursive: true })
      yield* fs.writeFileString(paths.hermes, "model:\n  provider: openrouter\n  default: anthropic/claude-sonnet-4\n")

      const service = yield* makeHarnessConnectionService({
        paths,
        detect: (candidate) => candidate.detect(""),
        resolveModels: Effect.succeed(testModels),
        installStartup: Effect.void,
      })

      const listed = yield* service.list
      expect(listed.find((entry) => entry.id === "hermes")).toMatchObject({
        id: "hermes",
        availability: "Installed",
        selectable: true,
        connected: false,
      })

      yield* service.connect(HarnessIdSchema.make("hermes"), { model: Option.some(modelId), installSkill: true })
      const connectedYaml = parseDocument(yield* fs.readFileString(paths.hermes)).toJS()
      expect(connectedYaml).toMatchObject({
        providers: { magnitude: hermesProviderConfig(testModels) },
        model: { provider: "custom:magnitude", default: hermesLocalModelId(modelId) },
        agent: { reasoning_overrides: { [hermesLocalModelId(modelId)]: "high" } },
      })

      const inspected = yield* service.inspect
      expect(inspected.find((entry) => entry.id === "hermes")).toMatchObject({
        id: "hermes",
        installed: true,
        inspection: { _tag: "Connected" },
      })

      yield* service.disconnect(HarnessIdSchema.make("hermes"))
      const restoredYaml = parseDocument(yield* fs.readFileString(paths.hermes)).toJS()
      expect(restoredYaml).toEqual({
        model: { provider: "openrouter", default: "anthropic/claude-sonnet-4" },
      })
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })

  it("returns Option.none when neither PATH nor desktop fallback finds Hermes", async () => {
    const home = mkdtempSync(join(tmpdir(), "magnitude-hermes-absent-"))
    vi.spyOn(executable, "isExecutableFile").mockReturnValue(false)

    const connector = makeHermesConnector(harnessConnectionPaths(home))
    const detected = await Effect.runPromise(connector.detect("").pipe(Effect.provide(BunContext.layer)))

    expect(detected).toEqual(Option.none())
  })
})

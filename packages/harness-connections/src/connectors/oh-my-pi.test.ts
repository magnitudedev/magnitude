import { FetchHttpClient } from "@effect/platform"
import * as FileSystem from "@effect/platform/FileSystem"
import { BunContext } from "@effect/platform-bun"
import { HarnessIdSchema, ProviderModelIdSchema, ReasoningEffortSchema } from "@magnitudedev/sdk"
import { BunSqliteDriverLayer } from "@magnitudedev/storage/sqlite/bun"
import { Effect, Option } from "effect"
import { chmodSync, mkdirSync, mkdtempSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { delimiter, dirname, join } from "node:path"
import { parseDocument } from "yaml"
import { afterEach, describe, expect, it, vi } from "vitest"
import * as executable from "../executable"
import { harnessConnectionPaths } from "../paths"
import { makeHarnessConnectionService, ohMyPiProviderConfig } from "../service"
import { findOhMyPiInstallation, makeOhMyPiConnector } from "./oh-my-pi"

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

describe("findOhMyPiInstallation", () => {
  it("detects Windows release binaries on PATH with host-architecture precedence and falls back to installer locations", () => {
    const root = mkdtempSync(join(tmpdir(), "magnitude-omp-win-"))
    restrictTo(root)
    const home = join(root, "home")
    const localAppData = join(home, "AppData", "Local")
    const customInstallDir = join(root, "custom-install")
    const firstPathDir = join(root, "tools-a")
    const secondPathDir = join(root, "tools-b")
    const searchPath = `${firstPathDir};${secondPathDir}`

    expect(
      findOhMyPiInstallation({ platform: "win32", arch: "x64", searchPath, environment: { LOCALAPPDATA: localAppData }, home }),
    ).toBeUndefined()

    // Official Windows installer default (%LOCALAPPDATA%\omp\omp.exe)
    const defaultInstall = join(localAppData, "omp", "omp.exe")
    touch(defaultInstall)
    expect(
      findOhMyPiInstallation({ platform: "win32", arch: "x64", searchPath, environment: { LOCALAPPDATA: localAppData }, home }),
    ).toEqual({ executable: defaultInstall, probeVersion: true })

    // Explicit PI_INSTALL_DIR takes precedence over %LOCALAPPDATA%\omp
    const customInstall = join(customInstallDir, "omp.exe")
    touch(customInstall)
    expect(
      findOhMyPiInstallation({
        platform: "win32",
        arch: "x64",
        searchPath,
        environment: { LOCALAPPDATA: localAppData, PI_INSTALL_DIR: customInstallDir },
        home,
      }),
    ).toEqual({ executable: customInstall, probeVersion: true })

    // Standalone release binary on PATH takes precedence over non-PATH fallback directories
    const arm64Binary = join(firstPathDir, "omp-windows-arm64.exe")
    touch(arm64Binary)
    expect(
      findOhMyPiInstallation({
        platform: "win32",
        arch: "x64",
        searchPath,
        environment: { LOCALAPPDATA: localAppData, PI_INSTALL_DIR: customInstallDir },
        home,
      }),
    ).toEqual({ executable: arm64Binary, probeVersion: true })

    // Native architecture binary wins over non-native architecture binary on PATH
    const x64Binary = join(secondPathDir, "omp-windows-x64.exe")
    touch(x64Binary)
    expect(
      findOhMyPiInstallation({ platform: "win32", arch: "x64", searchPath, environment: { LOCALAPPDATA: localAppData }, home }),
    ).toEqual({ executable: x64Binary, probeVersion: true })
    expect(
      findOhMyPiInstallation({ platform: "win32", arch: "arm64", searchPath, environment: { LOCALAPPDATA: localAppData }, home }),
    ).toEqual({ executable: arm64Binary, probeVersion: true })
  })

  it("ignores directories named like release binaries and non-matching platform binaries", () => {
    const root = mkdtempSync(join(tmpdir(), "magnitude-omp-filter-"))
    restrictTo(root)
    const home = join(root, "home")
    const binDir = join(root, "bin")

    mkdirSync(join(binDir, "omp-windows-x64.exe"), { recursive: true })
    touch(join(binDir, "omp-darwin-arm64"), true)
    expect(
      findOhMyPiInstallation({ platform: "win32", arch: "x64", searchPath: binDir, environment: {}, home }),
    ).toBeUndefined()
  })

  it("detects macOS release binaries on PATH and ~/.local/bin or PI_INSTALL_DIR installer targets", () => {
    const root = mkdtempSync(join(tmpdir(), "magnitude-omp-mac-"))
    restrictTo(root)
    const home = join(root, "home")
    const binDir = join(root, "bin")
    const customInstallDir = join(root, "custom-install")

    const localBin = join(home, ".local", "bin", "omp")
    touch(localBin, true)
    expect(
      findOhMyPiInstallation({ platform: "darwin", arch: "arm64", searchPath: binDir, environment: {}, home }),
    ).toEqual({ executable: localBin, probeVersion: true })

    const customBin = join(customInstallDir, "omp")
    touch(customBin, true)
    expect(
      findOhMyPiInstallation({
        platform: "darwin",
        arch: "arm64",
        searchPath: binDir,
        environment: { PI_INSTALL_DIR: customInstallDir },
        home,
      }),
    ).toEqual({ executable: customBin, probeVersion: true })

    // Non-executable POSIX file is ignored until chmod +x
    const darwinArm64 = join(binDir, "omp-darwin-arm64")
    touch(darwinArm64, false)
    if (process.platform !== "win32") {
      expect(
        findOhMyPiInstallation({ platform: "darwin", arch: "arm64", searchPath: binDir, environment: {}, home }),
      ).toEqual({ executable: localBin, probeVersion: true })
    }

    chmodSync(darwinArm64, 0o755)
    expect(
      findOhMyPiInstallation({ platform: "darwin", arch: "arm64", searchPath: binDir, environment: {}, home }),
    ).toEqual({ executable: darwinArm64, probeVersion: true })
  })

  it("detects Linux glibc and musl release binaries on PATH with host-architecture precedence", () => {
    const root = mkdtempSync(join(tmpdir(), "magnitude-omp-linux-"))
    restrictTo(root)
    const home = join(root, "home")
    const binDir = join(root, "bin")

    const muslX64 = join(binDir, "omp-linux-musl-x64")
    touch(muslX64, true)
    expect(
      findOhMyPiInstallation({ platform: "linux", arch: "x64", searchPath: binDir, environment: {}, home }),
    ).toEqual({ executable: muslX64, probeVersion: true })

    const glibcX64 = join(binDir, "omp-linux-x64")
    touch(glibcX64, true)
    expect(
      findOhMyPiInstallation({ platform: "linux", arch: "x64", searchPath: binDir, environment: {}, home }),
    ).toEqual({ executable: glibcX64, probeVersion: true })

    const muslArm64 = join(binDir, "omp-linux-musl-arm64")
    touch(muslArm64, true)
    expect(
      findOhMyPiInstallation({ platform: "linux", arch: "arm64", searchPath: binDir, environment: {}, home }),
    ).toEqual({ executable: muslArm64, probeVersion: true })
  })
})

describe("makeOhMyPiConnector detection and end-to-end connection", () => {
  it("detects a standalone release binary on PATH, prefers canonical omp when present, and connects/disconnects end-to-end", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const fs = yield* FileSystem.FileSystem
      const root = yield* fs.makeTempDirectoryScoped({ prefix: "magnitude-omp-e2e-" })
      restrictTo(root)
      const home = join(root, "home")
      const binDir = join(root, "bin")
      const releaseBinaryName = process.platform === "win32"
        ? (process.arch === "arm64" ? "omp-windows-arm64.exe" : "omp-windows-x64.exe")
        : process.platform === "darwin"
          ? (process.arch === "x64" ? "omp-darwin-x64" : "omp-darwin-arm64")
          : (process.arch === "arm64" ? "omp-linux-arm64" : "omp-linux-x64")
      const releaseBinary = join(binDir, releaseBinaryName)
      touch(releaseBinary, process.platform !== "win32")

      const paths = harnessConnectionPaths(home)
      const connector = makeOhMyPiConnector(paths)
      const detectedRelease = yield* connector.detect(binDir)
      expect(detectedRelease).toEqual(Option.some({ executable: releaseBinary }))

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

      yield* fs.makeDirectory(dirname(paths.ompSettings), { recursive: true })
      yield* fs.writeFileString(paths.ompSettings, "modelRoles:\n  default: anthropic/claude-sonnet-4\n")

      const service = yield* makeHarnessConnectionService({
        paths,
        detect: (candidate) => candidate.detect(binDir),
        resolveModels: Effect.succeed(testModels),
        installStartup: Effect.void,
      })

      const listed = yield* service.list
      expect(listed.find((entry) => entry.id === "oh-my-pi")).toMatchObject({
        id: "oh-my-pi",
        availability: "Installed",
        selectable: true,
        connected: false,
      })

      yield* service.connect(HarnessIdSchema.make("oh-my-pi"), { model: Option.some(modelId), installSkill: true })
      const connectedModelsYaml = parseDocument(yield* fs.readFileString(paths.ompModels)).toJS()
      expect(connectedModelsYaml).toMatchObject({
        providers: { magnitude: ohMyPiProviderConfig(testModels) },
      })
      const connectedSettingsYaml = parseDocument(yield* fs.readFileString(paths.ompSettings)).toJS()
      expect(connectedSettingsYaml).toMatchObject({
        modelRoles: { default: `magnitude/${modelId}` },
      })

      const inspected = yield* service.inspect
      expect(inspected.find((entry) => entry.id === "oh-my-pi")).toMatchObject({
        id: "oh-my-pi",
        installed: true,
        inspection: { _tag: "Connected" },
      })

      yield* service.disconnect(HarnessIdSchema.make("oh-my-pi"))
      const restoredSettingsYaml = parseDocument(yield* fs.readFileString(paths.ompSettings)).toJS()
      expect(restoredSettingsYaml).toEqual({
        modelRoles: { default: "anthropic/claude-sonnet-4" },
      })
      const disconnectedModelsYaml = parseDocument(yield* fs.readFileString(paths.ompModels)).toJS()
      expect(disconnectedModelsYaml).toEqual({})

      // Canonical omp takes precedence over a standalone release binary when both are on PATH
      const secondDir = join(root, "bin-canonical")
      const canonicalBinary = join(secondDir, process.platform === "win32" ? "omp.exe" : "omp")
      touch(canonicalBinary, process.platform !== "win32")
      const detectedCanonical = yield* connector.detect(`${binDir}${delimiter}${secondDir}`)
      expect(detectedCanonical).toEqual(Option.some({ executable: canonicalBinary }))
    }).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))
  })

  it("returns Option.none when neither PATH nor fallback locations contain Oh My Pi", async () => {
    const home = mkdtempSync(join(tmpdir(), "magnitude-omp-absent-"))
    vi.spyOn(executable, "isExecutableFile").mockReturnValue(false)

    const connector = makeOhMyPiConnector(harnessConnectionPaths(home))
    const detected = await Effect.runPromise(connector.detect("").pipe(Effect.provide(BunContext.layer)))

    expect(detected).toEqual(Option.none())
  })
})

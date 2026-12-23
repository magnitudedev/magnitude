import { BunFileSystem } from "@effect/platform-bun"
import { Effect, Option } from "effect"
import { afterEach, beforeEach, describe, expect, it } from "vitest"
import { mkdtemp, mkdir, realpath, rm, symlink, writeFile } from "node:fs/promises"
import { join } from "node:path"
import { tmpdir } from "node:os"
import {
  defaultModelStoreRoot,
  isPathInsideDirectory,
  modelStoreInsideInstallationMessage,
  resolveInstallationDirectory,
  resolveModelStoreLocation,
  resolveUsableModelStoreLocation,
  selectModelStorePath,
  suggestSafeModelStorePath,
} from "./model-storage"

describe("model store selection", () => {
  it("defaults to <dataDir>/models", () => {
    const selection = selectModelStorePath("/data", Option.none())
    expect(selection).toEqual({ path: join("/data", "models"), source: "Default", warning: Option.none() })
    expect(defaultModelStoreRoot("/data")).toBe(join("/data", "models"))
  })

  it("uses an absolute configured path", () => {
    const selection = selectModelStorePath("/data", Option.some("/Volumes/SSD/Models/"))
    expect(selection.source).toBe("Configured")
    expect(selection.path).toBe(join("/Volumes/SSD/Models/"))
    expect(selection.warning).toEqual(Option.none())
  })

  it("falls back with a warning for relative or blank values", () => {
    for (const value of ["models", "./models", "   ", ""]) {
      const selection = selectModelStorePath("/data", Option.some(value))
      expect(selection.source).toBe("Default")
      expect(selection.path).toBe(join("/data", "models"))
      expect(Option.isSome(selection.warning)).toBe(true)
    }
  })
})

describe("model store resolution", () => {
  let dataDir: string
  const resolve = (configured: Option.Option<string>) =>
    Effect.runPromise(resolveModelStoreLocation(dataDir, configured).pipe(Effect.provide(BunFileSystem.layer)))

  beforeEach(async () => {
    dataDir = await realpath(await mkdtemp(join(tmpdir(), "magnitude-model-store-")))
  })
  afterEach(async () => {
    await rm(dataDir, { recursive: true, force: true })
  })

  it("keeps a missing directory as-is so the engine can create it", async () => {
    const location = await resolve(Option.none())
    expect(location).toEqual({ path: join(dataDir, "models"), root: join(dataDir, "models"), source: "Default", warning: Option.none() })
    const target = join(dataDir, "elsewhere")
    const configured = await resolve(Option.some(target))
    expect(configured).toEqual({ path: target, root: target, source: "Configured", warning: Option.none() })
  })

  it("resolves a symlinked default store to its real directory", async () => {
    const real = join(dataDir, "external")
    await mkdir(real)
    await symlink(real, join(dataDir, "models"))
    const location = await resolve(Option.none())
    expect(location.source).toBe("Default")
    expect(location.path).toBe(join(dataDir, "models"))
    expect(location.root).toBe(real)
  })

  it("resolves a symlinked configured store to its real directory", async () => {
    const real = join(dataDir, "external")
    const link = join(dataDir, "link")
    await mkdir(real)
    await symlink(real, link)
    const location = await resolve(Option.some(link))
    expect(location).toEqual({ path: link, root: real, source: "Configured", warning: Option.none() })
  })

  it("falls back to the default when the configured path is a file", async () => {
    const file = join(dataDir, "not-a-directory")
    await writeFile(file, "x")
    const location = await resolve(Option.some(file))
    expect(location.source).toBe("Default")
    expect(location.root).toBe(join(dataDir, "models"))
    expect(Option.isSome(location.warning)).toBe(true)
  })

  it("starts with the default when the configured folder cannot be written", async () => {
    const locked = join(dataDir, "locked")
    await mkdir(locked, { mode: 0o500 })
    const location = await Effect.runPromise(resolveUsableModelStoreLocation(dataDir, Option.some(locked)).pipe(Effect.provide(BunFileSystem.layer)))
    expect(location.source).toBe("Default")
    expect(location.root).toBe(join(dataDir, "models"))
    expect(Option.getOrThrow(location.warning)).toContain("can't write")
  })

  it("starts with a configured folder it can write to", async () => {
    const target = join(dataDir, "elsewhere")
    const location = await Effect.runPromise(resolveUsableModelStoreLocation(dataDir, Option.some(target)).pipe(Effect.provide(BunFileSystem.layer)))
    expect(location).toEqual({ path: target, root: target, source: "Configured", warning: Option.none() })
  })

  it("falls back to the default for a relative configured path", async () => {
    const location = await resolve(Option.some("models"))
    expect(location.source).toBe("Default")
    expect(location.root).toBe(join(dataDir, "models"))
    expect(Option.isSome(location.warning)).toBe(true)
  })

  it("keeps an existing configured folder inside the installation directory usable while surfacing an update warning", async () => {
    const installDir = join(dataDir, "Magnitude")
    const inside = join(installDir, "models")
    await mkdir(inside, { recursive: true })
    const location = await Effect.runPromise(
      resolveUsableModelStoreLocation(dataDir, Option.some(inside), Option.some(installDir)).pipe(Effect.provide(BunFileSystem.layer)),
    )
    expect(location.source).toBe("Configured")
    expect(location.path).toBe(inside)
    expect(location.root).toBe(inside)
    expect(Option.getOrThrow(location.warning)).toContain("blocks application updates")
  })
})

describe("installation directory containment", () => {
  it("detects equal and nested paths case-insensitively on Windows and ignores sibling prefixes", () => {
    expect(isPathInsideDirectory("D:\\Magnitude", "D:\\Magnitude", "win32")).toBe(true)
    expect(isPathInsideDirectory("d:\\magnitude\\models\\", "D:\\Magnitude", "win32")).toBe(true)
    expect(isPathInsideDirectory("\\\\?\\D:\\Magnitude\\models", "D:\\Magnitude", "win32")).toBe(true)
    expect(isPathInsideDirectory("D:\\MagnitudeModels", "D:\\Magnitude", "win32")).toBe(false)
    expect(isPathInsideDirectory("D:\\", "D:\\Magnitude", "win32")).toBe(false)
    expect(isPathInsideDirectory("/Applications/Magnitude.app/Contents/models", "/Applications/Magnitude.app", "darwin")).toBe(true)
    expect(isPathInsideDirectory("/Applications/MagnitudeModels", "/Applications/Magnitude.app", "darwin")).toBe(false)
  })

  it("infers managed installation roots from Windows, macOS, and Linux installed executables", () => {
    expect(resolveInstallationDirectory("D:\\Magnitude\\resources\\magnitude-service.exe", "win32")).toEqual(Option.some("D:\\Magnitude"))
    expect(resolveInstallationDirectory("C:\\Users\\a\\AppData\\Local\\Programs\\Magnitude\\Magnitude.exe", "win32")).toEqual(
      Option.some("C:\\Users\\a\\AppData\\Local\\Programs\\Magnitude"),
    )
    expect(resolveInstallationDirectory("C:\\Users\\a\\.magnitude\\cli\\0.3.47\\magnitude-service.exe", "win32")).toEqual(
      Option.some("C:\\Users\\a\\.magnitude\\cli"),
    )
    expect(resolveInstallationDirectory("/Applications/Magnitude.app/Contents/Resources/magnitude-service", "darwin")).toEqual(
      Option.some("/Applications/Magnitude.app"),
    )
    expect(resolveInstallationDirectory("/opt/Magnitude/resources/magnitude-service", "linux")).toEqual(Option.some("/opt/Magnitude"))
    expect(resolveInstallationDirectory("/usr/local/bin/bun", "darwin")).toEqual(Option.none())
  })

  it("suggests a sibling folder outside the installation directory", () => {
    expect(suggestSafeModelStorePath("D:\\Magnitude", "win32")).toBe("D:\\MagnitudeModels")
    expect(modelStoreInsideInstallationMessage("D:\\Magnitude", "win32")).toContain("D:\\MagnitudeModels")
  })
})

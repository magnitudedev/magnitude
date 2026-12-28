import { execFileSync } from "node:child_process"
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, utimesSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { dirname, join, resolve } from "node:path"
import { fileURLToPath } from "node:url"
import { afterEach, describe, expect, it } from "vitest"
import { nativeHostArtifacts, nativeHostNeedsBuild } from "./dev"

const REPO_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "..")
const temporaryRoots: string[] = []

const makeTempRepo = () => {
  const root = mkdtempSync(join(tmpdir(), "magnitude-dev-script-"))
  temporaryRoots.push(root)
  mkdirSync(join(root, "packages/daemon-management/native/vendor"), { recursive: true })
  mkdirSync(join(root, "packages/daemon-management/scripts"), { recursive: true })
  writeFileSync(join(root, "packages/daemon-management/native/desktop-host.c"), "// native")
  writeFileSync(join(root, "packages/daemon-management/scripts/build-native.ts"), "// build")
  return root
}

const touch = (file: string, seconds: number) => {
  mkdirSync(dirname(file), { recursive: true })
  writeFileSync(file, "artifact")
  utimesSync(file, seconds, seconds)
}

afterEach(() => {
  for (const root of temporaryRoots.splice(0)) rmSync(root, { recursive: true, force: true })
})

describe("dev script native host freshness", () => {
  it("lists the expected platform-specific artifacts", () => {
    expect(nativeHostArtifacts("/repo", "linux", "x64")).toEqual([
      "/repo/packages/daemon-management/dist/native/linux-x64/desktop-host.node",
      "/repo/packages/daemon-management/dist/native/linux-x64/magnitude-command",
    ])
    expect(nativeHostArtifacts("/repo", "darwin", "arm64")).toEqual([
      "/repo/packages/daemon-management/dist/native/darwin-arm64/desktop-host.node",
      "/repo/packages/daemon-management/dist/native/darwin-arm64/magnitude-command",
      "/repo/packages/daemon-management/dist/native/darwin-arm64/magnitude-extract",
    ])
    expect(nativeHostArtifacts("/repo", "win32", "x64")).toEqual([
      "/repo/packages/daemon-management/dist/native/win32-x64/desktop-host.node",
      "/repo/packages/daemon-management/dist/native/win32-x64/magnitude-launcher.exe",
    ])
  })

  it("requires a build when any native host artifact is missing", () => {
    const root = makeTempRepo()
    expect(nativeHostNeedsBuild(root, "linux", "x64")).toBe(true)

    touch(join(root, "packages/daemon-management/dist/native/linux-x64/desktop-host.node"), 2000)
    expect(nativeHostNeedsBuild(root, "linux", "x64")).toBe(true)
  })

  it("skips rebuilding when all native host artifacts are newer than sources and build script", () => {
    const root = makeTempRepo()
    utimesSync(join(root, "packages/daemon-management/native/desktop-host.c"), 1000, 1000)
    utimesSync(join(root, "packages/daemon-management/scripts/build-native.ts"), 1000, 1000)
    for (const artifact of nativeHostArtifacts(root, "linux", "x64")) touch(artifact, 2000)

    expect(nativeHostNeedsBuild(root, "linux", "x64")).toBe(false)
  })

  it("rebuilds when a native source file or build-native.ts is newer than the outputs", () => {
    const root = makeTempRepo()
    utimesSync(join(root, "packages/daemon-management/native/desktop-host.c"), 1000, 1000)
    utimesSync(join(root, "packages/daemon-management/scripts/build-native.ts"), 1000, 1000)
    for (const artifact of nativeHostArtifacts(root, "linux", "x64")) touch(artifact, 2000)
    expect(nativeHostNeedsBuild(root, "linux", "x64")).toBe(false)

    touch(join(root, "packages/daemon-management/native/vendor/header.h"), 3000)
    expect(nativeHostNeedsBuild(root, "linux", "x64")).toBe(true)

    for (const artifact of nativeHostArtifacts(root, "linux", "x64")) touch(artifact, 4000)
    expect(nativeHostNeedsBuild(root, "linux", "x64")).toBe(false)

    utimesSync(join(root, "packages/daemon-management/scripts/build-native.ts"), 5000, 5000)
    expect(nativeHostNeedsBuild(root, "linux", "x64")).toBe(true)
  })
})

describe("repository submodule metadata", () => {
  it("tracks no orphaned gitlink entries missing from .gitmodules", () => {
    const staged = execFileSync("git", ["ls-files", "--stage"], { cwd: REPO_ROOT, encoding: "utf8" })
    const gitlinks = staged
      .split(/\r?\n/)
      .filter((line) => line.startsWith("160000 "))
      .map((line) => line.split("\t")[1]!)

    const gitmodulesPath = join(REPO_ROOT, ".gitmodules")
    const gitmodules = existsSync(gitmodulesPath) ? readFileSync(gitmodulesPath, "utf8") : ""
    for (const path of gitlinks) {
      expect(gitmodules).toContain(`path = ${path}`)
    }
  })
})

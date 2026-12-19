import { CommandExecutor, FileSystem } from "@effect/platform"
import { NodeContext } from "@effect/platform-node"
import { Effect, Layer, Option, Stream } from "effect"
import { execFileSync } from "node:child_process"
import { chmod, mkdir, mkdtemp, readdir, readFile, readlink, rm, symlink, writeFile } from "node:fs/promises"
import { tmpdir } from "node:os"
import { join, win32 } from "node:path"
import { afterEach, describe, expect, it } from "vitest"
import {
  installStandaloneArchive,
  readStandaloneCurrent,
  StandaloneCodeVerifier,
  standaloneReleaseFiles,
  switchStandaloneCurrent,
  unsignedStandaloneCode,
  type StandaloneFileOps,
} from "./standalone-installation"

const roots: string[] = []
afterEach(async () => { await Promise.all(roots.splice(0).map(root => rm(root, { recursive: true, force: true }))) })

const workspace = async () => {
  const root = await mkdtemp(join(tmpdir(), "magnitude-standalone-"))
  roots.push(root)
  return root
}

const errno = (code: string, message = `${code}: operation failed`) =>
  Object.assign(new Error(message), { code })

const releaseArchive = async (root: string, version: string, extra: Record<string, string> = {}, magnitudeScript?: string) => {
  const source = join(root, `source-${version}-${Math.random().toString(36).slice(2, 8)}`)
  await mkdir(source)
  const files: Record<string, string> = {
    magnitude: magnitudeScript ?? `#!/bin/sh\necho ${version}\n`,
    "magnitude-service": "service",
    "desktop-host.node": "addon",
    "magnitude-command": "command",
    "update-configuration.json": "{}",
    "update-trust.json": "{}",
    LICENSE: "license",
    ...extra,
  }
  for (const [name, content] of Object.entries(files)) await writeFile(join(source, name), content)
  await chmod(join(source, "magnitude"), 0o755)
  const archive = join(root, `magnitude-cli-only-${version}-${Math.random().toString(36).slice(2, 8)}.tar.gz`)
  execFileSync("tar", ["-czf", archive, "-C", source, ...Object.keys(files)])
  return archive
}

const run = <A, E>(effect: Effect.Effect<A, E, any>) => Effect.runPromise(effect.pipe(
  Effect.provideService(StandaloneCodeVerifier, unsignedStandaloneCode), Effect.provide(NodeContext.layer)) as Effect.Effect<A, E, never>)

/** Creates an isolated fake Windows environment so `platform: "win32"` standalone swaps can be tested deterministically on any host OS. */
const makeWindowsHarness = (options: {
  readonly root?: string
  readonly version?: string
  readonly keep?: string
  readonly existingTarget?: boolean
  readonly onRename?: (from: string, to: string, attempt: number) => Promise<void> | void
  readonly onRm?: (path: string, attempt: number) => Promise<void> | void
} = {}) => {
  const root = options.root ?? "C:\\Users\\test\\.magnitude\\cli"
  const version = options.version ?? "0.3.30"
  const keep = options.keep ?? "0.3.29"
  const staging = win32.join(root, `.staging-${version}`)
  const target = win32.join(root, version)
  const releaseFiles = standaloneReleaseFiles("win32").required
  const files = new Map<string, string>()
  const existingDirs = new Set<string>([root, win32.join(root, keep)])
  if (options.existingTarget) existingDirs.add(target)

  let renameAttempts = 0
  const rmAttempts = new Map<string, number>()
  const removedPaths: string[] = []
  const commandsRun: string[] = []

  const fakeFs = FileSystem.makeNoop({
    makeDirectory: (path) => Effect.sync(() => {
      existingDirs.add(path)
      if (path === staging) {
        for (const name of releaseFiles) files.set(win32.join(staging, name), "binary")
      }
    }),
    exists: (path) => Effect.sync(() => files.has(path) || existingDirs.has(path)),
    writeFileString: (path, data) => Effect.sync(() => { files.set(path, data) }),
    readFileString: (path) => Effect.sync(() => files.get(path) ?? ""),
  })

  const fakeExecutor = CommandExecutor.makeExecutor((command) => {
    const flat = command._tag === "StandardCommand" ? command : undefined
    const label = flat ? `${flat.command} ${flat.args.join(" ")}` : "piped"
    commandsRun.push(label)
    const isVersionCheck = flat !== undefined && flat.args.includes("--version")
    const stdoutBytes = new TextEncoder().encode(isVersionCheck ? `${version}\n` : "")
    return Effect.succeed({
      [CommandExecutor.ProcessTypeId]: CommandExecutor.ProcessTypeId,
      pid: CommandExecutor.ProcessId(1234),
      exitCode: Effect.succeed(CommandExecutor.ExitCode(0)),
      isRunning: Effect.succeed(false),
      kill: () => Effect.void,
      stdin: undefined as never,
      stdout: Stream.make(stdoutBytes),
      stderr: Stream.empty,
      toJSON: () => ({}),
      toString: () => label,
      [Symbol.for("effect/Inspectable")]: () => ({}),
    } as unknown as CommandExecutor.Process)
  })

  const fileOps: StandaloneFileOps = {
    retryDelays: ["1 millis", "1 millis", "1 millis"],
    readdir: async (dir) => {
      if (dir === staging) return [...releaseFiles]
      if (dir === root) {
        const names = new Set<string>()
        for (const d of existingDirs) {
          if (win32.dirname(d) === root) names.add(win32.basename(d))
        }
        for (const f of files.keys()) {
          if (win32.dirname(f) === root) names.add(win32.basename(f))
        }
        return [...names]
      }
      return []
    },
    lstat: async () => ({ isFile: () => true }),
    rename: async (from, to) => {
      renameAttempts++
      if (options.onRename) await options.onRename(from, to, renameAttempts)
      if (existingDirs.has(from)) {
        existingDirs.delete(from)
        existingDirs.add(to)
      }
      if (files.has(from)) {
        const content = files.get(from)!
        files.delete(from)
        files.set(to, content)
      }
    },
    rm: async (path) => {
      const count = (rmAttempts.get(path) ?? 0) + 1
      rmAttempts.set(path, count)
      removedPaths.push(path)
      if (options.onRm) await options.onRm(path, count)
      existingDirs.delete(path)
      files.delete(path)
    },
  }

  const layer = Layer.mergeAll(
    Layer.succeed(FileSystem.FileSystem, fakeFs),
    Layer.succeed(CommandExecutor.CommandExecutor, fakeExecutor),
    Layer.succeed(StandaloneCodeVerifier, unsignedStandaloneCode),
  )

  return {
    root,
    version,
    keep,
    staging,
    target,
    files,
    existingDirs,
    fileOps,
    commandsRun,
    removedPaths,
    getRenameAttempts: () => renameAttempts,
    getRmAttempts: (path: string) => rmAttempts.get(path) ?? 0,
    run: <A, E>(effect: Effect.Effect<A, E, any>) =>
      Effect.runPromise(effect.pipe(Effect.provide(layer)) as Effect.Effect<A, E, never>),
  }
}

describe.skipIf(process.platform === "win32")("standalone installation", () => {
  it("installs beside the running version, switches current and keeps only the two versions", async () => {
    const root = await workspace()
    const installation = join(root, "cli")
    await mkdir(join(installation, "1.0.0"), { recursive: true })
    await mkdir(join(installation, "0.9.0"), { recursive: true })
    await symlink("1.0.0", join(installation, "current"))
    const archive = await releaseArchive(root, "1.1.0")
    const executable = await run(installStandaloneArchive({ root: installation, archive, version: "1.1.0", keep: "1.0.0", platform: "linux", environment: {} }))
    expect(executable).toBe(join(installation, "1.1.0", "magnitude"))
    expect(await readlink(join(installation, "current"))).toBe("1.1.0")
    expect((await readdir(installation)).sort()).toEqual(["1.0.0", "1.1.0", "current"])
    expect(await run(readStandaloneCurrent(installation, "linux"))).toEqual(Option.some("1.1.0"))
  })

  it("refuses a release whose command reports another version, cleans up staging, and leaves current alone", async () => {
    const root = await workspace()
    const installation = join(root, "cli")
    await mkdir(join(installation, "1.0.0"), { recursive: true })
    await symlink("1.0.0", join(installation, "current"))
    const archive = await releaseArchive(root, "1.0.5")
    const result = await run(Effect.either(installStandaloneArchive({ root: installation, archive, version: "1.1.0", keep: "1.0.0", platform: "linux", environment: {} })))
    expect(result._tag).toBe("Left")
    expect(await readlink(join(installation, "current"))).toBe("1.0.0")
    expect((await readdir(installation)).sort()).toEqual(["1.0.0", "current"])
  })

  it("refuses unexpected entries and cleans up staging", async () => {
    const root = await workspace()
    const installation = join(root, "cli")
    await mkdir(installation, { recursive: true })
    const archive = await releaseArchive(root, "1.1.0", { "extra.sh": "unexpected" })
    const result = await run(Effect.either(installStandaloneArchive({ root: installation, archive, version: "1.1.0", keep: "1.0.0", platform: "linux", environment: {} })))
    expect(result._tag).toBe("Left")
    expect(await run(readStandaloneCurrent(installation, "linux"))).toEqual(Option.none())
    expect(await readdir(installation)).toEqual([])
  })

  it("waits for the staged version check process to exit cleanly even after stdout closes", async () => {
    const root = await workspace()
    const installation = join(root, "cli")
    const exitedMarker = join(root, "child-exited")
    await mkdir(join(installation, "1.0.0"), { recursive: true })
    await symlink("1.0.0", join(installation, "current"))
    // Close stdout immediately after printing version, then sleep briefly before writing marker and exiting.
    const script = `#!/bin/sh\necho 1.1.0\nexec 1>&-\nsleep 0.15\nprintf done > "${exitedMarker}"\n`
    const archive = await releaseArchive(root, "1.1.0", {}, script)
    let markerSeenBeforeRename = false
    const { rename: realRename } = await import("node:fs/promises")
    const executable = await run(installStandaloneArchive({
      root: installation,
      archive,
      version: "1.1.0",
      keep: "1.0.0",
      platform: "linux",
      environment: {},
      fileOps: {
        rename: async (from, to) => {
          if (from.includes(".staging-1.1.0")) {
            markerSeenBeforeRename = (await readFile(exitedMarker, "utf8").catch(() => "")) === "done"
          }
          await realRename(from, to)
        },
      },
    }))
    expect(executable).toBe(join(installation, "1.1.0", "magnitude"))
    expect(markerSeenBeforeRename).toBe(true)
  })

  it("refuses a staged command that exits non-zero even after printing the expected version", async () => {
    const root = await workspace()
    const installation = join(root, "cli")
    await mkdir(installation, { recursive: true })
    const archive = await releaseArchive(root, "1.1.0", {}, "#!/bin/sh\necho 1.1.0\nexit 1\n")
    const result = await run(Effect.either(installStandaloneArchive({ root: installation, archive, version: "1.1.0", keep: "1.0.0", platform: "linux", environment: {} })))
    expect(result._tag).toBe("Left")
    if (result._tag === "Left") expect(result.left.message).toBe("The updated command did not start.")
  })

  it("replaces an existing target directory when installing a non-running version", async () => {
    const root = await workspace()
    const installation = join(root, "cli")
    await mkdir(join(installation, "1.0.0"), { recursive: true })
    await mkdir(join(installation, "1.1.0"), { recursive: true })
    await writeFile(join(installation, "1.1.0", "stale"), "old")
    await symlink("1.0.0", join(installation, "current"))
    const archive = await releaseArchive(root, "1.1.0")
    await run(installStandaloneArchive({ root: installation, archive, version: "1.1.0", keep: "1.0.0", platform: "linux", environment: {} }))
    expect((await readdir(join(installation, "1.1.0"))).includes("stale")).toBe(false)
  })

  it("refuses cleanly when target already exists and matches the running version", async () => {
    const root = await workspace()
    const installation = join(root, "cli")
    await mkdir(join(installation, "1.0.0"), { recursive: true })
    await symlink("1.0.0", join(installation, "current"))
    const archive = await releaseArchive(root, "1.0.0")
    const result = await run(Effect.either(installStandaloneArchive({ root: installation, archive, version: "1.0.0", keep: "1.0.0", platform: "linux", environment: {} })))
    expect(result._tag).toBe("Left")
    if (result._tag === "Left") {
      expect(result.left.message).toContain("currently running")
      expect(result.left.message).toContain("magnitude update")
    }
    expect((await readdir(installation)).sort()).toEqual(["1.0.0", "current"])
  })
})

describe("Windows standalone staging lock handling", () => {
  it("retries transient EPERM, EBUSY, and EACCES when renaming staging into place and succeeds", async () => {
    const failures = [errno("EPERM"), errno("EBUSY"), errno("EACCES")]
    const h = makeWindowsHarness({
      onRename: (from, _to, attempt) => {
        if (from.includes(".staging-") && attempt <= failures.length) throw failures[attempt - 1]!
      },
    })
    const executable = await h.run(installStandaloneArchive({
      root: h.root,
      archive: "C:\\temp\\update.tar.gz",
      version: h.version,
      keep: h.keep,
      platform: "win32",
      environment: { SystemRoot: "C:\\Windows" },
      fileOps: h.fileOps,
    }))
    expect(executable).toBe(win32.join(h.target, "magnitude.exe"))
    // 3 failed staging rename attempts + 1 successful staging rename + 1 current pointer rename = 5
    expect(h.getRenameAttempts()).toBe(5)
    expect(h.files.get(win32.join(h.root, "current"))).toBe(`${h.version}\n`)
  })

  it("surfaces a clear actionable error when staging rename hits persistent EPERM", async () => {
    const h = makeWindowsHarness({
      onRename: (from) => {
        if (from.includes(".staging-")) throw errno("EPERM", "EPERM: operation not permitted")
      },
    })
    const error = await h.run(installStandaloneArchive({
      root: h.root,
      archive: "C:\\temp\\update.tar.gz",
      version: h.version,
      keep: h.keep,
      platform: "win32",
      environment: { SystemRoot: "C:\\Windows" },
      fileOps: h.fileOps,
    }).pipe(Effect.flip))
    expect(h.getRenameAttempts()).toBe(4)
    expect(error.message).toContain("running Magnitude process")
    expect(error.message).toContain("antivirus")
    expect(error.message).toContain("magnitude update")
    expect(error.message).toContain("EPERM")
    expect(error.message.length).toBeLessThanOrEqual(500)
    // Best-effort cleanup attempted on staging after rename failure.
    expect(h.getRmAttempts(h.staging)).toBeGreaterThanOrEqual(2)
  })

  it("retries transient EBUSY/ENOTEMPTY when replacing an existing target folder and succeeds", async () => {
    const h = makeWindowsHarness({
      existingTarget: true,
      onRm: (path, attempt) => {
        if (path.endsWith("\\0.3.30") && attempt === 1) throw errno("EBUSY")
        if (path.endsWith("\\0.3.30") && attempt === 2) throw errno("ENOTEMPTY")
      },
    })
    const executable = await h.run(installStandaloneArchive({
      root: h.root,
      archive: "C:\\temp\\update.tar.gz",
      version: h.version,
      keep: h.keep,
      platform: "win32",
      environment: { SystemRoot: "C:\\Windows" },
      fileOps: h.fileOps,
    }))
    expect(executable).toBe(win32.join(h.target, "magnitude.exe"))
    expect(h.getRmAttempts(h.target)).toBe(3)
  })

  it("fails with an actionable error when an existing target folder is persistently locked instead of ignoring it", async () => {
    const h = makeWindowsHarness({
      existingTarget: true,
      onRm: (path) => {
        if (path === h.target) throw errno("EPERM")
      },
    })
    const error = await h.run(installStandaloneArchive({
      root: h.root,
      archive: "C:\\temp\\update.tar.gz",
      version: h.version,
      keep: h.keep,
      platform: "win32",
      environment: { SystemRoot: "C:\\Windows" },
      fileOps: h.fileOps,
    }).pipe(Effect.flip))
    expect(h.getRmAttempts(h.target)).toBe(4)
    // Never proceeded to rename after target removal failed.
    expect(h.getRenameAttempts()).toBe(0)
    expect(error.message).toContain(h.target)
    expect(error.message).toContain("running Magnitude process")
    expect(error.message).toContain("EPERM")
  })

  it("fails fast without retrying non-lock errors like ENOSPC on staging rename", async () => {
    const h = makeWindowsHarness({
      onRename: (from) => {
        if (from.includes(".staging-")) throw errno("ENOSPC", "ENOSPC: no space left on device")
      },
    })
    const error = await h.run(installStandaloneArchive({
      root: h.root,
      archive: "C:\\temp\\update.tar.gz",
      version: h.version,
      keep: h.keep,
      platform: "win32",
      environment: { SystemRoot: "C:\\Windows" },
      fileOps: h.fileOps,
    }).pipe(Effect.flip))
    expect(h.getRenameAttempts()).toBe(1)
    expect(error.message).toContain("Could not move the update into place")
    expect(error.message).toContain("ENOSPC")
    expect(error.message).not.toContain("antivirus")
  })

  it("retries transient EPERM when switching the Windows current pointer and cleans up temp file on persistent failure", async () => {
    const h1 = makeWindowsHarness({
      onRename: (_from, to, attempt) => {
        if (to.endsWith("\\current") && attempt <= 2) throw errno("EBUSY")
      },
    })
    await h1.run(switchStandaloneCurrent(h1.root, "0.3.30", "win32", h1.fileOps))
    expect(h1.getRenameAttempts()).toBe(3)
    expect(h1.files.get(win32.join(h1.root, "current"))).toBe("0.3.30\n")

    const h2 = makeWindowsHarness({
      onRename: () => { throw errno("EPERM") },
    })
    const error = await h2.run(switchStandaloneCurrent(h2.root, "0.3.30", "win32", h2.fileOps).pipe(Effect.flip))
    expect(h2.getRenameAttempts()).toBe(4)
    expect(error.message).toContain("Could not switch the current version")
    expect(error.message).toContain("EPERM")
    expect(h2.removedPaths.some(p => p.includes(".current-"))).toBe(true)
  })
})

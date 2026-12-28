import { FetchHttpClient } from "@effect/platform"
import * as FileSystem from "@effect/platform/FileSystem"
import { BunContext } from "@effect/platform-bun"
import { BunSqliteDriverLayer } from "@magnitudedev/storage/sqlite/bun"
import { Effect, Option } from "effect"
import { chmodSync, mkdirSync, writeFileSync } from "node:fs"
import { homedir } from "node:os"
import { dirname, join } from "node:path"
import { afterEach, describe, expect, it, vi } from "vitest"
import * as executable from "../executable"
import { harnessConnectionPaths } from "../paths"
import { makeHarnessConnectionService } from "../service"
import { makePiConnector } from "./pi"

const piBinary = process.platform === "win32" ? "pi.cmd" : "pi"

const touch = (file: string, mode = 0o755) => {
  mkdirSync(dirname(file), { recursive: true })
  writeFileSync(file, "")
  chmodSync(file, mode)
}

const makeRoot = Effect.flatMap(FileSystem.FileSystem, (fs) =>
  fs.makeTempDirectoryScoped({ prefix: "magnitude-pi-connector-" }))

afterEach(() => {
  vi.restoreAllMocks()
})

describe("makePiConnector fallback detection", () => {
  it("lists Pi as installed from ~/.pi/agent/bin when PATH lookup misses", () => Effect.runPromise(Effect.scoped(Effect.gen(function* () {
    const home = yield* makeRoot
    const managedPi = join(home, ".pi", "agent", "bin", piBinary)
    touch(managedPi)
    const paths = harnessConnectionPaths(home)

    expect(yield* makePiConnector(paths).detect("")).toEqual(Option.some({ executable: managedPi }))

    const service = yield* makeHarnessConnectionService({
      paths,
      detect: (connector) => connector.id === "pi" ? connector.detect("") : Effect.succeedNone,
      resolveModels: Effect.succeed([]),
      installStartup: Effect.void,
    })
    expect((yield* service.list).find((entry) => entry.id === "pi")).toMatchObject({ availability: "Installed" })
  })).pipe(Effect.provide([BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer]))))

  it("prefers Pi on PATH over the managed installation", () => Effect.runPromise(Effect.scoped(Effect.gen(function* () {
    const home = yield* makeRoot
    const binDir = join(home, "bin")
    touch(join(home, ".pi", "agent", "bin", piBinary))
    touch(join(binDir, piBinary))

    const detected = yield* makePiConnector(harnessConnectionPaths(home)).detect(binDir)

    expect(Option.getOrThrow(detected).executable.toLowerCase()).toBe(join(binDir, piBinary).toLowerCase())
  })).pipe(Effect.provide(BunContext.layer))))

  it("prefers PI_CODING_AGENT_DIR and falls back to the default install when it has no Pi binary", async () => {
    const agentDir = join(homedir(), "custom-agent")
    const defaultPi = join(homedir(), ".pi", "agent", "bin", piBinary)
    const customPi = join(agentDir, "bin", piBinary)
    const installed = new Set([defaultPi])
    vi.spyOn(executable, "isExecutableFile").mockImplementation((path) => installed.has(path))
    const connector = makePiConnector(harnessConnectionPaths(undefined, { PI_CODING_AGENT_DIR: agentDir }))
    const detect = () => Effect.runPromise(connector.detect("").pipe(Effect.provide(BunContext.layer)))

    expect(await detect()).toEqual(Option.some({ executable: defaultPi }))

    installed.add(customPi)
    expect(await detect()).toEqual(Option.some({ executable: customPi }))
  })

  // Windows has no execute permission bit; any regular file there counts as executable.
  it.skipIf(process.platform === "win32")("skips a preferred candidate that is not executable", () => Effect.runPromise(Effect.scoped(Effect.gen(function* () {
    const home = yield* makeRoot
    const customPi = join(home, "custom-agent", "bin", "pi")
    const defaultPi = join(home, ".pi", "agent", "bin", "pi")
    touch(customPi, 0o644)
    touch(defaultPi)
    const connector = makePiConnector({ ...harnessConnectionPaths(home), piExecutables: [customPi, defaultPi] })

    expect(yield* connector.detect("")).toEqual(Option.some({ executable: defaultPi }))
  })).pipe(Effect.provide(BunContext.layer))))

  it("returns Option.none when Pi is absent from PATH and fallback locations", async () => {
    vi.spyOn(executable, "isExecutableFile").mockReturnValue(false)
    const connector = makePiConnector(harnessConnectionPaths("/isolated"))

    expect(await Effect.runPromise(connector.detect("").pipe(Effect.provide(BunContext.layer)))).toEqual(Option.none())
  })
})

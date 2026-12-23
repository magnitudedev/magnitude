import { CommandExecutor } from "@effect/platform"
import { Deferred, Effect, Fiber, Option, Ref } from "effect"
import { createHash, generateKeyPairSync } from "node:crypto"
import { existsSync, mkdtempSync, rmSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { describe, expect, it, vi } from "vitest"
import { signUpdateRelease } from "../../../release/src/hosted-update/release"
import { PreparedUpdateFailed, PreparedUpdateStore } from "../desktop-native/prepared-update"
import { TerminalCommand } from "../desktop-native/terminal-command"
import { completeLinuxForegroundUpdate } from "./linux-foreground-update"

const key = generateKeyPairSync("ed25519")
const release = await Effect.runPromise(signUpdateRelease({ version: "0.1.6", bytes: 1,
  sha256: createHash("sha256").update("x").digest("hex") }, { os: "linux", arch: "arm64", package: "deb" }, key.privateKey))
const fixture = (scenario: "success" | "absent" | "verify" | "attempt" | "installer" | "version", prompt = false, installerCode = 1) => {
  const events: string[] = []
  const step = (name: string) => Effect.sync(() => { events.push(name) })
  const failed = new PreparedUpdateFailed({ message: "Fixture refused" })
  const store = PreparedUpdateStore.of({
    read: Effect.succeed(scenario === "absent" ? Option.none() : Option.some({ release, from: Option.none(), installation: { _tag: "Unattempted" } })),
    verify: () => step("verify").pipe(Effect.zipRight(scenario === "verify" ? failed : Effect.succeed("archive"))),
    recordAttempt: () => step("attempt").pipe(Effect.zipRight(scenario === "attempt" ? failed : Effect.void)),
    recordFailure: (_, kind) => step(`failure:${kind}`), complete: () => step("complete"), discard: step("discard"), removeAbandonedTransfers: Effect.void, outcome: Effect.succeed(Option.none()), previousVersion: Effect.succeed(Option.none()), recordOutcome: () => Effect.void, markOutcomeReported: Effect.void, hold: Effect.succeed(Option.none()), recordHold: () => Effect.void, releaseHold: Effect.void,
    prepare: () => Effect.die("Installation cannot prepare a different download"),
  })
  const terminal = TerminalCommand.of({
    run: (executable, args, options) => step("installer").pipe(Effect.map(() => {
      expect(executable).toBe("/usr/bin/sudo")
      expect(args).toEqual([...(prompt ? [] : ["-n"]), "--", "/usr/lib/magnitude-desktop/resources/magnitude", "_install-application-update", "/profile/updates/update.json", "--parent-stdin"])
      expect(options.stdin).toBe("lifetime")
      return scenario === "installer" ? installerCode : 0
    })),
  })
  const executor = { ...CommandExecutor.makeExecutor(() => Effect.die("Unexpected start")),
    string: (command: import("@effect/platform/Command").Command) => step("version").pipe(Effect.map(() => {
      if (command._tag !== "StandardCommand") throw new Error("Expected version command")
      expect(command.command).toBe("/usr/lib/magnitude-desktop/resources/magnitude")
      expect(command.args).toEqual(["--version"])
      return scenario === "version" ? "0.1.5\n" : "0.1.6\n"
    })),
  }
  return { events, store, executor, terminal }
}
describe("foreground Linux update completion", () => {
  it("refuses explicit Linux desktop downgrades in non-terminal invokers without touching _install-application-update", async () => {
    const f = fixture("success")
    const downgradeStore = PreparedUpdateStore.of({
      ...f.store,
      read: Effect.succeed(Option.some({ release, from: Option.some("0.2.0"), explicit: true, installation: { _tag: "Unattempted" } })),
      verify: () => Effect.succeed("/tmp/magnitude.deb"),
    })
    for (const invoker of ["Unattended", "Server"] as const) {
      const failure = await Effect.runPromise(completeLinuxForegroundUpdate("/profile", invoker, "0.2.0").pipe(
        Effect.provideService(PreparedUpdateStore, downgradeStore),
        Effect.provideService(CommandExecutor.CommandExecutor, f.executor),
        Effect.provideService(TerminalCommand, TerminalCommand.of({ run: () => Effect.die("Must never run sudo on non-terminal downgrade") })),
        Effect.flip,
      ))
      expect(failure.message).toContain("terminal with sudo")
    }
  })
  it("uses interactive sudo with --allow-downgrades for explicit deb downgrades in Terminal", async () => {
    const ran: Array<{ executable: string; args: readonly string[] }> = []
    const f = fixture("success", true)
    const downgradeStore = PreparedUpdateStore.of({
      ...f.store,
      read: Effect.succeed(Option.some({ release, from: Option.some("0.2.0"), explicit: true, installation: { _tag: "Unattempted" } })),
      verify: () => Effect.succeed("/tmp/magnitude.deb"),
    })
    const arch = process.arch === "arm64" ? "arm64" : "amd64"
    const executor = {
      ...CommandExecutor.makeExecutor(() => Effect.die("Unexpected start")),
      string: (command: import("@effect/platform/Command").Command) => Effect.sync(() => {
        if (command._tag !== "StandardCommand") throw new Error("Expected command")
        if (command.command === "/usr/bin/dpkg-deb") return `magnitude-desktop\t0.1.6-1\t${arch}\n`
        return "0.1.6\n"
      }),
    }
    const terminal = TerminalCommand.of({
      run: (executable, args) => Effect.sync(() => { ran.push({ executable, args }); return 0 }),
    })
    const installed = await Effect.runPromise(completeLinuxForegroundUpdate("/profile", "Terminal", "0.2.0").pipe(
      Effect.provideService(PreparedUpdateStore, downgradeStore),
      Effect.provideService(CommandExecutor.CommandExecutor, executor),
      Effect.provideService(TerminalCommand, terminal),
    ))
    expect(installed).toBe("0.1.6")
    expect(ran).toHaveLength(1)
    expect(ran[0]!.executable).toBe("/usr/bin/sudo")
    expect(ran[0]!.args).toContain("--allow-downgrades")
    expect(ran[0]!.args).not.toContain("_install-application-update")
  })
  it("refuses an explicit downgrade to a package that is not the prepared release before running sudo", async () => {
    const f = fixture("success", true)
    const failure = await Effect.runPromise(completeLinuxForegroundUpdate("/profile", "Terminal", "0.2.0").pipe(
      Effect.provideService(PreparedUpdateStore, PreparedUpdateStore.of({
        ...f.store,
        read: Effect.succeed(Option.some({ release, from: Option.some("0.2.0"), explicit: true, installation: { _tag: "Unattempted" } })),
        verify: () => Effect.succeed("/tmp/magnitude.deb"),
      })),
      Effect.provideService(CommandExecutor.CommandExecutor, {
        ...f.executor,
        string: () => Effect.succeed(`another-package\t0.1.6-1\t${process.arch === "arm64" ? "arm64" : "amd64"}\n`),
      }),
      Effect.provideService(TerminalCommand, TerminalCommand.of({ run: () => Effect.die("Must never run sudo for another package") })),
      Effect.flip,
    ))
    expect(failure.message).toContain("failed verification")
    expect(f.events).toEqual(["failure:verify"])
  })
  it("runs an explicit pacman downgrade only after another transaction releases the lock", async () => {
    const database = mkdtempSync(join(tmpdir(), "pacman-database-"))
    const lock = join(database, "db.lck")
    vi.stubGlobal("process", { ...process, arch: "x64" })
    try {
      const f = fixture("success", true)
      const lockedAtInstall: boolean[] = []
      const installed = await Effect.runPromise(completeLinuxForegroundUpdate("/profile", "Terminal", "0.2.0").pipe(
        Effect.provideService(PreparedUpdateStore, PreparedUpdateStore.of({
          ...f.store,
          read: Effect.succeed(Option.some({ release, from: Option.some("0.2.0"), explicit: true, installation: { _tag: "Unattempted" } })),
          verify: () => Effect.succeed("/tmp/magnitude.pacman"),
        })),
        Effect.provideService(CommandExecutor.CommandExecutor, {
          ...f.executor,
          string: (command: import("@effect/platform/Command").Command) => Effect.sync(() => {
            if (command._tag !== "StandardCommand") throw new Error("Expected command")
            if (command.command === "/usr/bin/pacman-conf") return `${database}/\n`
            if (command.command !== "/usr/bin/bsdtar") return "0.1.6\n"
            writeFileSync(lock, "")
            setTimeout(() => rmSync(lock, { force: true }), 100)
            return "pkgname = magnitude-desktop\npkgver = 0.1.6-1\narch = x86_64\n"
          }),
        }),
        Effect.provideService(TerminalCommand, TerminalCommand.of({ run: (_, args) => Effect.sync(() => {
          expect(args).toContain("/usr/bin/pacman")
          lockedAtInstall.push(existsSync(lock))
          return 0
        }) })),
      ))
      expect(installed).toBe("0.1.6")
      expect(lockedAtInstall).toEqual([false])
    } finally {
      vi.unstubAllGlobals()
      rmSync(database, { recursive: true, force: true })
    }
  })
  it.each([false, true])("waits for replacement and verifies its version before clearing state (prompt %s)", async prompt => {
    const f = fixture("success", prompt)
    expect(await Effect.runPromise(completeLinuxForegroundUpdate("/profile", prompt ? "Terminal" : "Unattended").pipe(
      Effect.provideService(PreparedUpdateStore, f.store), Effect.provideService(CommandExecutor.CommandExecutor, f.executor), Effect.provideService(TerminalCommand, f.terminal)))).toBe("0.1.6")
    expect(f.events).toEqual(["verify", "attempt", "installer", "version", "complete"])
  })
  it.each([
    ["absent", []], ["verify", ["verify", "failure:verify"]], ["attempt", ["verify", "attempt"]],
    ["installer", ["verify", "attempt", "installer", "failure:authorization"]],
    ["version", ["verify", "attempt", "installer", "version", "failure:install"]],
  ] as const)("retains the preparation after %s failure", async (scenario, events) => {
    const f = fixture(scenario)
    expect(await Effect.runPromise(completeLinuxForegroundUpdate("/profile", "Unattended").pipe(
      Effect.provideService(PreparedUpdateStore, f.store), Effect.provideService(CommandExecutor.CommandExecutor, f.executor), Effect.provideService(TerminalCommand, f.terminal), Effect.isFailure))).toBe(true)
    expect(f.events).toEqual(events)
  })
  it.each([[1, "authorization"], [3, "verify"], [4, "install"], [9, "install"]] as const)("classifies installer exit %i as %s", async (code, reason) => {
    const f = fixture("installer", false, code)
    expect(await Effect.runPromise(completeLinuxForegroundUpdate("/profile", "Unattended").pipe(
      Effect.provideService(PreparedUpdateStore, f.store), Effect.provideService(CommandExecutor.CommandExecutor, f.executor), Effect.provideService(TerminalCommand, f.terminal), Effect.isFailure))).toBe(true)
    expect(f.events.at(-1)).toBe(`failure:${reason}`)
  })
  it.each([["Server", false], ["Unattended", true]] as const)("names `update install` in a %s failure only outside the server: %s", async (invoker, named) => {
    const f = fixture("installer", false, 4)
    const error = await Effect.runPromise(completeLinuxForegroundUpdate("/profile", invoker).pipe(
      Effect.provideService(PreparedUpdateStore, f.store), Effect.provideService(CommandExecutor.CommandExecutor, f.executor), Effect.provideService(TerminalCommand, f.terminal), Effect.flip))
    expect(error.message.includes("magnitude update install")).toBe(named)
  })
  it("does not clear the attempted record or continue after cancellation", async () => {
    const f = fixture("success")
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const entered = yield* Deferred.make<void>()
      const retired = yield* Ref.make(false)
      const worker = yield* completeLinuxForegroundUpdate("/profile", "Unattended").pipe(
        Effect.provideService(PreparedUpdateStore, f.store), Effect.provideService(CommandExecutor.CommandExecutor, f.executor),
        Effect.provideService(TerminalCommand, {
          run: () => Deferred.succeed(entered, undefined).pipe(Effect.zipRight(Effect.never), Effect.ensuring(Ref.set(retired, true))),
        }), Effect.forkScoped)
      yield* Deferred.await(entered)
      yield* Fiber.interrupt(worker)
      expect(yield* Ref.get(retired)).toBe(true)
      expect(f.events).toEqual(["verify", "attempt"])
    })))
  })
})

import { describe, expect, it, vi } from "vitest"
import { Cause, Duration, Effect, Exit, Fiber, Option, TestClock, TestContext } from "effect"
import { Command } from "@commander-js/extra-typings"
import type { ApplicationSnapshot } from "@magnitudedev/sdk/desktop-host"
import { ApplicationControlClosed, ApplicationControlUnavailable } from "@magnitudedev/daemon-management/desktop-native"

const fake = vi.hoisted(() => ({
  observe: undefined as unknown,
  quit: undefined as unknown,
  quitCalls: 0,
}))

vi.mock("../server/application", () => ({
  desktopApplication: {
    get observe() { return fake.observe },
    get quit() { return fake.quit },
  },
}))

import { registerServeCommand } from "./serve"
import { serveStopRefusal, stopServe } from "./serve-stop"

const snapshot = (owner: ApplicationSnapshot["owner"]) => ({ version: 1, pid: 10, endpoint: "http://127.0.0.1:10100", owner, service: { _tag: "Ready" } }) as unknown as ApplicationSnapshot

describe("magnitude serve stop", () => {
  it("registers serve stop", () => {
    const program = new Command().name("magnitude")
    registerServeCommand(program)
    expect(program.commands.map((command) => command.name())).toEqual(["serve"])
    expect(program.commands[0]!.commands.map((command) => command.name())).toEqual(["stop"])
  })

  it("refuses to stop the desktop app's server", () => {
    expect(serveStopRefusal({ _tag: "Desktop", tray: { _tag: "Registered" } }))
      .toBe("Magnitude Desktop is running the server. Quit the desktop app to stop it.")
  })

  it("refuses to stop a Windows service-managed server", () => {
    expect(serveStopRefusal({ _tag: "Headless", service: true }))
      .toBe("Magnitude server is managed by a system service. Stop it through that service manager.")
  })

  it("says when no server is running", async () => {
    fake.observe = Effect.fail(new ApplicationControlUnavailable({ message: "not running" }))
    expect(await Effect.runPromise(stopServe)).toBe("Magnitude server is not running.")
  })

  it("treats a control endpoint that closes during the first observation as not running", async () => {
    fake.quitCalls = 0
    fake.observe = Effect.fail(new ApplicationControlClosed())
    fake.quit = Effect.sync(() => { fake.quitCalls += 1; return snapshot({ _tag: "Headless", service: false }) })
    expect(await Effect.runPromise(stopServe)).toBe("Magnitude server is not running.")
    expect(fake.quitCalls).toBe(0)
  })

  it("refuses without sending quit when a system service manages the server", async () => {
    fake.quitCalls = 0
    fake.observe = Effect.succeed(snapshot({ _tag: "Headless", service: true }))
    fake.quit = Effect.sync(() => { fake.quitCalls += 1; return snapshot({ _tag: "Headless", service: true }) })
    const exit = await Effect.runPromiseExit(stopServe)
    expect(Exit.isFailure(exit)).toBe(true)
    if (Exit.isFailure(exit)) expect((Cause.squash(exit.cause) as { readonly message?: string }).message).toContain("system service")
    expect(fake.quitCalls).toBe(0)
  })

  it("asks a serve-owned server to stop and waits for it to go", async () => {
    let observations = 0
    fake.quitCalls = 0
    fake.observe = Effect.suspend(() => {
      observations += 1
      return observations === 1
        ? Effect.succeed(snapshot({ _tag: "Headless", service: false }))
        : Effect.fail(new ApplicationControlUnavailable({ message: "not running" }))
    })
    fake.quit = Effect.sync(() => { fake.quitCalls += 1; return snapshot({ _tag: "Headless", service: false }) })
    expect(await Effect.runPromise(stopServe)).toBe("Magnitude server stopped.")
    expect(fake.quitCalls).toBe(1)
  })

  it("refuses without sending quit when the desktop owns the server", async () => {
    fake.quitCalls = 0
    fake.observe = Effect.succeed(snapshot({ _tag: "Desktop", tray: { _tag: "Registered" } }))
    fake.quit = Effect.sync(() => { fake.quitCalls += 1; return snapshot({ _tag: "Desktop", tray: { _tag: "Registered" } }) })
    const exit = await Effect.runPromiseExit(stopServe)
    expect(Exit.isFailure(exit)).toBe(true)
    if (Exit.isFailure(exit)) expect((Cause.squash(exit.cause) as { readonly message?: string }).message).toContain("Quit the desktop app")
    expect(fake.quitCalls).toBe(0)
  })

  it("keeps waiting while the owner is still observed after quit", async () => {
    let observations = 0
    fake.quitCalls = 0
    fake.observe = Effect.suspend(() => {
      observations += 1
      return observations <= 2
        ? Effect.succeed(snapshot({ _tag: "Headless", service: false }))
        : Effect.fail(new ApplicationControlUnavailable({ message: "not running" }))
    })
    fake.quit = Effect.sync(() => { fake.quitCalls += 1; return snapshot({ _tag: "Headless", service: false }) })
    expect(await Effect.runPromise(stopServe)).toBe("Magnitude server stopped.")
    expect(fake.quitCalls).toBe(1)
    expect(observations).toBe(3)
  })

  it("treats a closed quit reply as stopping, then waits for observe to clear", async () => {
    let observations = 0
    fake.quitCalls = 0
    fake.observe = Effect.suspend(() => {
      observations += 1
      return observations === 1
        ? Effect.succeed(snapshot({ _tag: "Headless", service: false }))
        : Effect.fail(new ApplicationControlUnavailable({ message: "not running" }))
    })
    fake.quit = Effect.suspend(() => { fake.quitCalls += 1; return Effect.fail(new ApplicationControlClosed()) })
    expect(await Effect.runPromise(stopServe)).toBe("Magnitude server stopped.")
    expect(fake.quitCalls).toBe(1)
  })

  it("times out after a minute if the server never stops answering", async () => {
    fake.quitCalls = 0
    fake.observe = Effect.succeed(snapshot({ _tag: "Headless", service: false }))
    fake.quit = Effect.sync(() => { fake.quitCalls += 1; return snapshot({ _tag: "Headless", service: false }) })
    await Effect.runPromise(Effect.gen(function* () {
      const fiber = yield* stopServe.pipe(Effect.fork)
      yield* TestClock.adjust(Duration.seconds(59))
      expect(yield* Fiber.poll(fiber)).toEqual(Option.none())
      yield* TestClock.adjust(Duration.seconds(2))
      const exit = yield* Fiber.await(fiber)
      expect(Exit.isFailure(exit)).toBe(true)
      if (Exit.isFailure(exit)) expect((Cause.squash(exit.cause) as { readonly message?: string }).message).toContain("has not finished stopping")
    }).pipe(Effect.provide(TestContext.TestContext)))
    expect(fake.quitCalls).toBe(1)
  })
})

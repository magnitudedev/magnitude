import { createServer } from "node:http"
import { Effect, Either, Option } from "effect"
import { expect, it } from "vitest"
import { OwnedChildSpawner, OwnedChildSpawnFailed } from "./owned-child"
import {
  classifyServicePortFailure,
  formatServicePortFailure,
  occupiedMessage,
  requireServicePort,
  servicePortLingering,
} from "./service-port"

const command = { output: "DiagnosticTail" as const, logFile: Option.none(), executable: "test-service", arguments: [], environment: {} }
const reachedChild = new OwnedChildSpawnFailed({ executable: command.executable, message: "Reached child creation" })
const listener = Effect.acquireRelease(
  Effect.async<ReturnType<typeof createServer>>(resume => {
    const server = createServer((_request, response) => response.end("incumbent"))
    server.listen(0, "127.0.0.1", () => resume(Effect.succeed(server)))
  }),
  server => Effect.async<void>(resume => { server.close(() => resume(Effect.void)) }),
)

it("leaves an occupied port untouched and releases its probe before retrying child creation", async () => {
  await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
    const incumbent = yield* listener
    const address = incumbent.address()
    if (!address || typeof address === "string") throw new Error("Expected TCP address")
    let spawns = 0
    const spawner = yield* requireServicePort(address.port).pipe(Effect.provideService(OwnedChildSpawner, {
      spawn: () => Effect.sync(() => { spawns++ }).pipe(Effect.zipRight(Effect.fail(reachedChild))),
    }))
    for (let attempt = 0; attempt < 2; attempt++) {
      const result = yield* Effect.either(spawner.spawn(command))
      expect(Either.isLeft(result) && result.left.message).toContain(`Port ${address.port} is already in use`)
      expect(spawns).toBe(0)
      expect(yield* Effect.promise(() => fetch(`http://127.0.0.1:${address.port}`).then(response => response.text()))).toBe("incumbent")
    }
    yield* Effect.async<void>(resume => { incumbent.close(() => resume(Effect.void)) })
    const result = yield* Effect.either(spawner.spawn(command))
    expect(Either.isLeft(result) && result.left).toBe(reachedChild)
    expect(spawns).toBe(1)
    // The preflight is not a persistent listener; a child can bind the exact port.
    const replacement = yield* listener
    yield* Effect.async<void>(resume => { replacement.close(() => resume(Effect.void)) })
    yield* Effect.async<void>(resume => { replacement.listen(address.port, "127.0.0.1", () => resume(Effect.void)) })
  })))
})

it("names another Magnitude server that holds the port", async () => {
  await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
    const incumbent = yield* Effect.acquireRelease(
      Effect.async<ReturnType<typeof createServer>>(resume => {
        const server = createServer((_request, response) => response.end(JSON.stringify({ service: "magnitude-acn" })))
        server.listen(0, "127.0.0.1", () => resume(Effect.succeed(server)))
      }),
      server => Effect.async<void>(resume => { server.close(() => resume(Effect.void)) }),
    )
    const address = incumbent.address()
    if (!address || typeof address === "string") throw new Error("Expected TCP address")
    const spawner = yield* requireServicePort(address.port).pipe(Effect.provideService(OwnedChildSpawner, {
      spawn: () => Effect.die("An occupied port must not reach child creation"),
    }))
    const result = yield* Effect.either(spawner.spawn(command))
    expect(Either.isLeft(result) && result.left.message).toContain("Another Magnitude server is already running")
  })))
})

it("reports invalid port admission without starting a child", async () => {
  await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
    const spawner = yield* requireServicePort(-1).pipe(Effect.provideService(OwnedChildSpawner, {
      spawn: () => Effect.die("Invalid port must not reach child creation"),
    }))
    const result = yield* Effect.either(spawner.spawn(command))
    expect(Either.isLeft(result) && result.left.message).toContain("could not open its local service port")
  })))
})

it("words another Magnitude server's advice for the platform", () => {
  expect(occupiedMessage(10100, true, "win32")).toContain("nssm stop Magnitude")
  expect(occupiedMessage(10100, true, "linux")).toContain("sudo systemctl stop magnitude")
  expect(occupiedMessage(10100, true, "linux")).not.toContain("NSSM")
  expect(occupiedMessage(10100, true, "darwin")).toContain("stop its service")
  expect(occupiedMessage(10100, true, "darwin")).not.toContain("server remove")
  expect(occupiedMessage(10100, true, "darwin")).not.toContain("NSSM")
})

it("does not take a free port or a listening one for a port that is still being released", async () => {
  await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
    const server = yield* listener
    const address = server.address()
    const port = typeof address === "object" && address ? address.port : 0
    expect(yield* servicePortLingering(port)).toBe(false)
    yield* Effect.async<void>(resume => { server.close(() => resume(Effect.void)) })
    expect(yield* servicePortLingering(port)).toBe(false)
  })))
})

it("classifies Windows EACCES with no listener as access denied / reserved range, never port-in-use", async () => {
  const status = await Effect.runPromise(classifyServicePortFailure(Option.some("EACCES"), {
    platform: "win32",
    accepts: Effect.succeed(false),
    servedByMagnitude: Effect.succeed(false),
  }))
  expect(status).toEqual({ _tag: "AccessDenied" })
  const message = formatServicePortFailure(10100, status, "win32")
  expect(message).toContain("WSAEACCES 10013")
  expect(message).toContain("netsh int ipv4 show excludedportrange protocol=tcp")
  expect(message).toContain("MAGNITUDE_PORT")
  expect(message).toContain("network.port")
  expect(message.toLowerCase()).not.toContain("in use")
})

it("still detects another Magnitude server on Windows EACCES when the port accepts connections", async () => {
  const status = await Effect.runPromise(classifyServicePortFailure(Option.some("EACCES"), {
    platform: "win32",
    accepts: Effect.succeed(true),
    servedByMagnitude: Effect.succeed(true),
  }))
  expect(status).toEqual({ _tag: "Occupied", magnitude: true })
  const message = formatServicePortFailure(10100, status, "win32")
  expect(message).toContain("Another Magnitude server is already running")
  expect(message).toContain("nssm stop Magnitude")
})

it("classifies Windows EACCES with an active non-Magnitude listener as occupied by another program", async () => {
  const status = await Effect.runPromise(classifyServicePortFailure(Option.some("EACCES"), {
    platform: "win32",
    accepts: Effect.succeed(true),
    servedByMagnitude: Effect.succeed(false),
  }))
  expect(status).toEqual({ _tag: "Occupied", magnitude: false })
  const message = formatServicePortFailure(10100, status, "win32")
  expect(message).toContain("Port 10100 is already in use by another program")
  expect(message).toContain("MAGNITUDE_PORT")
})

it("classifies EADDRINUSE as occupied and non-Windows EACCES as access denied", async () => {
  const inUse = await Effect.runPromise(classifyServicePortFailure(Option.some("EADDRINUSE"), {
    platform: "linux",
    accepts: Effect.succeed(true),
    servedByMagnitude: Effect.succeed(false),
  }))
  expect(inUse).toEqual({ _tag: "Occupied", magnitude: false })
  expect(formatServicePortFailure(10100, inUse, "linux")).toContain("Port 10100 is already in use")

  const unixDenied = await Effect.runPromise(classifyServicePortFailure(Option.some("EACCES"), {
    platform: "linux",
    accepts: Effect.succeed(false),
    servedByMagnitude: Effect.succeed(false),
  }))
  expect(unixDenied).toEqual({ _tag: "AccessDenied" })
  const message = formatServicePortFailure(80, unixDenied, "linux")
  expect(message).toContain("EACCES")
  expect(message.toLowerCase()).not.toContain("in use")
})

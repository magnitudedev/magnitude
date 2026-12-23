import { spawn } from "node:child_process"
import { resolve } from "node:path"
import type { Duplex } from "node:stream"
import { describe, expect, it } from "vitest"

const ownedControlModule = resolve(import.meta.dirname, "owned-control.ts")

describe.skipIf(process.platform === "win32")("owned-control Unix channel teardown", () => {
  it("closes its Duplex fd 3 channel cleanly without throwing Bun AbortError on shutdown", async () => {
    const script = `
      import { Effect } from "effect"
      import { makeAcnOwnerControl } from ${JSON.stringify(ownedControlModule)}
      await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
        const owner = yield* makeAcnOwnerControl
        yield* owner.awaitStart
        yield* owner.awaitShutdown
      })))
    `

    const child = spawn(process.execPath, ["-e", script], {
      stdio: ["pipe", "pipe", "pipe", "pipe"],
    })

    let stderr = ""
    child.stderr?.on("data", chunk => {
      stderr += chunk.toString()
    })

    const channel = child.stdio[3] as Duplex
    channel.on("error", () => {})

    await new Promise<void>((resolveBooted, rejectBooted) => {
      let buffer = ""
      const timer = setTimeout(() => rejectBooted(new Error(`Timed out waiting for Booted; stderr=${stderr}`)), 5000)
      channel.on("data", chunk => {
        buffer += chunk.toString()
        const newline = buffer.indexOf("\n")
        if (newline < 0) return
        const line = buffer.slice(0, newline)
        clearTimeout(timer)
        expect(JSON.parse(line)).toMatchObject({ _tag: "Booted" })
        resolveBooted()
      })
    })

    channel.write(`${JSON.stringify({ _tag: "Start" })}\n`)
    channel.write(`${JSON.stringify({ _tag: "Shutdown" })}\n`)

    const exitCode = await new Promise<number | null>((resolveExit, rejectExit) => {
      const timer = setTimeout(() => {
        child.kill("SIGKILL")
        rejectExit(new Error(`Timed out waiting for child exit; stderr=${stderr}`))
      }, 5000)
      child.once("exit", code => {
        clearTimeout(timer)
        resolveExit(code)
      })
    })

    expect(stderr).toBe("")
    expect(exitCode).toBe(0)
  }, 15000)

  it("handles multi-frame Start, Health(Stopping)/StoppingObserved, and Shutdown cleanly on fd 3", async () => {
    const script = `
      import { Effect, Option } from "effect"
      import { AcnStopping } from "@magnitudedev/acn-protocol"
      import { makeAcnOwnerControl } from ${JSON.stringify(ownedControlModule)}
      await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
        const owner = yield* makeAcnOwnerControl
        yield* owner.awaitStart
        yield* owner.reportHealth({
          service: "magnitude-acn",
          version: "0.0.0-test",
          revision: 1,
          id: "test-id",
          pid: process.pid,
          rpcVersion: 1,
          state: new AcnStopping({ reason: "signal", safeDetail: Option.none(), permanent: Option.none() }),
        })
        yield* owner.awaitShutdown
      })))
    `

    const child = spawn(process.execPath, ["-e", script], {
      stdio: ["pipe", "pipe", "pipe", "pipe"],
    })

    let stderr = ""
    child.stderr?.on("data", chunk => {
      stderr += chunk.toString()
    })

    const channel = child.stdio[3] as Duplex
    channel.on("error", () => {})

    const events: Array<{ _tag: string }> = []
    await new Promise<void>((resolveDone, rejectDone) => {
      let buffer = ""
      const timer = setTimeout(() => rejectDone(new Error(`Timed out waiting for protocol; events=${JSON.stringify(events)}; stderr=${stderr}`)), 5000)
      channel.on("data", chunk => {
        buffer += chunk.toString()
        for (;;) {
          const newline = buffer.indexOf("\n")
          if (newline < 0) break
          const line = buffer.slice(0, newline)
          buffer = buffer.slice(newline + 1)
          const parsed = JSON.parse(line) as { _tag: string }
          events.push(parsed)
          if (parsed._tag === "Booted") {
            channel.write(`${JSON.stringify({ _tag: "Start" })}\n`)
          } else if (parsed._tag === "Health") {
            channel.write(`${JSON.stringify({ _tag: "StoppingObserved" })}\n`)
            channel.write(`${JSON.stringify({ _tag: "Shutdown" })}\n`)
            clearTimeout(timer)
            resolveDone()
          }
        }
      })
    })

    const exitCode = await new Promise<number | null>((resolveExit, rejectExit) => {
      const timer = setTimeout(() => {
        child.kill("SIGKILL")
        rejectExit(new Error(`Timed out waiting for child exit; stderr=${stderr}`))
      }, 5000)
      child.once("exit", code => {
        clearTimeout(timer)
        resolveExit(code)
      })
    })

    expect(events.map(e => e._tag)).toEqual(["Booted", "Health"])
    expect(stderr).toBe("")
    expect(exitCode).toBe(0)
  }, 15000)
})

import { Effect } from "effect"
import { describe, expect, it } from "vitest"
import { makeRendererRecovery } from "./renderer-recovery"

describe("renderer recovery", () => {
  it("bounds automatic reloads and permits explicit recovery after exhaustion", async () => {
    await Effect.runPromise(Effect.gen(function* () {
      const recovery = yield* makeRendererRecovery
      expect(yield* recovery.open).toBe("None")
      expect(yield* recovery.crashed).toBe(true)
      expect(yield* recovery.crashed).toBe(true)
      expect(yield* recovery.crashed).toBe(true)
      expect(yield* recovery.crashed).toBe(false)
      expect(yield* recovery.crashed).toBe(false)
      expect(yield* recovery.open).toBe("Reload")
      expect(yield* recovery.crashed).toBe(true)
    }))
  })

  it("retains a failed initial load for explicit retry without an automatic loop", async () => {
    await Effect.runPromise(Effect.gen(function* () {
      const recovery = yield* makeRendererRecovery
      yield* recovery.loadFailed
      expect(yield* recovery.crashed).toBe(false)
      expect(yield* recovery.open).toBe("Reload")
      expect(yield* recovery.open).toBe("None")
    }))
  })

  it("clears unresponsive state when the window becomes responsive again", async () => {
    await Effect.runPromise(Effect.gen(function* () {
      const recovery = yield* makeRendererRecovery
      yield* recovery.unresponsive
      yield* recovery.responsive
      expect(yield* recovery.open).toBe("None")
    }))
  })

  it("recreates an unresponsive BrowserWindow immediately on the first reopen", async () => {
    await Effect.runPromise(Effect.gen(function* () {
      const recovery = yield* makeRendererRecovery
      yield* recovery.unresponsive
      yield* recovery.unresponsive
      // Same-origin loadURL stalls on a hung renderer process, so the very first reopen
      // destroys and recreates the BrowserWindow.
      expect(yield* recovery.open).toBe("RecreateWindow")
      expect(yield* recovery.open).toBe("None")
    }))
  })

  it("auto-reloads once if an unresponsive window crashes before manual reopen", async () => {
    await Effect.runPromise(Effect.gen(function* () {
      const recovery = yield* makeRendererRecovery
      yield* recovery.unresponsive
      expect(yield* recovery.crashed).toBe(true)
      expect(yield* recovery.open).toBe("None")
    }))
  })

  it("recreates the BrowserWindow after GPU process loss from any state", async () => {
    await Effect.runPromise(Effect.gen(function* () {
      // From Operational
      const operational = yield* makeRendererRecovery
      yield* operational.gpuGone
      // A stray responsive signal or renderer crash must not clear GPU loss.
      yield* operational.responsive
      expect(yield* operational.crashed).toBe(false)
      expect(yield* operational.open).toBe("RecreateWindow")
      expect(yield* operational.open).toBe("None")

      // From Unresponsive
      const hung = yield* makeRendererRecovery
      yield* hung.unresponsive
      yield* hung.gpuGone
      expect(yield* hung.open).toBe("RecreateWindow")

      // From Suspended
      const suspended = yield* makeRendererRecovery
      yield* suspended.loadFailed
      yield* suspended.gpuGone
      expect(yield* suspended.open).toBe("RecreateWindow")
    }))
  })
})

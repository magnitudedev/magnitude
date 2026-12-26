import { Effect } from "effect"
import { RpcGroup } from "@effect/rpc"
import { describe, expect, it, vi } from "vitest"
import { InferenceHostRpcs, ShowNotification } from "./desktop-rpc"
import { showDesktopNotification } from "./notification"

describe("showDesktopNotification", () => {
  it("shows a native notification with title/body and raises chat on click", async () => {
    const listeners = new Map<string, () => void>()
    const show = vi.fn()
    const onClick = vi.fn()
    const create = vi.fn(() => ({
      on: (event: "click", listener: () => void) => { listeners.set(event, listener) },
      show,
    }))
    const handler = showDesktopNotification({ isSupported: () => true, create, onClick })

    await Effect.runPromise(handler({ title: "Agent paused", body: "Paused after 50 tool calls." }))
    expect(create).toHaveBeenCalledWith({ title: "Agent paused", body: "Paused after 50 tool calls." })
    expect(show).toHaveBeenCalledTimes(1)
    listeners.get("click")?.()
    expect(onClick).toHaveBeenCalledTimes(1)
  })

  it("no-ops cleanly when notifications are unsupported and registers ShowNotification in InferenceHostRpcs", async () => {
    const create = vi.fn()
    const handler = showDesktopNotification({ isSupported: () => false, create, onClick: () => {} })
    await Effect.runPromise(handler({ title: "Agent paused", body: "Paused." }))
    expect(create).not.toHaveBeenCalled()
    expect(InferenceHostRpcs.requests.get("ShowNotification")).toBe(ShowNotification)
    expect(RpcGroup.make(ShowNotification).requests.has("ShowNotification")).toBe(true)
  })
})

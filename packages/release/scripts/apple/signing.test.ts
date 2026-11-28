import { Effect } from "effect"
import { describe, expect, it } from "vitest"
import { AppleDistributionFailed, withCodesignLock } from "./signing"

describe("withCodesignLock", () => {
  it("serializes concurrent callers and releases the lock after failures", async () => {
    let active = 0
    let maxActive = 0
    const order: string[] = []

    const task = (name: string, fail = false) =>
      Effect.runPromiseExit(withCodesignLock(Effect.gen(function* () {
        active += 1
        maxActive = Math.max(maxActive, active)
        order.push(`start:${name}`)
        yield* Effect.sleep("15 millis")
        order.push(`end:${name}`)
        active -= 1
        if (fail) {
          return yield* new AppleDistributionFailed({ message: `failed:${name}` })
        }
        return name
      })))

    const results = await Promise.all([task("a"), task("b", true), task("c")])
    expect(maxActive).toBe(1)
    expect(order).toEqual(["start:a", "end:a", "start:b", "end:b", "start:c", "end:c"])
    expect(results.map((exit) => exit._tag)).toEqual(["Success", "Failure", "Success"])
  })
})

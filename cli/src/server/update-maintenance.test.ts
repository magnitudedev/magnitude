import { Effect, Option } from "effect"
import { afterEach, describe, expect, it } from "vitest"
import { runLocalUpdateMaintenance } from "./update-maintenance"

const options = {
  targetVersion: Option.none<string>(),
  dataDirectory: "missing",
  stateDirectory: "missing",
  isolated: false,
}

describe("installations a package manager owns", () => {
  const previous = process.env.MAGNITUDE_UPDATES_MANAGED_BY
  afterEach(() => {
    if (previous === undefined) delete process.env.MAGNITUDE_UPDATES_MANAGED_BY
    else process.env.MAGNITUDE_UPDATES_MANAGED_BY = previous
  })

  it.each(["status", "check", "download", "install"] as const)(
    "refuses %s with the package manager named",
    async action => {
      process.env.MAGNITUDE_UPDATES_MANAGED_BY = "Homebrew"
      const failure = await Effect.runPromise(
        runLocalUpdateMaintenance({ ...options, action }).pipe(Effect.flip),
      )
      expect(failure.message).toBe(
        "This Magnitude installation is managed by Homebrew: update it with Homebrew.",
      )
    },
  )
})

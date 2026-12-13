import { describe, expect, it } from "vitest"
import { matchesModelSearch } from "./model-settings-picker"

describe("Settings → Chat model search", () => {
  it("finds a model by any of its words in any order and case, quant included, and only when every word is there", () => {
    const name = "Magistral Small 2509 (Q4_K_M)"
    expect(matchesModelSearch(name, "")).toBe(true)
    expect(matchesModelSearch(name, "small magistral")).toBe(true)
    expect(matchesModelSearch(name, "q4_k")).toBe(true)
    expect(matchesModelSearch(name, "magistral q5_k")).toBe(false)
  })
})

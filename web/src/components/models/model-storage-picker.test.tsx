import { describe, expect, it } from "vitest"
import { compactStoragePath } from "./model-storage-picker"

describe("compactStoragePath", () => {
  it("abbreviates the home directory prefix", () => {
    expect(compactStoragePath("/Users/alice/.magnitude/models")).toBe("~/.magnitude/models")
    expect(compactStoragePath("/home/bob/.magnitude/models")).toBe("~/.magnitude/models")
  })

  it("middle-truncates long paths while preserving the trailing segments", () => {
    expect(compactStoragePath("/Volumes/ExternalFastSSD/AI/LocalModels/magnitude")).toBe("/…/LocalModels/magnitude")
    expect(compactStoragePath("/Users/alice/Documents/Projects/LargeModels/magnitude-store")).toBe("~/…/LargeModels/magnitude-store")
  })
})

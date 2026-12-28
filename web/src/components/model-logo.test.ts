import { readFileSync } from "node:fs"
import { resolve } from "node:path"
import { describe, expect, it } from "vitest"
import type { LocalModelFamily } from "@magnitudedev/sdk"
import { labForDeveloper, labForName, modelLabs } from "./model-logo"
import { runnableFamily } from "./models/data"

const catalog = JSON.parse(
  readFileSync(resolve(import.meta.dirname, "../../../inference/catalog/models.json"), "utf8"),
) as {
  readonly labs: readonly { readonly id: string; readonly name: string }[]
  readonly families: readonly { readonly name: string; readonly lab: string }[]
}

describe("model provider logos", () => {
  it("resolves Amazon logo for developer id, supported family, and Ergo model names", () => {
    const amazon = labForDeveloper("amazon")
    expect(amazon).toBeDefined()
    expect(amazon?.name).toBe("Amazon")

    const family = runnableFamily({
      name: "Amazon Ergo",
      developer: { lab: "amazon", name: "Amazon", country: "US" },
      architectures: ["ergo"],
      status: "Supported",
    } as unknown as LocalModelFamily)
    expect(family.lab?.id).toBe("amazon")
    expect(family.models).toBe("Amazon Ergo")

    expect(labForName("Amazon Ergo")?.id).toBe("amazon")
    expect(labForName("Ergo-MXFP4")?.id).toBe("amazon")
    expect(labForName("Ergo-1.0-Compact")?.id).toBe("amazon")
  })

  it("provides logo artwork for every lab declared in inference/catalog/models.json", () => {
    const missing = catalog.labs
      .map(lab => lab.id)
      .filter(id => !labForDeveloper(id))
    expect(missing).toEqual([])
    expect(modelLabs.length).toBeGreaterThanOrEqual(catalog.labs.length)
  })
})

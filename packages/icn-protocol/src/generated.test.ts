import { describe, expect, it } from "vitest"
import { Schema } from "effect"
import {
  IcnInstallationDeclaration,
  IcnStartupRecord,
  ModelLoadPlan,
  Tool,
} from "./generated/schemas.js"

describe("generated ICN bootstrap protocol", () => {
  it("decodes a load plan only with its execution device", () => {
    const decode = Schema.decodeUnknownSync(Schema.parseJson(ModelLoadPlan))
    const plan = decode(JSON.stringify({
      contextWindowTokens: 262_144,
      requiredMemoryBytes: 3_204_000_000,
      device: { id: "metal:0000000100000abc", backend: "metal" },
    }))
    expect(plan.device.backend).toBe("metal")
    expect(() => decode(JSON.stringify({
      contextWindowTokens: 262_144,
      requiredMemoryBytes: 3_204_000_000,
    }))).toThrow()
  })

  it("preserves the native readiness and installation field names", () => {
    const startup = Schema.decodeUnknownSync(
      Schema.parseJson(IcnStartupRecord),
    )(JSON.stringify({
      type: "icn_ready",
      protocolVersion: 1,
      origin: "http://127.0.0.1:3000",
      instanceId: "instance",
      pid: 1,
      apiVersion: 1,
      nativeBuild: "native",
    }))
    expect(startup.type).toBe("icn_ready")

    const installation = Schema.encodeSync(
      Schema.parseJson(IcnInstallationDeclaration),
    )({
      schemaVersion: 1,
      nativeBuild: "native",
    })
    expect(JSON.parse(installation)).toEqual({
      schemaVersion: 1,
      nativeBuild: "native",
    })
  })

  it("decodes both custom and server Anthropic tool declarations", () => {
    const decode = Schema.decodeUnknownSync(Schema.parseJson(Tool))
    const implicitCustom = decode(JSON.stringify({
      name: "Artifact",
      input_schema: { type: "object" },
    }))
    expect(implicitCustom).toMatchObject({ name: "Artifact" })

    const explicitCustom = decode(JSON.stringify({
      type: "custom",
      name: "ArtifactData",
      input_schema: { type: "object" },
    }))
    expect(explicitCustom).toMatchObject({ name: "ArtifactData" })

    const serverTool = decode(JSON.stringify({
      type: "web_search_20250305",
      name: "web_search",
      max_uses: 5,
    }))
    expect(serverTool).toMatchObject({
      type: "web_search_20250305",
      name: "web_search",
    })
  })
})

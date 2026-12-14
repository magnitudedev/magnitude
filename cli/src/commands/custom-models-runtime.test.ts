import { Effect, Either, Option } from "effect"
import { describe, expect, it } from "vitest"
import { renderContextRungs } from "./custom-models-runtime"
import { parseContextArgument } from "./model-references"

describe("renderContextRungs", () => {
  it("suggests a context argument that selects one of the listed rungs", () => {
    const output = renderContextRungs({
      modelId: "local:test:0123456789ab" as never,
      current: { _tag: "Auto" },
      nativeLimit: 262_144,
      autoRung: Option.none(),
      autoShortfallBytes: Option.none(),
      rungs: [{
        tokens: 131_000,
        isNative: false,
        fits: true,
        shortfallBytes: Option.none(),
        memoryBytes: 1,
        placement: Option.none(),
        residency: Option.none(),
        drafterEffect: Option.none(),
      }],
    })
    const argument = /<auto \| ([^ |]+) \| \.\.\.>/.exec(output)?.[1]
    expect(argument).toBeDefined()
    expect(Effect.runSync(Effect.either(parseContextArgument(argument!))))
      .toEqual(Either.right({ _tag: "Fixed", tokens: 131_000 }))
  })
})

import * as Registry from "@effect-atom/atom/Registry"
import { Effect, Layer, Option } from "effect"
import { describe, expect, it } from "vitest"
import { Client, Group } from "@magnitudedev/effect-query"
import {
  HuggingFaceRepositoryIdSchema,
  MagnitudeClient,
  type HuggingFaceRepositoryCheck,
} from "@magnitudedev/sdk"
import { Models } from "./models"

describe("CheckHuggingFaceRepository cache key", () => {
  it("shares the exact same client cache entry between background idle drip and foreground Explore", () => {
    const calls: Array<{ readonly repository: string; readonly background?: boolean }> = []
    const fakeResult: HuggingFaceRepositoryCheck = {
      _tag: "NotAModel",
    }
    const sdk = {
      models: {
        checkHuggingFaceRepository: (input: {
          readonly repository: string
          readonly commit: string
          readonly architecture: Option.Option<string>
          readonly restricted: boolean
          readonly background?: boolean
        }) =>
          Effect.sync(() => {
            calls.push({ repository: input.repository, background: input.background })
            return fakeResult
          }),
      },
    } as unknown as MagnitudeClient

    const operations = Group.make({ Models })
    const client = Client.make(operations, Layer.empty, () => Layer.succeed(MagnitudeClient, sdk))
    const registry = Registry.make()

    const base = {
      repository: HuggingFaceRepositoryIdSchema.make("unsloth/Qwen3.6-35B-A3B-GGUF"),
      commit: "abc123",
      architecture: Option.none<string>(),
      restricted: false,
    }

    const dripAtom = client.Models.CheckHuggingFaceRepository({ ...base, background: true })
    const foregroundOmittedAtom = client.Models.CheckHuggingFaceRepository(base)
    const foregroundFalseAtom = client.Models.CheckHuggingFaceRepository({ ...base, background: false })

    // All three variants resolve to the exact same Atom instance / cache key.
    expect(foregroundOmittedAtom).toBe(dripAtom)
    expect(foregroundFalseAtom).toBe(dripAtom)

    // Reading via background drip fetches once with background: true; foreground read hits cache with 0 extra RPCs.
    registry.mount(dripAtom)
    const dripState = registry.get(dripAtom)
    expect(dripState.result._tag).toBe("Success")
    expect(calls).toEqual([{ repository: base.repository, background: true }])

    const foregroundState = registry.get(foregroundOmittedAtom)
    expect(foregroundState.result._tag).toBe("Success")
    expect(calls).toHaveLength(1)

    registry.dispose()
  })
})

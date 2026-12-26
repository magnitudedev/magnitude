import { Option, Schema } from "effect"
import { describe, expect, it } from "vitest"
import {
  DrafterReferenceSchema,
  HuggingFaceFormModelIdSchema,
} from "@magnitudedev/acn-protocol"
import type { ExploreModelSource } from "./local-model-sources"
import {
  drafterReferenceKey,
  drafterReferenceNaming,
  productDrafterCandidate,
} from "./drafter-references"

const reference = (path: string) => Schema.decodeUnknownSync(DrafterReferenceSchema)({
  _tag: "HuggingFace", repository: "z-lab/drafters", commit: "abc", path,
})

describe("drafter identity", () => {
  it("keys each kind of reference stably", () => {
    expect(drafterReferenceKey(reference("d.gguf"))).toBe("hf:z-lab/drafters@abc/d.gguf")
    expect(drafterReferenceKey({ _tag: "Embedded" })).toBe("embedded")
    expect(drafterReferenceKey({ _tag: "Local", path: "/d.gguf" })).toBe("local:/d.gguf")
  })

  it("renders a rejected verdict without reasons as an unknown reason", () => {
    const product = productDrafterCandidate({
      category: "Other",
      reference: { _tag: "Local", path: "/d.gguf" },
      name: "d.gguf",
      label: "d",
      lineage: "None",
      method: Option.none(),
      automatic: false,
      onThisComputer: true,
      sizeBytes: 1,
      verdict: { _tag: "Rejected", reasons: [], detail: "mismatch" },
    } as never, [])
    expect(Option.map(product, ({ verdict }) => verdict)).toEqual(Option.some({
      _tag: "Rejected",
      reasons: [{ _tag: "Unknown", kind: "Unknown", detail: "mismatch" }],
      detail: "mismatch",
    }))
  })
})

describe("drafter naming", () => {
  const exploreId = HuggingFaceFormModelIdSchema.make("hf:unsloth/Qwen3.5-4B-GGUF/Qwen3.5-4B-UD-Q4_K_XL.gguf")
  const curatedReference = Schema.decodeUnknownSync(DrafterReferenceSchema)({
    _tag: "HuggingFace",
    repository: "magnitudedev/Qwen3.5-4B-DFlash-GGUF",
    commit: "dflash1",
    path: "Qwen3.5-4B-DFlash.gguf",
  })
  const explore = [{
    id: exploreId,
    source: {
      displayName: "Qwen3.5 4B",
      drafter: Option.some({
        method: { _tag: "DFlash" },
        reference: curatedReference,
        repository: "magnitudedev/Qwen3.5-4B-DFlash-GGUF",
        sizeBytes: 1,
      }),
    },
  }] as unknown as readonly ExploreModelSource[]

  it("names a curated drafter from Explore, as ICN does, before ICN describes it", () => {
    expect(drafterReferenceNaming(curatedReference, explore, Option.some({ _tag: "DFlash" }))).toEqual({
      name: "Magnitude DFlash for Qwen3.5 4B",
      label: "Trained for Qwen3.5 4B",
    })
  })

  it("names embedded heads, and Hugging Face and local files the user chose", () => {
    expect(drafterReferenceNaming({ _tag: "Embedded" }, [], Option.none())).toEqual({ name: "MTP heads", label: "Built into this model" })
    expect(drafterReferenceNaming(reference("sub/dflash.gguf"), [], Option.none())).toEqual({
      name: "z-lab/drafters/dflash.gguf",
      label: "Chosen by you",
    })
    expect(drafterReferenceNaming({ _tag: "Local", path: "/models/mtp.gguf" }, [], Option.none())).toEqual({
      name: "mtp.gguf",
      label: "Chosen by you",
    })
  })

  it("gives a curated drafter candidate the curated Explore name whatever ICN called it", () => {
    const product = productDrafterCandidate({
      category: "CuratedDrafter",
      reference: curatedReference,
      name: "Something else",
      label: "Something",
      lineage: "Lineage",
      method: Option.some({ _tag: "DFlash" }),
      automatic: true,
      onThisComputer: false,
      sizeBytes: 1,
      verdict: { _tag: "Bound", method: { _tag: "DFlash" }, memoryBytes: 1 },
    } as never, explore)
    expect(Option.map(product, ({ name, label }) => ({ name, label }))).toEqual(Option.some({
      name: "Magnitude DFlash for Qwen3.5 4B",
      label: "Trained for Qwen3.5 4B",
    }))
  })

  it("preserves withheldReason when a bound drafter candidate does not fit", () => {
    const product = productDrafterCandidate({
      category: "CuratedDrafter",
      reference: curatedReference,
      name: "Magnitude DFlash for Qwen3.5 4B",
      label: "Trained for Qwen3.5 4B",
      lineage: "Lineage",
      method: Option.some({ _tag: "DFlash" }),
      automatic: false,
      onThisComputer: false,
      sizeBytes: 900_000_000,
      verdict: { _tag: "Bound", method: { _tag: "DFlash" }, memoryBytes: 900_000_000 },
      withheldReason: Option.some("DoesNotFit"),
    } as never, explore)
    expect(Option.map(product, ({ withheldReason }) => withheldReason)).toEqual(Option.some("DoesNotFit"))
  })
})

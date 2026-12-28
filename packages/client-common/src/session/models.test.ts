import { Option } from "effect"
import { describe, expect, it } from "vitest"
import { defaultChatModel } from "./models"

const servable: Record<string, string> = { "catalog:big-q4": "hf:big", "catalog:small-q4": "hf:small", "catalog:fast-q8": "hf:fast" }
const servableOf = (id: string) => Option.fromNullable(servable[id])

describe("a new chat's model", () => {
  it("is the model a chat last sent with while it is usable, before onboarding's", () => {
    expect(defaultChatModel({ usable: ["hf:big", "hf:fast"], servableOf, lastUsed: Option.some("hf:big"), onboardingChoice: Option.some("catalog:fast-q8"), recommended: [] }))
      .toEqual(Option.some("hf:big"))
    expect(defaultChatModel({ usable: ["hf:fast"], servableOf, lastUsed: Option.some("hf:deleted"), onboardingChoice: Option.some("catalog:fast-q8"), recommended: [] }))
      .toEqual(Option.some("hf:fast"))
  })

  it("is the model onboarding downloaded when it is installed and can use tools", () => {
    expect(defaultChatModel({ usable: ["hf:big", "hf:fast"], servableOf, lastUsed: Option.none(), onboardingChoice: Option.some("catalog:fast-q8"), recommended: [["catalog:big-q4"], ["catalog:fast-q8"]] }))
      .toEqual(Option.some("hf:fast"))
  })

  it("is otherwise the installed tool-capable model ranked highest", () => {
    expect(defaultChatModel({ usable: ["hf:small", "hf:big"], servableOf, lastUsed: Option.none(), onboardingChoice: Option.some("catalog:gone-q4"), recommended: [["catalog:huge-q4"], ["catalog:big-q4"], ["catalog:small-q4"]] }))
      .toEqual(Option.some("hf:big"))
  })

  it("is the first tool-capable model when nothing installed is recommended, and none without one", () => {
    expect(defaultChatModel({ usable: ["hf:other"], servableOf, lastUsed: Option.none(), onboardingChoice: Option.none(), recommended: [["catalog:big-q4"]] })).toEqual(Option.some("hf:other"))
    expect(defaultChatModel({ usable: [], servableOf, lastUsed: Option.none(), onboardingChoice: Option.none(), recommended: [] })).toEqual(Option.none())
  })
})

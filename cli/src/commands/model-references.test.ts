import { Effect, Either, Option } from "effect"
import { describe, expect, it } from "vitest"
import { drafterReferenceMatches } from "./hugging-face-runtime"
import { formatContextArgument } from "./inference-format"
import {
  absolutePath,
  decodeModelId,
  drafterReferenceArgument,
  huggingFaceFileOfModelId,
  isLocalPathReference,
  MODEL_REFERENCE_MESSAGE,
  parseContextArgument,
  parseDrafterArgument,
  parseHuggingFaceReference,
  parsePullReference,
} from "./model-references"

const pullReference = (input: string) => Effect.runSync(Effect.either(parsePullReference(input)))

describe("model references", () => {
  it("parses canonical IDs, legacy aliases, Explore group slugs, and Hugging Face repositories for pull", () => {
    expect(pullReference("qwen-test:gguf:q4")).toEqual(Either.right({ _tag: "Legacy", alias: "qwen-test:gguf:q4" }))
    expect(pullReference("lfm3-1.7b")).toEqual(Either.right({ _tag: "ExploreGroup", groupId: "lfm3-1.7b" }))
    expect(pullReference("hf:owner/repo/model.gguf")).toEqual(Either.right({ _tag: "Model", modelId: "hf:owner/repo/model.gguf" }))
    expect(pullReference("HauhauCS/Qwen-GGUF:Q4_K_P")).toEqual(Either.right({
      _tag: "HuggingFace",
      reference: { repository: "HauhauCS/Qwen-GGUF", revision: Option.none(), version: Option.some("Q4_K_P"), file: Option.none() },
    }))
    expect(pullReference("HauhauCS/Qwen-GGUF")).toMatchObject(Either.right({ reference: { version: Option.none() } }))
    expect(Either.isLeft(pullReference("owner/repo:"))).toBe(true)
    expect(Either.isLeft(pullReference("not a model"))).toBe(true)
    expect(Either.isLeft(pullReference("a/b/c"))).toBe(true)
    expect(Either.isLeft(pullReference("models/q.gguf"))).toBe(true)
  })

  it("reads the Hugging Face file a model ID names", () => {
    expect(huggingFaceFileOfModelId("hf:owner/Repo-GGUF/sub/model-Q4_K_M.gguf")).toEqual(Option.some("owner/Repo-GGUF/sub/model-Q4_K_M.gguf"))
    expect(huggingFaceFileOfModelId("hf:owner/Repo-GGUF")).toEqual(Option.none())
    expect(huggingFaceFileOfModelId("local:model-q4:0123456789ab")).toEqual(Option.none())
    expect(huggingFaceFileOfModelId("qwen-test:gguf:q4")).toEqual(Option.none())
  })

  it("parses huggingface.co links with revisions and files", () => {
    expect(parseHuggingFaceReference("https://huggingface.co/unsloth/Qwen-GGUF")).toEqual(Option.some({
      repository: "unsloth/Qwen-GGUF", revision: Option.none(), version: Option.none(), file: Option.none(),
    }))
    expect(parseHuggingFaceReference("https://huggingface.co/unsloth/Qwen-GGUF/tree/abc123")).toMatchObject(Option.some({
      revision: Option.some("abc123"), file: Option.none(),
    }))
    expect(parseHuggingFaceReference("https://hf.co/unsloth/Qwen-GGUF/resolve/main/Q4/model-00001-of-00002.gguf")).toMatchObject(Option.some({
      revision: Option.some("main"), file: Option.some("Q4/model-00001-of-00002.gguf"),
    }))
    expect(parseHuggingFaceReference("hf.co/unsloth/Qwen-GGUF")).toEqual(Option.some({
      repository: "unsloth/Qwen-GGUF", revision: Option.none(), version: Option.none(), file: Option.none(),
    }))
    expect(parseHuggingFaceReference("huggingface.co/unsloth/Qwen-GGUF/blob/abc123/model-Q4_K_M.gguf")).toEqual(Option.some({
      repository: "unsloth/Qwen-GGUF", revision: Option.some("abc123"), version: Option.none(), file: Option.some("model-Q4_K_M.gguf"),
    }))
    expect(parseHuggingFaceReference("www.huggingface.co/unsloth/Qwen-GGUF")).toEqual(Option.some({
      repository: "unsloth/Qwen-GGUF", revision: Option.none(), version: Option.none(), file: Option.none(),
    }))
    expect(parseHuggingFaceReference("unsloth/Qwen-GGUF@abc123:Q4_K_M")).toEqual(Option.some({
      repository: "unsloth/Qwen-GGUF", revision: Option.some("abc123"), version: Option.some("Q4_K_M"), file: Option.none(),
    }))
    expect(parseHuggingFaceReference("hf:unsloth/Qwen-GGUF:Q4_K_M")).toEqual(Option.some({
      repository: "unsloth/Qwen-GGUF", revision: Option.none(), version: Option.some("Q4_K_M"), file: Option.none(),
    }))
    expect(parseHuggingFaceReference("unsloth/Qwen-GGUF/Q4/model-Q4_K_M.gguf")).toEqual(Option.some({
      repository: "unsloth/Qwen-GGUF", revision: Option.none(), version: Option.none(), file: Option.some("Q4/model-Q4_K_M.gguf"),
    }))
    expect(parseHuggingFaceReference("unsloth/Qwen-GGUF@abc123/model-Q4_K_M.gguf")).toEqual(Option.some({
      repository: "unsloth/Qwen-GGUF", revision: Option.some("abc123"), version: Option.none(), file: Option.some("model-Q4_K_M.gguf"),
    }))
    expect(parseHuggingFaceReference("unsloth/Qwen-GGUF@")).toEqual(Option.none())
    expect(parseHuggingFaceReference("unsloth/Qwen-GGUF/not-a-gguf.bin")).toEqual(Option.none())
    expect(parseHuggingFaceReference("https://example.com/unsloth/Qwen-GGUF")).toEqual(Option.none())
  })

  it("reports malformed Hugging Face URL escapes as invalid model references", () => {
    const input = "https://huggingface.co/owner/repo/resolve/main/model%ZZ.gguf"
    expect(parseHuggingFaceReference(input)).toEqual(Option.none())
    expect(pullReference(input)).toMatchObject(Either.left({ message: `${MODEL_REFERENCE_MESSAGE}: ${input}` }))
    expect(parseHuggingFaceReference("https://hf.co/owner/repo/resolve/main/model%20name.gguf")).toMatchObject(
      Option.some({ file: Option.some("model name.gguf") }),
    )
  })

  it("tells local paths from Hugging Face references", () => {
    for (const path of [
      "/models/q.gguf",
      "./q.gguf",
      "../q.gguf",
      "~/models/q.gguf",
      "~\\models\\q.gguf",
      "q.gguf",
      "models/q.gguf",
      "C:\\models\\q.gguf",
      "C:/models/q.gguf",
      ".\\q.gguf",
      "..\\q.gguf",
      "\\models\\q.gguf",
    ]) {
      expect(isLocalPathReference(path), path).toBe(true)
    }
    for (const reference of [
      "owner/repo",
      "owner/repo:Q4",
      "owner/repo:drafter.gguf",
      "incoai/Qwen3.8-Flash-Next-DFlash2-GGUF:Qwen3.8-Flash-Next-DFlash2-Q8_0.gguf",
      "owner/repo@rev:drafter.gguf",
      "owner/repo:sub/drafter.gguf",
      "hf:owner/repo:drafter.gguf",
      "hf:owner/repo@rev:drafter.gguf",
      "hf:owner/repo/drafter.gguf",
      "owner/repo/drafter.gguf",
      "https://huggingface.co/a/b/blob/main/x.gguf",
      "https://hf.co/a/b/resolve/main/x.gguf",
    ]) {
      expect(isLocalPathReference(reference), reference).toBe(false)
    }
    expect(absolutePath("models/q.gguf", "/work")).toBe("/work/models/q.gguf")
    expect(absolutePath("/abs/q.gguf", "/work")).toBe("/abs/q.gguf")
    expect(absolutePath("~", "/work")).not.toContain("~")
    expect(absolutePath("~/q.gguf", "/work")).not.toContain("~")
    expect(absolutePath("~\\q.gguf", "/work")).toBe(absolutePath("~/q.gguf", "/work"))
  })

  it("parses drafter arguments and prints them back", () => {
    const parse = (input: string) => Effect.runSync(parseDrafterArgument(input, "/work"))
    expect(parse("AUTO")).toEqual({ _tag: "Auto" })
    expect(parse("none")).toEqual({ _tag: "None" })
    expect(parse("built-in")).toEqual({ _tag: "Reference", reference: { _tag: "Embedded" } })
    expect(parse("qwen-test:gguf:q4")).toEqual({ _tag: "Lookup", reference: "qwen-test:gguf:q4" })
    expect(parse("z-lab/Qwen-DFlash")).toEqual({ _tag: "Lookup", reference: "z-lab/Qwen-DFlash" })
    expect(parse("drafters/mtp.gguf")).toEqual({ _tag: "Lookup", reference: "/work/drafters/mtp.gguf" })
    expect(parse("owner/Model-GGUF/MTP/mtp.gguf")).toEqual({ _tag: "Lookup", reference: "owner/Model-GGUF/MTP/mtp.gguf" })
    expect(parse("incoai/Qwen3.8-Flash-Next-DFlash2-GGUF:Qwen3.8-Flash-Next-DFlash2-Q8_0.gguf")).toEqual({
      _tag: "Lookup",
      reference: "incoai/Qwen3.8-Flash-Next-DFlash2-GGUF:Qwen3.8-Flash-Next-DFlash2-Q8_0.gguf",
    })
    expect(parse("owner/Model-GGUF@main:mtp.gguf")).toEqual({ _tag: "Lookup", reference: "owner/Model-GGUF@main:mtp.gguf" })
    expect(parse("hf:owner/Model-GGUF:mtp.gguf")).toEqual({ _tag: "Lookup", reference: "hf:owner/Model-GGUF:mtp.gguf" })
    expect(parse("hf:owner/Model-GGUF/mtp.gguf")).toEqual({ _tag: "Lookup", reference: "hf:owner/Model-GGUF/mtp.gguf" })
    expect(drafterReferenceArgument({ _tag: "Embedded" })).toBe("built-in")
    expect(drafterReferenceArgument({ _tag: "Local", path: "/d.gguf" })).toBe("/d.gguf")
  })

  it("parses context window arguments (auto, k/m suffixes, exact integers >= 4096)", () => {
    const parse = (input: string) => Effect.runSync(Effect.either(parseContextArgument(input)))
    expect(parse("auto")).toEqual(Either.right({ _tag: "Auto" }))
    expect(parse("AUTO")).toEqual(Either.right({ _tag: "Auto" }))
    expect(parse("24k")).toEqual(Either.right({ _tag: "Fixed", tokens: 24_576 }))
    expect(parse("64K")).toEqual(Either.right({ _tag: "Fixed", tokens: 65_536 }))
    expect(parse("1m")).toEqual(Either.right({ _tag: "Fixed", tokens: 1_048_576 }))
    expect(parse("4096")).toEqual(Either.right({ _tag: "Fixed", tokens: 4_096 }))
    expect(parse("131072")).toEqual(Either.right({ _tag: "Fixed", tokens: 131_072 }))
    expect(Either.isLeft(parse("2048"))).toBe(true)
    expect(Either.isLeft(parse("2k"))).toBe(true)
    expect(Either.isLeft(parse("0"))).toBe(true)
    expect(Either.isLeft(parse("abc"))).toBe(true)
  })

  it("round-trips every binary and decimal context rung through formatContextArgument -> parseContextArgument (#589)", () => {
    const cases: readonly (readonly [number, string])[] = [
      [4_096, "4k"],
      [16_384, "16k"],
      [24_576, "24k"],
      [32_768, "32k"],
      [40_960, "40k"],
      [65_536, "64k"],
      [100_000, "100000"],
      [128_000, "125k"],
      [131_000, "131000"],
      [131_072, "128k"],
      [200_000, "200000"],
      [262_144, "256k"],
      [1_000_000, "1000000"],
      [1_048_576, "1m"],
    ]
    for (const [tokens, expectedArg] of cases) {
      const arg = formatContextArgument(tokens)
      expect(arg).toBe(expectedArg)
      const parsed = Effect.runSync(Effect.either(parseContextArgument(arg)))
      expect(parsed).toEqual(Either.right({ _tag: "Fixed", tokens }))
    }
  })

  it("decodes canonical model IDs and rejects legacy or malformed IDs", () => {
    const result = Effect.runSync(Effect.either(decodeModelId("qwen-test:gguf:q4")))
    expect(result).toMatchObject(Either.left({ message: "Invalid model ID: qwen-test:gguf:q4" }))
    const local = "local:my-finetune-q4_k_m:eeeeeeeeeeee"
    expect(Effect.runSync(Effect.either(decodeModelId(local)))).toEqual(Either.right(local))
    // The pre-release form, a whole digest with no label, is no longer a model ID.
    expect(Effect.runSync(Effect.either(decodeModelId(`local:${"e".repeat(64)}`))))
      .toMatchObject(Either.left({ message: `Invalid model ID: local:${"e".repeat(64)}` }))
  })
})

describe("drafterReferenceMatches", () => {
  const hub = { _tag: "HuggingFace", repository: "owner/Model-GGUF", commit: "abc", path: "MTP/mtp-Model-Q8_0.gguf" } as const
  it("matches a listed Hub drafter by repository and file", () => {
    expect(drafterReferenceMatches("owner/model-gguf:MTP/mtp-Model-Q8_0.gguf", hub as never)).toBe(true)
    expect(drafterReferenceMatches("owner/Model-GGUF@main:MTP/mtp-Model-Q8_0.gguf", hub as never)).toBe(true)
    expect(drafterReferenceMatches("hf:owner/Model-GGUF:MTP/mtp-Model-Q8_0.gguf", hub as never)).toBe(true)
    expect(drafterReferenceMatches("hf:owner/Model-GGUF@main:MTP/mtp-Model-Q8_0.gguf", hub as never)).toBe(true)
    expect(drafterReferenceMatches("owner/Model-GGUF/MTP/mtp-Model-Q8_0.gguf", hub as never)).toBe(true)
    expect(drafterReferenceMatches("hf:owner/Model-GGUF/MTP/mtp-Model-Q8_0.gguf", hub as never)).toBe(true)
    expect(drafterReferenceMatches(drafterReferenceArgument(hub as never), hub as never)).toBe(true)
    expect(drafterReferenceMatches("https://huggingface.co/owner/Model-GGUF/blob/main/MTP/mtp-Model-Q8_0.gguf", hub as never)).toBe(true)
    expect(drafterReferenceMatches("https://hf.co/owner/Model-GGUF/resolve/main/MTP/mtp-Model-Q8_0.gguf", hub as never)).toBe(true)
  })
  it("rejects other files, repositories, and kinds", () => {
    expect(drafterReferenceMatches("owner/Model-GGUF:other.gguf", hub as never)).toBe(false)
    expect(drafterReferenceMatches("other/Model-GGUF:MTP/mtp-Model-Q8_0.gguf", hub as never)).toBe(false)
    expect(drafterReferenceMatches("owner/Model-GGUF:MTP/mtp-Model-Q8_0.gguf", { _tag: "Embedded" } as never)).toBe(false)
  })
  it("returns false cleanly for malformed percent-encoding instead of throwing URIError", () => {
    expect(drafterReferenceMatches("https://huggingface.co/owner/Model-GGUF/resolve/main/model%ZZ.gguf", hub as never)).toBe(false)
    expect(drafterReferenceMatches("owner/Model-GGUF:model%ZZ.gguf", hub as never)).toBe(false)
  })
  it("matches a local drafter by absolute path", () => {
    expect(drafterReferenceMatches("/models/draft.gguf", { _tag: "Local", path: "/models/draft.gguf" } as never)).toBe(true)
  })
})

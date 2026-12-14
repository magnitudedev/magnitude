import { Effect, Option } from "effect"
import { describe, expect, it, vi } from "vitest"
import { HuggingFaceFormModelIdSchema, ModelSourceUnavailable } from "@magnitudedev/sdk"
import { acquisitionHint, parseModelPart, pull, pullPart, pullJson, readSearch, renderInspection, renderPull, type PullResult } from "./hugging-face-runtime"
import type { CliModelsClient } from "./inference-client"
import { parseDrafterArgument, parsePullReference } from "./model-references"
import { fitsAssessment, makeHardware, makeInspection, TEST_REPOSITORY } from "./fixtures/inference"

const catalogModel = HuggingFaceFormModelIdSchema.make("hf:unsloth/Qwen-Test-GGUF/Qwen-Test-UD-Q4_K_XL.gguf")
const [tooLarge, onDisk, recommended, unsupported] = makeInspection().versions

describe("models show with a named version that doesn't run here", () => {
  it("explains a too-large version, how to force it, and the recommended version", () => {
    const inspection = makeInspection({ selectedVersion: Option.some("Q8_K_P") })
    expect(acquisitionHint(inspection)).toBe([
      `Q8_K_P needs 8.6 GB more memory than this computer can provide. Download it anyway with: magnitude models pull ${TEST_REPOSITORY}:Q8_K_P --force`,
      `The recommended version is Q4_K_P. Download: magnitude models pull ${TEST_REPOSITORY}:Q4_K_P`,
    ].join("\n"))
    expect(renderInspection({ inspection, drafters: [], models: [], memory: "Device" })).not.toContain("No version of this model runs")
  })

  it("explains an unsupported version with its reasons and points to the recommended version", () => {
    const hint = acquisitionHint(makeInspection({ selectedVersion: Option.some("Q2_K_P") }))
    expect(hint).toBe([
      "Magnitude can't run Q2_K_P: Uses Q2_K weights, which Magnitude doesn't support yet.",
      `The recommended version is Q4_K_P. Download: magnitude models pull ${TEST_REPOSITORY}:Q4_K_P`,
    ].join("\n"))
  })

  it("says other versions run when none is recommended, and that nothing runs only when nothing does", () => {
    const withoutRecommendation = makeInspection({
      selectedVersion: Option.some("Q8_K_P"),
      versions: [tooLarge!, { ...onDisk!, recommended: false }],
    })
    expect(acquisitionHint(withoutRecommendation).split("\n").at(-1)).toBe("Other versions run here; see the table above.")
    const nothingRuns = makeInspection({ selectedVersion: Option.some("Q8_K_P"), versions: [tooLarge!, unsupported!] })
    expect(acquisitionHint(nothingRuns).split("\n")).toEqual([
      `Q8_K_P needs 8.6 GB more memory than this computer can provide. Download it anyway with: magnitude models pull ${TEST_REPOSITORY}:Q8_K_P --force`,
      "No version of this model runs on this computer.",
    ])
  })

  it("never marks a named version that can't run as selected", () => {
    for (const label of ["Q8_K_P", "Q2_K_P"]) {
      const output = renderInspection({ inspection: makeInspection({ selectedVersion: Option.some(label) }), drafters: [], models: [], memory: "Device" })
      expect(output).not.toContain("(selected)")
      expect(output).toMatch(/^Q4_K_P .*Fits \(recommended\)$/m)
    }
    expect(renderInspection({ inspection: makeInspection({ selectedVersion: Option.some("Q6_K_P") }), drafters: [], models: [], memory: "Device" }))
      .toMatch(/^Q6_K_P .*Fits \(selected\) · already on this computer$/m)
  })

  it("keeps the download hint for a named version that fits", () => {
    expect(acquisitionHint(makeInspection({ selectedVersion: Option.some("Q6_K_P") })))
      .toBe(`Download: magnitude models pull ${TEST_REPOSITORY}:Q6_K_P`)
  })
})

describe("adding a Hugging Face version through pull", () => {
  it("points models show at pulling the recommended version", () => {
    const inspection = makeInspection({
      versions: [{ ...recommended!, assessment: Option.some(fitsAssessment()) }],
    })
    expect(acquisitionHint(inspection))
      .toBe(`Download: magnitude models pull ${TEST_REPOSITORY}:Q4_K_P`)
  })

  const addedResult = (outcome: "Started" | "AlreadyOnThisComputer"): PullResult => ({
    _tag: "HuggingFace",
    repository: TEST_REPOSITORY,
    versionRequested: false,
    added: {
      modelId: catalogModel,
      version: "Q4_K_P",
      drafter: Option.none(),
      outcome,
      drafterDownloadStarted: false,
    },
  })

  it("renders started and already-on-disk Hugging Face pull outcomes", () => {
    expect(renderPull(addedResult("Started"))).toBe([
      `Downloading ${TEST_REPOSITORY}:Q4_K_P (the recommended version).`,
      "Drafter: none",
      `Model ID: ${catalogModel}`,
      `Check progress: magnitude models show ${catalogModel}`,
      "",
    ].join("\n"))
    expect(renderPull(addedResult("AlreadyOnThisComputer"))).toBe([
      `${TEST_REPOSITORY}:Q4_K_P (the recommended version) is already on this computer. Nothing to download.`,
      "Drafter: none",
      `Model ID: ${catalogModel}`,
      `Load it: magnitude models load ${catalogModel}`,
      "",
    ].join("\n"))
  })

  it("passes the service's added model through pull and its JSON", async () => {
    const addHuggingFaceModel = vi.fn(() => Effect.succeed({
      modelId: catalogModel,
      version: "Q4_K_P",
      drafter: Option.none(),
      outcome: "Started" as const,
      drafterDownloadStarted: false,
    }))
    const client = { models: { addHuggingFaceModel } } as unknown as CliModelsClient
    const reference = Effect.runSync(parsePullReference(TEST_REPOSITORY))
    const result = await Effect.runPromise(pull(client, TEST_REPOSITORY, reference, Effect.runSync(parseDrafterArgument("auto", "/work"))))
    expect(addHuggingFaceModel).toHaveBeenCalledWith(expect.objectContaining({ repository: TEST_REPOSITORY, drafter: { _tag: "Auto" } }))
    expect(result).toEqual(addedResult("Started"))
    const document = await Effect.runPromise(pullJson.encode(result))
    expect(document).toEqual({
      _tag: "HuggingFace",
      repository: TEST_REPOSITORY,
      versionRequested: false,
      added: { modelId: catalogModel, version: "Q4_K_P", outcome: "Started", drafterDownloadStarted: false },
    })
  })
})

describe("downloading one model part", () => {
  it("downloads only the projector of a model and says so", async () => {
    const downloadModelPart = vi.fn(() => Effect.succeed({ started: true }))
    const syncLocalModel = vi.fn(() => Effect.die("only the part is downloaded"))
    const client = { models: { downloadModelPart, syncLocalModel } } as unknown as CliModelsClient
    const part = Effect.runSync(parseModelPart("projector"))
    const result = await Effect.runPromise(pullPart(client, catalogModel, part))
    expect(downloadModelPart).toHaveBeenCalledWith({ modelId: catalogModel, part: "Projector" })
    expect(syncLocalModel).not.toHaveBeenCalled()
    expect(renderPull(result)).toBe([
      `Downloading only the image input for ${catalogModel}.`,
      `Check progress: magnitude models show ${catalogModel}`,
      "",
    ].join("\n"))
    expect(await Effect.runPromise(pullJson.encode(result)))
      .toEqual({ _tag: "Part", modelId: catalogModel, part: "Projector", started: true })
    expect(renderPull({ ...result, started: false } as PullResult)).toBe(`${catalogModel} already has its image input. Nothing to download.\n`)
  })

  it("accepts only projector or drafter", () => {
    expect(Effect.runSync(parseModelPart("Drafter"))).toBe("Drafter")
    expect(Effect.runSync(Effect.flip(parseModelPart("weights"))).message).toBe("--only takes projector or drafter, not weights.")
  })
})

describe("offline Hugging Face search error", () => {
  it("normalizes raw upstream search failures to a clean user-facing message", async () => {
    const client = {
      models: {
        searchHuggingFaceModels: () => Effect.fail(new ModelSourceUnavailable({
          reason: "SourceUnreachable",
          message: "reqwest::Error { kind: Request, source: failed to lookup address information }",
          retryable: true,
        })),
        getLocalEnvironment: () => Effect.succeed({ hardware: makeHardware() }),
      },
    } as unknown as CliModelsClient
    const error = await Effect.runPromise(Effect.flip(readSearch(client, "qwen", Option.none(), Option.none())))
    expect(error).toBeInstanceOf(ModelSourceUnavailable)
    expect((error as ModelSourceUnavailable).message).toBe("Hugging Face search failed. Check your connection and try again.")
  })
})

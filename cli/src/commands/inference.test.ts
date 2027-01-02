import { Command } from "@commander-js/extra-typings"
import { Effect, Option, Stream } from "effect"
import {
  HuggingFaceFormModelIdSchema,
  DirectoryNotFound,
  LocalFormModelIdSchema,
  LocalInferenceAcceleratorIdSchema,
  LocalInferenceDeviceIdSchema,
  LocalInferenceMemoryDomainIdSchema,
  ModelVersionNotRunnable,
  CountryCodeSchema,
  LabIdSchema,
  type LocalInferenceHardware,
  type LocalModel,
  type ModelCatalogState,
} from "@magnitudedev/sdk"
import { afterEach, describe, expect, it, vi } from "vitest"
import {
  ADDED_MODEL_ID,
  catalogState,
  doesNotFitAssessment,
  fitsAssessment,
  FOUND_MODEL_ID,
  makeAcquiringModel,
  makeAddedModel,
  makeCatalogModel,
  makeDrafterCandidate,
  makeDrafterCandidates,
  makeFoundModel,
  makeHardware,
  makeFolderModel,
  makeInspection,
  makeInstalledCatalogModel,
  makeLocations,
  makePreparation,
  makeSearchResponse,
  listedSearch,
  searchChecks,
  makeUnsupportedLocalModel,
  makeUnsupportedSearchResult,
  TEST_COMMIT,
  TEST_REPOSITORY,
  unsupportedAssessment,
  unreadableAssessment,
  recommendedModel,
} from "./fixtures/inference"
import { drafterVerdictLabel, renderDrafterChoices } from "./drafter-output"
import { registerInferenceCommands } from "./inference"
import { CliModelsConnection, type CliModelsClient } from "./inference-client"
import { parseContextArgument, parseDrafterArgument, parsePullReference } from "./model-references"
import { asJson, jsonDocument, renderCommandError, runCommand } from "./output"
import { findModel, fitDetailSections } from "./model-format"
import { describeLocalHardware } from "./inference-format"
import {
  addModelFolder,
  cancelDownload,
  familiesJson,
  devicesViewFromHardware,
  hardwareJson,
  hideModel,
  inspectionJson,
  resetMemoryLimits,
  setMemoryLimits,
  showMemoryLimits,
  listModels,
  loadInstance,
  modelDetailJson,
  modelsListJson,
  pullJson,
  pullModel,
  removeModel,
  removeModelFolder,
  renderFamilies,
  renderDevices,
  renderContextRungs,
  renderHardware,
  manageModelContext,
  manageModelSampling,
  setDevices,
  renderInspection,
  renderPreparation,
  downloadSizeLine,
  execute,
  renderModelDetail,
  parseAutomaticLocation,
  renderModelLocations,
  renderPull,
  renderRecommendations,
  renderSearch,
  renderSetDrafter,
  renderRemoval,
  searchHuggingFace,
  searchJson,
  setModelDrafter,
  showModel,
  showRecommendations,
  unhideModel,
  versionVerdict,
  ModelLocationsJsonSchema,
  modelDetailResultJson,
  modelsListResultJson,
  recommendationsJson,
  pull,
  readModelDetail,
  readModelsList,
  readSearch,
  renderModelDetailResult,
  renderModelsList,
  renderModelsListResult,
  setDrafter,
  type ModelsListView,
} from "./inference-runtime"

afterEach(() => {
  vi.restoreAllMocks()
  process.exitCode = undefined
})

const capture = async (command: () => Effect.Effect<void> | Promise<void>) => {
  let stdout = ""
  let stderr = ""
  vi.spyOn(process.stdout, "write").mockImplementation((chunk) => { stdout += String(chunk); return true })
  vi.spyOn(process.stderr, "write").mockImplementation((chunk) => { stderr += String(chunk); return true })
  await execute(command())
  return { stdout, stderr, exitCode: process.exitCode }
}

const fakeClient = (handlers: Record<string, (payload: never) => Effect.Effect<unknown, unknown> | Stream.Stream<unknown, unknown>>) => {
  const models = Object.fromEntries(Object.entries(handlers).map(([name, handler]) => [name, vi.fn(handler)]))
  return { client: { models } as unknown as CliModelsClient, models }
}

/** The inspection subscription: its result, then open until the subscriber leaves. */
const inspected = (inspection: unknown) => () =>
  Stream.concat(Stream.make({ _tag: "Inspected", inspection }), Stream.never)

const run = <A>(effect: Effect.Effect<A, unknown>) => Effect.runPromise(Effect.either(effect))

const statusView = (overrides: Partial<ModelsListView> = {}): ModelsListView => ({
  models: [],
  unsupported: [],
  hidden: [],
  all: false,
  preparation: makePreparation(),
  warnings: [],
  ...overrides,
})

const leafCommands = (command: Command): Command[] => command.commands.length === 0
  ? [command as Command]
  : command.commands.flatMap((child) => leafCommands(child as Command))

const program = () => {
  const root = new Command().name("magnitude").exitOverride().configureOutput({ writeErr: () => {}, writeOut: () => {} })
  registerInferenceCommands(root)
  return root
}

describe("inference argument validation", () => {
  it.each([
    [() => showRecommendations("USA", "10"), "Country must be a two-letter ISO 3166-1 code, such as US"],
    [() => showRecommendations(undefined, "0"), "Limit must be a positive integer"],
    [() => showModel(""), "Expected a model ID, a Hugging Face link, or owner/repo[:QUANT]: "],
    [() => showModel("not:a model"), "Expected a model ID, a Hugging Face link, or owner/repo[:QUANT]: not:a model"],
    [() => pullModel(""), "Expected a model ID, a Hugging Face link, or owner/repo[:QUANT]: "],
    [() => pullModel("not a model"), "Expected a model ID, a Hugging Face link, or owner/repo[:QUANT]: not a model"],
    [() => pullModel("https://example.com/owner/repo"), "Expected a model ID, a Hugging Face link, or owner/repo[:QUANT]: https://example.com/owner/repo"],
    [() => pullModel("test:gguf:q4", { drafter: "none" }), "Change this model's drafter with: magnitude models drafter test:gguf:q4 <auto | none | drafter>"],
    [() => pullModel("owner/repo", { drafter: " " }), "Drafter must be auto, none, built-in, a Hugging Face reference, or a GGUF path"],
    [() => cancelDownload(""), "Invalid model ID: "],
    [() => removeModel("nonsense"), "Invalid model ID: nonsense"],
    [() => loadInstance("local:not-a-digest"), "Invalid model ID: local:not-a-digest"],
    [() => searchHuggingFace("  "), "Search query must not be empty"],
    [() => searchHuggingFace("qwen", { limit: "51" }), "Limit must be an integer from 1 to 50"],
    [() => searchHuggingFace("qwen", { limit: "0" }), "Limit must be an integer from 1 to 50"],
    [() => showModel("/models/qwen.gguf"), "Expected a model ID, a Hugging Face link, or owner/repo[:QUANT]: /models/qwen.gguf"],
    [() => setModelDrafter("garbage", "auto"), "Invalid model ID: garbage"],
    [() => hideModel("nope"), "Invalid model ID: nope"],
    [() => unhideModel("nope"), "Invalid model ID: nope"],
    [() => addModelFolder(""), "Expected a folder path"],
    [() => removeModelFolder("  "), "Expected a folder path"],
  ])("rejects invalid input before acquiring a service (%#)", async (command, message) => {
    const result = await capture(command)
    expect(result.stderr).toBe(`${message}\n`)
    expect(result.stdout).toBe("")
    expect(result.exitCode).toBe(1)
  })
})

describe("inference command surface", () => {
  it("puts finding, downloading, and running models under models", () => {
    const root = program()
    expect(root.commands.map((command) => command.name())).toEqual(["hardware", "devices", "memory", "models"])
    const devices = root.commands[1]!
    expect(devices.commands.map((command) => command.name())).toEqual(["list", "set"])
    const memory = root.commands[2]!
    expect(memory.commands.map((command) => command.name())).toEqual(["show", "set", "reset"])
    const models = root.commands[3]!
    expect(models.commands.map((command) => command.name())).toEqual([
      "list", "recommend", "search", "show", "pull", "cancel", "load", "stop", "rm", "drafter", "context", "vision", "sampling", "hide", "unhide", "folders", "families",
    ])
    expect(models.commands[15]!.commands.map((command) => command.name())).toEqual(["list", "add", "remove", "enable", "disable"])
    expect(models.commands[7]!.registeredArguments.map((argument) => argument.required)).toEqual([false])
  })

  it("accepts --json on every inference command", () => {
    const leaves = leafCommands(program())
    expect(leaves.length).toBe(27)
    for (const command of leaves) {
      expect(command.options.map(({ long }) => long), command.name()).toContain("--json")
    }
  })

  it("declares the options and arguments of each command", () => {
    const shape = Object.fromEntries(leafCommands(program()).map((command) => [
      `${command.parent!.name()} ${command.name()}`,
      {
        arguments: command.registeredArguments.map((argument) => `${argument.required ? "<" : "["}${argument.name()}${argument.required ? ">" : "]"}`),
        options: command.options.map(({ long }) => long).filter((long) => long !== "--json"),
      },
    ]))
    expect(shape).toEqual({
      "magnitude hardware": { arguments: [], options: [] },
      "devices list": { arguments: [], options: [] },
      "devices set": { arguments: ["<selection>"], options: [] },
      "memory show": { arguments: [], options: [] },
      "memory set": { arguments: [], options: ["--ram-max", "--ram-reserve", "--vram-max", "--vram-reserve", "--device"] },
      "memory reset": { arguments: [], options: ["--device"] },
      "models list": { arguments: [], options: ["--all", "--hidden", "--sort"] },
      "models recommend": { arguments: [], options: ["--country", "--limit"] },
      "models search": { arguments: ["<query>"], options: ["--limit", "--more", "--sort", "--fits", "--min-speed"] },
      "models show": { arguments: ["<model>"], options: [] },
      "models pull": { arguments: ["<model>"], options: ["--drafter", "--context", "--no-vision", "--force", "--only"] },
      "models cancel": { arguments: ["<model-id>"], options: [] },
      "models load": { arguments: ["<model-id>"], options: [] },
      "models stop": { arguments: ["[model-id]"], options: [] },
      "models rm": { arguments: ["<model-id>"], options: [] },
      "models drafter": { arguments: ["<model-id>", "<drafter>"], options: [] },
      "models context": { arguments: ["<model-id>", "[context]"], options: [] },
      "models vision": { arguments: ["<model-id>", "<state>"], options: [] },
      "models sampling": {
        arguments: ["<model-id>"],
        options: [
          "--temperature",
          "--top-p",
          "--top-k",
          "--min-p",
          "--repetition-penalty",
          "--presence-penalty",
          "--frequency-penalty",
          "--reset",
        ],
      },
      "models hide": { arguments: ["<model-id>"], options: [] },
      "models unhide": { arguments: ["<model-id>"], options: [] },
      "folders list": { arguments: [], options: [] },
      "folders add": { arguments: ["<path>"], options: [] },
      "folders remove": { arguments: ["<path>"], options: [] },
      "folders enable": { arguments: ["<location>"], options: [] },
      "folders disable": { arguments: ["<location>"], options: [] },
      "models families": { arguments: [], options: [] },
    })
  })

  it("gives every command and option help text", () => {
    for (const command of leafCommands(program())) {
      expect(command.description().length, command.name()).toBeGreaterThan(0)
      for (const option of command.options) expect(option.description.length).toBeGreaterThan(0)
      for (const argument of command.registeredArguments) expect(argument.description.length).toBeGreaterThan(0)
    }
  })

  it.each([
    [["models", "search"]],
    [["models", "show"]],
    [["models", "pull"]],
    [["models", "rm"]],
    [["models", "drafter", "hf:a/b/c.gguf"]],
    [["models", "hide"]],
    [["models", "unhide"]],
    [["models", "folders", "add"]],
    [["models", "folders", "remove"]],
    [["models", "folders", "enable"]],
    [["models", "folders", "disable"]],
  ])("requires arguments: %j", async (args) => {
    await expect(program().parseAsync(args, { from: "user" })).rejects.toMatchObject({ code: "commander.missingArgument" })
  })

  it.each([
    [["models", "search", "qwen", "--quant", "Q4"]],
    [["models", "folders", "list", "--all"]],
    [["models", "stop", "--force"]],
  ])("rejects unknown options: %j", async (args) => {
    await expect(program().parseAsync(args, { from: "user" })).rejects.toMatchObject({ code: "commander.unknownOption" })
  })
})

describe("recommendations, families, and assessment progress", () => {
  it("renders assessment progress", () => {
    const measured = makeCatalogModel()
    expect(renderPreparation(makePreparation(3, 4), [measured])).toBe("Assessment: In progress - 3 of 4 models assessed")
    expect(renderPreparation(makePreparation(4, 4), [measured])).toBe("Assessment: Complete - 4 of 4 models assessed")
    const measuring = makeCatalogModel({ servingState: { ...measured.servingState, assessment: {
      ...fitsAssessment(), residency: { _tag: "Resident", performance: { _tag: "Pending", measurement: { _tag: "Measuring", progress: Option.none() } } } } } as typeof measured.servingState })
    expect(renderPreparation(makePreparation(4, 4), [measured, measuring]))
      .toBe("Assessment: In progress - 4 of 4 models assessed, measuring the speed of 1 quant")
  })

  it("says recommendations may change while quants are still measured, even once every model is assessed", () => {
    const model = makeCatalogModel()
    const view = { catalog: catalogState([model]), models: [model], hardware: makeHardware(), developerCountry: Option.none() }
    expect(renderRecommendations({ ...view, recommended: [model].map(recommendedModel), unmeasured: 3 }))
      .toContain("Measuring 3 more quants; recommendations may change.")
    const empty = renderRecommendations({ ...view, recommended: [], unmeasured: 1 }).split("\n")
    expect(empty[0]).toBe("Magnitude is still measuring how models run on this computer.")
    expect(empty[1]).toBe("Measuring 1 more quant; recommendations may change.")
    expect(renderRecommendations({ ...view, recommended: [], unmeasured: 0 }).split("\n")[0]).toBe("No models run on this computer.")
  })

  it("shows each recommendation's chosen quant with its speed, context and placement, and its ladder", () => {
    const model = makeCatalogModel()
    const lines = renderRecommendations({ catalog: catalogState([model]), models: [model], hardware: makeHardware(), developerCountry: Option.none(), recommended: [model].map(recommendedModel), unmeasured: 0 }).split("\n")
    expect(lines.slice(3, 9)).toEqual([
      "1. Qwen Test (UD-Q4_K_XL) - Alibaba (CN) - Intelligence 75%",
      "   4-bit unsloth UD-Q4_K_XL - 17.2 GB - ~24 tok/s - 32K context - Fits in GPU",
      "   Model ID: hf:unsloth/Qwen-Test-GGUF/Qwen-Test-UD-Q4_K_XL.gguf",
      "   Acceleration DFlash - tools, structured output",
      "   QUANT                       SIZE     SPEED      CONTEXT  PLACEMENT    MODEL ID",
      "   4-bit unsloth UD-Q4_K_XL *  17.2 GB  ~24 tok/s  32K      Fits in GPU  hf:unsloth/Qwen-Test-GGUF/Qwen-Test-UD-Q4_K_XL.gguf",
    ])
  })

  it("lists the families Magnitude runs", () => {
    const families = [
      { name: "Qwen", developer: { lab: LabIdSchema.make("qwen"), name: "Alibaba", country: CountryCodeSchema.make("CN") }, architectures: ["qwen3", "qwen3moe"] as const, status: "Supported" as const },
      { name: "DeepSeek", developer: { lab: LabIdSchema.make("deepseek"), name: "DeepSeek", country: CountryCodeSchema.make("CN") }, architectures: ["deepseek4"] as const, status: "ComingSoon" as const },
    ]
    expect(renderFamilies(families)).toBe([
      "Model families Magnitude runs; their finetunes run too",
      "",
      "FAMILY    DEVELOPER  COUNTRY  ARCHITECTURES    STATUS",
      "Qwen      Alibaba    CN       qwen3, qwen3moe  Supported",
      "DeepSeek  DeepSeek   CN       deepseek4        Coming soon",
      "",
    ].join("\n"))
    expect(Effect.runSync(familiesJson.encode(families))).toMatchObject({ families: [{ name: "Qwen", status: "Supported" }, { name: "DeepSeek" }] })
  })

  it("ends recommendations with the methodology and Hugging Face hints", () => {
    const model = makeCatalogModel()
    const view = { catalog: catalogState([model]), models: [model], hardware: makeHardware(), developerCountry: Option.none() }
    const lines = renderRecommendations({ ...view, recommended: [model].map(recommendedModel), unmeasured: 0 }).trimEnd().split("\n")
    expect(lines.at(-2)).toBe("Learn more: magnitude docs recommendations")
    expect(lines.at(-1)).toBe("Looking for a specific version, finetune, or uncensored model? magnitude models search \"<model name>\"")
    expect(renderRecommendations({ ...view, recommended: [], unmeasured: 0 }).trimEnd().split("\n").at(-1)).toContain("magnitude models search")
  })

  it("heads recommendations with the machine, and lists the device in use before available ones", () => {
    const base = makeHardware({ productName: Option.some("Workstation") })
    const system = LocalInferenceMemoryDomainIdSchema.make("system")
    const igpu = { ...base.accelerators[0]!, acceleratorId: LocalInferenceAcceleratorIdSchema.make("igpu"), name: "Integrated graphics",
      executors: [{ deviceId: LocalInferenceDeviceIdSchema.make("vulkan:0"), backend: "vulkan" as const, memoryDomainIds: [system] }] }
    const hardware = { ...base, accelerators: [igpu, ...base.accelerators],
      memoryDomains: [{ memoryDomainId: system, kind: "System" as const, totalBytes: base.totalSystemMemoryBytes, availableBytes: Option.none() }, ...base.memoryDomains] }
    const model = makeCatalogModel()
    const lines = renderRecommendations({ catalog: catalogState([model]), models: [model], hardware, developerCountry: Option.none(), recommended: [model].map(recommendedModel), unmeasured: 0 }).split("\n")
    expect(lines[1]).toBe("Workstation · Test CPU - 64 GB")
    expect(describeLocalHardware(hardware).accelerators).toEqual([
      { name: "Test GPU", details: "24 GB VRAM · CUDA acceleration · in use" },
      { name: "Integrated graphics", details: "shares system memory · available" },
    ])
  })

  it("breaks a fitting model's memory into weights, context and overhead in model details", () => {
    const GB = 1_000_000_000
    const fitting = (served: number) => {
      const model = makeCatalogModel()
      if (model.servingState._tag !== "Assessed") {
        throw new Error("the fixture model fits")
      }
      return makeCatalogModel({ servingState: { ...model.servingState, assessment: {
        ...fitsAssessment(),
        profile: { contextLength: 1_048_576 },
        served: { contextLength: served },
        memory: { domains: [], totalRequiredBytes: 45.4 * GB, requiredSystemMemoryBytes: 0, breakdown: { weightsBytes: 36 * GB, contextBytes: 7.1 * GB, overheadBytes: 2.3 * GB } },
      } } })
    }
    const full = fitting(1_048_576)
    const line = /Breakdown +Weights 36 GB · 1M context 7\.1 GB · Overhead 2\.3 GB\n/
    expect(renderModelDetail({ model: full, models: [full], hardware: makeHardware(), drafters: { _tag: "NotApplicable" }, hidden: false })).toMatch(line)
    const reduced = fitting(262_144)
    expect(renderModelDetail({ model: reduced, models: [reduced], hardware: makeHardware(), drafters: { _tag: "NotApplicable" }, hidden: false }))
      .toContain("256K context 7.1 GB · Overhead 2.3 GB (full 1M doesn’t fit)")
  })

  it("shows every quant of a catalog model, and where the chosen one's bytes are and its speed at each depth", () => {
    const small = makeCatalogModel()
    const large = makeCatalogModel({ modelId: HuggingFaceFormModelIdSchema.make("hf:unsloth/Qwen-Test-GGUF/Qwen-Test-UD-Q8_K_XL.gguf"), storageBytes: small.storageBytes * 2 })
    const lines = renderModelDetail({ model: small, models: [small, large], hardware: makeHardware(), drafters: { _tag: "NotApplicable" }, hidden: false }).split("\n")
    const placement = lines.indexOf("Placement - Fits in GPU")
    expect(lines.slice(placement, placement + 8)).toEqual([
      "Placement - Fits in GPU",
      "  GPU  19.3 GB",
      "  RAM  2.1 GB",
      "",
      "Estimated decode speed",
      "  25K context           ~28 tok/s",
      "  32K context (served)  ~24 tok/s",
      "",
    ])
    const quants = lines.indexOf("Quants")
    expect(lines[quants + 1]).toMatch(/^QUANT\s+SIZE\s+SPEED\s+CONTEXT\s+PLACEMENT\s+MODEL ID$/)
    expect(lines[quants + 2]).toMatch(/^4-bit unsloth UD-Q4_K_XL \*\s+17\.2 GB\s+~24 tok\/s\s+32K\s+Fits in GPU\s+hf:unsloth\/Qwen-Test-GGUF\/Qwen-Test-UD-Q4_K_XL\.gguf$/)
    expect(lines[quants + 3]).toMatch(/hf:unsloth\/Qwen-Test-GGUF\/Qwen-Test-UD-Q8_K_XL\.gguf$/)
  })

  it("prints the search command for other versions in catalog details", () => {
    const model = makeCatalogModel()
    expect(renderModelDetail({ model, models: [model], hardware: makeHardware(), drafters: { _tag: "NotApplicable" }, hidden: false }).trimEnd().split("\n").at(-1))
      .toBe("Other versions: magnitude models search \"Qwen Test\"")
  })
})

describe("placement wording", () => {
  it("says a model on a machine without a GPU in use is held in RAM", () => {
    const sections = fitDetailSections(Option.some(fitsAssessment()), "System")
    expect(sections).toContain("Placement - Fits in RAM")
    expect(sections.join("\n")).toMatch(/RAM\s+\S/)
    expect(sections.join("\n")).not.toMatch(/GPU/)
  })
})

describe("Hugging Face search", () => {
  it("lists repositories with their base model and how their recommended quant runs here, and those not checked in time apart", () => {
    const output = renderSearch({ query: "qwen test", response: makeSearchResponse(), memory: "Device" })
    expect(output).toBe([
      "Hugging Face models matching \"qwen test\"",
      "",
      "MODEL                 BASE MODEL                  QUANT                  SIZE     SPEED      PLACEMENT    DOWNLOADS  REPOSITORY",
      "Qwen Test Uncensored  Finetune of Qwen/Qwen-Test  4-bit HauhauCS Q4_K_P  23.4 GB  ~24 tok/s  Fits in GPU  48K        HauhauCS/Qwen-Test-Uncensored-GGUF",
      "",
      "Not checked in time",
      "",
      "MODEL                  BASE MODEL  DOWNLOADS  REPOSITORY",
      "Qwen Test abliterated  —           912        huihui-ai/Qwen-Test-abliterated-GGUF",
      "",
      "See every quant: magnitude models show <repository>",
      "",
    ].join("\n"))
  })

  it("labels a repository whose files need access on Hugging Face", () => {
    const [first, ...rest] = makeSearchResponse().results
    const output = renderSearch({ query: "qwen test", response: makeSearchResponse({ results: [{ ...first!, gated: true }, ...rest] }), memory: "Device" })
    expect(output).toContain("Qwen Test Uncensored · Requires access on Hugging Face")
  })

  it("lists results of architectures Magnitude doesn't run apart, with why", () => {
    const response = makeSearchResponse({ results: [...makeSearchResponse().results, makeUnsupportedSearchResult()] })
    const output = renderSearch({ query: "qwen test", response, memory: "Device" })
    expect(output).toContain([
      "Can't run in Magnitude",
      "",
      "MODEL              ARCHITECTURE  REASON                               REPOSITORY",
      "DeepSeek V4 Flash  deepseek4     Magnitude doesn't run deepseek4 yet  unsloth/DeepSeek-V4-Flash-GGUF",
    ].join("\n"))
    expect(output.split("Can't run in Magnitude")[0]).not.toContain("DeepSeek")
    const only = renderSearch({ query: "deepseek", response: makeSearchResponse({ results: [makeUnsupportedSearchResult()] }), memory: "Device" })
    expect(only).toContain("No Hugging Face models that run in Magnitude match \"deepseek\".")
    expect(only).not.toContain("See every quant")
  })
})

describe("candidate inspection", () => {
  it("prints the repository step with verdicts, drafters, and the download command", () => {
    const output = renderInspection({ inspection: makeInspection(), drafters: makeDrafterCandidates(), models: [makeCatalogModel()], memory: "Device" })
    const lines = output.split("\n")
    expect(lines.slice(0, 22)).toEqual([
      "Qwen Test Uncensored",
      "Variant of Qwen Test · apache-2.0 · pinned to 4f1c2e9",
      `https://huggingface.co/${TEST_REPOSITORY}`,
      "",
      "VERSION  BITS   SIZE     SPEED        CONTEXT  PLACEMENT    ON THIS COMPUTER",
      "Q2_K_P   2-bit  15 GB    Can't run    —        —            Unsupported: Q2_K weights",
      "Q4_K_P   4-bit  23.4 GB  ~24 tok/s    32K      Fits in GPU  Fits (recommended)",
      "Q6_K_P   6-bit  30.6 GB  ~24 tok/s    32K      Fits in GPU  Fits · already on this computer",
      "Q8_K_P   8-bit  43.6 GB  Doesn't fit  —        —            Too large",
      "",
      "How Q4_K_P runs on this computer",
      "",
      "Placement - Fits in GPU",
      "  GPU  19.3 GB",
      "  RAM  2.1 GB",
      "",
      "Estimated decode speed",
      "  25K context           ~28 tok/s",
      "  32K context (served)  ~24 tok/s",
      "",
      expect.stringMatching(/^DRAFTER\s+SIZE\s+VERDICT\s+NOTE\s+USE$/),
      expect.stringMatching(/^ {2}HauhauCS\/Qwen-Test-Uncensored-GGUF\/dflash\.gguf\s+1\.2 GB\s+Can't be used: Its drafter wasn't built for this model\s+In this repository\s+/),
    ])
    expect(lines[22]).toMatch(/^\* Magnitude DFlash for Qwen Test\s+900 MB\s+Works · DFlash\s+Recommended · Trained for Qwen Test\s+magnitudedev\/Qwen3\.5-9B-DFlash-GGUF\/Qwen3\.5-9B-DFlash\.gguf$/)
    expect(lines[23]).toMatch(/^ {2}MTP heads\s+Included\s+Works · MTP\s+Built into this model\s+built-in$/)
    expect(lines[24]).toMatch(/^ {2}None\s+—\s+—\s+Run without a drafter\s+none$/)
    expect(lines.at(-3)).toBe("Download size: 24.3 GB (model 23.4 GB + drafter 900 MB)")
    expect(lines.at(-2)).toBe(`Download: magnitude models pull ${TEST_REPOSITORY}:Q4_K_P`)
  })

  it("totals the download with the projector and the preselected drafter, omitting what is already here", () => {
    const [, onDisk, recommended] = makeInspection().versions
    const projector = Option.some({ path: "mmproj.gguf", sizeBytes: 670_000_000 })
    const inspection = makeInspection({
      projector,
      versions: [{ ...recommended!, sizeBytes: 3_010_000_000, downloadBytes: 3_680_000_000 }],
    })
    const [, drafter] = makeDrafterCandidates()
    expect(downloadSizeLine(inspection, inspection.versions[0]!, [{ ...drafter!, sizeBytes: 685_000_000 }]))
      .toBe("Download size: 4.37 GB (model 3.01 GB + projector 670 MB + drafter 685 MB)")
    expect(downloadSizeLine(inspection, { ...onDisk!, downloadBytes: 0 }, [{ ...drafter!, sizeBytes: 685_000_000 }]))
      .toBe("Download size: 685 MB (drafter)")
    expect(downloadSizeLine(inspection, { ...onDisk!, downloadBytes: 0 }, [{ ...drafter!, onThisComputer: true }]))
      .toBe("Download size: nothing to download, it's all on this computer.")
  })

  it("uses a selected version for the drafter list and hint", () => {
    const inspection = makeInspection({ selectedVersion: Option.some("Q6_K_P") })
    const output = renderInspection({ inspection, drafters: [], models: [], memory: "Device" })
    expect(output).toContain("Fits (selected) · already on this computer")
    expect(output.trimEnd().split("\n").at(-1)).toBe(`Download: magnitude models pull ${TEST_REPOSITORY}:Q6_K_P`)
  })

  it("explains an unsupported architecture instead of listing versions", () => {
    const output = renderInspection({
      inspection: makeInspection({ versions: [], unsupportedArchitecture: Option.some([{ _tag: "Architecture", architecture: "deepseek4" }]) }),
      drafters: [],
      models: [],
      memory: "Device",
    })
    expect(output).toContain("Magnitude can't run this model: No kernels for the deepseek4 architecture.")
    expect(output).not.toContain("VERSION")
    expect(output).not.toContain("Download:")
  })

  it("says when no version runs here and points local files at import", () => {
    const tooLarge = makeInspection({
      versions: makeInspection().versions.map((version) => ({ ...version, recommended: false, assessment: Option.some(doesNotFitAssessment()) })),
    })
    expect(renderInspection({ inspection: tooLarge, drafters: [], models: [], memory: "Device" })).toContain("No version of this model runs on this computer. Every version is too large for this machine.")
    const nothingRuns = makeInspection({ versions: [makeInspection().versions[0]!, makeInspection().versions[3]!] })
    expect(renderInspection({ inspection: nothingRuns, drafters: [], models: [], memory: "Device" })).toContain(
      "No version of this model runs on this computer. Some versions are too large for this machine, and Magnitude can't run the others: Uses Q2_K weights, which Magnitude doesn't support yet.",
    )
  })

  it("marks verdicts", () => {
    const [large, onDisk, recommended] = makeInspection().versions
    expect(versionVerdict(large!, false)).toBe("Too large")
    expect(versionVerdict(onDisk!, true)).toBe("Fits (selected) · already on this computer")
    expect(versionVerdict(recommended!, true)).toBe("Fits (recommended)")
    expect(versionVerdict({ ...recommended!, assessment: Option.none() }, false)).toBe("Not assessed (recommended)")
    const tensors = Array.from({ length: 60 }, (_, index) => ({ _tag: "UnrecognizedTensor" as const, name: `blk.${index}.attn_k` }))
    expect(versionVerdict({ ...large!, assessment: Option.some({
      _tag: "Unsupported", environmentId: "environment", profile: { contextLength: 32_768 }, reasons: tensors, detail: "",
    } as never) }, false)).toBe("Unsupported: Has parts Magnitude doesn't recognize (60 tensors)")
  })
})

describe("pull and model mutations", () => {
  const added = (outcome: "Started" | "AlreadyOnThisComputer", drafter = Option.some(makeDrafterCandidate())) => ({
    modelId: ADDED_MODEL_ID,
    version: "Q4_K_P",
    drafter,
    outcome,
    drafterDownloadStarted: outcome === "AlreadyOnThisComputer" && Option.isSome(drafter),
  })

  it("prints the chosen version, drafter, and model ID", () => {
    expect(renderPull({ _tag: "HuggingFace", repository: TEST_REPOSITORY, versionRequested: false, added: added("Started") })).toBe([
      `Downloading ${TEST_REPOSITORY}:Q4_K_P (the recommended version)`,
      "Drafter: Magnitude DFlash for Qwen Test",
      `Model ID: ${ADDED_MODEL_ID}`,
      `Check progress: magnitude models show ${ADDED_MODEL_ID}`,
      "",
    ].join("\n"))
  })

  it("downloads only the drafter for a version already on this computer", () => {
    const output = renderPull({ _tag: "HuggingFace", repository: TEST_REPOSITORY, versionRequested: true, added: added("AlreadyOnThisComputer") })
    expect(output).toContain(`${TEST_REPOSITORY}:Q4_K_P is already on this computer. Downloading only the drafter.`)
    expect(output).toContain("Check progress:")
    const nothing = renderPull({ _tag: "HuggingFace", repository: TEST_REPOSITORY, versionRequested: true, added: added("AlreadyOnThisComputer", Option.none()) })
    expect(nothing).toContain("Nothing to download.")
    expect(nothing).toContain("Drafter: none")
    expect(nothing).toContain(`Load it: magnitude models load ${ADDED_MODEL_ID}`)
  })

  it("says whether a pull downloads, resumes, or updates a model", () => {
    const modelId = makeCatalogModel().modelId
    expect(renderPull({ _tag: "Model", modelId, outcome: "AlreadyCurrent" })).toBe(`${modelId} is already installed and up to date.\n`)
    expect(renderPull({ _tag: "Model", modelId, outcome: "Installing" }))
      .toBe(`Downloading ${modelId}\nCheck progress: magnitude models show ${modelId}\n`)
    expect(renderPull({ _tag: "Model", modelId, outcome: "Updating" }))
      .toBe(`Updating ${modelId}\nCheck progress: magnitude models show ${modelId}\n`)
    expect(renderPull({ _tag: "Model", modelId: ADDED_MODEL_ID, outcome: "Installing" }))
      .toBe(`Downloading ${ADDED_MODEL_ID}\nCheck progress: magnitude models show ${ADDED_MODEL_ID}\n`)
    expect(renderPull({ _tag: "Model", modelId: ADDED_MODEL_ID, outcome: "DownloadingDrafter" }))
      .toBe(`Downloading the drafter for ${ADDED_MODEL_ID}\nCheck progress: magnitude models show ${ADDED_MODEL_ID}\n`)
    expect(renderPull({ _tag: "Model", modelId: ADDED_MODEL_ID, outcome: "AlreadyCurrent" }))
      .toBe(`${ADDED_MODEL_ID} is already installed and up to date.\n`)
  })

  it("renders drafter and removal acknowledgements", () => {
    const modelId = LocalFormModelIdSchema.make("local:my-finetune-q4_k_m:bbbbbbbbbbbb")
    expect(renderSetDrafter({ modelId, drafter: Option.none(), drafterDownloadStarted: false })).toBe(`Turned off the drafter for ${modelId}\n`)
    expect(renderSetDrafter({ modelId, drafter: Option.none(), drafterDownloadStarted: false }, "Auto"))
      .toBe(`No drafter is known to work with ${modelId}, so it runs without one.\n`)
    const withheldAuto = renderSetDrafter(
      { modelId, drafter: Option.none(), drafterDownloadStarted: false, withheldReason: "DoesNotFit" },
      "Auto",
    )
    expect(withheldAuto).not.toContain("No drafter is known to work")
    expect(withheldAuto).toContain("compatible drafter")
    expect(withheldAuto).toContain("doesn't fit")
    const unfittingCandidate = makeDrafterCandidate({
      automatic: false,
      method: Option.some({ _tag: "DFlash2" }),
      verdict: { _tag: "Bound", method: { _tag: "DFlash2" }, memoryBytes: 900_000_000 },
      withheldReason: "DoesNotFit",
    })
    expect(drafterVerdictLabel(unfittingCandidate)).toBe("Doesn't fit · DFlash2")
    expect(renderDrafterChoices([unfittingCandidate], Option.none())).toContain("Doesn't fit · DFlash2")
    expect(renderDrafterChoices([unfittingCandidate], Option.none())).not.toContain("Works · DFlash2")
    expect(renderRemoval(modelId, Option.some("hide")))
      .toBe(`Hid ${modelId} from Magnitude. Its files are untouched.\nUnhide it: magnitude models unhide ${modelId}\n`)
    expect(renderRemoval(FOUND_MODEL_ID, Option.some("hide")))
      .toContain(`Hid ${FOUND_MODEL_ID} from Magnitude. Its files are untouched.`)
    expect(renderRemoval(ADDED_MODEL_ID, Option.some("delete")))
      .toBe(`Removed ${ADDED_MODEL_ID}\nMagnitude deleted only its own copy; files other apps manage are untouched.\n`)
    expect(renderSetDrafter({ modelId, drafter: Option.some(makeDrafterCandidate()), drafterDownloadStarted: true }))
      .toContain(`Downloading the drafter.\nCheck progress: magnitude models show ${modelId}`)
    const onDisk = renderSetDrafter({ modelId, drafter: Option.some(makeDrafterCandidate({ onThisComputer: false })), drafterDownloadStarted: false })
    expect(onDisk).toBe(`Drafter for ${modelId}: ${makeDrafterCandidate().name}\n`)
    expect(onDisk).not.toContain("Downloading")
  })

  const pullReference = (input: string) => Effect.runSync(parsePullReference(input))
  const drafterArgument = (input: string) => Effect.runSync(parseDrafterArgument(input, "/work"))

  it("adds a Hugging Face model with the recommended version and auto drafter", async () => {
    const { client, models } = fakeClient({ addHuggingFaceModel: () => Effect.succeed(added("Started")) })
    const result = await run(pull(client, TEST_REPOSITORY, pullReference(TEST_REPOSITORY), drafterArgument("auto")))
    expect(models.addHuggingFaceModel).toHaveBeenCalledWith({
      repository: TEST_REPOSITORY,
      revision: Option.none(),
      version: Option.none(),
      drafter: { _tag: "Auto" },
      context: Option.none(),
      vision: Option.none(),
      force: false,
    })
    expect(result).toMatchObject({ _tag: "Right", right: { _tag: "HuggingFace", versionRequested: false } })
  })

  it("passes --force and words a version the service refuses", async () => {
    const { client, models } = fakeClient({ addHuggingFaceModel: () => Effect.succeed(added("Started")) })
    await run(pull(client, TEST_REPOSITORY, pullReference(TEST_REPOSITORY), drafterArgument("auto"), true))
    expect(models.addHuggingFaceModel).toHaveBeenCalledWith(expect.objectContaining({ force: true }))

    const reference = `${TEST_REPOSITORY}:Q8_0`
    const tooLarge = fakeClient({
      addHuggingFaceModel: () => Effect.fail(new ModelVersionNotRunnable({
        reference, version: "Q8_0", verdict: { _tag: "DoesNotFit", deficitBytes: 6 * 1024 ** 3, tightFitContextTokens: Option.none() },
      })),
    })
    const refused = await run(pull(tooLarge.client, reference, pullReference(reference), drafterArgument("auto")))
    expect(refused._tag === "Left" && (refused.left as { message: string }).message).toBe(
      `Q8_0 needs 6.5 GB more memory than this computer can provide. Download it anyway with: magnitude models pull ${reference} --force`,
    )
    const unsupported = fakeClient({
      addHuggingFaceModel: () => Effect.fail(new ModelVersionNotRunnable({
        reference, version: "Q2_K",
        verdict: { _tag: "Unsupported", reasons: [{ _tag: "WeightTypes", types: [{ ggmlType: "Q2_K", tensorCount: 2 }] }] },
      })),
    })
    const cannot = await run(pull(unsupported.client, reference, pullReference(reference), drafterArgument("auto"), true))
    expect(cannot._tag === "Left" && (cannot.left as { message: string }).message)
      .toBe("Magnitude can't run Q2_K: Uses Q2_K weights, which Magnitude doesn't support yet.")
  })

  it("keeps models pull of an Explore model on sync", async () => {
    const model = makeCatalogModel({ legacyAliases: ["qwen-test:gguf:q4"] })
    const { client, models } = fakeClient({
      getCatalog: () => Effect.succeed(catalogState([model])),
      syncLocalModel: () => Effect.succeed({ outcome: "Installing" }),
    })
    const result = await run(pull(client, "qwen-test:gguf:q4", pullReference("qwen-test:gguf:q4"), drafterArgument("auto")))
    expect(models.syncLocalModel).toHaveBeenCalledWith({ modelId: model.modelId, context: Option.none(), vision: Option.none() })
    expect(result).toMatchObject({ _tag: "Right", right: { _tag: "Model", modelId: model.modelId, outcome: "Installing" } })
  })

  it("resolves an Explore group slug in models pull to the chosen quant just like models show", async () => {
    const model = makeCatalogModel()
    const { client, models } = fakeClient({
      getCatalog: () => Effect.succeed(catalogState([model])),
      getRecommendations: () => Effect.succeed({
        models: [{
          base: "lfm3-1.7b" as never,
          developer: { id: "liquid" as never, name: "Liquid AI", country: "US" as never },
          chosen: Option.some(model.modelId),
          rungs: [model.modelId],
          meetsTarget: true,
        }],
        families: [],
        rungs: 1,
        measured: 1,
      }),
      syncLocalModel: () => Effect.succeed({ outcome: "Installing" }),
    })
    const result = await run(pull(client, "lfm3-1.7b", pullReference("lfm3-1.7b"), drafterArgument("auto")))
    expect(models.syncLocalModel).toHaveBeenCalledWith({ modelId: model.modelId, context: Option.none(), vision: Option.none() })
    expect(result).toMatchObject({ _tag: "Right", right: { _tag: "Model", modelId: model.modelId, outcome: "Installing" } })

    const unknown = await run(pull(client, "owner", pullReference("owner"), drafterArgument("auto")))
    expect(unknown._tag === "Left" && (unknown.left as { message: string }).message).toBe(
      "Expected a model ID, a Hugging Face link, or owner/repo[:QUANT]: owner",
    )
  })

  it("passes on the service's refusal of a model that doesn't fit, which can't be forced", async () => {
    const model = makeCatalogModel()
    const { client } = fakeClient({
      getCatalog: () => Effect.succeed(catalogState([model])),
      syncLocalModel: () => Effect.fail(new ModelVersionNotRunnable({
        reference: model.modelId, version: model.modelId, verdict: { _tag: "DoesNotFit", deficitBytes: 6 * 1024 ** 3, tightFitContextTokens: Option.none() },
      })),
    })
    const refused = await run(pull(client, model.modelId, pullReference(model.modelId), drafterArgument("auto")))
    expect(refused._tag === "Left" && refused.left).toBeInstanceOf(ModelVersionNotRunnable)
    expect(refused._tag === "Left" && renderCommandError(refused.left, false))
      .toBe(`${model.modelId} needs 6.5 GB more memory than this computer can provide.\n`)
  })

  it("resolves a drafter reference against the chosen version before adding", async () => {
    const other = makeDrafterCandidate({
      category: "Other",
      reference: { _tag: "Local", path: "/drafters/mtp.gguf" },
      label: "mtp.gguf",
    })
    const { client, models } = fakeClient({
      streamModelCandidateInspection: inspected(makeInspection({ selectedVersion: Option.some("Q6_K_P") })),
      listDrafterCandidates: () => Effect.succeed({ candidates: [makeDrafterCandidate(), other], entered: Option.none() }),
      addHuggingFaceModel: () => Effect.succeed(added("Started", Option.some(other))),
    })
    const input = `${TEST_REPOSITORY}:Q6_K_P`
    await run(pull(client, input, pullReference(input), drafterArgument("../drafters/mtp.gguf")))
    expect(models.streamModelCandidateInspection).toHaveBeenCalledWith({ reference: input })
    expect(models.listDrafterCandidates).toHaveBeenCalledWith({
      target: {
        _tag: "Candidate",
        source: { _tag: "HuggingFace", repository: TEST_REPOSITORY, commit: TEST_COMMIT },
        files: ["Qwen-Test-Q6_K_P.gguf"],
      },
      other: Option.some("/drafters/mtp.gguf"),
    })
    expect(models.addHuggingFaceModel).toHaveBeenCalledWith({
      repository: TEST_REPOSITORY,
      revision: Option.some(TEST_COMMIT),
      version: Option.some("Q6_K_P"),
      drafter: { _tag: "Reference", reference: { _tag: "Local", path: "/drafters/mtp.gguf" } },
      context: Option.none(),
      vision: Option.none(),
      force: false,
    })
  })

  it("resolves the version a Hugging Face file link names", async () => {
    const { client, models } = fakeClient({
      streamModelCandidateInspection: inspected(makeInspection({ selectedVersion: Option.some("Q4_K_P") })),
      addHuggingFaceModel: () => Effect.succeed(added("Started")),
    })
    const link = `https://huggingface.co/${TEST_REPOSITORY}/blob/main/Qwen-Test-Q4_K_P.gguf`
    const result = await run(pull(client, link, pullReference(link), drafterArgument("none")))
    expect(models.addHuggingFaceModel).toHaveBeenCalledWith({
      repository: TEST_REPOSITORY,
      revision: Option.some(TEST_COMMIT),
      version: Option.some("Q4_K_P"),
      drafter: { _tag: "None" },
      context: Option.none(),
      vision: Option.none(),
      force: false,
    })
    expect(result).toMatchObject({ _tag: "Right", right: { versionRequested: true } })
  })

  it("adds a Hugging Face model by the ID search gives it, before it is on this computer", async () => {
    const { client, models } = fakeClient({
      getCatalog: () => Effect.succeed(catalogState()),
      streamModelCandidateInspection: inspected(makeInspection({ selectedVersion: Option.some("Q4_K_P") })),
      addHuggingFaceModel: () => Effect.succeed(added("Started")),
    })
    const result = await run(pull(client, ADDED_MODEL_ID, pullReference(ADDED_MODEL_ID), drafterArgument("none")))
    expect(models.streamModelCandidateInspection).toHaveBeenCalledWith({ reference: `${TEST_REPOSITORY}/Qwen-Test-Q4_K_P.gguf` })
    expect(models.addHuggingFaceModel).toHaveBeenCalledWith({
      repository: TEST_REPOSITORY,
      revision: Option.some(TEST_COMMIT),
      version: Option.some("Q4_K_P"),
      drafter: { _tag: "None" },
      context: Option.none(),
      vision: Option.none(),
      force: false,
    })
    expect(result).toMatchObject({ _tag: "Right", right: { versionRequested: true } })
  })

  it("refuses a drafter the engine rejects", async () => {
    const rejected = makeDrafterCandidate({
      category: "Other",
      verdict: { _tag: "Rejected", reasons: [{ _tag: "TargetMismatch", detail: "x" }], detail: "x" },
    })
    const { client, models } = fakeClient({
      listDrafterCandidates: () => Effect.succeed({ candidates: [rejected], entered: Option.none() }),
      setModelDrafter: () => Effect.succeed({ drafter: Option.none() }),
    })
    const result = await run(setDrafter(client, FOUND_MODEL_ID, drafterArgument("z-lab/Other-DFlash/d.gguf")))
    expect(result).toMatchObject({
      _tag: "Left",
      left: { message: "z-lab/Other-DFlash/d.gguf can't be used as a drafter for this model: Its drafter wasn't built for this model." },
    })
    expect(models.setModelDrafter).not.toHaveBeenCalled()
  })

  // QA (mac-m1, round 3c): the catalog drafter typed by hand as a Hugging Face file was refused
  // ("couldn't find a drafter"), since its listed row is the catalog candidate, not an Other row.
  it("resolves a Hugging Face reference to the listed catalog drafter it is", async () => {
    const catalog = makeDrafterCandidate()
    const { client, models } = fakeClient({
      listDrafterCandidates: () => Effect.succeed({ candidates: [catalog], entered: Option.some(catalog) }),
      setModelDrafter: () => Effect.succeed({ drafter: Option.some(catalog), drafterDownloadStarted: false }),
    })
    const result = await run(setDrafter(client, FOUND_MODEL_ID, drafterArgument("magnitudedev/Qwen-Test-DFlash-GGUF/Qwen-Test-DFlash-Q8_0.gguf")))
    expect(result).toMatchObject({ _tag: "Right" })
    expect(models.setModelDrafter).toHaveBeenCalledWith({
      modelId: FOUND_MODEL_ID,
      drafter: { _tag: "Reference", reference: catalog.reference },
    })
  })

  it("reports a missing drafter reference without a trailing period", async () => {
    const { client, models } = fakeClient({
      listDrafterCandidates: () => Effect.succeed({ candidates: [], entered: Option.none() }),
      setModelDrafter: () => Effect.succeed({ drafter: Option.none() }),
    })
    const result = await run(setDrafter(client, FOUND_MODEL_ID, drafterArgument("z-lab/Missing-DFlash/d.gguf")))
    expect(result).toMatchObject({
      _tag: "Left",
      left: { message: "Magnitude couldn't find a drafter at z-lab/Missing-DFlash/d.gguf" },
    })
    expect(models.setModelDrafter).not.toHaveBeenCalled()
  })

  it("sets a built-in drafter without a lookup", async () => {
    const { client, models } = fakeClient({ setModelDrafter: () => Effect.succeed({ drafter: Option.some(makeDrafterCandidate({ reference: { _tag: "Embedded" } })) }) })
    await run(setDrafter(client, FOUND_MODEL_ID, drafterArgument("built-in")))
    expect(models.setModelDrafter).toHaveBeenCalledWith({
      modelId: FOUND_MODEL_ID,
      drafter: { _tag: "Reference", reference: { _tag: "Embedded" } },
    })
  })
})

describe("models list and show", () => {
  it.each([[996, "99%"], [1000, "100%"]])("reserves 100% for all download bytes received (%i of 1000)", (completedBytes, expected) => {
    const model = makeAcquiringModel({
      _tag: "Installing",
      progress: { stage: "downloading", completedBytes, totalBytes: 1000, bytesPerSecond: Option.none() },
    })
    expect(renderModelsList(statusView({ models: [model] }))).toContain(`Downloading ${expected}`)
  })

  it("keeps acquisition and residency in model status", () => {
    const downloading = makeAcquiringModel({
      _tag: "Installing",
      progress: { stage: "downloading", completedBytes: 50, totalBytes: 100, bytesPerSecond: Option.none() },
    })
    const output = renderModelsList(statusView({ models: [downloading, makeInstalledCatalogModel({ modelId: HuggingFaceFormModelIdSchema.make("hf:unsloth/other-GGUF/other-Q8.gguf") })] }))
    expect(output).toContain("Downloading 50%")
    expect(output).toContain("Unloaded")
    expect(output).toContain(downloading.modelId)
  })

  it("says a downloaded model doesn't fit, with what it lacks at the smallest context, instead of pairing that context's memory with its own", () => {
    const installed = makeInstalledCatalogModel()
    if (installed.servingState._tag !== "Assessed") throw new Error("Expected an assessed fixture")
    const tooLarge = { ...installed, servingState: { ...installed.servingState, assessment: { ...doesNotFitAssessment(), totalRequiredBytes: 11.8e9 } } } as typeof installed
    const row = renderModelsList(statusView({ models: [tooLarge] })).split("\n").find((line) => line.includes(tooLarge.modelId))
    expect(row).toMatch(/Doesn't fit\s+—\s+Magnitude\s+Doesn't fit - needs 8\.6 GB more, even at 32K/)
    const detail = renderModelDetail({ model: tooLarge, models: [tooLarge], hardware: makeHardware(), drafters: { _tag: "NotApplicable" }, hidden: false })
    expect(detail).toMatch(/Fit\s+Doesn't fit - needs 8\.6 GB more, even at 32K/)
    expect(detail).toMatch(/Memory\s+11\.8 GB at 32K/)
    expect(detail).not.toMatch(/Context\s/)
  })

  it("lists every visible custom model with its source and a footer for what can't run", () => {
    const output = renderModelsList(statusView({
      models: [makeCatalogModel(), makeFoundModel(), makeAddedModel(), makeFolderModel()],
      unsupported: [makeUnsupportedLocalModel(), makeUnsupportedLocalModel({ displayName: "Other" })],
      hidden: [makeFoundModel({ modelId: HuggingFaceFormModelIdSchema.make("hf:a/b/c.gguf") })],
    }))
    expect(output).toMatch(/MODEL\s+QUANT\s+SIZE\s+SPEED\s+CONTEXT\s+SOURCE\s+STATUS\s+MODEL ID/)
    expect(output).not.toMatch(/qwen-test:gguf:q4$/m)
    expect(output).toContain("HF cache")
    expect(output.split("\n").find((line) => line.includes(makeFolderModel().modelId))).toMatch(/\sfolder\s/)
    expect(output).toContain("Unavailable - The file was moved or deleted")
    expect(output).not.toContain("hf:a/b/c.gguf")
    expect(output.trimEnd().split("\n").slice(-4)).toEqual([
      "2 other models on this computer can't run in Magnitude.",
      "1 hidden model.",
      "List them: magnitude models list --all",
      "Assessment: Complete - 1 of 1 model assessed",
    ])
  })

  it("reports a projector a found target lacks as image input, never as an update, with the command that downloads only it", () => {
    const lacking = makeInstalledCatalogModel({ missingProjectorBytes: Option.some(1_034_945_421) })
    const command = `magnitude models pull ${lacking.modelId} --only projector`
    const list = renderModelsList(statusView({ models: [lacking] }))
    expect(list).not.toContain("Update available")
    expect(list).toContain(`Image input for Qwen Test (UD-Q4_K_XL) isn't downloaded (1.03 GB): ${command}`)
    const detail = renderModelDetail({ model: lacking, models: [lacking], hardware: makeHardware(), drafters: { _tag:"NotApplicable" }, hidden: false })
    expect(detail).toMatch(new RegExp(`Image input\\s+Not downloaded \\(1\\.03 GB\\) - ${command}`))
    expect(detail).toMatch(/Installation\s+Installed/)
    expect(detail).not.toMatch(/Update\s+Available/)
    const downloading = makeInstalledCatalogModel({
      missingProjectorBytes: lacking.missingProjectorBytes,
      acquisitionState: { ...lacking.acquisitionState, _tag: "Optimizing", progress: { stage: "preparing", completed: 0, total: 0, device: Option.none() } } as never,
    })
    expect(renderModelDetail({ model: downloading, models: [], hardware: makeHardware(), drafters: { _tag:"NotApplicable" }, hidden: false })).not.toContain("Image input")
  })

  it("lists unsupported models with reasons and hidden models under --all", () => {
    const hiddenId = HuggingFaceFormModelIdSchema.make("hf:a/b/c.gguf")
    const output = renderModelsList(statusView({
      models: [makeFoundModel()],
      unsupported: [makeUnsupportedLocalModel()],
      hidden: [makeFoundModel({ modelId: hiddenId })],
      all: true,
    }))
    expect(output).toMatch(new RegExp(`Hidden\\s+${hiddenId}`))
    expect(output).toMatch(/DeepSeek V4 Flash\s+Ollama\s+No kernels for the deepseek4 architecture/)
    expect(output).toContain("Unhide a model: magnitude models unhide <model-id>")
    expect(output).not.toContain("List them")
  })

  it("lists hidden models under --hidden without listing unsupported models", () => {
    const hiddenDownloaded = makeAddedModel()
    const output = renderModelsList(statusView({
      models: [makeFoundModel()],
      unsupported: [makeUnsupportedLocalModel()],
      hidden: [hiddenDownloaded],
      showHidden: true,
    }))
    expect(output).toMatch(new RegExp(`Hidden\\s+${hiddenDownloaded.modelId}`))
    expect(output).not.toContain("Can't run in Magnitude")
    expect(output).toContain("1 other model on this computer can't run in Magnitude.")
    expect(output).not.toContain("1 hidden model.")
    expect(output).toContain("Unhide a model: magnitude models unhide <model-id>")
  })

  it("lists a hidden catalog model found in an external location under --all", () => {
    const hidden = makeInstalledCatalogModel()
    const output = renderModelsList(statusView({ hidden: [hidden], all: true }))
    expect(output).toMatch(new RegExp(`Hidden\\s+${hidden.modelId}`))
    expect(encode(modelsListJson, statusView({ hidden: [hidden] }))).toMatchObject({ hidden: [{ modelId: hidden.modelId }] })
  })

  it("renders explicit empty states", () => {
    expect(renderModelsList(statusView())).toBe("No local models are on this computer.\nFind one: magnitude models recommend\n\nAssessment: Complete - 1 of 1 model assessed\n")
    expect(renderModelsList(statusView({ unsupported: [makeUnsupportedLocalModel()] })))
      .toContain("1 other model on this computer can't run in Magnitude.")
  })

  it("shows source, variant, drafter, and drafter choices for a custom model", () => {
    const model = makeAddedModel()
    const output = renderModelDetail({
      model,
      models: [makeCatalogModel(), model],
      hardware: makeHardware(), drafters: { _tag:"Listed", candidates: makeDrafterCandidates() }, hidden: false,
    })
    expect(output).toContain(`Source        Hugging Face · ${TEST_REPOSITORY}`)
    expect(output).toContain("Variant of    Qwen Test (qwen-test)")
    expect(output).toMatch(/^ {2}Drafter {7}Magnitude DFlash for Qwen Test$/m)
    expect(output).toMatch(/^DRAFTER\s+SIZE\s+VERDICT\s+NOTE\s+USE$/m)
    expect(output).toMatch(/\* Magnitude DFlash for Qwen Test/)
    expect(output).toMatch(/ {2}None\s+—/)
    expect(output).toContain(`Change: magnitude models drafter ${model.modelId} <auto | none | drafter>`)
  })

  it("marks a drafter entered by hand, listed as Other with its verdict, as the one in use", () => {
    const hand = { _tag: "Local", path: "/drafters/hand-dspark.gguf" } as const
    const verdict = { _tag: "Bound", method: { _tag: "DSpark" }, memoryBytes: 1_073_741_824 } as const
    const model = makeAddedModel({
      drafterChoice: { _tag: "Reference", reference: hand },
      drafter: Option.some({
        reference: hand, name: "hand-dspark.gguf", label: "Untested", sizeBytes: 5_000_000, verdict,
        availability: { _tag: "Present" }, updateAvailable: false,
      }),
    })
    const candidates = [
      ...makeDrafterCandidates(),
      makeDrafterCandidate({
        category: "Other", reference: hand, name: "hand-dspark.gguf", label: "Untested", sizeBytes: 5_000_000,
        lineage: "None", verdict, onThisComputer: true, method: Option.some({ _tag: "DSpark" }),
      }),
    ]
    const output = renderModelDetail({ model, models: [model], hardware: makeHardware(), drafters: { _tag:"Listed", candidates }, hidden: false })
    expect(output).toMatch(/^\* hand-dspark\.gguf\s+5 MB, no download\s+Works · DSpark\s+.*\/drafters\/hand-dspark\.gguf$/m)
    expect(output).toMatch(/^ {2}Magnitude DFlash for Qwen Test\s/m)
  })

  it("offers a recommended drafter and survives unavailable drafter choices", () => {
    const output = renderModelDetail({
      model: makeFoundModel(),
      models: [],
      hardware: makeHardware(), drafters: { _tag:"Unavailable", message: "Hugging Face is unreachable" }, hidden: false,
    })
    expect(output).toContain("Drafter     None · Faster with a drafter · Add (900 MB)")
    expect(output).toContain("Drafter choices are unavailable: Hugging Face is unreachable")
    expect(output).toContain("Files       On this computer, managed outside Magnitude")
  })

  it("renders exactly one Drafter row on installed models when withheld or drafting with MTP", () => {
    const baseServing = makeAddedModel().servingState as Extract<LocalModel["servingState"], { _tag: "Assessed" }>
    const withheld = renderModelDetail({
      model: makeAddedModel({
        drafter: Option.none(),
        drafterWithheld: true,
        servingState: { ...baseServing, speculativeMethod: Option.none() },
      }),
      models: [],
      hardware: makeHardware(),
      drafters: { _tag: "NotApplicable" },
      hidden: false,
    })
    const withheldDrafterLines = withheld.split("\n").filter((line) => /^\s*Drafter\s/.test(line))
    expect(withheldDrafterLines).toHaveLength(1)
    expect(withheldDrafterLines[0]).toContain("Off - this model fits this computer only without it")

    const withMtp = renderModelDetail({
      model: makeAddedModel({
        drafter: Option.some({
          reference: { _tag: "Embedded" },
          name: "MTP heads",
          label: "Built into this model",
          sizeBytes: 0,
          verdict: { _tag: "Bound", method: { _tag: "Mtp" }, memoryBytes: 0 },
          availability: { _tag: "Present" },
          updateAvailable: false,
        }),
        drafterWithheld: false,
        servingState: { ...baseServing, speculativeMethod: Option.some({ _tag: "Mtp" }) },
      }),
      models: [],
      hardware: makeHardware(),
      drafters: { _tag: "NotApplicable" },
      hidden: false,
    })
    const mtpDrafterLines = withMtp.split("\n").filter((line) => /^\s*Drafter\s/.test(line))
    expect(mtpDrafterLines).toHaveLength(1)
    expect(mtpDrafterLines[0]).toContain("MTP heads")
    expect(withMtp).not.toContain("Off - this model fits this computer only without it")
  })

  it("renders Acceleration None and target-only Size when an uninstalled Explore model withholds its drafter", () => {
    const base = makeCatalogModel()
    const baseServing = base.servingState as Extract<LocalModel["servingState"], { _tag: "Assessed" }>
    const baseExplore = Option.getOrThrow(base.explore)
    const targetBytes = 4_200_000_000
    const withheldExplore = makeCatalogModel({
      storageBytes: targetBytes,
      drafter: Option.none(),
      drafterWithheld: true,
      explore: Option.some({
        ...baseExplore,
        quant: { ...baseExplore.quant, downloadBytes: targetBytes },
        drafter: Option.some({
          ...Option.getOrThrow(baseExplore.drafter),
          method: { _tag: "DFlash2" },
          sizeBytes: 790_000_000,
        }),
      }),
      servingState: {
        ...baseServing,
        metadata: { ...baseServing.metadata, storageBytes: targetBytes },
        speculativeMethod: Option.none(),
      },
    })

    const detail = renderModelDetail({
      model: withheldExplore,
      models: [withheldExplore],
      hardware: makeHardware(),
      drafters: { _tag: "NotApplicable" },
      hidden: false,
    })
    expect(detail).toMatch(/^\s*Size\s+4\.2 GB$/m)
    expect(detail).toMatch(/^\s*Drafter\s+Off - this model fits this computer only without it$/m)
    expect(detail).toMatch(/^\s*Acceleration\s+None$/m)
    expect(detail).not.toContain("DFlash2")
    expect(encode(modelDetailJson, {
      model: withheldExplore,
      models: [withheldExplore],
      hardware: makeHardware(),
      drafters: { _tag: "NotApplicable" },
      hidden: false,
    })).toMatchObject({
      model: {
        drafterWithheld: true,
        storageBytes: targetBytes,
        servingState: { _tag: "Assessed" },
      },
    })

    const rec = renderRecommendations({
      catalog: catalogState([withheldExplore]),
      models: [withheldExplore],
      hardware: makeHardware(),
      developerCountry: Option.none(),
      recommended: [withheldExplore].map(recommendedModel),
      unmeasured: 0,
    })
    expect(rec).toContain("4.2 GB")
    expect(rec).toContain("Acceleration None")
    expect(rec).not.toContain("DFlash2")
  })

  it("marks an added model that can't run", () => {
    const unsupported = makeAddedModel({
      servingState: {
        _tag: "Assessed",
        metadata: (makeAddedModel().servingState as Extract<LocalModel["servingState"], { _tag: "Assessed" }>).metadata,
        capabilities: (makeAddedModel().servingState as Extract<LocalModel["servingState"], { _tag: "Assessed" }>).capabilities,
        speculativeMethod: Option.none(),
        assessment: unsupportedAssessment("IQ1_M"),
      },
    })
    const output = renderModelDetail({ model: unsupported, models: [], hardware: makeHardware(), drafters: { _tag:"NotApplicable" }, hidden: false })
    expect(output).toContain("Can't run     Uses IQ1_M weights, which Magnitude doesn't support yet")
    expect(renderModelsList(statusView({ models: [unsupported] }))).toContain("Can't run - Uses IQ1_M weights")
  })

  it("lists the drafter candidates for an addressed custom model", async () => {
    const model = makeFoundModel()
    const { client, models } = fakeClient({
      getCatalog: () => Effect.succeed(catalogState([model], [makeUnsupportedLocalModel()])),
      getLocalEnvironment: () => Effect.succeed(makeHardware()),
      listDrafterCandidates: () => Effect.succeed({ candidates: makeDrafterCandidates(), entered: Option.none() }),
    })
    const detail = await run(readModelDetail(client, model.modelId))
    expect(models.listDrafterCandidates).toHaveBeenCalledWith({ target: { _tag: "Model", modelId: model.modelId }, other: Option.none() })
    expect(detail._tag === "Right" && renderModelDetailResult(detail.right)).toContain("Built into this model")
    const list = await run(readModelsList(client, true))
    expect(list._tag === "Right" && renderModelsListResult(list.right)).toContain("No kernels for the deepseek4 architecture")
  })

  it("lists drafter candidates for installed Explore models, skips them for uninstalled ones, and reports unknown IDs", async () => {
    const installed = makeInstalledCatalogModel()
    const notInstalled = makeCatalogModel({ modelId: HuggingFaceFormModelIdSchema.make("hf:unsloth/other-GGUF/other-Q4.gguf") })
    const { client, models } = fakeClient({
      getCatalog: () => Effect.succeed(catalogState([installed, notInstalled])),
      getLocalEnvironment: () => Effect.succeed(makeHardware()),
      listDrafterCandidates: () => Effect.succeed({ candidates: [], entered: Option.none() }),
    })
    const installedDetail = await run(readModelDetail(client, installed.modelId))
    expect(models.listDrafterCandidates).toHaveBeenCalledWith({ target: { _tag: "Model", modelId: installed.modelId }, other: Option.none() })
    expect(installedDetail._tag === "Right" && renderModelDetailResult(installedDetail.right)).toMatch(/Source\s+Hugging Face · unsloth\/Qwen3\.5-9B-MTP-GGUF\n/)
    models.listDrafterCandidates!.mockClear()
    const notInstalledDetail = await run(readModelDetail(client, notInstalled.modelId))
    expect(models.listDrafterCandidates).not.toHaveBeenCalled()
    expect(notInstalledDetail._tag).toBe("Right")
    expect(await run(readModelDetail(client, FOUND_MODEL_ID)))
      .toMatchObject({ _tag: "Left", left: { message: `Unknown model: ${FOUND_MODEL_ID}` } })
  })

  // QA linux-cpu rounds 3c and 4c: a model listed under --all as can't run said "Unknown model".
  it("shows an addressed model that can't run with its reasons", async () => {
    const unsupported = makeUnsupportedLocalModel({
      modelId: Option.some(FOUND_MODEL_ID),
      displayName: "Qwen3 0.6B",
      origin: { _tag: "Found", source: { _tag: "HuggingFaceCache" } },
      path: "/home/ada/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B-GGUF/snapshots/c/Qwen3-0.6B-Q8_0.gguf",
      reasons: [{ _tag: "Architecture", architecture: "qwen3" }],
    })
    const { client, models } = fakeClient({ getCatalog: () => Effect.succeed(catalogState([], [unsupported])) })
    const detail = await run(readModelDetail(client, FOUND_MODEL_ID))
    expect(models.listDrafterCandidates).toBeUndefined()
    expect(detail).toMatchObject({ _tag: "Right", right: { _tag: "Unsupported", model: unsupported } })
    const output = detail._tag === "Right" ? renderModelDetailResult(detail.right) : ""
    expect(output).toContain("Qwen3 0.6B")
    expect(output).toContain(`Model ID   ${FOUND_MODEL_ID}`)
    expect(output).toContain("Source     Hugging Face cache")
    expect(output).toContain(`File       ${unsupported.path}`)
    expect(output).toContain("Can't run  No kernels for the qwen3 architecture")
    expect(detail._tag === "Right" && encode(modelDetailResultJson, detail.right))
      .toMatchObject({ unsupportedModel: { modelId: FOUND_MODEL_ID, displayName: "Qwen3 0.6B" } })
  })
})

describe("model locations", () => {
  it("parses automatic location arguments", () => {
    expect(parseAutomaticLocation("lm-studio")).toEqual(Option.some("LmStudio"))
    expect(parseAutomaticLocation(" Ollama ")).toEqual(Option.some("Ollama"))
    expect(parseAutomaticLocation("huggingface-cache")).toEqual(Option.some("HuggingFaceCache"))
    expect(parseAutomaticLocation("llama-cpp")).toEqual(Option.some("LlamaCpp"))
    expect(parseAutomaticLocation("folder")).toEqual(Option.none())
  })

  it("lists each automatic location's directories with their state, then your folders", () => {
    expect(renderModelLocations(makeLocations())).toBe([
      "Automatic locations",
      "",
      "LOCATION            STATUS     PATH",
      "Hugging Face cache  Found      /Volumes/hf/hub",
      "Hugging Face cache  Found      /Users/test/.cache/huggingface/hub",
      "LM Studio           Not found  /Users/test/.lmstudio/models",
      "LM Studio           Not found  /Users/test/.cache/lm-studio/models",
      "Ollama              Off        /Users/test/.ollama/models",
      "",
      "Your folders",
      "",
      "PATH                      STATUS",
      "/Volumes/External/models  Found",
      "",
    ].join("\n"))
    expect(renderModelLocations(makeLocations().slice(0, 1))).toContain("No folders added. Add one: magnitude models folders add <path>")
  })

  it("says which locations it can't read and how to grant access", () => {
    const rendered = renderModelLocations([
      { kind: "Ollama", paths: [
        { path: "/home/ada/.ollama/models", state: "Found" },
        { path: "/usr/share/ollama/.ollama/models", state: "Unreadable" },
        { path: "/var/lib/ollama", state: "NotFound" },
      ], enabled: true, automatic: true, state: "Found" },
      { kind: "Folder", paths: [{ path: "/srv/models", state: "Unreadable" }], enabled: true, automatic: false, state: "Unreadable" },
    ])
    expect(rendered).toContain("Ollama    Found       /home/ada/.ollama/models")
    expect(rendered).toContain("Ollama    Can't read  /usr/share/ollama/.ollama/models")
    expect(rendered).not.toContain("/var/lib/ollama")
    expect(rendered).toContain("Can't read /usr/share/ollama/.ollama/models. Magnitude doesn’t have permission to read this folder. A system Ollama service keeps its models in a folder that belongs to the ollama user: give your account read access to it, or set OLLAMA_MODELS to a folder you can read (Magnitude also scans the default folders).")
    expect(rendered).toContain("/srv/models  Can't read")
    expect(rendered).toContain("Can't read /srv/models. Magnitude doesn’t have permission to read this folder. Give your account read access to it.")
    expect(renderModelLocations([{ kind: "Ollama", paths: [{ path: "/o", state: "Unreadable" }], enabled: false, automatic: true, state: "Unreadable" }]))
      .not.toContain("permission")
  })
})

const encode = <A>(document: { readonly encode: (value: A) => Effect.Effect<unknown, unknown> }, value: A) =>
  JSON.parse(JSON.stringify(Effect.runSync(document.encode(value)))) as Record<string, unknown>

describe("--json output", () => {

  it("encodes Option fields as present or absent keys", () => {
    const search = encode(searchJson, { query: "q", response: makeSearchResponse(), memory: "Device" })
    const results = search.results as Record<string, unknown>[]
    expect(results[0]).toMatchObject({ repository: TEST_REPOSITORY, variantOf: "hf:unsloth/Qwen-Test-GGUF/Qwen-Test-UD-Q4_K_XL.gguf", downloads: 48_213 })
    expect(results[1]).not.toHaveProperty("variantOf")
    expect(results[1]).not.toHaveProperty("unsupported")
    expect(JSON.stringify(search)).not.toContain("\"_id\":\"Option\"")
  })

  it("includes structured unsupported reasons and drafter verdicts", () => {
    const document = encode(inspectionJson, { inspection: makeInspection(), drafters: makeDrafterCandidates(), models: [], memory: "Device" })
    const versions = (document.inspection as { versions: Record<string, unknown>[] }).versions
    expect(versions[3]!.assessment).toMatchObject({
      _tag: "Unsupported",
      reasons: [{ _tag: "WeightTypes", types: [{ ggmlType: "Q2_K", tensorCount: 2 }] }],
      detail: "source_element has no Q2_K case",
    })
    expect(versions[0]).not.toHaveProperty("onThisComputer")
    expect((document.drafters as Record<string, unknown>[])[0]!.verdict).toMatchObject({ _tag: "Rejected" })
  })

  it("renders and encodes an unreadable version, which has no serving profile", () => {
    const [, , recommended] = makeInspection().versions
    const inspection = makeInspection({
      versions: [recommended!, { ...recommended!, label: "Q3_K_M", recommended: false, assessment: Option.some(unreadableAssessment()) }],
    })
    const output = renderInspection({ inspection, drafters: [], models: [], memory: "Device" })
    expect(output).toMatch(/Q3_K_M.*Unsupported: Magnitude can't read this file/)
    const document = encode(inspectionJson, { inspection, drafters: [], models: [], memory: "Device" })
    const unreadable = (document.inspection as { versions: Record<string, unknown>[] }).versions[1]!.assessment
    expect(unreadable).toMatchObject({ _tag: "Unsupported", reasons: [{ _tag: "Unreadable" }] })
    expect(unreadable).not.toHaveProperty("profile")
  })

  it("encodes status, detail, pull, catalog, and hardware documents", () => {
    const status = encode(modelsListJson, statusView({ models: [makeFoundModel(), makeCatalogModel()], unsupported: [makeUnsupportedLocalModel()] }))
    expect(status.initializing).toBe(false)
    expect((status.models as Record<string, unknown>[]).map(({ modelId }) => modelId)).toEqual([FOUND_MODEL_ID])
    expect((status.unsupported as Record<string, unknown>[])[0]).toMatchObject({ reasons: [{ _tag: "Architecture", architecture: "deepseek4" }] })

    const detail = encode(modelDetailJson, { model: makeAddedModel(), models: [], hardware: makeHardware(), drafters: { _tag:"Listed", candidates: makeDrafterCandidates() }, hidden: false })
    expect(detail.drafterCandidates).toHaveLength(3)
    expect(detail).not.toHaveProperty("drafterCandidatesUnavailable")

    const pull = encode(pullJson, {
      _tag: "HuggingFace",
      repository: TEST_REPOSITORY,
      versionRequested: false,
      added: { modelId: ADDED_MODEL_ID, version: "Q4_K_P", drafter: Option.none(), outcome: "Started", drafterDownloadStarted: false },
    })
    expect(pull).toEqual({
      _tag: "HuggingFace",
      repository: TEST_REPOSITORY,
      versionRequested: false,
      added: { modelId: ADDED_MODEL_ID, version: "Q4_K_P", outcome: "Started", drafterDownloadStarted: false },
    })

    const hardware = encode(hardwareJson, { hardware: makeHardware(), models: [makeFoundModel()] })
    expect(hardware).not.toHaveProperty("currentModel")
    expect((hardware.hardware as Record<string, unknown>).processor).toBe("Test CPU")
  })

  it("prints one JSON document in place of the text output", async () => {
    const { client } = fakeClient({
      searchHuggingFaceModels: () => Effect.succeed(listedSearch(makeSearchResponse())),
      checkHuggingFaceRepository: (request: { readonly repository: string }) => Effect.succeed(searchChecks(makeSearchResponse())(request)),
      getLocalEnvironment: () => Effect.succeed(makeHardware()),
    })
    const effect = readSearch(client, "qwen", Option.some(5), Option.none())
    const json = await capture(() => runCommand({ effect, render: renderSearch, json: asJson({ json: true }, searchJson) }))
    expect(json.stderr).toBe("")
    expect(JSON.parse(json.stdout).results).toHaveLength(2)
    expect(json.stdout.endsWith("}\n")).toBe(true)
    const text = await capture(() => runCommand({ effect, render: renderSearch, json: asJson({}, searchJson) }))
    expect(text.stdout).toContain("Hugging Face models matching \"qwen\"")
  })

  it("encodes models list and show results for every form", () => {
    expect(encode(modelsListResultJson, { _tag: "Initializing" })).toEqual({ initializing: true, models: [], unsupported: [], hidden: [], warnings: [] })
    expect(encode(modelsListResultJson, { _tag: "List", view: statusView({ models: [makeFoundModel()] }) }))
      .toMatchObject({ initializing: false, preparation: { assessment: { complete: true } }, models: [{ modelId: FOUND_MODEL_ID }] })
    expect(encode(modelDetailResultJson, { _tag: "Detail", view: { model: makeFoundModel(), models: [], hardware: makeHardware(), drafters: { _tag:"Unavailable", message: "offline" }, hidden: false } }))
      .toMatchObject({ model: { modelId: FOUND_MODEL_ID }, drafterCandidatesUnavailable: "offline" })
  })

  it("encodes model locations", () => {
    const locations = encode(jsonDocument(ModelLocationsJsonSchema, (value: ReturnType<typeof makeLocations>) => ({ locations: value })), makeLocations())
    expect(locations.locations).toHaveLength(4)
  })

  it.each([
    [() => showModel("bad:name:x:y", { json: true }), "Expected a model ID, a Hugging Face link, or owner/repo[:QUANT]: bad:name:x:y"],
    [() => removeModel("nonsense", { json: true }), "Invalid model ID: nonsense"],
    [() => loadInstance("local:not-a-digest", { json: true }), "Invalid model ID: local:not-a-digest"],
    [() => searchHuggingFace("  ", { json: true }), "Search query must not be empty"],
    [() => hideModel("nope", { json: true }), "Invalid model ID: nope"],
  ])("prints one JSON error document on stderr in JSON mode (%#)", async (command, message) => {
    const result = await capture(command)
    expect(result.stdout).toBe("")
    expect(JSON.parse(result.stderr)).toEqual({ error: { message, code: "model_command_error" } })
    expect(result.exitCode).toBe(1)
  })

  it("says plainly that a folder to add doesn't exist, in text and in JSON", async () => {
    const missing = new DirectoryNotFound({ path: "/home/qa/nonexistent" })
    const text = await capture(() => runCommand({ effect: Effect.fail(missing), render: () => "", json: asJson({}, searchJson) }))
    expect(text.stderr).toBe("/home/qa/nonexistent doesn't exist.\n")
    const json = await capture(() => runCommand({ effect: Effect.fail(missing), render: () => "", json: asJson({ json: true }, searchJson) }))
    expect(JSON.parse(json.stderr)).toEqual({ error: { message: "/home/qa/nonexistent doesn't exist.", code: "directory_not_found" } })
  })

  it("carries the service's own failure code in the JSON error document", async () => {
    const failure = { _tag: "LocalModelMutationFailed", code: "managed_model_not_hideable", message: "Remove it instead.", retryable: false }
    const result = await capture(() => runCommand({ effect: Effect.fail(failure), render: () => "", json: asJson({ json: true }, searchJson) }))
    expect(JSON.parse(result.stderr)).toEqual({ error: { message: "Remove it instead.", code: "managed_model_not_hideable" } })
    const text = await capture(() => runCommand({ effect: Effect.fail(failure), render: () => "", json: asJson({}, searchJson) }))
    expect(text.stderr).toBe("Remove it instead.\n")
  })
})

describe("upgraded model IDs", () => {
  it("finds the Explore model a request names by a legacy alias", async () => {
    const alias = "qwen-test:gguf:q4"
    const catalog = makeCatalogModel({ legacyAliases: [alias] })
    const found = await run(findModel([catalog], alias))
    expect(found._tag === "Right" && found.right.modelId).toBe(catalog.modelId)
  })
})

describe("custom model license", () => {
  it("shows a custom model's license in its details when it is known", () => {
    const base = makeFoundModel()
    const licensed = makeFoundModel({ presentation: { ...base.presentation, license: Option.some("apache-2.0") } })
    expect(renderModelDetail({ model: licensed, models: [], hardware: makeHardware(), drafters: { _tag:"NotApplicable" }, hidden: false })).toMatch(/License\s+apache-2\.0/)
    expect(renderModelDetail({ model: makeFoundModel({ presentation: { ...base.presentation, license: Option.none() } }), models: [], hardware: makeHardware(), drafters: { _tag:"NotApplicable" }, hidden: false }))
      .not.toContain("License")
  })
})

describe("hidden models", () => {
  it("counts hidden models from the service in the footer and lists them marked hidden under --all", async () => {
    const hiddenId = HuggingFaceFormModelIdSchema.make("hf:a/b/c.gguf")
    const hidden = makeFoundModel({ modelId: hiddenId })
    const { client } = fakeClient({ getCatalog: () => Effect.succeed(catalogState([makeAddedModel()], [], [hidden])) })
    const list = await run(readModelsList(client, false))
    const listed = list._tag === "Right" ? renderModelsListResult(list.right) : ""
    expect(listed).toContain("1 hidden model.")
    expect(listed).not.toContain(hiddenId)
    const all = await run(readModelsList(client, true))
    expect(all._tag === "Right" && renderModelsListResult(all.right)).toMatch(new RegExp(`Hidden\\s+${hiddenId}`))
    expect(all._tag === "Right" && encode(modelsListResultJson, all.right)).toMatchObject({ hidden: [{ modelId: hiddenId }] })
  })
})

describe("drafter updates", () => {
  it("shows Update when the attached curated drafter has a newer revision", () => {
    const base = makeAddedModel()
    const drafter = Option.getOrThrow(base.drafter)
    const found = makeFoundModel({ recommendedDrafter: Option.none(), drafter: Option.some({ ...drafter, updateAvailable: true }) })
    expect(renderModelsList(statusView({ models: [found] }))).toContain("Update available")
    expect(renderModelDetail({ model: found, models: [], hardware: makeHardware(), drafters: { _tag:"NotApplicable" }, hidden: false }))
      .toContain(`Update      A newer drafter is available - magnitude models pull ${FOUND_MODEL_ID}`)
    const downloading = makeFoundModel({ drafter: Option.some({ ...drafter, updateAvailable: true, availability: { _tag: "Downloading", progress: { stage: "downloading", completedBytes: 1, totalBytes: 4, bytesPerSecond: Option.none() } } }) })
    expect(renderModelsList(statusView({ models: [downloading] }))).not.toContain("Update available")
    expect(renderModelsList(statusView({ models: [base] }))).not.toContain("Update available")
  })

  it("syncs a known model when models pull names its ID", async () => {
    expect(Effect.runSync(parsePullReference(FOUND_MODEL_ID))).toEqual({ _tag: "Model", modelId: FOUND_MODEL_ID })
    const { client, models } = fakeClient({
      getCatalog: () => Effect.succeed(catalogState([makeFoundModel()])),
      syncLocalModel: () => Effect.succeed({ outcome: "Updating" }),
    })
    const result = await run(pull(client, FOUND_MODEL_ID, Effect.runSync(parsePullReference(FOUND_MODEL_ID)), { _tag: "Auto" }))
    expect(models.syncLocalModel).toHaveBeenCalledWith({ modelId: FOUND_MODEL_ID, context: Option.none(), vision: Option.none() })
    expect(result).toMatchObject({ _tag: "Right", right: { _tag: "Model", modelId: FOUND_MODEL_ID, outcome: "Updating" } })
    expect(renderPull({ _tag: "Model", modelId: FOUND_MODEL_ID, outcome: "Updating" }))
      .toBe(`Updating ${FOUND_MODEL_ID}\nCheck progress: magnitude models show ${FOUND_MODEL_ID}\n`)
    expect(renderPull({ _tag: "Model", modelId: FOUND_MODEL_ID, outcome: "AlreadyCurrent" }))
      .toBe(`${FOUND_MODEL_ID} is already installed and up to date.\n`)
    expect(encode(pullJson, { _tag: "Model", modelId: FOUND_MODEL_ID, outcome: "AlreadyCurrent" }))
      .toEqual({ _tag: "Model", modelId: FOUND_MODEL_ID, outcome: "AlreadyCurrent" })
  })

  it("points --drafter on a model ID at models drafter", async () => {
    const result = await capture(() => pullModel(FOUND_MODEL_ID, { drafter: "none" }))
    expect(result.stderr).toBe(`Change this model's drafter with: magnitude models drafter ${FOUND_MODEL_ID} <auto | none | drafter>\n`)
    expect(result.exitCode).toBe(1)
  })
})

describe("--json internal identities", () => {
  const internal = /"(assessmentId|environmentId|acceleratorId|memoryDomainId|deviceId|primaryPath|ownership|limitingResource)"/
  const loading = (model: LocalModel): LocalModel => model.acquisitionState._tag === "External"
    ? { ...model, acquisitionState: { ...model.acquisitionState, residencyState: { _tag: "Requested" } } }
    : model

  it("never includes internal identities, managed paths, ownership, or ranking inputs", () => {
    const assessed = makeAddedModel().servingState as Extract<LocalModel["servingState"], { _tag: "Assessed" }>
    const unrunnable = makeFolderModel({ servingState: { ...assessed, assessment: unsupportedAssessment("IQ1_M") } })
    const catalog = catalogState([makeCatalogModel(), makeFoundModel(), makeAddedModel()], [makeUnsupportedLocalModel()], [unrunnable])
    const documents = [
      encode(recommendationsJson, { catalog, models: [makeCatalogModel()], hardware: makeHardware(), developerCountry: Option.none(), recommended: [makeCatalogModel()].map(recommendedModel), unmeasured: 0 }),
      encode(modelsListJson, statusView({ models: [makeCatalogModel(), makeFoundModel(), makeAddedModel(), unrunnable], hidden: [makeFoundModel({ modelId: HuggingFaceFormModelIdSchema.make("hf:a/b/c.gguf") })] })),
      encode(modelDetailJson, { model: makeAddedModel(), models: [], hardware: makeHardware(), drafters: { _tag:"Listed", candidates: makeDrafterCandidates() }, hidden: false }),
      encode(modelDetailJson, { model: makeInstalledCatalogModel(), models: [], hardware: makeHardware(), drafters: { _tag:"NotApplicable" }, hidden: false }),
      encode(inspectionJson, { inspection: makeInspection(), drafters: makeDrafterCandidates(), models: [], memory: "Device" }),
      encode(hardwareJson, { hardware: makeHardware(), models: [loading(makeFoundModel())] }),
    ]
    for (const document of documents) expect(JSON.stringify(document)).not.toMatch(internal)
    expect(JSON.stringify(makeFoundModel())).toMatch(internal)
  })

  it("keeps the product facts of each assessment", () => {
    const status = encode(modelsListJson, statusView({ models: [makeFoundModel()] }))
    expect((status.models as { servingState: { assessment: Record<string, unknown> } }[])[0]!.servingState.assessment)
      .toMatchObject({ _tag: "Fits", profile: { contextLength: expect.any(Number) }, served: { contextLength: expect.any(Number) }, memory: { totalRequiredBytes: expect.any(Number) } })
    const hardware = encode(hardwareJson, { hardware: makeHardware(), models: [loading(makeFoundModel())] })
    expect(hardware.currentModel).toMatchObject({ modelId: FOUND_MODEL_ID, servingState: { _tag: "Assessed" } })
    const inspection = encode(inspectionJson, { inspection: makeInspection(), drafters: [], models: [], memory: "Device" })
    expect((inspection.inspection as { versions: { assessment?: Record<string, unknown> }[] }).versions[3]!.assessment)
      .toMatchObject({ _tag: "Unsupported", reasons: [{ _tag: "WeightTypes" }] })
  })
})

describe("hardware output", () => {
  const GiB = 1024 ** 3

  it("surfaces why a GPU is unavailable when running on CPU", () => {
    const cpuOnly = makeHardware({
      accelerators: [],
      activeDeviceId: LocalInferenceDeviceIdSchema.make("host-cpu"),
      gpuUnusedReason: "vulkan: Vulkan loader not found",
    })
    expect(describeLocalHardware(cpuOnly).system.details).toContain("GPU unavailable: vulkan: Vulkan loader not found")
    expect(renderHardware({ hardware: cpuOnly, models: [] })).toContain("GPU unavailable: vulkan: Vulkan loader not found")
  })

  it("surfaces why a preferred backend was rejected when falling back to Vulkan on a GPU (#549)", () => {
    const fallback = makeHardware({
      activeDeviceId: LocalInferenceDeviceIdSchema.make("vulkan:0"),
      accelerators: [{
        acceleratorId: LocalInferenceAcceleratorIdSchema.make("uuid:gb10"),
        name: "NVIDIA GB10",
        executors: [{
          deviceId: LocalInferenceDeviceIdSchema.make("vulkan:0"),
          backend: "vulkan",
          memoryDomainIds: [LocalInferenceMemoryDomainIdSchema.make("system")],
        }],
      }],
      memoryDomains: [{
        memoryDomainId: LocalInferenceMemoryDomainIdSchema.make("system"),
        kind: "UnifiedMemory",
        totalBytes: 120 * GiB,
        availableBytes: Option.some(110 * GiB),
      }],
      gpuUnusedReason: "cuda: NVIDIA GB10: NVRTC is unavailable",
    })
    expect(describeLocalHardware(fallback).system.details).toContain(
      "Preferred backend unavailable: cuda: NVIDIA GB10: NVRTC is unavailable",
    )
    expect(renderHardware({ hardware: fallback, models: [] })).toContain(
      "Preferred backend unavailable: cuda: NVIDIA GB10: NVRTC is unavailable",
    )
  })

  it("omits zero-byte model breakdown rows for non-participating domains and inconsistent domains", () => {
    const base = makeHardware()
    const systemId = LocalInferenceMemoryDomainIdSchema.make("system")
    const gpuId = base.accelerators[0]!.executors[0]!.memoryDomainIds[0]!
    const hardware = {
      ...base,
      memoryDomains: [
        { memoryDomainId: systemId, kind: "System" as const, totalBytes: 64 * GiB, availableBytes: Option.some(50 * GiB) },
        { memoryDomainId: gpuId, kind: "PhysicalDevice" as const, totalBytes: 24 * GiB, availableBytes: Option.some(4 * GiB) },
      ],
    }
    const installed = makeInstalledCatalogModel()
    if (installed.acquisitionState._tag !== "Installed") throw new Error("expected installed fixture")
    const readyOnGpu = makeInstalledCatalogModel({
      acquisitionState: {
        ...installed.acquisitionState,
        residencyState: {
          _tag: "Ready",
          allocation: {
            contextWindowTokens: 32_768,
            memoryDomains: [{
              memoryDomainId: gpuId,
              modelBytes: 16 * GiB,
              contextBytes: 2 * GiB,
              computeBytes: 1 * GiB,
              auxiliaryBytes: 0,
            }],
            promptGroupPlaces: { held: 1, capacity: 1 },
            streaming: Option.none(),
          },
          device: { deviceId: LocalInferenceDeviceIdSchema.make("cuda:0"), backend: "cuda" },
        },
      },
    })
    const output = renderHardware({ hardware, models: [readyOnGpu] })
    const systemSection = output.slice(output.indexOf("  System memory"), output.indexOf("  Test GPU · GPU 1"))
    const gpuSection = output.slice(output.indexOf("  Test GPU · GPU 1"), output.indexOf("Current model"))
    expect(systemSection).not.toContain("Weights")
    expect(systemSection).not.toContain("Context")
    expect(systemSection).not.toContain("Overhead")
    expect(gpuSection).toContain("Weights")
    expect(gpuSection).toContain("Context")
    expect(gpuSection).toContain("Overhead")

    // When allocation exceeds reported used bytes beyond tolerance, domain.status === "inconsistent".
    const inconsistentHardware = {
      ...hardware,
      memoryDomains: [
        hardware.memoryDomains[0]!,
        { memoryDomainId: gpuId, kind: "PhysicalDevice" as const, totalBytes: 24 * GiB, availableBytes: Option.some(23 * GiB) },
      ],
    }
    const inconsistentOutput = renderHardware({ hardware: inconsistentHardware, models: [readyOnGpu] })
    const inconsistentGpu = inconsistentOutput.slice(inconsistentOutput.indexOf("  Test GPU · GPU 1"), inconsistentOutput.indexOf("Current model"))
    expect(inconsistentGpu).toContain("Allocation and resident usage could not be reconciled.")
    expect(inconsistentGpu).not.toContain("Weights")
    expect(inconsistentGpu).not.toContain("Context")
    expect(inconsistentGpu).not.toContain("Overhead")
  })

  it("renders multi-GPU pool summary, interconnect, and GPU selection table", () => {
    const base = makeHardware({ productName: Option.some("Linux workstation") })
    const vram0 = LocalInferenceMemoryDomainIdSchema.make("cuda-0")
    const vram1 = LocalInferenceMemoryDomainIdSchema.make("cuda-1")
    const system = LocalInferenceMemoryDomainIdSchema.make("system")
    const dualGpu = {
      ...base,
      accelerators: [
        {
          acceleratorId: LocalInferenceAcceleratorIdSchema.make("gpu0"),
          name: "NVIDIA GeForce RTX 5090",
          executors: [{ deviceId: LocalInferenceDeviceIdSchema.make("cuda:0"), backend: "cuda" as const, memoryDomainIds: [vram0] }],
        },
        {
          acceleratorId: LocalInferenceAcceleratorIdSchema.make("gpu1"),
          name: "NVIDIA GeForce RTX 5090",
          executors: [{ deviceId: LocalInferenceDeviceIdSchema.make("cuda:1"), backend: "cuda" as const, memoryDomainIds: [vram1] }],
        },
      ],
      activeDeviceId: LocalInferenceDeviceIdSchema.make("cuda:0"),
      activeDeviceIds: [LocalInferenceDeviceIdSchema.make("cuda:0"), LocalInferenceDeviceIdSchema.make("cuda:1")],
      deviceSelectionMode: "automatic" as const,
      interconnect: "nvlink" as const,
      memoryDomains: [
        { memoryDomainId: system, kind: "System" as const, totalBytes: 128 * GiB, availableBytes: Option.some(96 * GiB) },
        { memoryDomainId: vram0, kind: "PhysicalDevice" as const, totalBytes: 32 * GiB, availableBytes: Option.some(30 * GiB) },
        { memoryDomainId: vram1, kind: "PhysicalDevice" as const, totalBytes: 32 * GiB, availableBytes: Option.some(30 * GiB) },
      ],
    }
    const presentation = describeLocalHardware(dualGpu)
    expect(presentation.system.details).toContain("2 of 2 GPUs active (automatic) · NVLink")
    expect(presentation.accelerators).toEqual([
      { name: "NVIDIA GeForce RTX 5090", details: "32 GB VRAM · CUDA acceleration · in use" },
      { name: "NVIDIA GeForce RTX 5090", details: "32 GB VRAM · CUDA acceleration · in use" },
    ])
    const table = renderDevices(devicesViewFromHardware(dualGpu))
    expect(table).toContain("Mode: automatic · 2 of 2 active · Interconnect: NVLink")
    expect(table).toContain("DEVICE")
    expect(table).toContain("NVIDIA GeForce RTX 5090")
    expect(table).toContain("Active")
  })

  it("prints the updated custom device snapshot from magnitude devices set --json", async () => {
    const GiB = 1024 ** 3
    const system = LocalInferenceMemoryDomainIdSchema.make("host-ram")
    const vram0 = LocalInferenceMemoryDomainIdSchema.make("gpu-0-vram")
    const vram1 = LocalInferenceMemoryDomainIdSchema.make("gpu-1-vram")
    const baseDualGpu = {
      ...makeHardware(),
      accelerators: [
        {
          acceleratorId: LocalInferenceAcceleratorIdSchema.make("gpu-0"),
          name: "NVIDIA GeForce RTX 3090",
          executors: [{ deviceId: LocalInferenceDeviceIdSchema.make("cuda:0"), backend: "cuda" as const, memoryDomainIds: [vram0] }],
        },
        {
          acceleratorId: LocalInferenceAcceleratorIdSchema.make("gpu-1"),
          name: "NVIDIA GeForce RTX 3090",
          executors: [{ deviceId: LocalInferenceDeviceIdSchema.make("cuda:1"), backend: "cuda" as const, memoryDomainIds: [vram1] }],
        },
      ],
      activeDeviceId: LocalInferenceDeviceIdSchema.make("cuda:0"),
      activeDeviceIds: [LocalInferenceDeviceIdSchema.make("cuda:0"), LocalInferenceDeviceIdSchema.make("cuda:1")],
      deviceSelectionMode: "automatic" as const,
      interconnect: "pcie" as const,
      memoryDomains: [
        { memoryDomainId: system, kind: "System" as const, totalBytes: 128 * GiB, availableBytes: Option.some(96 * GiB) },
        { memoryDomainId: vram0, kind: "PhysicalDevice" as const, totalBytes: 24 * GiB, availableBytes: Option.some(24 * GiB) },
        { memoryDomainId: vram1, kind: "PhysicalDevice" as const, totalBytes: 24 * GiB, availableBytes: Option.some(24 * GiB) },
      ],
    }

    let currentHardware: LocalInferenceHardware = baseDualGpu
    const setGpuDevices = vi.fn((change: { mode: "automatic" | "custom"; deviceIds: readonly string[] }) => {
      const { interconnect: _prevInterconnect, ...withoutInterconnect } = baseDualGpu
      currentHardware = {
        ...withoutInterconnect,
        deviceSelectionMode: change.mode,
        activeDeviceIds: change.deviceIds.map((id) => LocalInferenceDeviceIdSchema.make(id)),
        ...(change.deviceIds.length > 1 ? { interconnect: "pcie" as const } : {}),
      }
      return Effect.succeed({ mode: change.mode, deviceIds: [...change.deviceIds] })
    })
    const client = {
      models: {
        getLocalEnvironment: vi.fn(() => Effect.sync(() => currentHardware)),
      },
      configuration: {
        setGpuDevices,
      },
    } as unknown as CliModelsClient

    const { stdout, stderr } = await capture(() =>
      setDevices(["1"], { json: true }).pipe(
        Effect.provideService(CliModelsConnection, { connect: Effect.succeed(client) }),
      ),
    )

    expect(stderr).toBe("")
    expect(setGpuDevices).toHaveBeenCalledWith({ mode: "custom", deviceIds: ["cuda:0"] })
    const parsed = JSON.parse(stdout)
    expect(parsed.mode).toBe("custom")
    expect(parsed.interconnect).toBeNull()
    expect(parsed.devices).toEqual([
      { index: 1, name: "NVIDIA GeForce RTX 3090", vramBytes: 24 * GiB, backend: "CUDA", active: true },
      { index: 2, name: "NVIDIA GeForce RTX 3090", vramBytes: 24 * GiB, backend: "CUDA", active: false },
    ])
  })

  it("displays GPU-usable aperture beside total unified RAM on APUs (#492)", () => {
    const system = LocalInferenceMemoryDomainIdSchema.make("system")
    const apuHardware: LocalInferenceHardware = {
      ...makeHardware({
        platform: "Linux",
        architecture: "X64",
        productName: Option.some("ThinkPad"),
        processor: Option.some("AMD Ryzen 7 8845HS"),
        totalSystemMemoryBytes: 32 * GiB,
        unifiedGpuCapacityBytes: 16 * GiB,
        activeDeviceId: LocalInferenceDeviceIdSchema.make("vulkan:0"),
        accelerators: [{
          acceleratorId: LocalInferenceAcceleratorIdSchema.make("uuid:apu"),
          name: "AMD Radeon 780M",
          executors: [{
            deviceId: LocalInferenceDeviceIdSchema.make("vulkan:0"),
            backend: "vulkan",
            memoryDomainIds: [system],
          }],
        }],
        memoryDomains: [{
          memoryDomainId: system,
          kind: "UnifiedMemory",
          totalBytes: 32 * GiB,
          availableBytes: Option.some(24 * GiB),
        }],
      }),
    }
    const presentation = describeLocalHardware(apuHardware)
    expect(presentation.system.details[1]).toBe(
      "32 GB unified memory (16 GB GPU) · Vulkan GPU acceleration · in use",
    )
    expect(presentation.accelerators).toEqual([])
  })

  it("shows, sets (global + per-device), and resets memory limits via CLI", async () => {
    const system = LocalInferenceMemoryDomainIdSchema.make("system")
    const vram0 = LocalInferenceMemoryDomainIdSchema.make("vram0")
    const vram1 = LocalInferenceMemoryDomainIdSchema.make("vram1")
    const uuid0 = LocalInferenceAcceleratorIdSchema.make("uuid:11111111111111111111111111111111")
    const uuid1 = LocalInferenceAcceleratorIdSchema.make("uuid:22222222222222222222222222222222")
    let limitsState: Record<string, unknown> = {}
    const makeMultiGpuHw = (): LocalInferenceHardware => ({
      ...makeHardware({
        totalSystemMemoryBytes: 64 * GiB,
        activeDeviceId: LocalInferenceDeviceIdSchema.make("cuda:0"),
        activeDeviceIds: [
          LocalInferenceDeviceIdSchema.make("cuda:0"),
          LocalInferenceDeviceIdSchema.make("cuda:1"),
        ],
        accelerators: [
          {
            acceleratorId: uuid0,
            name: "NVIDIA GeForce RTX 4060 Ti",
            executors: [{ deviceId: LocalInferenceDeviceIdSchema.make("cuda:0"), backend: "cuda", memoryDomainIds: [vram0] }],
          },
          {
            acceleratorId: uuid1,
            name: "NVIDIA GeForce RTX 4060 Ti",
            executors: [{ deviceId: LocalInferenceDeviceIdSchema.make("cuda:1"), backend: "cuda", memoryDomainIds: [vram1] }],
          },
        ],
        memoryDomains: [
          {
            memoryDomainId: system,
            kind: "System",
            totalBytes: 64 * GiB,
            availableBytes: Option.some(50 * GiB),
            allocationCapacityBytes: (limitsState.host as { maxBytes?: number } | undefined)?.maxBytes ?? 64 * GiB,
            ...(limitsState.host ? { configuredLimit: limitsState.host as { maxBytes?: number; reserveBytes?: number } } : {}),
          },
          {
            memoryDomainId: vram0,
            kind: "PhysicalDevice",
            totalBytes: 16 * GiB,
            availableBytes: Option.some(15 * GiB),
            allocationCapacityBytes: ((limitsState.devices as Record<string, { maxBytes?: number }> | undefined)?.[uuid0]?.maxBytes)
              ?? (limitsState.vram as { maxBytes?: number } | undefined)?.maxBytes
              ?? 16 * GiB,
            ...(((limitsState.devices as Record<string, { maxBytes?: number }> | undefined)?.[uuid0] ?? limitsState.vram)
              ? { configuredLimit: ((limitsState.devices as Record<string, { maxBytes?: number }> | undefined)?.[uuid0] ?? limitsState.vram) as { maxBytes?: number; reserveBytes?: number } }
              : {}),
            physicalDeviceId: uuid0,
          },
          {
            memoryDomainId: vram1,
            kind: "PhysicalDevice",
            totalBytes: 16 * GiB,
            availableBytes: Option.some(15 * GiB),
            allocationCapacityBytes: (limitsState.vram as { maxBytes?: number } | undefined)?.maxBytes ?? 16 * GiB,
            ...(limitsState.vram ? { configuredLimit: limitsState.vram as { maxBytes?: number; reserveBytes?: number } } : {}),
            physicalDeviceId: uuid1,
          },
        ],
      }),
    })

    const setLimitsMock = vi.fn((next: Record<string, unknown>) => {
      limitsState = next
      return Effect.succeed(limitsState)
    })
    const client = {
      models: { getLocalEnvironment: vi.fn(() => Effect.sync(makeMultiGpuHw)) },
      configuration: {
        getMemoryLimits: vi.fn(() => Effect.sync(() => limitsState)),
        setMemoryLimits: setLimitsMock,
      },
    } as unknown as CliModelsClient

    const setRes = await capture(() =>
      setMemoryLimits({ ramMax: "40G", vramMax: "12G", json: true }).pipe(
        Effect.provideService(CliModelsConnection, { connect: Effect.succeed(client) }),
      ),
    )
    expect(setRes.stderr).toBe("")
    expect(setLimitsMock).toHaveBeenCalledWith({
      host: { maxBytes: 40 * GiB },
      vram: { maxBytes: 12 * GiB },
    })

    const perDeviceRes = await capture(() =>
      setMemoryLimits({ device: "1", vramMax: "8G", json: true }).pipe(
        Effect.provideService(CliModelsConnection, { connect: Effect.succeed(client) }),
      ),
    )
    expect(perDeviceRes.stderr).toBe("")
    expect(setLimitsMock).toHaveBeenLastCalledWith({
      host: { maxBytes: 40 * GiB },
      vram: { maxBytes: 12 * GiB },
      devices: { [uuid0]: { maxBytes: 8 * GiB } },
    })

    const showRes = await capture(() =>
      showMemoryLimits().pipe(
        Effect.provideService(CliModelsConnection, { connect: Effect.succeed(client) }),
      ),
    )
    expect(showRes.stdout).toContain("Memory limits: Custom")
    expect(showRes.stdout).toContain("SOURCE")
    expect(showRes.stdout).toMatch(/System memory\s+64 GB\s+40 GB\s+40 GB\s+Auto\s+Custom/)
    expect(showRes.stdout).toMatch(/NVIDIA GeForce RTX 4060 Ti · GPU 1\s+16 GB\s+8 GB\s+8 GB\s+Auto\s+Device override/)
    expect(showRes.stdout).toMatch(/NVIDIA GeForce RTX 4060 Ti · GPU 2\s+16 GB\s+12 GB\s+12 GB\s+Auto\s+VRAM default/)
    expect(showRes.stdout).toContain(
      "Global VRAM default: max 12 GB (overridden on GPU 1 — run 'magnitude memory reset --device 1' to inherit)",
    )

    const showJsonRes = await capture(() =>
      showMemoryLimits({ json: true }).pipe(
        Effect.provideService(CliModelsConnection, { connect: Effect.succeed(client) }),
      ),
    )
    expect(JSON.parse(showJsonRes.stdout).pools.map((p: { pool: string; source: string }) => [p.pool, p.source])).toEqual([
      ["System memory", "custom"],
      ["NVIDIA GeForce RTX 4060 Ti · GPU 1", "device"],
      ["NVIDIA GeForce RTX 4060 Ti · GPU 2", "vram"],
    ])

    const hwText = renderHardware({ hardware: makeMultiGpuHw(), models: [] })
    expect(hwText).toContain("Limit         max 40 GB")
    expect(hwText).toContain("Limit         max 8 GB")

    // Resetting only GPU 1 removes its per-device override (both max and reserve) while preserving host & global vram.
    limitsState = {
      host: { maxBytes: 40 * GiB },
      vram: { maxBytes: 12 * GiB },
      devices: {
        [uuid0]: { maxBytes: 8 * GiB, reserveBytes: 2 * GiB },
        [uuid1]: { maxBytes: 14 * GiB },
      },
    }
    const bothOverriddenRes = await capture(() =>
      showMemoryLimits().pipe(
        Effect.provideService(CliModelsConnection, { connect: Effect.succeed(client) }),
      ),
    )
    expect(bothOverriddenRes.stdout).toContain(
      "Global VRAM default: max 12 GB (overridden on GPUs 1, 2 — run 'magnitude memory reset --device <n>' to inherit)",
    )

    const resetGpu1Res = await capture(() =>
      resetMemoryLimits({ device: "1" }).pipe(
        Effect.provideService(CliModelsConnection, { connect: Effect.succeed(client) }),
      ),
    )
    expect(resetGpu1Res.stderr).toBe("")
    expect(setLimitsMock).toHaveBeenLastCalledWith({
      host: { maxBytes: 40 * GiB },
      vram: { maxBytes: 12 * GiB },
      devices: { [uuid1]: { maxBytes: 14 * GiB } },
    })
    expect(resetGpu1Res.stdout).toMatch(/NVIDIA GeForce RTX 4060 Ti · GPU 1\s+16 GB\s+12 GB\s+12 GB\s+Auto\s+VRAM default/)

    const resetRes = await capture(() =>
      resetMemoryLimits({ json: true }).pipe(
        Effect.provideService(CliModelsConnection, { connect: Effect.succeed(client) }),
      ),
    )
    expect(resetRes.stderr).toBe("")
    expect(JSON.parse(resetRes.stdout).mode).toBe("automatic")
    expect(JSON.parse(resetRes.stdout).pools.every((p: { source: string }) => p.source === "auto")).toBe(true)
  })

  it("explains shadowed global VRAM defaults, no-GPU VRAM defaults, and unmatched device overrides (#975)", async () => {
    const system = LocalInferenceMemoryDomainIdSchema.make("system")
    const vram0 = LocalInferenceMemoryDomainIdSchema.make("vram0")
    const uuid0 = LocalInferenceAcceleratorIdSchema.make("uuid:11111111111111111111111111111111")
    const staleUuid = "uuid:deadbeef000000000000000000000000"

    // Single-GPU: global vram=11G shadowed by GPU 1 override=8G, plus a stale removed GPU entry.
    let singleGpuLimits: Record<string, unknown> = {
      vram: { maxBytes: 11 * GiB },
      devices: {
        [uuid0]: { maxBytes: 8 * GiB, reserveBytes: 1 * GiB },
        [staleUuid]: { maxBytes: 6 * GiB },
      },
    }
    const makeSingleGpuHw = (): LocalInferenceHardware => makeHardware({
      totalSystemMemoryBytes: 64 * GiB,
      activeDeviceId: LocalInferenceDeviceIdSchema.make("cuda:0"),
      activeDeviceIds: [LocalInferenceDeviceIdSchema.make("cuda:0")],
      accelerators: [{
        acceleratorId: uuid0,
        name: "NVIDIA GeForce RTX 4060 Ti",
        executors: [{ deviceId: LocalInferenceDeviceIdSchema.make("cuda:0"), backend: "cuda", memoryDomainIds: [vram0] }],
      }],
      memoryDomains: [
        {
          memoryDomainId: system,
          kind: "System",
          totalBytes: 64 * GiB,
          availableBytes: Option.some(50 * GiB),
        },
        {
          memoryDomainId: vram0,
          kind: "PhysicalDevice",
          totalBytes: 16 * GiB,
          availableBytes: Option.some(15 * GiB),
          physicalDeviceId: uuid0,
          ...(((singleGpuLimits.devices as Record<string, { maxBytes?: number; reserveBytes?: number }> | undefined)?.[uuid0]
            ?? (singleGpuLimits.vram as { maxBytes?: number; reserveBytes?: number } | undefined))
            ? {
                configuredLimit: (singleGpuLimits.devices as Record<string, { maxBytes?: number; reserveBytes?: number }> | undefined)?.[uuid0]
                  ?? (singleGpuLimits.vram as { maxBytes?: number; reserveBytes?: number }),
                allocationCapacityBytes: ((singleGpuLimits.devices as Record<string, { maxBytes?: number }> | undefined)?.[uuid0]?.maxBytes)
                  ?? (singleGpuLimits.vram as { maxBytes?: number } | undefined)?.maxBytes
                  ?? 16 * GiB,
              }
            : {}),
        },
      ],
    })
    const singleClient = {
      models: { getLocalEnvironment: vi.fn(() => Effect.sync(makeSingleGpuHw)) },
      configuration: {
        getMemoryLimits: vi.fn(() => Effect.sync(() => singleGpuLimits)),
        setMemoryLimits: vi.fn((next: Record<string, unknown>) => {
          singleGpuLimits = next
          return Effect.succeed(singleGpuLimits)
        }),
      },
    } as unknown as CliModelsClient

    const showSingle = await capture(() =>
      showMemoryLimits().pipe(
        Effect.provideService(CliModelsConnection, { connect: Effect.succeed(singleClient) }),
      ),
    )
    expect(showSingle.stderr).toBe("")
    expect(showSingle.stdout).toMatch(/NVIDIA GeForce RTX 4060 Ti · GPU 1\s+16 GB\s+8 GB\s+8 GB\s+1 GB\s+Device override/)
    expect(showSingle.stdout).toContain(
      "Global VRAM default: max 11 GB (overridden on GPU 1 — run 'magnitude memory reset --device 1' to inherit)",
    )
    expect(showSingle.stdout).toContain(
      `Unused device override: ${staleUuid} (max 6 GB; GPU not currently detected — run 'magnitude memory reset --device ${staleUuid}' to remove)`,
    )

    // Removing the stale physical ID works cleanly without affecting active limits.
    const removeStale = await capture(() =>
      resetMemoryLimits({ device: staleUuid }).pipe(
        Effect.provideService(CliModelsConnection, { connect: Effect.succeed(singleClient) }),
      ),
    )
    expect(removeStale.stderr).toBe("")
    expect(singleGpuLimits).toEqual({
      vram: { maxBytes: 11 * GiB },
      devices: { [uuid0]: { maxBytes: 8 * GiB, reserveBytes: 1 * GiB } },
    })
    expect(removeStale.stdout).not.toContain("Unused device override")
    expect(removeStale.stdout).toContain("Global VRAM default: max 11 GB (overridden on GPU 1")

    // Resetting GPU 1 drops both maxBytes and reserveBytes so GPU 1 inherits the 11 GB global default cleanly.
    const inheritGlobal = await capture(() =>
      resetMemoryLimits({ device: "1" }).pipe(
        Effect.provideService(CliModelsConnection, { connect: Effect.succeed(singleClient) }),
      ),
    )
    expect(inheritGlobal.stderr).toBe("")
    expect(singleGpuLimits).toEqual({ vram: { maxBytes: 11 * GiB } })
    expect(inheritGlobal.stdout).toMatch(/NVIDIA GeForce RTX 4060 Ti · GPU 1\s+16 GB\s+11 GB\s+11 GB\s+Auto\s+VRAM default/)
    expect(inheritGlobal.stdout).not.toContain("Global VRAM default:")

    // Unknown device on memory reset --device fails cleanly.
    const unknownReset = await capture(() =>
      resetMemoryLimits({ device: "9" }).pipe(
        Effect.provideService(CliModelsConnection, { connect: Effect.succeed(singleClient) }),
      ),
    )
    expect(unknownReset.exitCode).toBe(1)
    expect(unknownReset.stderr).toContain("Unknown GPU device '9'")

    // Unified-memory host with a global VRAM default shows why mode is Custom and how to clear it.
    const unifiedHw = makeHardware({
      accelerators: [{
        acceleratorId: LocalInferenceAcceleratorIdSchema.make("apple-gpu"),
        name: "Apple M3 Max",
        executors: [{ deviceId: LocalInferenceDeviceIdSchema.make("metal:0"), backend: "metal", memoryDomainIds: [system] }],
      }],
      activeDeviceId: LocalInferenceDeviceIdSchema.make("metal:0"),
      memoryDomains: [{ memoryDomainId: system, kind: "UnifiedMemory", totalBytes: 64 * GiB, availableBytes: Option.some(48 * GiB) }],
    })
    const unifiedClient = {
      models: { getLocalEnvironment: vi.fn(() => Effect.succeed(unifiedHw)) },
      configuration: {
        getMemoryLimits: vi.fn(() => Effect.succeed({ vram: { maxBytes: 11 * GiB } })),
        setMemoryLimits: vi.fn(),
      },
    } as unknown as CliModelsClient

    const unifiedShow = await capture(() =>
      showMemoryLimits().pipe(
        Effect.provideService(CliModelsConnection, { connect: Effect.succeed(unifiedClient) }),
      ),
    )
    expect(unifiedShow.stdout).toContain("Memory limits: Custom")
    expect(unifiedShow.stdout).toMatch(/Unified memory\s+64 GB\s+64 GB\s+Auto\s+Auto\s+Auto/)
    expect(unifiedShow.stdout).toContain(
      "Global VRAM default: max 11 GB (applies to discrete GPUs only; none detected — run 'magnitude memory set --vram-max auto' to clear)",
    )
  })

  it("renders EFFECTIVE as 24 GB (not 120 GB) when --ram-max 24GiB is set on a 126 GB split-unified machine (#630)", async () => {
    const GiB = 1024 ** 3
    const system = LocalInferenceMemoryDomainIdSchema.make("system")
    const gpuId = LocalInferenceDeviceIdSchema.make("cuda:0")
    const accelId = LocalInferenceAcceleratorIdSchema.make("uuid:n1x")
    const osRam = Math.round(30.5 * GiB)
    const dedicated = 96 * GiB
    const totalUnified = osRam + dedicated
    const cap24 = 24 * GiB

    const n1xHw = (): LocalInferenceHardware => ({
      platform: "Windows",
      architecture: "Arm64",
      productName: Option.some("ASUS ProArt P16"),
      identity: { _tag: "Unavailable", formFactor: "Portable" },
      processor: Option.some("ARMv9"),
      chipCores: 20,
      logicalCpus: 20,
      cpuPoolCores: 16,
      totalSystemMemoryBytes: totalUnified,
      accelerators: [{
        acceleratorId: accelId,
        name: "NVIDIA RTX Spark N1X",
        executors: [{ deviceId: gpuId, backend: "cuda", memoryDomainIds: [system] }],
      }],
      activeDeviceId: gpuId,
      activeDeviceIds: [gpuId],
      deviceSelectionMode: "automatic",
      memoryDomains: [{
        memoryDomainId: system,
        kind: "UnifiedMemory",
        totalBytes: totalUnified,
        availableBytes: Option.some(116 * GiB),
        allocationCapacityBytes: cap24,
        configuredLimit: { maxBytes: cap24 },
      }],
      modelStorage: Option.none(),
    })

    const client = {
      models: { getLocalEnvironment: vi.fn(() => Effect.sync(n1xHw)) },
      configuration: {
        getMemoryLimits: vi.fn(() => Effect.succeed({ host: { maxBytes: cap24 } })),
        setMemoryLimits: vi.fn(),
      },
    } as unknown as CliModelsClient

    const showRes = await capture(() =>
      showMemoryLimits().pipe(
        Effect.provideService(CliModelsConnection, { connect: Effect.succeed(client) }),
      ),
    )
    expect(showRes.stderr).toBe("")
    expect(showRes.stdout).toContain("Memory limits: Custom")
    expect(showRes.stdout).toContain("Unified memory")
    expect(showRes.stdout).not.toContain("120 GB")
    const jsonRes = await capture(() =>
      showMemoryLimits({ json: true }).pipe(
        Effect.provideService(CliModelsConnection, { connect: Effect.succeed(client) }),
      ),
    )
    const parsed = JSON.parse(jsonRes.stdout)
    expect(parsed.pools[0]).toMatchObject({
      pool: "Unified memory",
      kind: "UnifiedMemory",
      physicalBytes: totalUnified,
      effectiveBytes: cap24,
      maxBytes: cap24,
      reserveBytes: null,
    })
  })

  it("maps --device N to the same GPU order as devices list and devices set when raw GPU 2 is active (#588)", async () => {
    const system = LocalInferenceMemoryDomainIdSchema.make("system")
    const vramA = LocalInferenceMemoryDomainIdSchema.make("vram-a")
    const vramB = LocalInferenceMemoryDomainIdSchema.make("vram-b")
    const uuidA = LocalInferenceAcceleratorIdSchema.make("uuid:aaaa-gpu-a")
    const uuidB = LocalInferenceAcceleratorIdSchema.make("uuid:bbbb-gpu-b")
    const devA = LocalInferenceDeviceIdSchema.make("vulkan:0")
    const devB = LocalInferenceDeviceIdSchema.make("vulkan:1")

    let limitsState: { host?: { maxBytes?: number }; vram?: { maxBytes?: number }; devices?: Record<string, { maxBytes?: number }> } = {}
    const makeReversedDualGpuHw = (): LocalInferenceHardware => ({
      ...makeHardware({
        totalSystemMemoryBytes: 64 * GiB,
        activeDeviceId: devB,
        activeDeviceIds: [devB],
        deviceSelectionMode: "custom",
        accelerators: [
          {
            acceleratorId: uuidA,
            name: "AMD Radeon RX 7900 XTX",
            executors: [{ deviceId: devA, backend: "vulkan", memoryDomainIds: [vramA] }],
          },
          {
            acceleratorId: uuidB,
            name: "AMD Radeon RX 7900 XTX",
            executors: [{ deviceId: devB, backend: "vulkan", memoryDomainIds: [vramB] }],
          },
        ],
        memoryDomains: [
          { memoryDomainId: system, kind: "System", totalBytes: 64 * GiB, availableBytes: Option.some(48 * GiB) },
          {
            memoryDomainId: vramA,
            kind: "PhysicalDevice",
            totalBytes: 24 * GiB,
            availableBytes: Option.some(23 * GiB),
            physicalDeviceId: uuidA,
            ...(limitsState.devices?.[uuidA] ? { configuredLimit: limitsState.devices[uuidA], allocationCapacityBytes: limitsState.devices[uuidA]!.maxBytes ?? 24 * GiB } : {}),
          },
          {
            memoryDomainId: vramB,
            kind: "PhysicalDevice",
            totalBytes: 24 * GiB,
            availableBytes: Option.some(23 * GiB),
            physicalDeviceId: uuidB,
            ...(limitsState.devices?.[uuidB] ? { configuredLimit: limitsState.devices[uuidB], allocationCapacityBytes: limitsState.devices[uuidB]!.maxBytes ?? 24 * GiB } : {}),
          },
        ],
      }),
    })

    const setLimitsMock = vi.fn((next: typeof limitsState) => {
      limitsState = next
      return Effect.succeed(limitsState)
    })
    const setGpuDevicesMock = vi.fn((change: { mode: "automatic" | "custom"; deviceIds: readonly string[] }) =>
      Effect.succeed({ mode: change.mode, deviceIds: [...change.deviceIds] }),
    )
    const client = {
      models: { getLocalEnvironment: vi.fn(() => Effect.sync(makeReversedDualGpuHw)) },
      configuration: {
        getMemoryLimits: vi.fn(() => Effect.sync(() => limitsState)),
        setMemoryLimits: setLimitsMock,
        setGpuDevices: setGpuDevicesMock,
      },
    } as unknown as CliModelsClient

    // devices list puts active GPU B at index 1 and inactive GPU A at index 2.
    const view = devicesViewFromHardware(makeReversedDualGpuHw())
    expect(view.devices.map((d) => [d.index, d.deviceId, d.active])).toEqual([
      [1, devB, true],
      [2, devA, false],
    ])

    // devices set 1 selects GPU B (vulkan:1).
    await capture(() =>
      setDevices(["1"], { json: true }).pipe(
        Effect.provideService(CliModelsConnection, { connect: Effect.succeed(client) }),
      ),
    )
    expect(setGpuDevicesMock).toHaveBeenLastCalledWith({ mode: "custom", deviceIds: [devB] })

    // memory set --device 1 MUST target GPU B (uuidB), NOT raw index 0 (uuidA).
    const setDevice1 = await capture(() =>
      setMemoryLimits({ device: "1", vramMax: "8G" }).pipe(
        Effect.provideService(CliModelsConnection, { connect: Effect.succeed(client) }),
      ),
    )
    expect(setDevice1.stderr).toBe("")
    expect(setLimitsMock).toHaveBeenLastCalledWith({
      devices: { [uuidB]: { maxBytes: 8 * GiB } },
    })
    // And the rendered table labels active GPU B as GPU 1 with 8 GB and inactive GPU A as GPU 2 with Auto.
    expect(setDevice1.stdout).toMatch(/AMD Radeon RX 7900 XTX · GPU 1\s+24 GB\s+8 GB\s+8 GB\s+Auto/)
    expect(setDevice1.stdout).toMatch(/AMD Radeon RX 7900 XTX · GPU 2\s+24 GB\s+24 GB\s+Auto\s+Auto/)

    // memory set --device 2 targets inactive GPU A (uuidA), preserving GPU B's limit.
    const setDevice2 = await capture(() =>
      setMemoryLimits({ device: "2", vramMax: "12G", json: true }).pipe(
        Effect.provideService(CliModelsConnection, { connect: Effect.succeed(client) }),
      ),
    )
    expect(setDevice2.stderr).toBe("")
    expect(setLimitsMock).toHaveBeenLastCalledWith({
      devices: {
        [uuidB]: { maxBytes: 8 * GiB },
        [uuidA]: { maxBytes: 12 * GiB },
      },
    })
    const parsedShow = JSON.parse(setDevice2.stdout)
    expect(parsedShow.pools.map((p: { pool: string; maxBytes: number | null }) => [p.pool, p.maxBytes])).toEqual([
      ["System memory", null],
      ["AMD Radeon RX 7900 XTX · GPU 1", 8 * GiB],
      ["AMD Radeon RX 7900 XTX · GPU 2", 12 * GiB],
    ])

    // hardware view also puts GPU 1 (8 GB) before GPU 2 (12 GB).
    const hwText = renderHardware({ hardware: makeReversedDualGpuHw(), models: [] })
    expect(hwText.indexOf("GPU 1")).toBeLessThan(hwText.indexOf("GPU 2"))
    expect(hwText.indexOf("Limit         max 8 GB")).toBeLessThan(hwText.indexOf("Limit         max 12 GB"))

    // Unified-memory machine gives a clean error (never "1-0") for --device 1.
    const unifiedHw = makeHardware({
      accelerators: [{
        acceleratorId: LocalInferenceAcceleratorIdSchema.make("apple-gpu"),
        name: "Apple M3 Max",
        executors: [{ deviceId: LocalInferenceDeviceIdSchema.make("metal:0"), backend: "metal", memoryDomainIds: [system] }],
      }],
      activeDeviceId: LocalInferenceDeviceIdSchema.make("metal:0"),
      memoryDomains: [{ memoryDomainId: system, kind: "UnifiedMemory", totalBytes: 64 * GiB, availableBytes: Option.some(48 * GiB) }],
    })
    const unifiedClient = {
      models: { getLocalEnvironment: vi.fn(() => Effect.succeed(unifiedHw)) },
      configuration: { getMemoryLimits: vi.fn(() => Effect.succeed({})), setMemoryLimits: vi.fn() },
    } as unknown as CliModelsClient
    const unifiedErr = await capture(() =>
      setMemoryLimits({ device: "1", vramMax: "8G" }).pipe(
        Effect.provideService(CliModelsConnection, { connect: Effect.succeed(unifiedClient) }),
      ),
    )
    expect(unifiedErr.exitCode).toBe(1)
    expect(unifiedErr.stderr).toContain("No discrete GPU devices detected")
    expect(unifiedErr.stderr).not.toContain("1-0")
  })

  it("suggests copy-pasteable context arguments that round-trip to exact rung token counts (#589)", async () => {
    const output = renderContextRungs({
      modelId: FOUND_MODEL_ID,
      current: { _tag: "Auto" },
      nativeLimit: 131_000,
      autoRung: Option.some(131_000),
      autoShortfallBytes: Option.none(),
      rungs: [
        {
          tokens: 131_000,
          isNative: true,
          fits: true,
          shortfallBytes: Option.none(),
          memoryBytes: 14 * GiB,
          placement: Option.none(),
          residency: Option.none(),
          drafterEffect: Option.none(),
        },
        {
          tokens: 65_536,
          isNative: false,
          fits: true,
          shortfallBytes: Option.none(),
          memoryBytes: 10 * GiB,
          placement: Option.none(),
          residency: Option.none(),
          drafterEffect: Option.none(),
        },
      ],
    })
    // Table keeps readable shorthand while copy-pasteable command uses exact 131000.
    expect(output).toContain("131K *")
    expect(output).toContain(`Change: magnitude models context ${FOUND_MODEL_ID} <auto | 131000 | ...>`)
    expect(output).not.toContain("<auto | 131k |")

    // Round-trip the printed suggestion through manageModelContext -> setModelContext.
    const suggested = /<auto \| ([^ |]+) \| \.\.\.>/.exec(output)?.[1]
    expect(suggested).toBe("131000")
    expect(Effect.runSync(parseContextArgument(suggested!))).toEqual({ _tag: "Fixed", tokens: 131_000 })

    const setModelContext = vi.fn(({ context }: { modelId: string; context: unknown }) => Effect.succeed({ context }))
    const client = {
      models: { setModelContext },
    } as unknown as CliModelsClient
    const res = await capture(() =>
      manageModelContext(FOUND_MODEL_ID, suggested).pipe(
        Effect.provideService(CliModelsConnection, { connect: Effect.succeed(client) }),
      ),
    )
    expect(res.stderr).toBe("")
    expect(setModelContext).toHaveBeenCalledWith({
      modelId: FOUND_MODEL_ID,
      context: { _tag: "Fixed", tokens: 131_000 },
    })

    // Binary rung (131072) still suggests 128k, and 1000000 suggests 1000000.
    const binaryOutput = renderContextRungs({
      modelId: FOUND_MODEL_ID,
      current: { _tag: "Auto" },
      nativeLimit: 131_072,
      autoRung: Option.some(131_072),
      autoShortfallBytes: Option.none(),
      rungs: [{
        tokens: 131_072,
        isNative: true,
        fits: true,
        shortfallBytes: Option.none(),
        memoryBytes: 14 * GiB,
        placement: Option.none(),
        residency: Option.none(),
        drafterEffect: Option.none(),
      }],
    })
    expect(binaryOutput).toContain(`Change: magnitude models context ${FOUND_MODEL_ID} <auto | 128k | ...>`)

    // Model detail tightFitContext suggestion and HF pull refusal suggestion also use exact tokens.
    const baseDoesNotFit = doesNotFitAssessment()
    if (baseDoesNotFit._tag !== "DoesNotFit") throw new Error("expected DoesNotFit fixture")
    const baseFound = makeFoundModel()
    if (baseFound.servingState._tag !== "Assessed") throw new Error("expected Assessed fixture")
    const tightDetail = renderModelDetail({
      model: makeFoundModel({
        servingState: {
          ...baseFound.servingState,
          assessment: {
            ...baseDoesNotFit,
            tightFitContext: Option.some({ tokens: 100_000, estimatedTokensPerSecond: Option.some(35) }),
          },
        },
      }),
      models: [],
      hardware: makeHardware(),
      drafters: { _tag: "NotApplicable" },
      hidden: false,
    })
    expect(tightDetail).toContain(`Fits at 100K - magnitude models context ${FOUND_MODEL_ID} 100000`)
    expect(tightDetail).not.toContain(`magnitude models context ${FOUND_MODEL_ID} 100k`)

    const refusalClient = {
      models: {
        addHuggingFaceModel: () => Effect.fail(new ModelVersionNotRunnable({
          reference: `${TEST_REPOSITORY}:Q4_K_M`,
          version: "Q4_K_M",
          verdict: { _tag: "DoesNotFit", deficitBytes: 2 * GiB, tightFitContextTokens: Option.some(131_000) },
        })),
      },
    } as unknown as CliModelsClient
    const pullErr = await capture(() =>
      pullModel(`${TEST_REPOSITORY}:Q4_K_M`, {}).pipe(
        Effect.provideService(CliModelsConnection, { connect: Effect.succeed(refusalClient) }),
      ),
    )
    expect(pullErr.exitCode).toBe(1)
    expect(pullErr.stderr).toContain(`Fits at 131K context. Download with: magnitude models pull ${TEST_REPOSITORY}:Q4_K_M --context 131000`)
    expect(pullErr.stderr).not.toContain("--context 131k")
  })

  it("manages per-model shared sampling defaults via models sampling (show, update, merge, reset, json, validation)", async () => {
    let stored = {
      temperature: Option.none<number>(),
      topP: Option.none<number>(),
      topK: Option.none<number>(),
      minP: Option.none<number>(),
      repetitionPenalty: Option.none<number>(),
      presencePenalty: Option.none<number>(),
      frequencyPenalty: Option.none<number>(),
    }
    const getModelSampling = vi.fn(() => Effect.succeed({ sampling: stored }))
    const setModelSampling = vi.fn(({ sampling }: { modelId: string; sampling: typeof stored }) => {
      stored = sampling
      return Effect.succeed({ sampling: stored })
    })
    const client = {
      models: { getModelSampling, setModelSampling },
    } as unknown as CliModelsClient
    const provide = <A, E>(effect: Effect.Effect<A, E, CliModelsConnection>) =>
      effect.pipe(Effect.provideService(CliModelsConnection, { connect: Effect.succeed(client) }))

    // 1. Show mode with no flags renders engine defaults.
    const shown = await capture(() => provide(manageModelSampling(FOUND_MODEL_ID, {})))
    expect(shown.stderr).toBe("")
    expect(shown.stdout).toContain(`Sampling defaults for ${FOUND_MODEL_ID}`)
    expect(shown.stdout).toContain("Temperature")
    expect(shown.stdout).toContain("Default")
    expect(getModelSampling).toHaveBeenCalledTimes(1)
    expect(setModelSampling).not.toHaveBeenCalled()

    // 2. Setting temperature and repetition penalty persists overrides and outputs JSON cleanly.
    const updated = await capture(() => provide(manageModelSampling(FOUND_MODEL_ID, {
      temperature: "0.7",
      repetitionPenalty: "1.15",
      json: true,
    })))
    expect(updated.stderr).toBe("")
    const parsed = JSON.parse(updated.stdout)
    expect(parsed.modelId).toBe(FOUND_MODEL_ID)
    expect(parsed.sampling).toEqual({ temperature: 0.7, repetitionPenalty: 1.15 })
    expect(parsed.effective.temperature).toBe(0.7)
    expect(parsed.effective.repetitionPenalty).toBe(1.15)
    expect(parsed.effective.topK).toBe(20)

    // 3. Updating another field preserves existing overrides, and 'default' clears one field.
    const merged = await capture(() => provide(manageModelSampling(FOUND_MODEL_ID, {
      topK: "40",
      temperature: "default",
      json: true,
    })))
    expect(merged.stderr).toBe("")
    expect(JSON.parse(merged.stdout).sampling).toEqual({ topK: 40, repetitionPenalty: 1.15 })

    // 4. --reset clears all overrides.
    const reset = await capture(() => provide(manageModelSampling(FOUND_MODEL_ID, { reset: true })))
    expect(reset.stderr).toBe("")
    expect(reset.stdout).toContain(`Sampling defaults for ${FOUND_MODEL_ID} reset to engine defaults.`)
    expect(Option.isNone(stored.repetitionPenalty)).toBe(true)
    expect(Option.isNone(stored.topK)).toBe(true)

    // 5. Validation errors: combining --reset with flags or out-of-range values fail before RPC.
    const combinedErr = await capture(() => provide(manageModelSampling(FOUND_MODEL_ID, {
      reset: true,
      temperature: "0.5",
    })))
    expect(combinedErr.exitCode).toBe(1)
    expect(combinedErr.stderr).toContain("Cannot combine --reset")

    const rangeErr = await capture(() => provide(manageModelSampling(FOUND_MODEL_ID, {
      temperature: "3.5",
    })))
    expect(rangeErr.exitCode).toBe(1)
    expect(rangeErr.stderr).toContain("Invalid value for --temperature")
  })
})

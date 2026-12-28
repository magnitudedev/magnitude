import { BunFileSystem } from "@effect/platform-bun"
import { Duration, Effect, Either, Fiber, Layer, Option, Schema, Stream, SubscriptionRef } from "effect"
import { describe, expect, it } from "vitest"
import type { CustomModelsConfig } from "@magnitudedev/storage"
import { mkdtempSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import {
  IcnCandidates,
  IcnDownloads,
  IcnLocalModels,
  IcnModelAssessments,
  type IcnCandidatesService,
} from "@magnitudedev/icn"
import {
  CandidateInspection,
  CandidateInspectionProgress,
  ContextCandidatesResponse as NativeContextCandidatesResponse,
  DrafterCandidate as NativeDrafterCandidate,
  ModelAssessment as NativeModelAssessment,
  ModelDownload as NativeModelDownload,
  type ModelDownload,
  type ModelDownloadEncoded,
} from "@magnitudedev/icn-protocol/schemas"
import {
  DrafterReferenceSchema,
  HuggingFaceFormModelIdSchema,
  HuggingFaceRepositoryIdSchema,
  type DrafterReference,
  type HuggingFaceRepositoryId,
  LocalModelMutationFailed,
  ModelIdSchema,
  type LocalModelsState,
  type ModelId,
} from "@magnitudedev/acn-protocol"
import { CustomModelCommands, CustomModelCommandsLive, makeCustomModelCommandsLive } from "./custom-model-commands"
import { CustomModelReconciler } from "./custom-model-reconciler"
import { CustomModels, configuredDrafterChoice, localModelsConfiguration } from "./custom-models"
import { HuggingFaceAccount } from "./hugging-face-account"
import { LocalModelSources, type ExploreModelSource } from "./local-model-sources"
import { LocalModels, projectPresentLocalModel } from "./local-models"
import { modelDownloadsFor, type RelatedDownload } from "./custom-model-downloads"
import { makeModelLocations } from "./model-locations"
import {
  addedId,
  customModelsConfig,
  customSource,
  drafterReference,
  drafterSetting,
  foundId,
  localId,
  makeTestCustomModels,
  modelPackage,
  nativeCustomModel,
  nativeDownload,
  readyModel,
  targetDownload,
  drafterDownload,
} from "./custom-models.test-support"

const repository = HuggingFaceRepositoryIdSchema.make("owner/model-GGUF")

const bound = { _tag: "Bound", method: { _tag: "DFlash" }, memoryBytes: 900 }

const nativeCandidate = (overrides: Record<string, unknown> = {}) => Schema.decodeUnknownSync(NativeDrafterCandidate)({
  category: "CuratedDrafter",
  reference: drafterReference,
  name: "Magnitude DFlash for Model",
  label: "Magnitude DFlash",
  lineage: "Lineage",
  method: { _tag: "DFlash" },
  onThisComputer: false,
  sizeBytes: 900,
  verdict: bound,
  automatic: (overrides.category ?? "CuratedDrafter") !== "Other"
    && ((overrides.verdict as { _tag?: string } | undefined)?._tag ?? "Bound") === "Bound",
  ...overrides,
})

const fitsQ4KM = {
  _tag: "Fits",
  assessmentId: "assessment",
  profile: { contextLength: 32_768 },
  served: { contextLength: 32_768 },
  memory: [{ memoryDomainId: "system", capacityBytes: 200, requiredBytes: 100, remainingBytes: 100 }],
  memoryBreakdown: { weightsBytes: 100, contextBytes: 0, overheadBytes: 0 },
  placement: { deviceBytes: 100, hostBytes: 0, diskBytes: 0, lookupDiskBytes: 0 },
  residency: {
    _tag: "Resident",
    performance: { _tag: "Estimated", samples: [{ contextTokens: 32_768, estimatedTokensPerSecond: 40 }] },
  },
  projector: { _tag: "None" },
  drafter: { _tag: "None" },
}

const inspection = (onThisComputer?: string) => Schema.decodeUnknownSync(CandidateInspection)({
  source: { _tag: "HuggingFace", repository: "owner/model-GGUF", commit: "c0ffee" },
  displayName: "",
  versions: [
    {
      label: "Q4_K_M",
      modelId: "hf:owner/model-GGUF/model-Q4_K_M.gguf",
      files: [{ path: "model-Q4_K_M.gguf", sizeBytes: 100 }],
      sizeBytes: 100,
      downloadBytes: 100,
      recommended: true,
      assessment: fitsQ4KM,
      ...(onThisComputer === undefined ? {} : { onThisComputer }),
    },
    {
      label: "Q2_K",
      modelId: "hf:owner/model-GGUF/model-Q2_K.gguf",
      files: [{ path: "model-Q2_K.gguf", sizeBytes: 50 }],
      sizeBytes: 50,
      downloadBytes: 50,
      recommended: false,
      assessment: { _tag: "Unsupported", profile: { contextLength: 4096 }, reasons: [{ _tag: "WeightTypes", types: [{ ggmlType: "Q2_K", tensorCount: 2 }] }], detail: "" },
    },
  ],
})

const progressOf = (phase: unknown, assessments: readonly unknown[]) => Schema.decodeUnknownSync(CandidateInspectionProgress)({
  phase,
  versions: [
    { label: "Q4_K_M", sizeBytes: 100, ...(assessments[0] === undefined ? {} : { assessment: assessments[0] }) },
    { label: "Q2_K", sizeBytes: 50, ...(assessments[1] === undefined ? {} : { assessment: assessments[1] }) },
  ],
})

const unsupportedQ2K = { _tag: "Unsupported", profile: { contextLength: 4096 }, reasons: [{ _tag: "WeightTypes", types: [{ ggmlType: "Q2_K", tensorCount: 2 }] }], detail: "" }

interface DrafterList {
  readonly candidates: readonly NativeDrafterCandidate[]
  readonly entered: Option.Option<NativeDrafterCandidate["reference"]>
}

/** ICN's drafter list; `entered` is the listed candidate a different drafter resolved to. */
const listed = (candidates: readonly NativeDrafterCandidate[], entered?: NativeDrafterCandidate): DrafterList =>
  ({ candidates, entered: Option.map(Option.fromNullable(entered), ({ reference }) => reference) })

/** A download ICN was asked to start: the model, and which part of it (`none` for the model itself). */
interface StartedDownload {
  readonly modelId: string
  readonly part: Option.Option<"Projector" | "Drafter" | "Update">
}

const startedTarget = (modelId: string): StartedDownload => ({ modelId, part: Option.none() })
const startedProjector = (modelId: string): StartedDownload => ({ modelId, part: Option.some("Projector") })
const startedDrafter = (modelId: string): StartedDownload => ({ modelId, part: Option.some("Drafter") })
const startedUpdate = (modelId: string): StartedDownload => ({ modelId, part: Option.some("Update") })

interface Recorded {
  readonly started: StartedDownload[]
  readonly cancelled: string[]
  readonly acknowledged: string[]
  readonly removedFiles: string[]
  readonly drafterRequests: unknown[]
  readonly contextRequests: unknown[]
  pushes: number
  prunes: number
}

/** The inspection a reference's inspection ends with. */
const inspected = (commands: Effect.Effect.Success<typeof CustomModelCommands>, reference: string) =>
  commands.inspectCandidate(reference).pipe(
    Stream.filterMap((update) => update._tag === "Inspected" ? Option.some(update.inspection) : Option.none()),
    Stream.runHead,
    Effect.map(Option.getOrThrow),
  )

const harness = (options: {
  readonly config?: ReturnType<typeof customModelsConfig>
  readonly inspect?: ReturnType<typeof inspection>
  readonly searchFailure?: unknown
  readonly inspectFailure?: unknown
  readonly progress?: readonly ReturnType<typeof progressOf>[]
  readonly progressFailure?: unknown
  readonly drafters?: readonly NativeDrafterCandidate[]
  readonly draftersFor?: (request: { readonly other: Option.Option<string> }) => Effect.Effect<DrafterList, unknown>
  readonly contexts?: NativeContextCandidatesResponse
  readonly contextsFor?: (request: Parameters<IcnCandidatesService["contexts"]>[0]) => Effect.Effect<NativeContextCandidatesResponse>
  readonly assessments?: SubscriptionRef.SubscriptionRef<{ readonly revision: number; readonly state: unknown }>
  readonly assessmentWait?: Duration.DurationInput
  readonly downloads?: readonly ModelDownload[]
  readonly customModels?: ReturnType<typeof nativeCustomModel>[]
  readonly explore?: readonly ExploreModelSource[]
  readonly exploreRows?: readonly LocalModelsState["models"][number][]
  readonly legacyAliases?: ReadonlyMap<string, ModelId>
  readonly legacyDrafterAliases?: ReadonlyMap<string, DrafterReference>
  readonly signedIn?: boolean
  readonly startDownload?: (started: StartedDownload) => Option.Option<ModelDownload>
  readonly pushFailure?: LocalModelMutationFailed
  /** The local models as ICN lists them now, when they differ from the custom models' own rows. */
  readonly listedModels?: readonly LocalModelsState["models"][number][]
  /** Whether the local models change once after the commands start. */
  readonly localModelsChange?: boolean
  /** How ICN refuses removing a model's files, when it does. */
  readonly removeFilesFailure?: unknown
} = {}) => {
  const recorded: Recorded = {
    started: [], cancelled: [], acknowledged: [], removedFiles: [], drafterRequests: [], contextRequests: [], pushes: 0, prunes: 0,
  }
  const downloadList = Effect.runSync(SubscriptionRef.make<readonly ModelDownload[]>(options.downloads ?? []))
  const sourceModels = (options.customModels ?? [nativeCustomModel()]).map(customSource)
  const candidates: IcnCandidatesService = {
    search: () => options.searchFailure === undefined
      ? Effect.succeed({
      results: [{
        repository: "HauhauCS/Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive",
        architecture: Option.some("qwen35moe"),
        commit: "c",
        downloads: Option.some(12),
        gated: false,
        versionCount: Option.none(),
        private: false,
        lastModified: Option.none(),
        likes: Option.none(),
        tags: [],
        developer: Option.some({ lab: "alibaba", name: "Alibaba", country: "CN" }),
        base: Option.some({ repository: "Qwen/Qwen3.6-35B-A3B", relation: "finetune" }),
      }, {
        repository: "unsloth/DeepSeek-V4-Flash-GGUF",
        architecture: Option.some("deepseek4"),
        commit: "d",
        downloads: Option.some(3),
        gated: true,
        versionCount: Option.none(),
        private: false,
        lastModified: Option.none(),
        likes: Option.none(),
        tags: [],
        developer: Option.none(),
        base: Option.none(),
      }],
    }) as never
      : Effect.fail(options.searchFailure as never),
    check: ({ repository }) => Effect.succeed(repository === "unsloth/DeepSeek-V4-Flash-GGUF"
      ? {
          _tag: "Model",
          architecture: Option.some("deepseek4"),
          unsupported: [{ _tag: "Architecture", architecture: "deepseek4" }],
          variantOf: Option.none(),
          developer: Option.none(),
          base: Option.none(),
          recommended: Option.none(),
        }
      : repository === "drafters/Qwen-DFlash-GGUF"
        ? { _tag: "NotAModel" }
        : {
            _tag: "Model",
            architecture: Option.some("qwen35moe"),
            unsupported: [],
            variantOf: Option.some("hf:unsloth/Qwen3.6-35B-A3B-MTP-GGUF/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf"),
            developer: Option.some({ lab: "alibaba", name: "Alibaba", country: "CN" }),
            base: Option.none(),
            recommended: Option.some({
              label: "Q2_K",
              modelId: "hf:HauhauCS/Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive/model-Q2_K.gguf",
              sizeBytes: 50,
              downloadBytes: 60,
              assessment: Schema.decodeUnknownSync(NativeModelAssessment)(unsupportedQ2K),
            }),
          }) as never,
    resolveRepository: () => Effect.die("unused"),
    inspect: () => options.inspectFailure === undefined
      ? Effect.succeed(options.inspect ?? inspection())
      : Effect.fail(options.inspectFailure as never),
    inspectWithProgress: () => Stream.concat(
      Stream.fromIterable((options.progress ?? []).map((progress) => ({ _tag: "Progress" as const, progress }))),
      options.progressFailure === undefined && options.inspectFailure === undefined
        ? Stream.make({ _tag: "Inspected" as const, inspection: options.inspect ?? inspection() })
        : Stream.fail((options.progressFailure ?? options.inspectFailure) as never),
    ) as never,
    drafters: (request) => Effect.suspend(() => {
      recorded.drafterRequests.push(request)
      return options.draftersFor?.(request as { readonly other: Option.Option<string> })
        ?? Effect.succeed(listed(options.drafters ?? [nativeCandidate()]))
    }) as never,
    contexts: (request) => Effect.suspend(() => {
      recorded.contextRequests.push(request)
      return options.contextsFor?.(request) ?? Effect.succeed(options.contexts ?? Schema.decodeUnknownSync(NativeContextCandidatesResponse)({
        nativeLimit: 131_072,
        autoRung: 131_072,
        rungs: [{
          tokens: 131_072,
          isNative: true,
          fits: true,
          memoryBytes: 8 * 1024 ** 3,
          placement: { deviceBytes: 8 * 1024 ** 3, hostBytes: 0, diskBytes: 0, lookupDiskBytes: 0 },
          residency: {
            _tag: "Resident",
            performance: { _tag: "Estimated", samples: [{ contextTokens: 131_072, estimatedTokensPerSecond: 40 }] },
          },
        }],
      }))
    }),
    assess: () => Effect.die("unused"),
  }
  const layer = Effect.gen(function* () {
    const config = options.config ?? customModelsConfig()
    const custom = yield* makeTestCustomModels(config)
    const rows = sourceModels.flatMap((entry) => Option.toArray(projectPresentLocalModel({
      entry, explore: Option.none(), allExplore: options.explore ?? [], assessment: undefined, instances: [], related: [],
      drafterChoice: configuredDrafterChoice(config, entry.id),
    })))
    const localState: LocalModelsState = {
      preparation: { discovery: { complete: true, modelsFound: rows.length }, assessment: { complete: true, settledModels: 0, totalModels: 0 }, measurement: { _tag: "Measured" } },
      models: [...(options.exploreRows ?? []), ...(options.listedModels ?? rows)],
      unsupported: [],
      hidden: [],
    }
    return Layer.mergeAll(
      Layer.succeed(IcnCandidates, candidates),
      Layer.succeed(IcnDownloads, {
        get: SubscriptionRef.get(downloadList).pipe(Effect.map((list) => ({ revision: 1, state: { downloads: [...list] } }))),
        changes: downloadList.changes,
        initialized: Effect.succeed(true),
        refresh: Effect.void,
        start: (modelId: string, part: StartedDownload["part"]) => Effect.gen(function* () {
          recorded.started.push({ modelId, part })
          const started = options.startDownload?.({ modelId, part }) ?? Option.none()
          if (Option.isSome(started)) yield* SubscriptionRef.update(downloadList, (list) => [...list, started.value])
          return started
        }),
        cancel: (id: string) => Effect.sync(() => { recorded.cancelled.push(id); return {} as ModelDownload }),
        acknowledgeFailure: (id: string) => Effect.sync(() => { recorded.acknowledged.push(id); return {} as ModelDownload }),
      } as never),
      Layer.succeed(IcnModelAssessments, (options.assessments !== undefined
        ? {
            get: SubscriptionRef.get(options.assessments),
            changes: options.assessments.changes,
            initialized: Effect.succeed(true),
            refresh: Effect.void,
          }
        : { get: Effect.succeed({ revision: 1, state: { environmentId: "environment" } }) }) as never),
      Layer.succeed(IcnLocalModels, {
        removeFiles: (modelId: string) => options.removeFilesFailure === undefined
          ? Effect.sync(() => {
            recorded.removedFiles.push(modelId)
            return { modelId, removed: true, freedBytes: 1 }
          })
          : Effect.fail(options.removeFilesFailure as never),
        pruneDrafters: Effect.sync(() => {
          recorded.prunes += 1
          return { removed: [], freedBytes: 0 }
        }),
      } as never),
      Layer.succeed(LocalModelSources, {
        state: Effect.succeed({
          localModelsRevision: 1,
          reconciliationComplete: true,
          localModels: sourceModels,
          hiddenModels: [],
          exploreModels: options.explore ?? [],
          families: [],
          legacyAliases: options.legacyAliases ?? new Map(),
          legacyDrafterAliases: options.legacyDrafterAliases ?? new Map(),
          unsupported: [],
        }),
      } as never),
      Layer.succeed(LocalModels, {
        state: Effect.succeed(localState),
        changes: options.localModelsChange ? Stream.make(undefined) : Stream.never,
      } as never),
      Layer.succeed(CustomModels, custom),
      Layer.succeed(CustomModelReconciler, {
        push: Effect.sync(() => { recorded.pushes += 1 }).pipe(
          Effect.zipRight(options.pushFailure === undefined ? Effect.void : Effect.fail(options.pushFailure)),
        ),
      }),
      Layer.succeed(HuggingFaceAccount, {
        account: Effect.succeed(options.signedIn
          ? { _tag: "SignedIn" as const, username: "ada", avatarUrl: Option.none() }
          : { _tag: "SignedOut" as const, reason: Option.none() }),
      } as never),
      makeModelLocations({ platform: "linux", env: { OLLAMA_MODELS: "/nonexistent/ollama" }, home: "/nonexistent-home" })
        .pipe(Layer.provide(BunFileSystem.layer)),
      BunFileSystem.layer,
    )
  })
  const run = <A, E>(use: (commands: Effect.Effect.Success<typeof CustomModelCommands>, models: Effect.Effect.Success<typeof CustomModels>) => Effect.Effect<A, E>) =>
    Effect.runPromise(Effect.gen(function* () {
      const context = yield* layer
      return yield* Effect.gen(function* () {
        const commands = yield* CustomModelCommands
        const models = yield* CustomModels
        return yield* use(commands, models)
      }).pipe(Effect.provide((options.assessmentWait === undefined
        ? CustomModelCommandsLive
        : makeCustomModelCommandsLive({ assessmentWait: options.assessmentWait })).pipe(Layer.provideMerge(context))))
    }))
  return { recorded, run, downloadList }
}

describe("finding models", () => {
  it("lists search results as Hugging Face does, with their uploader, developer, and base", async () => {
    const { run } = harness()
    const result = await run((commands) => commands.searchHuggingFace({ query: "qwen", limit: Option.none(), cursor: Option.none() }))
    expect(result.results[0]).toMatchObject({
      repository: "HauhauCS/Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive",
      commit: "c",
      displayName: "Qwen3.6 35B A3B Uncensored HauhauCS Aggressive",
      uploader: "HauhauCS",
      developer: Option.some({ lab: "alibaba", name: "Alibaba", country: "CN" }),
      downloads: 12,
      architecture: Option.some("qwen35moe"),
      gated: false,
      base: Option.some({ repository: "Qwen/Qwen3.6-35B-A3B", relation: "Finetune" }),
    })
    expect(result.results[1]).toMatchObject({ displayName: "DeepSeek V4 Flash", developer: Option.none(), gated: true, base: Option.none() })
  })

  it("maps raw upstream/network Hugging Face search errors to a clean user-facing message", async () => {
    const { run } = harness({
      searchFailure: {
        _tag: "GeneratedClientRemoteError",
        status: 500,
        body: { error: { type: "server_error", code: "inventory_error", message: "reqwest::Error { kind: Request, url: https://huggingface.co/api/models, source: dns error }" } },
      },
    })
    const result = await run((commands) => commands.searchHuggingFace({ query: "qwen", limit: Option.none(), cursor: Option.none() }).pipe(Effect.either))
    expect(result._tag === "Left" && result.left).toMatchObject({
      _tag: "ModelSourceUnavailable",
      reason: "SourceUnreachable",
      message: "Hugging Face search failed. Check your connection and try again.",
      retryable: true,
    })

    const unreachableService = harness({
      searchFailure: { _tag: "GeneratedClientTransportError", message: "ECONNREFUSED" },
    })
    const serviceResult = await unreachableService.run((commands) => commands.searchHuggingFace({ query: "qwen", limit: Option.none(), cursor: Option.none() }).pipe(Effect.either))
    expect(serviceResult._tag === "Left" && serviceResult.left).toMatchObject({
      _tag: "ModelSourceUnavailable",
      reason: "ServiceUnreachable",
      message: "Magnitude couldn't reach its inference service. Try again in a moment.",
    })
  })

  it("checks a listed repository: its variant and recommended version, an unsupported architecture's reason, or no model", async () => {
    const { run } = harness()
    const check = (repository: string) => run((commands) => commands.checkHuggingFace({
      repository: repository as HuggingFaceRepositoryId, commit: "c", architecture: Option.none(), restricted: false,
    }))
    const qwen = await check("HauhauCS/Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive")
    expect(qwen).toMatchObject({ _tag: "Model", variantOf: Option.some("hf:unsloth/Qwen3.6-35B-A3B-MTP-GGUF/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf"), unsupported: Option.none() })
    expect(qwen._tag === "Model" && qwen.recommended.pipe(Option.map(({ label, downloadBytes, assessment }) =>
      [label, downloadBytes, assessment._tag]))).toEqual(Option.some(["Q2_K", 60, "Unsupported"]))
    expect(await check("unsloth/DeepSeek-V4-Flash-GGUF")).toMatchObject({
      _tag: "Model",
      unsupported: Option.some([{ _tag: "Architecture", architecture: "deepseek4" }]),
      recommended: Option.none(),
    })
    expect(await check("drafters/Qwen-DFlash-GGUF")).toEqual({ _tag: "NotAModel" })
  })

  it("inspects owner/repo:QUANT and selects that version", async () => {
    const { run } = harness()
    const result = await run((commands) => inspected(commands, "owner/model-GGUF:q2_k"))
    expect(result.displayName).toBe("model")
    expect(result.selectedVersion).toEqual(Option.some("Q2_K"))
    expect(result.versions.map(({ modelId }) => modelId)).toEqual([
      "hf:owner/model-GGUF/model-Q4_K_M.gguf",
      "hf:owner/model-GGUF/model-Q2_K.gguf",
    ])
    expect(result.versions[1]?.assessment.pipe(Option.map(({ _tag }) => _tag))).toEqual(Option.some("Unsupported"))
  })

  it("relays the inspection's progress in order, each verdict projected, then the inspection", async () => {
    const { run } = harness({
      progress: [
        progressOf({ _tag: "ReadingHeaders", completed: 1, total: 2 }, []),
        progressOf({ _tag: "CheckingVersions", completed: 1, total: 2 }, [undefined, unsupportedQ2K]),
        progressOf({ _tag: "CheckingDrafters", version: "Q4_K_M", completed: 0, total: 1 }, [undefined, unsupportedQ2K]),
      ],
    })
    const updates = await run((commands) => Stream.runCollect(commands.inspectCandidate("owner/model-GGUF:q2_k")))
    const [reading, checking, drafters, done] = [...updates]
    expect([...updates].map(({ _tag }) => _tag)).toEqual(["Inspecting", "Inspecting", "Inspecting", "Inspected"])
    expect(reading?._tag === "Inspecting" && reading.progress.phase).toEqual({ _tag: "ReadingHeaders", completed: 1, total: 2 })
    expect(checking?._tag === "Inspecting" && checking.progress.versions.map(({ label, assessment }) =>
      [label, Option.map(assessment, ({ _tag }) => _tag)])).toEqual([["Q4_K_M", Option.none()], ["Q2_K", Option.some("Unsupported")]])
    expect(drafters?._tag === "Inspecting" && drafters.progress.phase).toEqual({ _tag: "CheckingDrafters", version: "Q4_K_M", completed: 0, total: 1 })
    expect(done?._tag === "Inspected" && done.inspection.selectedVersion).toEqual(Option.some("Q2_K"))
  })

  it("reports a failure after the inspection's progress began as the request/response inspection would", async () => {
    const { run } = harness({
      progress: [progressOf({ _tag: "ReadingHeaders", completed: 0, total: 2 }, [])],
      progressFailure: {
        _tag: "GeneratedClientRemoteError",
        status: 200,
        body: { error: { type: "server_error", code: "inventory_error", message: "upstream model service failed: timed out" } },
      },
    })
    const result = await run((commands) => Stream.runCollect(commands.inspectCandidate("owner/model-GGUF")).pipe(Effect.either))
    expect(result._tag === "Left" && result.left).toMatchObject({
      _tag: "ModelSourceUnavailable",
      reason: "SourceUnreachable",
      message: "upstream model service failed: timed out",
      retryable: true,
    })
  })

  it("projects an unreadable version without a serving profile", async () => {
    const wire = Schema.encodeSync(CandidateInspection)(inspection())
    const unreadable = Schema.decodeUnknownSync(CandidateInspection)({
      ...wire,
      versions: [wire.versions[0], {
        ...wire.versions[1],
        assessment: { _tag: "Unsupported", reasons: [{ _tag: "Unreadable" }], detail: "file is shorter than its header declares" },
      }],
    })
    const { run } = harness({ inspect: unreadable })
    const result = await run((commands) => inspected(commands, "owner/model-GGUF"))
    expect(result.versions[1]?.assessment).toEqual(Option.some({
      _tag: "Unsupported",
      environmentId: expect.any(String),
      profile: Option.none(),
      reasons: [{ _tag: "Unreadable" }],
      detail: "file is shorter than its header declares",
    }))
  })

  it("reports the inference service's own message, and never a contract failure as unreachable", async () => {
    const integrity = harness({
      inspectFailure: {
        _tag: "GeneratedClientRemoteError",
        status: 422,
        body: { error: { code: "integrity_failed", message: "unknown GGUF tensor type 31" } },
      },
    })
    const rejected = await integrity.run((commands) => inspected(commands, "owner/model-GGUF").pipe(Effect.either))
    expect(rejected._tag === "Left" && rejected.left).toMatchObject({
      _tag: "ModelSourceUnavailable",
      reason: "Unreadable",
      message: "Magnitude couldn't read this file. It may be incomplete, damaged, or use a format Magnitude doesn't support yet.",
      retryable: false,
    })

    const upstream = harness({
      inspectFailure: {
        _tag: "GeneratedClientRemoteError",
        status: 500,
        body: { error: { code: "inventory_error", message: "upstream model service failed: timed out" } },
      },
    })
    const failed = await upstream.run((commands) => inspected(commands, "owner/model-GGUF").pipe(Effect.either))
    expect(failed._tag === "Left" && failed.left).toMatchObject({ reason: "SourceUnreachable", retryable: true })

    const invalid = harness({
      inspectFailure: { _tag: "GeneratedClientInvalidResponseError", status: 418, message: "undeclared status" },
    })
    const unreadable = await invalid.run((commands) => inspected(commands, "owner/model-GGUF").pipe(Effect.either))
    expect(unreadable._tag === "Left" && unreadable.left._tag).toBe("ModelSourceUnavailable")
    expect(unreadable._tag === "Left" && unreadable.left.message).not.toMatch(/reach|connection/i)

    const transport = harness({ inspectFailure: { _tag: "GeneratedClientTransportError", cause: new Error("refused") } })
    const unreachable = await transport.run((commands) => inspected(commands, "owner/model-GGUF").pipe(Effect.either))
    expect(unreachable._tag === "Left" && unreachable.left).toMatchObject({ _tag: "ModelSourceUnavailable", reason: "ServiceUnreachable", retryable: true })

    const assessmentFailed = harness({
      inspectFailure: {
        _tag: "GeneratedClientRemoteError",
        status: 500,
        body: {
          error: {
            code: "assessment_failed",
            message: "graph error: block 0 (whole) has no certified layout for topology (Prefill, false, false, Run(Whole), 2)",
            retryable: true,
          },
        },
      },
    })
    const sanitized = await assessmentFailed.run((commands) => inspected(commands, "owner/model-GGUF").pipe(Effect.either))
    expect(sanitized._tag === "Left" && sanitized.left).toMatchObject({
      _tag: "ModelSourceUnavailable",
      reason: "Unavailable",
      message: "Magnitude couldn't assess this model on this computer.",
      retryable: true,
    })
    expect(sanitized._tag === "Left" && sanitized.left.message).not.toMatch(/certified layout|topology/i)
  })

  it("asks to sign in to Hugging Face, or to accept the terms, for a gated repository", async () => {
    const refused = (code: string, signedIn: boolean) => harness({
      signedIn,
      inspectFailure: {
        _tag: "GeneratedClientRemoteError",
        status: 409,
        body: { error: { code, message: "GGUF header request returned HTTP 401 Unauthorized" } },
      },
    })
    const add = (commands: Effect.Effect.Success<typeof CustomModelCommands>) => commands.addHuggingFaceModel({
      repository, revision: Option.none(), version: Option.none(), drafter: { _tag: "Auto" }, force: false
    }).pipe(Effect.either)
    const signIn = await refused("hugging_face_sign_in_required", false).run(add)
    expect(signIn._tag === "Left" && signIn.left).toMatchObject({
      _tag: "HuggingFaceAccessRequired",
      repository,
      access: "SignIn",
      message: "Sign in to Hugging Face to use this model.",
    })
    const terms = await refused("hugging_face_terms_required", true).run((commands) =>
      inspected(commands, `https://huggingface.co/${repository}`).pipe(Effect.either))
    expect(terms._tag === "Left" && terms.left).toMatchObject({
      _tag: "HuggingFaceAccessRequired",
      repository,
      access: "AcceptTerms",
      message: "Accept this model's terms on Hugging Face, then try again. Some models also need the author's approval.",
    })
    expect(JSON.stringify(terms)).not.toMatch(/HF_TOKEN/)
  })

  it("surfaces a non-gated Hugging Face refusal message instead of prompting to sign in", async () => {
    const regionBlocked = "This model is not available in your region."
    const refused = (signedIn: boolean) => harness({
      signedIn,
      inspectFailure: {
        _tag: "GeneratedClientRemoteError",
        status: 409,
        body: { error: { code: "hugging_face_access_refused", message: regionBlocked, retryable: false } },
      },
    })
    for (const signedIn of [false, true]) {
      const result = await refused(signedIn).run((commands) =>
        inspected(commands, "meta-models/Muse-Glimmer-1.5-30B-GGUF").pipe(Effect.either))
      expect(result._tag === "Left" && result.left).toMatchObject({
        _tag: "ModelSourceUnavailable",
        reason: "Refused",
        message: regionBlocked,
        retryable: false,
      })
    }
  })

  it("says a repository Hugging Face won't show may be missing, private or gated, for inspect and add", async () => {
    const missing = (signedIn: boolean) => harness({
      signedIn,
      inspectFailure: {
        _tag: "GeneratedClientRemoteError",
        status: 409,
        body: { error: { code: "hugging_face_repository_not_found", message: "Repository not found" } },
      },
    })
    const message = "Repository not found, or it's private or gated. Check the name, or sign in to Hugging Face if you have access."
    const notFound = await missing(false).run((commands) => inspected(commands, "nobody-xyz/does-not-exist-GGUF").pipe(Effect.either))
    expect(notFound._tag === "Left" && notFound.left).toMatchObject({
      _tag: "ModelRepositoryNotFound",
      reference: "nobody-xyz/does-not-exist-GGUF",
      message,
    })
    const added = await missing(false).run((commands) => commands.addHuggingFaceModel({
      repository, revision: Option.none(), version: Option.none(), drafter: { _tag: "Auto" }, force: false
    }).pipe(Effect.either))
    expect(added._tag === "Left" && added.left).toMatchObject({ _tag: "ModelRepositoryNotFound", message })
    const signedIn = await missing(true).run((commands) => inspected(commands, "nobody-xyz/does-not-exist-GGUF").pipe(Effect.either))
    expect(signedIn._tag === "Left" && signedIn.left).toMatchObject({
      message: "Repository not found, or your Hugging Face account doesn't have access to it. Check the name.",
    })
  })

  it("says a repository without GGUF files has none Magnitude can use", async () => {
    const { run } = harness({
      inspectFailure: {
        _tag: "GeneratedClientRemoteError",
        status: 409,
        body: {
          error: {
            code: "hugging_face_repository_without_gguf",
            message: "This repository has no GGUF files Magnitude can use.",
          },
        },
      },
    })
    const result = await run((commands) => inspected(commands, "meta-llama/Llama-3.2-1B-Instruct").pipe(Effect.either))
    expect(result._tag === "Left" && result.left).toMatchObject({
      _tag: "ModelSourceUnavailable",
      reason: "Unavailable",
      message: "This repository has no GGUF files Magnitude can use.",
      retryable: false,
    })
  })

  it("refuses a version the repository does not have", async () => {
    const { run } = harness()
    const result = await run((commands) => inspected(commands, "owner/model-GGUF:IQ1_M").pipe(Effect.either))
    expect(result._tag === "Left" && result.left._tag).toBe("InvalidModelReference")
  })

  it("keeps ICN's drafter order and passes a different drafter to the engine", async () => {
    const { run, recorded } = harness({
      drafters: [
        nativeCandidate({ category: "NextToModel", reference: { _tag: "Local", path: "/d/large.gguf" }, label: "Large", sizeBytes: 9 }),
        nativeCandidate({ category: "NextToModel", reference: { _tag: "Local", path: "/d/small.gguf" }, label: "Small", sizeBytes: 1 }),
        nativeCandidate(),
        nativeCandidate({ category: "BuiltIn", reference: { _tag: "Embedded" }, label: "Built in", lineage: "Exact", sizeBytes: 0 }),
      ],
    })
    const result = await run((commands) => commands.listDrafterCandidates({ _tag: "Model", modelId: foundId }, Option.some("z-lab/d:dflash.gguf")).pipe(Effect.map(({ candidates }) => candidates)))
    expect(result.map(({ label }) => label)).toEqual(["Large", "Small", "Magnitude DFlash", "Built in"])
    expect(recorded.drafterRequests[0]).toMatchObject({ _tag: "Model", modelId: foundId, other: Option.some("z-lab/d:dflash.gguf") })
  })
})

describe("a drafter entered by hand", () => {
  const hand = { _tag: "Local", path: "/drafters/hand-dspark.gguf" } as const
  const handBound = { _tag: "Bound", method: { _tag: "DSpark" }, memoryBytes: 1 }
  const pinnedByHand = customModelsConfig({ drafters: { [foundId]: hand.path } })
  const entered = nativeCandidate({
    category: "Other", reference: hand, name: "hand-dspark.gguf", label: "Untested", lineage: "None",
    method: { _tag: "DSpark" }, onThisComputer: true, sizeBytes: 5, verdict: handBound,
  })

  it("is listed as Other with its verdict after ICN's list when ICN doesn't list it", async () => {
    const { run, recorded } = harness({
      config: pinnedByHand,
      draftersFor: ({ other }) => Effect.succeed(Option.isSome(other) ? listed([nativeCandidate(), entered], entered) : listed([nativeCandidate()])),
    })
    const result = await run((commands) => commands.listDrafterCandidates({ _tag: "Model", modelId: foundId }, Option.none()).pipe(Effect.map(({ candidates }) => candidates)))
    expect(result.map(({ category, reference }) => [category, reference])).toEqual([
      ["CuratedDrafter", drafterReference],
      ["Other", hand],
    ])
    expect(result[1]?.verdict).toEqual(handBound)
    expect(recorded.drafterRequests).toHaveLength(2)
    expect(recorded.drafterRequests[1]).toMatchObject({ _tag: "Model", modelId: foundId, other: Option.some(hand.path) })
  })

  it("is not checked again when ICN lists it, and is left out when it can't be checked", async () => {
    const nextToModel = harness({ config: pinnedByHand, drafters: [nativeCandidate(), nativeCandidate({ category: "NextToModel", reference: hand })] })
    await nextToModel.run((commands) => commands.listDrafterCandidates({ _tag: "Model", modelId: foundId }, Option.none()).pipe(Effect.map(({ candidates }) => candidates)))
    expect(nextToModel.recorded.drafterRequests).toHaveLength(1)
    const failing = harness({
      config: pinnedByHand,
      draftersFor: ({ other }) => Option.isSome(other) ? Effect.fail({ _tag: "NotFound", message: "gone" }) : Effect.succeed(listed([nativeCandidate()])),
    })
    const result = await failing.run((commands) => commands.listDrafterCandidates({ _tag: "Model", modelId: foundId }, Option.none()).pipe(Effect.map(({ candidates }) => candidates)))
    expect(result.map(({ category }) => category)).toEqual(["CuratedDrafter"])
  })
})

describe("a drafter entered by hand that is a listed candidate's file", () => {
  const curatedFile = Schema.decodeUnknownSync(DrafterReferenceSchema)({
    _tag: "HuggingFace", repository: "magnitudedev/Model-DFlash-GGUF", commit: "d1", path: "Model-DFlash-Q8_0.gguf",
  })
  const curated = nativeCandidate({ onThisComputer: true })
  const resolvesToCurated = ({ other }: { readonly other: Option.Option<string> }) =>
    Effect.succeed(Option.isSome(other) ? listed([curated], curated) : listed([curated]))

  it("adds no Other row when the pinned file resolves to the listed curated drafter", async () => {
    const { run } = harness({
      config: customModelsConfig({ drafters: { [foundId]: "hf:magnitudedev/Model-DFlash-GGUF/Model-DFlash-Q8_0.gguf@d1" } }),
      draftersFor: resolvesToCurated,
    })
    const result = await run((commands) => commands.listDrafterCandidates({ _tag: "Model", modelId: foundId }, Option.none()).pipe(Effect.map(({ candidates }) => candidates)))
    expect(result.map(({ category, reference }) => [category, reference])).toEqual([["CuratedDrafter", drafterReference]])
  })

  it("attaches the listed curated drafter when its file is chosen by its Hugging Face path", async () => {
    const recommendedDrafter = {
      category: "CuratedDrafter", reference: drafterReference, name: "Magnitude DFlash for Model", label: "Magnitude DFlash",
      lineage: "Lineage", method: { _tag: "DFlash" }, onThisComputer: true, sizeBytes: 900, verdict: bound, automatic: true,
    }
    const recommended = harness({
      config: customModelsConfig({ drafters: {} }),
      customModels: [nativeCustomModel({ recommendedDrafter })],
      draftersFor: resolvesToCurated,
    })
    const chosen = await recommended.run((commands, models) => commands.setModelDrafter(foundId, { _tag: "Reference", reference: curatedFile }).pipe(
      Effect.zipWith(models.get, (result, config) => ({ result, saved: config.drafters[foundId] })),
    ))
    expect(Option.map(chosen.result.drafter, ({ reference }) => reference)).toEqual(Option.some(drafterReference))
    // Automatic choice is stored by leaving the model out.
    expect(chosen.saved).toBeUndefined()

    const notRecommended = harness({ config: customModelsConfig({ drafters: {} }), draftersFor: resolvesToCurated })
    const saved = await notRecommended.run((commands, models) => commands.setModelDrafter(foundId, { _tag: "Reference", reference: curatedFile }).pipe(
      Effect.zipRight(models.get),
    ))
    expect(saved.drafters[foundId]).toEqual({
      _tag: "HuggingFace", repository: "magnitudedev/model-DFlash-GGUF", path: "dflash.gguf", revision: "d1",
    })
  })
})

describe("adding models", () => {
  const notYetAdded = () => customModelsConfig({ added: {} })

  it("stores an added model at its commit and asks the inference service to download it", async () => {
    const { run, recorded } = harness({ config: notYetAdded() })
    const result = await run((commands, models) => Effect.gen(function* () {
      const added = yield* commands.addHuggingFaceModel({ repository, revision: Option.none(), version: Option.none(), drafter: { _tag: "Auto" }, force: false })
      return { added, config: yield* models.get }
    }))
    expect(result.added).toMatchObject({ modelId: addedId, version: "Q4_K_M", outcome: "Started" })
    expect(result.config.added[addedId]).toEqual({ revision: "c0ffee", projector: Option.none() })
    // Automatic choice is stored by leaving the model out of `drafters`.
    expect(result.config.drafters[addedId]).toBeUndefined()
    expect(recorded.started).toEqual([startedTarget(addedId)])
    expect(recorded.pushes).toBeGreaterThan(0)
  })

  it("stores an added model's projector from the inspection", async () => {
    const withProjector = Schema.decodeUnknownSync(CandidateInspection)({
      ...Schema.encodeSync(CandidateInspection)(inspection()),
      projector: { path: "mmproj-F16.gguf", sizeBytes: 10 },
    })
    const { run } = harness({ config: notYetAdded(), inspect: withProjector })
    const config = await run((commands, models) => commands.addHuggingFaceModel({
      repository, revision: Option.none(), version: Option.none(), drafter: { _tag: "Auto" }, force: false,
    }).pipe(Effect.zipRight(models.get)))
    expect(config.added[addedId]).toEqual({ revision: "c0ffee", projector: Option.some("mmproj-F16.gguf") })
  })

  it("adds a version whose curated drafter is Auto without pinning it in config", async () => {
    const { run, recorded } = harness({ config: notYetAdded(), drafters: [nativeCandidate({ reference: drafterReference, lineage: "Exact" })] })
    const result = await run((commands, models) => Effect.gen(function* () {
      const added = yield* commands.addHuggingFaceModel({ repository, revision: Option.none(), version: Option.some("Q4_K_M"), drafter: { _tag: "Auto" }, force: false })
      return { added, config: yield* models.get }
    }))
    expect(result.added).toMatchObject({ modelId: addedId, outcome: "Started" })
    expect(Option.map(result.added.drafter, ({ reference }) => reference)).toEqual(Option.some(drafterReference))
    expect(result.config.added[addedId]?.revision).toBe("c0ffee")
    expect(result.config.drafters[addedId]).toBeUndefined()
    expect(recorded.started).toEqual([startedTarget(addedId)])
  })

  it("pins a drafter the user names when adding, as config.json spells it", async () => {
    const other = { _tag: "Local", path: "/drafters/dspark.gguf" } as const
    const { run } = harness({ config: notYetAdded(), drafters: [nativeCandidate({
      category: "Other", reference: other, method: { _tag: "DSpark" }, verdict: { _tag: "Bound", method: { _tag: "DSpark" }, memoryBytes: 1 },
    })] })
    const config = await run((commands, models) => commands.addHuggingFaceModel({
      repository, revision: Option.none(), version: Option.none(), drafter: { _tag: "Reference", reference: other }, force: false,
    }).pipe(Effect.zipRight(models.get)))
    expect(config.drafters[addedId]).toEqual({ _tag: "Local", path: "/drafters/dspark.gguf" })
  })

  it("asks only for the model when the chosen drafter is already on this computer, leaving its files to the inference service", async () => {
    const { run, recorded } = harness({ config: notYetAdded(), drafters: [nativeCandidate({ onThisComputer: true })] })
    const result = await run((commands, models) => Effect.gen(function* () {
      const added = yield* commands.addHuggingFaceModel({ repository, revision: Option.none(), version: Option.none(), drafter: { _tag: "Auto" }, force: false })
      return { added, config: yield* models.get }
    }))
    expect(result.added.drafter.pipe(Option.map(({ onThisComputer }) => onThisComputer))).toEqual(Option.some(true))
    expect(result.added.drafterDownloadStarted).toBe(false)
    expect(result.config.drafters[addedId]).toBeUndefined()
    expect(recorded.started).toEqual([startedTarget(addedId)])
  })

  it("refuses an unsupported version before anything downloads", async () => {
    const { run, recorded } = harness()
    const result = await run((commands) => commands.addHuggingFaceModel({
      repository, revision: Option.none(), version: Option.some("Q2_K"), drafter: { _tag: "None" }, force: false
    }).pipe(Effect.either))
    expect(result._tag === "Left" && result.left).toMatchObject({
      _tag: "ModelVersionNotRunnable",
      version: "Q2_K",
      verdict: { _tag: "Unsupported", reasons: [{ _tag: "WeightTypes" }] },
    })
    expect(recorded.started).toEqual([])
  })

  it("refuses a version that needs more memory than this computer can provide unless forced", async () => {
    const tooLarge = Schema.decodeUnknownSync(CandidateInspection)({
      source: { _tag: "HuggingFace", repository: "owner/model-GGUF", commit: "c0ffee" },
      displayName: "",
      versions: [{
        label: "Q8_0",
        modelId: "hf:owner/model-GGUF/model-Q8_0.gguf",
        files: [{ path: "model-Q8_0.gguf", sizeBytes: 100 }],
        sizeBytes: 100,
        downloadBytes: 100,
        recommended: false,
        assessment: {
          _tag: "DoesNotFit",
          assessmentId: "assessment",
          profile: { contextLength: 4096 },
          shortfall: { contextLength: 32_768 },
          memory: [{ memoryDomainId: "system", capacityBytes: 8, remainingBytes: -4, requiredBytes: 12 }],
          limitingResource: "system",
          deficitBytes: 4,
          projector: { _tag: "None" },
          drafter: { _tag: "None" },
        },
      }],
    })
    const refused = harness({ inspect: tooLarge })
    const result = await refused.run((commands) => commands.addHuggingFaceModel({
      repository, revision: Option.none(), version: Option.some("Q8_0"), drafter: { _tag: "None" }, force: false,
    }).pipe(Effect.either))
    expect(result._tag === "Left" && result.left).toMatchObject({
      _tag: "ModelVersionNotRunnable",
      version: "Q8_0",
      verdict: { _tag: "DoesNotFit", deficitBytes: 4 },
    })
    expect(refused.recorded.started).toEqual([])

    const forced = harness({ inspect: tooLarge })
    const added = await forced.run((commands) => commands.addHuggingFaceModel({
      repository, revision: Option.none(), version: Option.some("Q8_0"), drafter: { _tag: "None" }, force: true,
    }))
    expect(added).toMatchObject({ version: "Q8_0", outcome: "Started" })
    expect(forced.recorded.started).toHaveLength(1)
  })

  it("adds a version already on this computer by fetching only its drafter", async () => {
    const { run, recorded } = harness({ inspect: inspection(foundId) })
    const result = await run((commands, models) => Effect.gen(function* () {
      const added = yield* commands.addHuggingFaceModel({ repository, revision: Option.none(), version: Option.none(), drafter: { _tag: "Auto" }, force: false })
      return { added, config: yield* models.get }
    }))
    expect(result.added).toMatchObject({ modelId: foundId, outcome: "AlreadyOnThisComputer" })
    expect(result.config.added[foundId]).toBeUndefined()
    expect(recorded.started).toEqual([startedDrafter(foundId)])
  })

  // QA linux-cuda round 3c: pulling a version that is already a found model ("already on this computer") declares
  // nothing, so the model stays found and Remove hides it, as it hides any found model.
  it("hides a found model on Remove after adding it reported it as already on this computer", async () => {
    const { run, recorded } = harness({ inspect: inspection(foundId) })
    const config = await run((commands, models) => Effect.gen(function* () {
      yield* commands.addHuggingFaceModel({ repository, revision: Option.none(), version: Option.none(), drafter: { _tag: "Auto" }, force: false })
      yield* commands.remove(foundId)
      return yield* models.get
    }))
    expect(config.added[foundId]).toBeUndefined()
    expect(config.hidden).toEqual([foundId])
    expect(recorded.removedFiles).toEqual([])
  })

  it("refuses an unassessed version unless forced, and falls back to no drafter on operational Auto drafter failures when forced", async () => {
    const unassessed = Schema.decodeUnknownSync(CandidateInspection)({
      source: { _tag: "HuggingFace", repository: "owner/model-GGUF", commit: "c0ffee" },
      displayName: "",
      versions: [{
        label: "Q4_K_M",
        modelId: "hf:owner/model-GGUF/model-Q4_K_M.gguf",
        files: [{ path: "model-Q4_K_M.gguf", sizeBytes: 100 }],
        sizeBytes: 100,
        downloadBytes: 100,
        recommended: false,
      }],
    })
    const drafterAssessmentFailure = {
      _tag: "GeneratedClientRemoteError",
      status: 500,
      body: {
        error: {
          code: "assessment_failed",
          message: "graph error: block 0 (whole) has no certified layout for topology (Prefill, false, false, Run(Whole), 2)",
          retryable: true,
        },
      },
    }

    // Without --force, an unassessed version is refused even with --drafter none.
    const refused = harness({ config: notYetAdded(), inspect: unassessed })
    const rejected = await refused.run((commands) => commands.addHuggingFaceModel({
      repository, revision: Option.none(), version: Option.some("Q4_K_M"), drafter: { _tag: "None" }, force: false,
    }).pipe(Effect.either))
    expect(rejected._tag === "Left" && rejected.left).toMatchObject({
      _tag: "LocalModelMutationFailed",
      code: "assessment_failed",
      message: "Magnitude couldn't assess Q4_K_M on this computer. Download it anyway with --force.",
      retryable: true,
    })
    expect(refused.recorded.started).toEqual([])

    // With --force and --drafter auto, an operational drafter assessment failure falls back to no drafter.
    const forcedAuto = harness({
      config: notYetAdded(),
      inspect: unassessed,
      draftersFor: () => Effect.fail(drafterAssessmentFailure),
    })
    const added = await forcedAuto.run((commands) => commands.addHuggingFaceModel({
      repository, revision: Option.none(), version: Option.some("Q4_K_M"), drafter: { _tag: "Auto" }, force: true,
    }))
    expect(added).toMatchObject({ modelId: addedId, version: "Q4_K_M", drafter: Option.none(), outcome: "Started" })
    expect(forcedAuto.recorded.started).toEqual([startedTarget(addedId)])

    // With --force and an explicit --drafter <ref>, operational drafter failure stays strict (and sanitized).
    const forcedExplicit = harness({
      config: notYetAdded(),
      inspect: unassessed,
      draftersFor: () => Effect.fail(drafterAssessmentFailure),
    })
    const explicitResult = await forcedExplicit.run((commands) => commands.addHuggingFaceModel({
      repository, revision: Option.none(), version: Option.some("Q4_K_M"),
      drafter: { _tag: "Reference", reference: drafterReference }, force: true,
    }).pipe(Effect.either))
    expect(explicitResult._tag === "Left" && explicitResult.left).toMatchObject({
      _tag: "ModelSourceUnavailable",
      reason: "Unavailable",
      message: "Magnitude couldn't assess this model on this computer.",
    })
    expect(forcedExplicit.recorded.started).toEqual([])
  })

})

describe("syncing Explore models and downloading parts", () => {
  const exploreId = HuggingFaceFormModelIdSchema.make("hf:unsloth/Qwen3.6-35B-A3B-MTP-GGUF/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf")
  const exploreEntry = {
    id: exploreId,
    source: {
      quant: {
        repository: "unsloth/Qwen3.6-35B-A3B-MTP-GGUF",
        revision: "exp-rev",
        path: "Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf",
        name: "UD-Q4_K_XL",
        downloadBytes: 1_000,
        projector: Option.some({ path: "mmproj.gguf", sizeBytes: 100 }),
      },
    },
  } as unknown as ExploreModelSource

  it("installs an uninstalled Explore model by adding it to config and starting a download", async () => {
    const { run, recorded } = harness({
      config: customModelsConfig({ added: {} }),
      explore: [exploreEntry],
      exploreRows: [{
        modelId: exploreId,
        legacyAliases: [],
        origin: Option.none(),
        presentation: { variantLabel: "Q4" },
        drafter: Option.none(),
        acquisitionState: { _tag: "NotInstalled" },
        servingState: { _tag: "Assessed", assessment: { _tag: "Fits" } },
      } as unknown as LocalModelsState["models"][number]],
      startDownload: () => Option.some(targetDownload("dl", { _tag: "Pending", completedBytes: 0, totalBytes: 1_000 })),
    })
    const result = await run((commands, models) => Effect.gen(function* () {
      const synced = yield* commands.sync(exploreId)
      return { synced, config: yield* models.get }
    }))
    expect(result.synced).toEqual({ outcome: "Installing" })
    expect(result.config.added[exploreId]).toEqual({ revision: "exp-rev", projector: Option.some("mmproj.gguf") })
    expect(recorded.started).toEqual([startedTarget(exploreId)])
  })

  it("refuses to sync an uninstalled Explore model that does not fit", async () => {
    const { run, recorded } = harness({
      config: customModelsConfig({ added: {} }),
      explore: [exploreEntry],
      exploreRows: [{
        modelId: exploreId,
        legacyAliases: [],
        origin: Option.none(),
        presentation: { variantLabel: "Q4" },
        drafter: Option.none(),
        acquisitionState: { _tag: "NotInstalled" },
        servingState: { _tag: "Assessed", assessment: { _tag: "DoesNotFit", deficitBytes: 5_600_000_000, tightFitContext: Option.none() } },
      } as unknown as LocalModelsState["models"][number]],
    })
    const refused = await run((commands) => commands.sync(exploreId).pipe(Effect.flip))
    expect(refused).toMatchObject({
      _tag: "ModelVersionNotRunnable",
      reference: exploreId,
      version: "Q4",
      verdict: { _tag: "DoesNotFit", deficitBytes: 5_600_000_000 },
    })
    expect(recorded.started).toEqual([])
  })

  it("downloads a named part (Projector) via downloadPart", async () => {
    const started = harness({
      startDownload: () => Option.some(targetDownload("proj", { _tag: "Pending", completedBytes: 0, totalBytes: 100 })),
    })
    expect(await started.run((commands) => commands.downloadPart(exploreId, "Projector"))).toEqual({ started: true })
    expect(started.recorded.started).toEqual([startedProjector(exploreId)])

    const current = harness()
    expect(await current.run((commands) => commands.downloadPart(exploreId, "Projector"))).toEqual({ started: false })
  })
})

describe("hiding a model that isn't on this computer", () => {
  it("fails for an unknown ID and changes nothing", async () => {
    const { run } = harness({ config: customModelsConfig({ added: {} }) })
    const unknownLocal = ModelIdSchema.make("local:unknown-model-q4_k_m:cccccccccccc")
    const unknownHf = ModelIdSchema.make("hf:owner/no-such-model/model-Q4_K_M.gguf")
    const result = await run((commands, models) => Effect.gen(function* () {
      const local = yield* commands.hide(unknownLocal).pipe(Effect.flip)
      const hf = yield* commands.hide(unknownHf).pipe(Effect.flip)
      return { local, hf, hidden: (yield* models.get).hidden }
    }))
    expect(result.local).toMatchObject({ code: "model_not_found", message: `${unknownLocal} is not a model on this computer.` })
    expect(result.hf).toMatchObject({ code: "model_not_found", message: `${unknownHf} is not a model on this computer.` })
    expect(result.hidden).toEqual([])
  })

  it("hides an Explore model named by its legacy alias under its canonical ID", async () => {
    const external = HuggingFaceFormModelIdSchema.make("hf:unsloth/Qwen3.6-35B-A3B-MTP-GGUF/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf")
    const alias = "qwen3.6-35b-a3b:gguf:q4"
    const { run } = harness({
      exploreRows: [{
        modelId: external,
        legacyAliases: [alias],
        origin: Option.some({ _tag: "Found", source: { _tag: "HuggingFaceCache" } }),
        acquisitionState: {
          _tag: "External",
          installation: { _tag: "Resolved", installedBytes: 1, primaryPath: "/nonexistent-home/m.gguf", ownership: "External" },
          residencyState: { _tag: "Unloaded" },
        },
      } as unknown as LocalModelsState["models"][number]],
    })
    const hidden = await run((commands, models) => commands.hide(alias as ModelId).pipe(Effect.zipRight(models.get), Effect.map(({ hidden }) => hidden)))
    expect(hidden).toEqual([external])
  })
})

describe("adding a repository whose architecture has no kernels", () => {
  it("refuses with the engine's reasons", async () => {
    const { run, recorded } = harness({
      inspect: Schema.decodeUnknownSync(CandidateInspection)({
        source: { _tag: "HuggingFace", repository: "owner/model-GGUF", commit: "c0ffee" },
        displayName: "DeepSeek",
        versions: [],
        unsupportedArchitecture: [{ _tag: "Architecture", architecture: "deepseek4" }],
      }),
    })
    const result = await run((commands) => commands.addHuggingFaceModel({
      repository, revision: Option.none(), version: Option.none(), drafter: { _tag: "Auto" }, force: false,
    }).pipe(Effect.either))
    expect(result._tag === "Left" && result.left).toMatchObject({
      _tag: "ModelVersionNotRunnable",
      version: "owner/model-GGUF",
      verdict: { _tag: "Unsupported", reasons: [{ _tag: "Architecture", architecture: "deepseek4" }] },
    })
    expect(recorded.started).toEqual([])
  })
})

describe("drafter changes", () => {
  it("refuses a drafter the engine rejects", async () => {
    const { run } = harness({
      drafters: [nativeCandidate({ verdict: { _tag: "Rejected", reasons: [{ _tag: "TargetMismatch", detail: "x" }], detail: "hidden size" } })],
    })
    const result = await run((commands) => commands.setModelDrafter(foundId, { _tag: "Reference", reference: drafterReference }).pipe(Effect.either))
    expect(result._tag === "Left" && result.left).toMatchObject({
      _tag: "DrafterNotUsable",
      reasons: [{ _tag: "TargetMismatch", detail: "x" }],
    })
    expect(JSON.stringify(result)).not.toContain("hidden size")
  })

  it("turns a drafter off without downloading anything", async () => {
    const { run, recorded } = harness()
    const result = await run((commands, models) => commands.setModelDrafter(foundId, { _tag: "None" }).pipe(
      Effect.zipRight(models.get),
    ))
    expect(result.drafters[foundId]).toEqual({ _tag: "None" })
    expect(recorded.started).toEqual([])
    expect(recorded.prunes).toBe(0)
  })

  it("never prunes on any drafter change: built-in heads, another drafter, none or auto", async () => {
    const builtIn = { _tag: "Embedded" } as const
    const { run, recorded } = harness({
      drafters: [
        nativeCandidate({ onThisComputer: true }),
        nativeCandidate({ category: "BuiltIn", reference: builtIn, label: "Built in", lineage: "Exact", sizeBytes: 0, method: { _tag: "Mtp" }, verdict: { _tag: "Bound", method: { _tag: "Mtp" }, memoryBytes: 1 } }),
      ],
    })
    await run((commands) => Effect.gen(function* () {
      yield* commands.setModelDrafter(foundId, { _tag: "Reference", reference: builtIn })
      yield* commands.setModelDrafter(foundId, { _tag: "Reference", reference: drafterReference })
      yield* commands.setModelDrafter(foundId, { _tag: "None" })
      yield* commands.setModelDrafter(foundId, { _tag: "Auto" })
    }))
    expect(recorded.prunes).toBe(0)
    expect(recorded.removedFiles).toEqual([])
  })

  it("keeps the drafter's files when it is turned off, so turning it back on downloads nothing", async () => {
    const { run, recorded } = harness({ drafters: [nativeCandidate({ onThisComputer: true })] })
    const chosen = await run((commands) => commands.setModelDrafter(foundId, { _tag: "None" }).pipe(
      Effect.zipRight(commands.setModelDrafter(foundId, { _tag: "Auto" })),
    ))
    expect(recorded.prunes).toBe(0)
    expect(recorded.removedFiles).toEqual([])
    expect(chosen.drafterDownloadStarted).toBe(false)
    expect(recorded.started).toEqual([])
  })

  it("says a drafter download started only when one did", async () => {
    const onDisk = harness({ drafters: [nativeCandidate({ category: "NextToModel", onThisComputer: true })] })
    const chosen = await onDisk.run((commands) => commands.setModelDrafter(foundId, { _tag: "Auto" }))
    expect(chosen.drafterDownloadStarted).toBe(false)
    expect(onDisk.recorded.started).toEqual([])
    const missing = harness({ startDownload: () => Option.some(drafterDownload("drafter", { _tag: "Pending", completedBytes: 0, totalBytes: 9 })) })
    expect((await missing.run((commands) => commands.setModelDrafter(foundId, { _tag: "Auto" }))).drafterDownloadStarted).toBe(true)
    expect(missing.recorded.started).toEqual([startedDrafter(foundId)])
    // Everything the drafter needs is already here: the inference service admits no download.
    const nothingToFetch = harness()
    expect((await nothingToFetch.run((commands) => commands.setModelDrafter(foundId, { _tag: "Auto" }))).drafterDownloadStarted).toBe(false)
  })

  it("keeps Auto, and picking the recommended drafter, saved as Auto; another drafter is pinned without its method", async () => {
    const other = { _tag: "Local", path: "/drafters/dspark.gguf" } as const
    const recommendedDrafter = {
      category: "CuratedDrafter", reference: drafterReference, name: "Magnitude DFlash for Model", label: "Magnitude DFlash",
      lineage: "Lineage", method: { _tag: "DFlash" }, onThisComputer: true, sizeBytes: 900, verdict: bound, automatic: true,
    }
    const { run } = harness({
      customModels: [nativeCustomModel({ recommendedDrafter })],
      drafters: [
        nativeCandidate({ onThisComputer: true }),
        nativeCandidate({
          category: "NextToModel", reference: other, method: { _tag: "DSpark" }, onThisComputer: true,
          verdict: { _tag: "Bound", method: { _tag: "DSpark" }, memoryBytes: 1 },
        }),
      ],
    })
    const saved = await run((commands, models) => Effect.gen(function* () {
      yield* commands.setModelDrafter(foundId, { _tag: "Reference", reference: drafterReference })
      const recommended = (yield* models.get).drafters[foundId]
      yield* commands.setModelDrafter(foundId, { _tag: "Reference", reference: other })
      const pinned = (yield* models.get).drafters[foundId]
      yield* commands.setModelDrafter(foundId, { _tag: "Auto" })
      const automatic = (yield* models.get).drafters[foundId]
      return { recommended, pinned, automatic }
    }))
    expect(saved.recommended).toBeUndefined()
    expect(saved.pinned).toEqual({ _tag: "Local", path: other.path })
    expect(saved.automatic).toBeUndefined()
  })

  it("refuses a model that is not on this computer", async () => {
    const { run } = harness()
    const result = await run((commands) => commands.setModelDrafter(ModelIdSchema.make("hf:a/b/c.gguf"), { _tag: "None" }).pipe(Effect.either))
    expect(result._tag === "Left" && result.left._tag).toBe("LocalModelMutationFailed")
  })

  it("allows changing the drafter on recommended Explore models by canonical ID or legacy alias", async () => {
    const recommended = HuggingFaceFormModelIdSchema.make("hf:unsloth/Qwen3.6-35B-A3B-MTP-GGUF/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf")
    const legacy = "qwen3.6-35b-a3b:gguf:q4"
    const { run } = harness({
      exploreRows: [{
        modelId: recommended,
        legacyAliases: [legacy],
        recommendedDrafter: Option.none(),
      } as unknown as LocalModelsState["models"][number]],
    })
    const drafters = await run((commands, models) => Effect.gen(function* () {
      yield* commands.setModelDrafter(recommended, { _tag: "None" })
      const afterCanonical = (yield* models.get).drafters[recommended]
      yield* commands.setModelDrafter(legacy as ModelId, { _tag: "Auto" })
      const afterAlias = (yield* models.get).drafters[recommended]
      return { afterCanonical, afterAlias }
    }))
    expect(drafters.afterCanonical).toEqual({ _tag: "None" })
    expect(drafters.afterAlias).toBeUndefined()
  })

  it("resolves a retired model's legacy alias when changing its drafter", async () => {
    const retiredLegacy = "qwen3.5-9b:gguf:q4"
    const { run } = harness({
      customModels: [nativeCustomModel({ modelId: addedId, legacyAliases: [retiredLegacy] })],
    })
    const drafters = await run((commands, models) =>
      commands.setModelDrafter(retiredLegacy as ModelId, { _tag: "None" }).pipe(
        Effect.zipRight(models.get),
        Effect.map(({ drafters }) => drafters),
      ))
    expect(drafters[addedId]).toEqual({ _tag: "None" })
  })
})

describe("removal by origin", () => {
  it("deletes an added model's copy and hides a found model", async () => {
    const { run, recorded } = harness({
      config: customModelsConfig({ drafters: { [addedId]: "none", [foundId]: drafterSetting } }),
      downloads: [targetDownload("active", { _tag: "Downloading", completedBytes: 1, totalBytes: 2, stage: "downloading" })],
    })
    const config = await run((commands, models) => Effect.gen(function* () {
      yield* commands.remove(addedId)
      yield* commands.remove(foundId)
      return yield* models.get
    }))
    expect(recorded.cancelled).toEqual(["active"])
    expect(recorded.removedFiles).toEqual([addedId])
    expect(recorded.prunes).toBe(1)
    expect(config.added).toEqual({})
    expect(Object.keys(config.drafters)).toEqual([foundId])
    expect(config.hidden).toEqual([foundId])
  })

  it("hides a model found in a folder by its local ID", async () => {
    const { run, recorded } = harness({
      customModels: [nativeCustomModel({ modelId: localId, origin: { _tag: "Found", source: { _tag: "Folder", path: "/models" } } })],
    })
    const config = await run((commands, models) => commands.remove(localId).pipe(Effect.zipRight(models.get)))
    expect(config.hidden).toEqual([localId])
    expect(recorded.removedFiles).toEqual([])
  })

  it("ends a removed model's downloads, so none resumes after a restart", async () => {
    const { run, recorded } = harness({
      downloads: [
        drafterDownload("running", { _tag: "Pending", completedBytes: 0, totalBytes: 9 }),
        drafterDownload("failed", { _tag: "Failed", acknowledged: false, completedBytes: 0, totalBytes: 9, failure: { _tag: "Interrupted" } }),
      ],
    })
    const config = await run((commands, models) => commands.remove(foundId).pipe(Effect.zipRight(models.get)))
    expect(recorded.cancelled).toEqual(["running"])
    expect(recorded.acknowledged).toEqual(["failed"])
    expect(config.hidden).toEqual([foundId])
  })

  it("removes only Magnitude's copy of an added model also found in llama.cpp, and never hides it", async () => {
    const { run, recorded } = harness({
      customModels: [nativeCustomModel({
        modelId: addedId,
        origin: { _tag: "Added", repository: "owner/model-GGUF", commit: "c0ffee" },
        files: [{ path: "/store/model-Q4_K_M.gguf", sizeBytes: 1_000 }],
        state: {
          _tag: "Ready",
          installation: { _tag: "Resolved", installedBytes: 1_000, ownership: "Mixed", primaryPath: "/store/model-Q4_K_M.gguf" },
          model: readyModel,
        },
      })],
    })
    const config = await run((commands, models) => commands.remove(addedId).pipe(Effect.zipRight(models.get)))
    expect(recorded.removedFiles).toEqual([addedId])
    expect(config.added[addedId]).toBeUndefined()
    expect(config.drafters[addedId]).toBeUndefined()
    expect(config.hidden).toEqual([])
  })

  it("hides and then removes files (clearing hidden) for a retired model surfaced with Added origin outside config.added", async () => {
    const retiredId = ModelIdSchema.make("hf:openbmb/MiniCPM5-1B-GGUF/MiniCPM5-1B-Q4_K_M.gguf")
    const { run, recorded } = harness({
      config: customModelsConfig({ added: {} }),
      customModels: [nativeCustomModel({
        modelId: retiredId,
        origin: { _tag: "Added", repository: "openbmb/MiniCPM5-1B-GGUF", commit: "3d55fac8" },
        files: [{ path: "/store/MiniCPM5-1B-Q4_K_M.gguf", sizeBytes: 688_065_920 }],
        state: {
          _tag: "Ready",
          installation: { _tag: "Resolved", installedBytes: 688_065_920, ownership: "Magnitude", primaryPath: "/store/MiniCPM5-1B-Q4_K_M.gguf" },
          model: readyModel,
        },
      })],
    })
    const result = await run((commands, models) => Effect.gen(function* () {
      yield* commands.hide(retiredId)
      const hiddenBeforeRemove = (yield* models.get).hidden
      yield* commands.remove(retiredId)
      return { hiddenBeforeRemove, config: yield* models.get }
    }))
    expect(result.hiddenBeforeRemove).toEqual([retiredId])
    expect(recorded.removedFiles).toEqual([retiredId])
    expect(result.config.hidden).toEqual([])
  })

  it("reports a removal ICN refuses for the moment, as one racing the model's load, as retryable", async () => {
    const { run } = harness({
      customModels: [nativeCustomModel({
        modelId: addedId,
        origin: { _tag: "Added", repository: "owner/model-GGUF", commit: "c0ffee" },
        files: [{ path: "/store/model-Q4_K_M.gguf", sizeBytes: 1_000 }],
      })],
      removeFilesFailure: {
        _tag: "GeneratedClientRemoteError",
        status: 409,
        body: { error: { code: "model_removal_busy", message: "Magnitude is still loading or stopping a model.", retryable: true } },
      },
    })
    const refused = await run((commands) => commands.remove(addedId).pipe(Effect.flip))
    expect(refused).toMatchObject({ message: "Magnitude is still loading or stopping a model.", retryable: true })
  })

  it("hides both a model downloaded from Hugging Face and a found one without deleting files", async () => {
    const { run, recorded } = harness({
      customModels: [
        nativeCustomModel({
          modelId: addedId,
          origin: { _tag: "Added", repository: "owner/model-GGUF", commit: "c0ffee" },
          files: [{ path: "/store/model-Q4_K_M.gguf", sizeBytes: 1_000 }],
        }),
        nativeCustomModel({ modelId: foundId }),
      ],
    })
    const result = await run((commands, models) => Effect.gen(function* () {
      yield* commands.hide(addedId)
      yield* commands.hide(addedId)
      yield* commands.hide(foundId)
      yield* commands.hide(foundId)
      const hidden = (yield* models.get).hidden
      yield* commands.unhide(addedId)
      return { hidden, afterUnhide: (yield* models.get).hidden, added: (yield* models.get).added }
    }))
    expect(result.hidden).toEqual([addedId, foundId])
    expect(result.afterUnhide).toEqual([foundId])
    expect(result.added[addedId]).toBeDefined()
    expect(recorded.removedFiles).toEqual([])
  })

  it("unhides a hidden model", async () => {
    const { run } = harness({ config: customModelsConfig({ hidden: [foundId] }) })
    const config = await run((commands, models) => commands.unhide(foundId).pipe(Effect.zipRight(models.get)))
    expect(config.hidden).toEqual([])
  })

  it("matches a local model hidden under an older label by its hash, for hide and unhide", async () => {
    const olderLabel = ModelIdSchema.make("local:old-name-q4_k_m:0123456789ab")
    const { run } = harness({
      config: customModelsConfig({ hidden: [olderLabel] }),
      customModels: [nativeCustomModel({ modelId: localId, origin: { _tag: "Found", source: { _tag: "Folder", path: "/models" } } })],
    })
    const result = await run((commands, models) => Effect.gen(function* () {
      yield* commands.hide(localId)
      const hidden = (yield* models.get).hidden
      yield* commands.unhide(localId)
      return { hidden, afterUnhide: (yield* models.get).hidden }
    }))
    expect(result.hidden).toEqual([localId])
    expect(result.afterUnhide).toEqual([])
  })
})

describe("stored IDs following the models they name", () => {
  const olderLabel = ModelIdSchema.make("local:old-name-q4_k_m:0123456789ab")
  const folderModel = () => nativeCustomModel({ modelId: localId, origin: { _tag: "Found", source: { _tag: "Folder", path: "/models" } } })
  const renamedTo = (models: Effect.Effect.Success<typeof CustomModels>, done: (config: CustomModelsConfig) => boolean) => Effect.gen(function* () {
    for (let attempt = 0; attempt < 200; attempt += 1) {
      const current = yield* models.get
      if (done(current)) return current
      yield* Effect.sleep("10 millis")
    }
    return yield* models.get
  })

  it("renames a local model stored under an older label in hidden and drafters to its current ID", async () => {
    const { run } = harness({
      config: customModelsConfig({ hidden: [olderLabel], drafters: { [olderLabel]: "none", [foundId]: drafterSetting } }),
      customModels: [folderModel(), nativeCustomModel()],
      localModelsChange: true,
    })
    const config = await run((_, models) => renamedTo(models, (current) => current.hidden.includes(localId)))
    expect(config.hidden).toEqual([localId])
    expect(config.drafters).toEqual({
      [localId]: { _tag: "None" },
      [foundId]: { _tag: "HuggingFace", repository: "magnitudedev/model-DFlash-GGUF", path: "dflash.gguf", revision: "d1" },
    })
  })

  it("migrates legacy model and drafter aliases to canonical IDs and direct HF references while preserving drafter choices", async () => {
    const external = HuggingFaceFormModelIdSchema.make("hf:unsloth/Qwen3.6-35B-A3B-MTP-GGUF/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf")
    const alias = "qwen3.6-35b-a3b:gguf:q4"
    const { run } = harness({
      config: customModelsConfig({ hidden: [alias], drafters: { [alias]: "none", [foundId]: alias } }),
      exploreRows: [{
        modelId: external, legacyAliases: [alias], acquisitionState: { _tag: "NotInstalled" },
      } as unknown as LocalModelsState["models"][number]],
      legacyAliases: new Map([[alias, external]]),
      legacyDrafterAliases: new Map([[alias, drafterReference]]),
      localModelsChange: true,
    })
    const config = await run((_, models) => renamedTo(models, (current) => current.hidden.includes(external)))
    expect(config.hidden).toEqual([external])
    expect(config.drafters).toEqual({
      [external]: { _tag: "None" },
      [foundId]: { _tag: "HuggingFace", repository: "magnitudedev/model-DFlash-GGUF", path: "dflash.gguf", revision: "d1" },
    })
  })

  it("renames a legacy ID in hidden to its canonical hf ID via legacyAliases", async () => {
    const canonical = HuggingFaceFormModelIdSchema.make("hf:unsloth/Qwen3.5-4B-MTP-GGUF/Qwen3.5-4B-UD-Q4_K_XL.gguf")
    const legacy = "qwen3.5-4b:gguf:q4"
    const { run } = harness({
      config: customModelsConfig({ hidden: [legacy] }),
      legacyAliases: new Map([[legacy, canonical]]),
      localModelsChange: true,
    })
    const config = await run((_, models) => renamedTo(models, (current) => current.hidden.includes(canonical)))
    expect(config.hidden).toEqual([canonical])
  })

  it("keeps IDs that name no listed model as they are", async () => {
    const unlisted = ModelIdSchema.make("local:gone-q8_0:ffffffffffff")
    const { run } = harness({
      config: customModelsConfig({ hidden: [unlisted], drafters: { [unlisted]: "none" } }),
      customModels: [folderModel()],
      localModelsChange: true,
    })
    const config = await run((_, models) => Effect.sleep("50 millis").pipe(Effect.zipRight(models.get)))
    expect(config.hidden).toEqual([unlisted])
    expect(Object.keys(config.drafters)).toEqual([unlisted])
  })
})

describe("drafter and download recovery", () => {
  it("cancels and acknowledges a drafter-only download", async () => {
    const { run, recorded } = harness({
      downloads: [
        drafterDownload("running", { _tag: "Pending", completedBytes: 0, totalBytes: 9 }),
        drafterDownload("failed", { _tag: "Failed", acknowledged: false, completedBytes: 0, totalBytes: 9, failure: { _tag: "Interrupted" } }),
      ],
    })
    await run((commands) => commands.cancelSync(foundId).pipe(Effect.zipRight(commands.acknowledgeSyncFailure(foundId))))
    expect(recorded.cancelled).toEqual(["running"])
    expect(recorded.acknowledged).toEqual(["failed"])
  })

  it("removes a model added from Hugging Face entirely when its first download is cancelled", async () => {
    const { run, recorded } = harness({
      config: customModelsConfig({ drafters: { [addedId]: drafterSetting, [foundId]: drafterSetting } }),
      customModels: [nativeCustomModel({
        modelId: addedId,
        origin: { _tag: "Added", repository: "owner/model-GGUF", commit: "c0ffee" },
        state: { _tag: "NotInstalled" },
      })],
      downloads: [targetDownload("first", { _tag: "Downloading", completedBytes: 1, totalBytes: 2, stage: "downloading" })],
    })
    const config = await run((commands, models) => commands.cancelSync(addedId).pipe(Effect.zipRight(models.get)))
    expect(recorded.cancelled).toEqual(["first"])
    expect(recorded.removedFiles).toEqual([addedId])
    expect(config.added).toEqual({})
    expect(Object.keys(config.drafters)).toEqual([foundId])
    expect(config.hidden).toEqual([])
  })

  it("restarts a missing added model's download", async () => {
    const { run, recorded } = harness({
      customModels: [nativeCustomModel({
        modelId: addedId,
        origin: { _tag: "Added", repository: "owner/model-GGUF", commit: "c0ffee" },
        state: { _tag: "NotInstalled" },
      })],
      startDownload: () => Option.some(targetDownload("target", { _tag: "Pending", completedBytes: 0, totalBytes: 10 })),
    })
    const result = await run((commands) => commands.sync(addedId))
    expect(result.outcome).toBe("Installing")
    expect(recorded.started).toEqual([startedTarget(addedId)])
  })

  // QA mac-r4-14: a cancelled queued pull came back after a restart, because ACN took every added model still
  // missing its files for an interrupted download. ICN resumes exactly the downloads still requested.
  it("starts no download when the service starts, so a cancelled one stays cancelled", async () => {
    const { run, recorded } = harness({
      customModels: [
        nativeCustomModel({ drafter: { method: { _tag: "DFlash" }, reference: drafterReference, state: { _tag: "NotInstalled" }, updateAvailable: false } }),
        nativeCustomModel({
          modelId: addedId,
          origin: { _tag: "Added", repository: "owner/model-GGUF", commit: "c0ffee" },
          state: { _tag: "NotInstalled" },
        }),
      ],
    })
    await run(() => Effect.sleep("50 millis"))
    expect(recorded.started).toEqual([])
  })

  it("lists an added model's drafters from its repository files while it downloads", async () => {
    const { run, recorded } = harness({
      customModels: [nativeCustomModel({
        modelId: addedId,
        origin: { _tag: "Added", repository: "owner/model-GGUF", commit: "c0ffee" },
        files: [{ path: "model-Q4_K_M.gguf", sizeBytes: 1_000 }],
        state: { _tag: "NotInstalled" },
      })],
    })
    const result = await run((commands) => commands.listDrafterCandidates({ _tag: "Model", modelId: addedId }, Option.none()).pipe(Effect.map(({ candidates }) => candidates)))
    expect(result.map(({ label }) => label)).toEqual(["Magnitude DFlash"])
    expect(recorded.drafterRequests.at(-1)).toMatchObject({
      _tag: "Candidate",
      candidate: { source: { _tag: "HuggingFace", repository: "owner/model-GGUF", commit: "c0ffee" }, target: ["model-Q4_K_M.gguf"] },
    })
  })

  it("downloads a missing attached drafter on Sync", async () => {
    const { run, recorded } = harness({
      customModels: [nativeCustomModel({ drafter: { method: { _tag: "DFlash" }, reference: drafterReference, state: { _tag: "NotInstalled" }, updateAvailable: false } })],
      startDownload: () => Option.some(drafterDownload("drafter", { _tag: "Pending", completedBytes: 0, totalBytes: 9 })),
    })
    const result = await run((commands) => commands.sync(foundId))
    expect(result.outcome).toBe("DownloadingDrafter")
    expect(recorded.started).toEqual([startedDrafter(foundId)])
  })

  it("reports Installing when syncing an added model whose target download is already active", async () => {
    const { run, recorded } = harness({
      config: customModelsConfig({ added: { [addedId]: { revision: "c0ffee" } } }),
      customModels: [nativeCustomModel({
        modelId: addedId,
        origin: { _tag: "Added", repository: "owner/model-GGUF", commit: "c0ffee" },
        state: { _tag: "NotInstalled" },
      })],
      downloads: [targetDownload("target", { _tag: "Downloading", stage: "downloading", completedBytes: 4, totalBytes: 10, bytesPerSecond: 2 })],
    })
    const result = await run((commands) => commands.sync(addedId))
    expect(result.outcome).toBe("Installing")
    expect(recorded.started).toEqual([])
  })

  it("reports DownloadingDrafter or Updating when syncing while a drafter download is already active", async () => {
    for (const [updateAvailable, expected] of [[false, "DownloadingDrafter"], [true, "Updating"]] as const) {
      const { run, recorded } = harness({
        customModels: [nativeCustomModel({
          drafter: { method: { _tag: "DFlash" }, reference: drafterReference, state: { _tag: updateAvailable ? "Ready" : "NotInstalled" }, updateAvailable },
        })],
        downloads: [drafterDownload("drafter", { _tag: "Downloading", stage: "downloading", completedBytes: 3, totalBytes: 9, bytesPerSecond: 1 })],
      })
      const result = await run((commands) => commands.sync(foundId))
      expect(result.outcome).toBe(expected)
      expect(recorded.started).toEqual([])
    }
  })
})

describe("drafter updates", () => {
  const curatedDrafter = drafterReference
  const explore = [{
    id: HuggingFaceFormModelIdSchema.make("hf:unsloth/Qwen3.6-35B-A3B-MTP-GGUF/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf"),
    source: {
      displayName: "Qwen3.6 35B-A3B",
      drafter: Option.some({
        method: { _tag: "DFlash" },
        reference: curatedDrafter,
        repository: "magnitudedev/model-DFlash-GGUF",
        sizeBytes: 900,
      }),
    },
  }] as unknown as readonly ExploreModelSource[]

  it("updates a curated drafter with a newer revision, and is current otherwise", async () => {
    const withDrafter = (updateAvailable: boolean) =>
      [nativeCustomModel({ drafter: { method: { _tag: "DFlash" }, reference: curatedDrafter, state: { _tag: "Ready" }, updateAvailable } })]
    const updating = harness({
      customModels: withDrafter(true),
      explore,
      startDownload: () => Option.some(drafterDownload("drafter", { _tag: "Pending", completedBytes: 0, totalBytes: 9 })),
    })
    expect((await updating.run((commands) => commands.sync(foundId))).outcome).toBe("Updating")
    expect(updating.recorded.started).toEqual([startedDrafter(foundId)])
    const current = harness({ customModels: withDrafter(false), explore })
    expect((await current.run((commands) => commands.sync(foundId))).outcome).toBe("AlreadyCurrent")
    expect(current.recorded.started).toEqual([])
  })
})

describe("added model updates", () => {
  const newer = "b".repeat(40)
  const sameRepositoryDrafter = { _tag: "HuggingFace", repository: "owner/model-GGUF", commit: "c0ffee", path: "mtp.gguf" } as const
  const sameRepositorySetting = "hf:owner/model-GGUF/mtp.gguf@c0ffee"
  const addedReady = (updateCommit?: string) => nativeCustomModel({
    modelId: addedId,
    origin: { _tag: "Added", repository: "owner/model-GGUF", commit: "c0ffee" },
    files: [{ path: "/store/model-Q4_K_M.gguf", sizeBytes: 1_000 }],
    drafter: { method: { _tag: "Mtp" }, reference: sameRepositoryDrafter, state: { _tag: "Ready" }, updateAvailable: false },
    state: {
      _tag: "Ready",
      installation: { _tag: "Resolved", installedBytes: 1_000, ownership: "Magnitude", primaryPath: "/store/model-Q4_K_M.gguf" },
      model: readyModel,
    },
    ...(updateCommit === undefined ? {} : { updateCommit }),
  })
  const config = (drafter: string = sameRepositorySetting) => customModelsConfig({
    added: { [addedId]: { revision: "c0ffee" } },
    drafters: { [addedId]: drafter },
  })
  // At the newer commit the same version, named by its first shard, gains a second shard and a projector; ICN fetches
  // them with the same-repository drafter at that commit.
  const newerTarget = modelPackage("owner/model-GGUF", newer, [
    "model-Q4_K_M.gguf", "model-Q4_K_M-part2.gguf", { path: "mmproj.gguf", role: "projector" },
  ])
  const update = (state: ModelDownloadEncoded["state"], fetched: { readonly drafter: boolean } = { drafter: true }) =>
    Schema.decodeUnknownSync(NativeModelDownload)({
      id: "update",
      forModel: addedId,
      bundle: fetched.drafter
        ? {
            _tag: "SpeculativeDecoding",
            method: { _tag: "Mtp" },
            target: newerTarget,
            draftSource: { _tag: "Separate", draft: modelPackage("owner/model-GGUF", newer, ["mtp.gguf"]) },
          }
        : { _tag: "Standalone", package: newerTarget },
      state,
    })
  const running = update({ _tag: "Downloading", stage: "downloading", completedBytes: 30, totalBytes: 120, bytesPerSecond: 10 })
  const updating = (options: { readonly downloads?: readonly ModelDownload[]; readonly drafter?: string } = {}) => harness({
    config: config(options.drafter),
    customModels: [addedReady(newer)],
    downloads: options.downloads,
    startDownload: () => Option.some(running),
  })
  const settled = <A, E>(effect: Effect.Effect<A, E>) => effect.pipe(Effect.zipLeft(Effect.sleep("30 millis")))
  /** The configuration once the model is pinned to `revision`, as the background pinning gets to it. */
  const pinnedTo = (models: Effect.Effect.Success<typeof CustomModels>, revision: string) => Effect.gen(function* () {
    for (let attempt = 0; attempt < 200; attempt += 1) {
      const current = yield* models.get
      if (current.added[addedId]?.revision === revision) return current
      yield* Effect.sleep("10 millis")
    }
    return yield* models.get
  })
  const pinnedSetting = {
    revision: newer,
    projector: Option.some("mmproj.gguf"),
  }
  const sameRepositoryAt = (revision: string) => ({ _tag: "HuggingFace", repository: "owner/model-GGUF", path: "mtp.gguf", revision })

  it("shows Update for an added model whose repository has a newer target, and Updating while it downloads", () => {
    const row = (model: ReturnType<typeof nativeCustomModel>, related: readonly RelatedDownload[] = []) => Option.getOrThrow(projectPresentLocalModel({
      entry: customSource(model), explore: Option.none(), allExplore: [], assessment: undefined, instances: [], related,
      drafterChoice: { _tag: "Auto" },
    }))
    expect(row(addedReady(newer)).acquisitionState._tag).toBe("UpdateAvailable")
    expect(row(addedReady()).acquisitionState._tag).toBe("Installed")
    // The download of the newer commit counts as the target's, so the model reads as updating, still installed.
    const related = modelDownloadsFor(addedId, [running])
    expect(related.map(({ kind }) => kind)).toEqual(["Target"])
    expect(row(addedReady(newer), related).acquisitionState).toMatchObject({
      _tag: "Updating",
      installation: { primaryPath: "/store/model-Q4_K_M.gguf" },
      progress: { completedBytes: 30, totalBytes: 120 },
    })
  })

  it("keeps serving the pinned commit while the update downloads, and pins the newer one only once it finishes", async () => {
    const { run, recorded, downloadList } = updating()
    const result = await run((commands, models) => Effect.gen(function* () {
      const synced = yield* commands.sync(addedId)
      const during = yield* settled(models.get)
      yield* SubscriptionRef.set(downloadList, [update({ _tag: "Completed" })])
      const after = yield* pinnedTo(models, newer)
      return { synced, during, after }
    }))
    expect(result.synced.outcome).toBe("Updating")
    // ICN works out what the update fetches; ACN asks for it by intent.
    expect(recorded.started).toEqual([startedUpdate(addedId)])
    // Nothing changes while it downloads, so ICN keeps serving the pinned commit.
    expect(result.during.added[addedId]).toEqual({ revision: "c0ffee", projector: Option.none() })
    expect(localModelsConfiguration(result.during, []).added).toEqual([
      { repository: "owner/model-GGUF", path: "model-Q4_K_M.gguf", revision: "c0ffee", projector: Option.none() },
    ])
    expect(result.during.drafters[addedId]).toEqual(sameRepositoryAt("c0ffee"))
    // Once it completes: the newer revision, its projector, and the same-repository drafter it fetched.
    expect(result.after.added[addedId]).toEqual(pinnedSetting)
    expect(result.after.drafters[addedId]).toEqual(sameRepositoryAt(newer))
  })

  it("pins an update that finished while the service was not running", async () => {
    const { run, recorded } = updating({ downloads: [update({ _tag: "Completed" })] })
    const config = await run((_, models) => pinnedTo(models, newer))
    expect(recorded.started).toEqual([])
    expect(config.added[addedId]).toEqual(pinnedSetting)
    expect(config.drafters[addedId]).toEqual(sameRepositoryAt(newer))
  })

  it("moves the revision but keeps a drafter the update didn't fetch, or one from another repository", async () => {
    const notFetched = updating({ downloads: [update({ _tag: "Completed" }, { drafter: false })] })
    const kept = await notFetched.run((_, models) => pinnedTo(models, newer))
    expect(kept.added[addedId]).toEqual(pinnedSetting)
    expect(kept.drafters[addedId]).toEqual(sameRepositoryAt("c0ffee"))

    const otherRepository = updating({ drafter: drafterSetting, downloads: [update({ _tag: "Completed" })] })
    const other = await otherRepository.run((_, models) => pinnedTo(models, newer))
    expect(other.added[addedId]).toEqual(pinnedSetting)
    expect(other.drafters[addedId]).toEqual({
      _tag: "HuggingFace", repository: "magnitudedev/model-DFlash-GGUF", path: "dflash.gguf", revision: "d1",
    })
  })

  it("ignores a cancelled or failed update and stays on the pinned commit", async () => {
    for (const ended of [
      update({ _tag: "Cancelled", completedBytes: 30, totalBytes: 120 }),
      update({ _tag: "Failed", acknowledged: false, completedBytes: 30, totalBytes: 120, failure: { _tag: "Interrupted" } }),
    ]) {
      const { run, recorded, downloadList } = updating()
      const result = await run((commands, models) => Effect.gen(function* () {
        yield* commands.sync(addedId)
        yield* settled(commands.cancelSync(addedId))
        yield* settled(SubscriptionRef.set(downloadList, [ended]))
        return yield* models.get
      }))
      expect(recorded.cancelled).toEqual(["update"])
      expect(result.added[addedId]).toEqual({ revision: "c0ffee", projector: Option.none() })
      expect(result.drafters[addedId]).toEqual(sameRepositoryAt("c0ffee"))
    }
  })

  it("is current without a newer target and changes nothing", async () => {
    const { run, recorded } = harness({ config: config(), customModels: [addedReady()] })
    const result = await run((commands, models) => Effect.gen(function* () {
      const synced = yield* commands.sync(addedId)
      return { synced, config: yield* models.get }
    }))
    expect(result.synced.outcome).toBe("AlreadyCurrent")
    expect(result.config.added[addedId]).toEqual({ revision: "c0ffee", projector: Option.none() })
    expect(recorded.started).toEqual([])
  })

  it("reports Updating when syncing while a target update download is already active", async () => {
    const { run, recorded } = updating({ downloads: [running] })
    const result = await run((commands) => commands.sync(addedId))
    expect(result.outcome).toBe("Updating")
    expect(recorded.started).toEqual([])
  })

  it("reports AlreadyCurrent when an installed target is only optimizing", async () => {
    const optimizing = update({
      _tag: "Optimizing",
      progress: { stage: "waiting", completed: 0, total: 1 },
    })
    const { run, recorded } = harness({ config: config(), customModels: [addedReady()], downloads: [optimizing] })
    const result = await run((commands) => commands.sync(addedId))
    expect(result.outcome).toBe("AlreadyCurrent")
    expect(recorded.started).toEqual([])
  })
})

describe("Explore models found elsewhere", () => {
  const exploreRow = (modelId: string, origin: "Found" | "Added", primaryPath: string, legacyAliases: readonly string[] = []) => ({
    modelId,
    legacyAliases,
    origin: Option.some(origin === "Found"
      ? { _tag: "Found", source: { _tag: "HuggingFaceCache" } }
      : { _tag: "Added", repository: "unsloth/Qwen3.6-27B-GGUF", commit: "rev1" }),
    acquisitionState: {
      _tag: origin === "Found" ? "External" : "Installed",
      installation: { _tag: "Resolved", installedBytes: 1, primaryPath, ownership: origin === "Found" ? "External" : "Magnitude" },
      residencyState: { _tag: "Unloaded" },
    },
  }) as unknown as LocalModelsState["models"][number]
  const external = HuggingFaceFormModelIdSchema.make("hf:unsloth/Qwen3.6-35B-A3B-MTP-GGUF/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf")
  const owned = HuggingFaceFormModelIdSchema.make("hf:unsloth/Qwen3.6-27B-GGUF/Qwen3.6-27B-UD-Q4_K_XL.gguf")
  const cachePath = "/nonexistent-home/.cache/huggingface/hub/models--o--r/snapshots/c/m.gguf"

  it("hides both externally found and Magnitude-downloaded Explore models, and unhides by canonical ID or alias", async () => {
    const alias = "qwen3.6-35b-a3b:gguf:q4"
    const { run } = harness({
      exploreRows: [
        exploreRow(external, "Found", cachePath, [alias]),
        exploreRow(owned, "Added", "/store/m.gguf"),
      ],
    })
    const result = await run((commands, models) => Effect.gen(function* () {
      yield* commands.hide(external)
      yield* commands.hide(owned)
      const hidden = (yield* models.get).hidden
      yield* commands.unhide(external)
      yield* commands.unhide(owned)
      const afterUnhide = (yield* models.get).hidden
      yield* commands.hide(external)
      yield* commands.unhide(alias as ModelId)
      return { hidden, afterUnhide, afterAliasUnhide: (yield* models.get).hidden }
    }))
    expect(result.hidden).toEqual([external, owned])
    expect(result.afterUnhide).toEqual([])
    expect(result.afterAliasUnhide).toEqual([])
  })

  it("hides an already hidden found Explore model again without change, and unhides it", async () => {
    const { run } = harness({
      config: customModelsConfig({ hidden: [external] }),
      exploreRows: [exploreRow(external, "Found", cachePath)],
    })
    const result = await run((commands, models) => Effect.gen(function* () {
      yield* commands.hide(external)
      const hidden = (yield* models.get).hidden
      yield* commands.unhide(external)
      return { hidden, afterUnhide: (yield* models.get).hidden }
    }))
    expect(result.hidden).toEqual([external])
    expect(result.afterUnhide).toEqual([])
  })
})

describe("model locations", () => {
  it("validates, adds, and removes user folders and turns automatic locations off", async () => {
    const folder = mkdtempSync(join(tmpdir(), "magnitude-folder-"))
    const file = join(folder, "a.gguf")
    writeFileSync(file, "")
    const { run } = harness()
    const result = await run((commands, models) => Effect.gen(function* () {
      const relative = yield* commands.addFolder("models").pipe(Effect.either)
      const missing = yield* commands.addFolder(join(folder, "missing")).pipe(Effect.either)
      const notDirectory = yield* commands.addFolder(file).pipe(Effect.either)
      yield* commands.addFolder(folder)
      yield* commands.addFolder(folder)
      yield* commands.setLocationEnabled("Ollama", false)
      const locations = yield* commands.listLocations
      const afterAdd = yield* models.get
      yield* commands.removeFolder(folder)
      return { relative, missing, notDirectory, locations, afterAdd, afterRemove: yield* models.get }
    }))
    expect(result.relative._tag === "Left" && result.relative.left._tag).toBe("InvalidDirectoryPath")
    expect(result.missing._tag === "Left" && result.missing.left._tag).toBe("DirectoryNotFound")
    expect(result.notDirectory._tag === "Left" && result.notDirectory.left._tag).toBe("PathNotDirectory")
    expect(result.afterAdd.paths).toEqual([folder])
    expect(result.afterAdd.locations).toEqual({ ollama: false })
    expect(result.locations.find(({ kind }) => kind === "Ollama")).toMatchObject({ enabled: false, automatic: true, state: "NotFound" })
    expect(result.locations.find(({ kind }) => kind === "Folder"))
      .toEqual({ kind: "Folder", paths: [{ path: folder, state: "Found" }], enabled: true, automatic: false, state: "Found" })
    expect(result.locations.find(({ kind }) => kind === "Ollama")?.paths.map(({ path }) => path)).toEqual([
      "/nonexistent/ollama", "/nonexistent-home/.ollama/models", "/usr/share/ollama/.ollama/models", "/var/lib/ollama",
    ])
    expect(result.afterRemove.paths).toEqual([])
  })

  it("fails a location change the inference service refuses", async () => {
    const folder = mkdtempSync(join(tmpdir(), "magnitude-folder-"))
    const refused = new LocalModelMutationFailed({ code: "local_models_configuration_failed", message: "refused", retryable: true })
    const { run } = harness({ pushFailure: refused })
    const result = await run((commands) => Effect.gen(function* () {
      return {
        add: yield* commands.addFolder(folder).pipe(Effect.either),
        remove: yield* commands.removeFolder(folder).pipe(Effect.either),
        disable: yield* commands.setLocationEnabled("Ollama", false).pipe(Effect.either),
        enable: yield* commands.setLocationEnabled("Ollama", true).pipe(Effect.either),
      }
    }))
    for (const outcome of Object.values(result)) expect(outcome).toEqual(Either.left(refused))
  })
})

describe("context candidates", () => {
  const nativeContexts = (raw: unknown) => Schema.decodeUnknownSync(NativeContextCandidatesResponse)(raw)

  it("projects real decoded native placements with mesh None, multi-GPU mesh, and singleGpuReason", async () => {
    const response = nativeContexts({
      nativeLimit: 262_144,
      autoRung: 65_536,
      rungs: [
        {
          tokens: 262_144,
          isNative: true,
          fits: false,
          shortfallBytes: 2 * 1024 ** 3,
          memoryBytes: 18 * 1024 ** 3,
        },
        {
          tokens: 131_072,
          isNative: false,
          fits: true,
          memoryBytes: 14 * 1024 ** 3,
          placement: {
            deviceBytes: 12 * 1024 ** 3,
            hostBytes: 0,
            diskBytes: 0,
            lookupDiskBytes: 0,
            mesh: {
              gpuCount: 2,
              devices: ["cuda:0", "cuda:1"],
              splitPercents: [55, 45],
              gpuSplitBytes: [6_600_000_000, 5_400_000_000],
              interconnect: "nv_link",
            },
          },
          residency: {
            _tag: "Resident",
            performance: { _tag: "Estimated", samples: [{ contextTokens: 131_072, estimatedTokensPerSecond: 52 }] },
          },
        },
        {
          tokens: 65_536,
          isNative: false,
          fits: true,
          memoryBytes: 6 * 1024 ** 3,
          placement: {
            deviceBytes: 4 * 1024 ** 3,
            hostBytes: 0,
            diskBytes: 0,
            lookupDiskBytes: 0,
            mesh: {
              gpuCount: 1,
              devices: ["cuda:0"],
              splitPercents: [100],
              gpuSplitBytes: [4 * 1024 ** 3],
              singleGpuReason: "Fits on one GPU",
            },
          },
          residency: {
            _tag: "Resident",
            performance: { _tag: "Estimated", samples: [{ contextTokens: 65_536, estimatedTokensPerSecond: 78 }] },
          },
        },
        {
          tokens: 32_768,
          isNative: false,
          fits: true,
          memoryBytes: 5 * 1024 ** 3,
          placement: {
            deviceBytes: 4 * 1024 ** 3,
            hostBytes: 0,
            diskBytes: 0,
            lookupDiskBytes: 0,
          },
          residency: {
            _tag: "Resident",
            performance: { _tag: "Estimated", samples: [{ contextTokens: 32_768, estimatedTokensPerSecond: 84 }] },
          },
        },
      ],
    })
    // Confirm the native fixture really carries Option wrappers on mesh and nested mesh fields.
    expect(Option.isNone(Option.getOrThrow(response.rungs[3]!.placement).mesh)).toBe(true)
    expect(Option.isSome(Option.getOrThrow(Option.getOrThrow(response.rungs[1]!.placement).mesh).interconnect)).toBe(true)
    expect(Option.isNone(Option.getOrThrow(Option.getOrThrow(response.rungs[1]!.placement).mesh).singleGpuReason)).toBe(true)
    expect(Option.isSome(Option.getOrThrow(Option.getOrThrow(response.rungs[2]!.placement).mesh).singleGpuReason)).toBe(true)

    const { run } = harness({ contexts: response })
    const result = await run((commands) => commands.listContextRungs({ _tag: "Model", modelId: foundId }))

    expect(result.nativeLimit).toBe(262_144)
    expect(result.autoRung).toEqual(Option.some(65_536))
    expect(result.rungs).toHaveLength(4)
    expect(result.rungs[0]?.placement).toEqual(Option.none())
    expect(result.rungs[1]?.placement).toEqual(Option.some({
      deviceBytes: 12 * 1024 ** 3,
      hostBytes: 0,
      diskBytes: 0,
      lookupDiskBytes: 0,
      mesh: {
        gpuCount: 2,
        devices: ["cuda:0", "cuda:1"],
        splitPercents: [55, 45],
        gpuSplitBytes: [6_600_000_000, 5_400_000_000],
        interconnect: "nvlink",
      },
    }))
    expect(result.rungs[2]?.placement).toEqual(Option.some({
      deviceBytes: 4 * 1024 ** 3,
      hostBytes: 0,
      diskBytes: 0,
      lookupDiskBytes: 0,
      mesh: {
        gpuCount: 1,
        devices: ["cuda:0"],
        splitPercents: [100],
        gpuSplitBytes: [4 * 1024 ** 3],
        singleGpuReason: "Fits on one GPU",
      },
    }))
    expect(result.rungs[3]?.placement).toEqual(Option.some({
      deviceBytes: 4 * 1024 ** 3,
      hostBytes: 0,
      diskBytes: 0,
      lookupDiskBytes: 0,
    }))
  })

  it("sets a fixed context rung when native placements decode with Option mesh fields", async () => {
    const response = nativeContexts({
      nativeLimit: 131_072,
      autoRung: 65_536,
      rungs: [{
        tokens: 65_536,
        isNative: false,
        fits: true,
        memoryBytes: 6 * 1024 ** 3,
        placement: { deviceBytes: 4 * 1024 ** 3, hostBytes: 0, diskBytes: 0, lookupDiskBytes: 0 },
        residency: {
          _tag: "Resident",
          performance: { _tag: "Estimated", samples: [{ contextTokens: 65_536, estimatedTokensPerSecond: 60 }] },
        },
      }],
    })
    const { run } = harness({ contexts: response })
    const result = await run((commands) => commands.setModelContext(foundId, { _tag: "Fixed", tokens: 65_536 }))
    expect(result).toEqual({ context: { _tag: "Fixed", tokens: 65_536 } })
  })

  it("accepts exact decimal context rungs and reports copy-pasteable options on mismatch (#589)", async () => {
    const response = nativeContexts({
      nativeLimit: 131_000,
      autoRung: 131_000,
      rungs: [
        {
          tokens: 131_000,
          isNative: true,
          fits: true,
          memoryBytes: 8 * 1024 ** 3,
          placement: { deviceBytes: 8 * 1024 ** 3, hostBytes: 0, diskBytes: 0, lookupDiskBytes: 0 },
          residency: {
            _tag: "Resident",
            performance: { _tag: "Estimated", samples: [{ contextTokens: 131_000, estimatedTokensPerSecond: 45 }] },
          },
        },
        {
          tokens: 65_536,
          isNative: false,
          fits: true,
          memoryBytes: 6 * 1024 ** 3,
          placement: { deviceBytes: 6 * 1024 ** 3, hostBytes: 0, diskBytes: 0, lookupDiskBytes: 0 },
          residency: {
            _tag: "Resident",
            performance: { _tag: "Estimated", samples: [{ contextTokens: 65_536, estimatedTokensPerSecond: 50 }] },
          },
        },
      ],
    })
    const { run } = harness({ contexts: response })

    const accepted = await run((commands) => commands.setModelContext(foundId, { _tag: "Fixed", tokens: 131_000 }))
    expect(accepted).toEqual({ context: { _tag: "Fixed", tokens: 131_000 } })

    const rejected = await run((commands) => Effect.flip(commands.setModelContext(foundId, { _tag: "Fixed", tokens: 134_144 })))
    expect(rejected).toMatchObject({
      _tag: "LocalModelMutationFailed",
      code: "invalid_context_rung",
      message: "Choose one of the available context sizes for this model: 131000, 64k.",
    })
  })

  it("waits for pending hardware measurement before refusing a fixed context rung (#620)", async () => {
    const unmeasured = nativeContexts({
      nativeLimit: 262_144,
      autoRung: 131_072,
      rungs: [
        {
          tokens: 262_144,
          isNative: true,
          fits: false,
          shortfallBytes: 2 * 1024 ** 3,
          memoryBytes: 98 * 1024 ** 3,
        },
        {
          tokens: 131_072,
          isNative: false,
          fits: true,
          memoryBytes: 80 * 1024 ** 3,
          placement: { deviceBytes: 80 * 1024 ** 3, hostBytes: 0, diskBytes: 0, lookupDiskBytes: 0 },
          residency: { _tag: "Resident", performance: { _tag: "Pending" } },
        },
      ],
    })
    const measured = nativeContexts({
      nativeLimit: 262_144,
      autoRung: 262_144,
      rungs: [
        {
          tokens: 262_144,
          isNative: true,
          fits: true,
          memoryBytes: 90 * 1024 ** 3,
          placement: { deviceBytes: 90 * 1024 ** 3, hostBytes: 0, diskBytes: 0, lookupDiskBytes: 0 },
          residency: {
            _tag: "Resident",
            performance: { _tag: "Estimated", samples: [{ contextTokens: 262_144, estimatedTokensPerSecond: 40 }] },
          },
        },
      ],
    })
    let settled = false
    let contextCalls = 0
    const assessments = Effect.runSync(SubscriptionRef.make<{ readonly revision: number; readonly state: unknown }>({
      revision: 1,
      state: {
        environmentId: "env-pending",
        measurement: { _tag: "Measuring", progress: Option.none() },
        models: { _tag: "Available", entries: [{ subject: { modelId: foundId }, state: { _tag: "Assessing" } }] },
      },
    }))
    const { run } = harness({
      assessments,
      contextsFor: () => Effect.sync(() => {
        contextCalls += 1
        return settled ? measured : unmeasured
      }),
    })

    const result = await run((commands) => Effect.gen(function* () {
      const fiber = yield* commands.setModelContext(foundId, { _tag: "Fixed", tokens: 262_144 }).pipe(Effect.fork)
      yield* Effect.sleep("15 millis")
      settled = true
      yield* SubscriptionRef.set(assessments, {
        revision: 2,
        state: {
          environmentId: "env-measured",
          measurement: { _tag: "Measured" },
          models: { _tag: "Available", entries: [{ subject: { modelId: foundId }, state: { _tag: "Assessed", profiles: [] } }] },
        },
      })
      return yield* Fiber.join(fiber)
    }))
    expect(result).toEqual({ context: { _tag: "Fixed", tokens: 262_144 } })
    expect(contextCalls).toBe(2)
  })

  it("refuses a fixed context rung as context_does_not_fit once pending assessment settles and it still does not fit (#620)", async () => {
    const doesNotFit = nativeContexts({
      nativeLimit: 262_144,
      autoRung: 131_072,
      rungs: [{
        tokens: 262_144,
        isNative: true,
        fits: false,
        shortfallBytes: 8 * 1024 ** 3,
        memoryBytes: 104 * 1024 ** 3,
      }],
    })
    const assessments = Effect.runSync(SubscriptionRef.make<{ readonly revision: number; readonly state: unknown }>({
      revision: 1,
      state: {
        environmentId: "env-measured",
        measurement: { _tag: "Measured" },
        models: { _tag: "Available", entries: [{ subject: { modelId: foundId }, state: { _tag: "Assessing" } }] },
      },
    }))
    const { run } = harness({ assessments, contexts: doesNotFit })

    const error = await run((commands) => Effect.gen(function* () {
      const fiber = yield* Effect.flip(commands.setModelContext(foundId, { _tag: "Fixed", tokens: 262_144 })).pipe(Effect.fork)
      yield* Effect.sleep("15 millis")
      yield* SubscriptionRef.set(assessments, {
        revision: 2,
        state: {
          environmentId: "env-measured",
          measurement: { _tag: "Measured" },
          models: { _tag: "Available", entries: [{ subject: { modelId: foundId }, state: { _tag: "Assessed", profiles: [] } }] },
        },
      })
      return yield* Fiber.join(fiber)
    }))
    expect(error).toMatchObject({
      _tag: "LocalModelMutationFailed",
      code: "context_does_not_fit",
      message: "That context size needs more memory than this computer can provide.",
      retryable: false,
    })
  })

  it("accepts a fitting fixed context immediately without waiting while hardware measurement is pending (#620)", async () => {
    const fitsAt64k = nativeContexts({
      nativeLimit: 262_144,
      autoRung: 65_536,
      rungs: [{
        tokens: 65_536,
        isNative: false,
        fits: true,
        memoryBytes: 60 * 1024 ** 3,
        placement: { deviceBytes: 60 * 1024 ** 3, hostBytes: 0, diskBytes: 0, lookupDiskBytes: 0 },
        residency: { _tag: "Resident", performance: { _tag: "Pending" } },
      }],
    })
    const assessments = Effect.runSync(SubscriptionRef.make<{ readonly revision: number; readonly state: unknown }>({
      revision: 1,
      state: {
        environmentId: "env-pending",
        measurement: { _tag: "Measuring", progress: Option.none() },
        models: { _tag: "Pending", sourceRevision: 1 },
      },
    }))
    const { run } = harness({ assessments, contexts: fitsAt64k })
    const result = await run((commands) => commands.setModelContext(foundId, { _tag: "Fixed", tokens: 65_536 }))
    expect(result).toEqual({ context: { _tag: "Fixed", tokens: 65_536 } })
  })

  it("fails with retryable assessment_pending instead of context_does_not_fit when pending assessment times out (#620)", async () => {
    const unmeasured = nativeContexts({
      nativeLimit: 262_144,
      autoRung: 131_072,
      rungs: [{
        tokens: 262_144,
        isNative: true,
        fits: false,
        shortfallBytes: 2 * 1024 ** 3,
        memoryBytes: 98 * 1024 ** 3,
      }],
    })
    const assessments = Effect.runSync(SubscriptionRef.make<{ readonly revision: number; readonly state: unknown }>({
      revision: 1,
      state: {
        environmentId: "env-pending",
        measurement: { _tag: "Measuring", progress: Option.none() },
        models: { _tag: "Pending", sourceRevision: 1 },
      },
    }))
    const { run } = harness({
      assessments,
      contexts: unmeasured,
      assessmentWait: "25 millis",
    })

    const error = await run((commands) => Effect.flip(commands.setModelContext(foundId, { _tag: "Fixed", tokens: 262_144 })))
    expect(error).toMatchObject({
      _tag: "LocalModelMutationFailed",
      code: "assessment_pending",
      message: `${foundId} is still being assessed for this computer. Try again once assessment finishes.`,
      retryable: true,
    })
  })
})

describe("candidate projector, drafter, and context threading (O9-S2)", () => {
  const projectorFile = { path: "mmproj-F16.gguf", sizeBytes: 670_000_000 }
  const candidateDrafter = { reference: drafterReference, method: { _tag: "DFlash" as const } }
  const fixed16k = { _tag: "Fixed" as const, tokens: 16_384 }

  it("threads projector, drafter, and context from Candidate targets into listDrafterCandidates and listContextRungs", async () => {
    const { run, recorded } = harness()
    const target = {
      _tag: "Candidate" as const,
      source: { _tag: "HuggingFace" as const, repository, commit: "c0ffee" },
      files: ["model-Q4_K_M.gguf"] as [string, ...string[]],
      projector: projectorFile,
      drafter: candidateDrafter,
      context: fixed16k,
    }
    await run((commands) => commands.listDrafterCandidates(target, Option.none()))
    await run((commands) => commands.listContextRungs(target))

    expect(recorded.drafterRequests.at(-1)).toMatchObject({
      _tag: "Candidate",
      candidate: {
        projector: Option.some(projectorFile),
        drafter: Option.some({ reference: drafterReference, method: { _tag: "DFlash" } }),
        context: Option.some(fixed16k),
      },
    })
    expect(recorded.contextRequests.at(-1)).toMatchObject({
      _tag: "Candidate",
      candidate: {
        projector: Option.some(projectorFile),
        drafter: Option.some({ reference: drafterReference, method: { _tag: "DFlash" } }),
        context: Option.some(fixed16k),
      },
    })
  })

  it("threads projector, active drafter, and context for NotInstalled Added models into listDrafterCandidates and listContextRungs", async () => {
    const { run, recorded } = harness({
      config: customModelsConfig({ contexts: { [addedId]: 16_384 } }),
      customModels: [nativeCustomModel({
        modelId: addedId,
        origin: { _tag: "Added", repository: "owner/model-GGUF", commit: "c0ffee" },
        files: [{ path: "model-Q4_K_M.gguf", sizeBytes: 1_000 }],
        projector: projectorFile,
        drafter: { method: { _tag: "DFlash" }, reference: drafterReference, state: { _tag: "NotInstalled" }, updateAvailable: false },
        contextChoice: fixed16k,
        state: { _tag: "NotInstalled" },
      })],
    })
    await run((commands) => commands.listDrafterCandidates({ _tag: "Model", modelId: addedId }, Option.none()))
    await run((commands) => commands.listContextRungs({ _tag: "Model", modelId: addedId }))

    expect(recorded.drafterRequests.at(-1)).toMatchObject({
      _tag: "Candidate",
      candidate: {
        projector: Option.some(projectorFile),
        drafter: Option.some({ reference: drafterReference, method: { _tag: "DFlash" } }),
        context: Option.some(fixed16k),
      },
    })
    expect(recorded.contextRequests.at(-1)).toMatchObject({
      _tag: "Candidate",
      candidate: {
        projector: Option.some(projectorFile),
        drafter: Option.some({ reference: drafterReference, method: { _tag: "DFlash" } }),
        context: Option.some(fixed16k),
      },
    })
  })

  it("threads inspection projector and fixed context inside addHuggingFaceModel", async () => {
    const withProjector = Schema.decodeUnknownSync(CandidateInspection)({
      ...Schema.encodeSync(CandidateInspection)(inspection()),
      projector: projectorFile,
    })
    const fitsAt16k = Schema.decodeUnknownSync(NativeContextCandidatesResponse)({
      nativeLimit: 131_072,
      autoRung: 131_072,
      rungs: [{
        tokens: 16_384,
        isNative: false,
        fits: true,
        memoryBytes: 6 * 1024 ** 3,
        placement: { deviceBytes: 6 * 1024 ** 3, hostBytes: 0, diskBytes: 0, lookupDiskBytes: 0 },
        residency: {
          _tag: "Resident",
          performance: { _tag: "Estimated", samples: [{ contextTokens: 16_384, estimatedTokensPerSecond: 50 }] },
        },
      }],
    })
    const { run, recorded } = harness({
      config: customModelsConfig({ added: {} }),
      inspect: withProjector,
      contexts: fitsAt16k,
    })
    await run((commands) => commands.addHuggingFaceModel({
      repository,
      revision: Option.none(),
      version: Option.some("Q4_K_M"),
      drafter: { _tag: "Auto" },
      context: Option.some(fixed16k),
      force: false,
    }))
    expect(recorded.contextRequests.at(-1)).toMatchObject({
      _tag: "Candidate",
      candidate: { projector: Option.some(projectorFile), drafter: Option.some(candidateDrafter) },
    })
    expect(recorded.drafterRequests.at(-1)).toMatchObject({
      _tag: "Candidate",
      candidate: { projector: Option.some(projectorFile), context: Option.some(fixed16k) },
    })
  })

  it.each([false, true])("checks the fixed context against the pinned drafter before downloading (force=%s)", async (force) => {
    const { run, recorded } = harness({
      config: customModelsConfig({ added: {}, drafters: {} }),
      drafters: [nativeCandidate({ automatic: false })],
      contextsFor: (request) => {
        const drafted = request._tag === "Candidate" && Option.isSome(request.candidate.drafter)
        return Effect.succeed(Schema.decodeUnknownSync(NativeContextCandidatesResponse)({
          nativeLimit: 131_072,
          rungs: [{
            tokens: fixed16k.tokens,
            isNative: false,
            fits: !drafted,
            memoryBytes: drafted ? 9_000 : 8_000,
            ...(drafted ? { shortfallBytes: 500 } : {}),
          }],
        }))
      },
    })
    const { result, config } = await run((commands, models) => Effect.gen(function* () {
      const result = yield* commands.addHuggingFaceModel({
        repository, revision: Option.none(), version: Option.some("Q4_K_M"),
        drafter: { _tag: "Reference", reference: drafterReference }, context: Option.some(fixed16k), force,
      }).pipe(Effect.either)
      return { result, config: yield* models.get }
    }))
    if (force) {
      expect(result).toMatchObject({ _tag: "Right", right: { outcome: "Started" } })
      expect(recorded.started).toEqual([startedTarget(addedId)])
    } else {
      expect(result).toMatchObject({ _tag: "Left", left: {
        _tag: "ModelVersionNotRunnable", verdict: { _tag: "DoesNotFit", deficitBytes: 500 },
      } })
      expect(config.added).toEqual({})
      expect(config.drafters).toEqual({})
      expect(recorded.started).toEqual([])
    }
    expect(recorded.contextRequests.at(-1)).toMatchObject({
      _tag: "Candidate", candidate: { drafter: Option.some(candidateDrafter) },
    })
  })

  it("reports withheldReason when setModelDrafter(Auto) withholds a compatible drafter for DoesNotFit", async () => {
    const { run } = harness({
      drafters: [nativeCandidate({ automatic: false, withheldReason: "DoesNotFit" })],
    })
    const result = await run((commands) => commands.setModelDrafter(foundId, { _tag: "Auto" }))
    expect(result.drafter).toEqual(Option.none())
    expect(result.withheldReason).toBe("DoesNotFit")
  })

  it("reads and updates per-model shared sampling defaults via getModelSampling and setModelSampling", async () => {
    const { run, recorded } = harness()
    const initial = await run((commands) => commands.getModelSampling(foundId))
    expect(Option.isNone(initial.sampling.temperature)).toBe(true)

    const updated = {
      temperature: Option.some(0.65),
      topP: Option.none(),
      topK: Option.some(32),
      minP: Option.none(),
      repetitionPenalty: Option.some(1.12),
      presencePenalty: Option.none(),
      frequencyPenalty: Option.none(),
    }
    const after = await run((commands, models) => Effect.gen(function* () {
      const saved = yield* commands.setModelSampling(foundId, updated)
      const readBack = yield* commands.getModelSampling(foundId)
      return { saved, readBack, config: yield* models.get }
    }))
    expect(after.saved.sampling).toEqual(updated)
    expect(after.readBack.sampling).toEqual(updated)
    expect(after.config.sampling[foundId]).toEqual(updated)
    expect(recorded.pushes).toBeGreaterThanOrEqual(1)
  })
})


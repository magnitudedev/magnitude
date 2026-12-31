import {
  assessmentMetrics,
  candidateDownloadBytes,
  deriveHardwareRoles,
  EMPTY_PERFORMANCE_FILTER,
  EXPLORE_MODEL_SORTS,
  filterAndSortModels,
  formatQuantLabel,
  isExploreModelSort,
  isPerformanceFilterActive,
  quantBitWidth,
  catalogVariantOfName,
  formatStorageSize,
  modelPartName,
  modelVersionNotRunnableMessage,
  noRunnableVersionReason,
  GATED_SEARCH_RESULT_LABEL,
  preselectedDrafterCandidate,
  searchResultUnsupportedMessage,
  unsupportedReasonGroupMessage,
  unsupportedReasonGroups,
  type ExploreModelSort,
  type ModelPerformanceFilter,
  type UnsupportedReasonGroup,
  unsupportedReasonMessages,
  type ServingMemory,
  QUICK_SEARCH_CHECKS,
} from "@magnitudedev/client-common"
import {
  DrafterCandidateSchema,
  HuggingFaceFormModelIdSchema,
  HuggingFaceRepositoryIdSchema,
  LocalModelPartSchema,
  LocalModelSyncOutcomeSchema,
  ModelIdSchema,
  Models,
  ModelSourceUnavailable,
  ModelVersionNotRunnable,
  shellArgument,
  type CandidateInspection,
  type CandidateVersion,
  type ContextChoice,
  type DrafterCandidate,
  type DrafterChoice,
  type DrafterTarget,
  type VisionChoice,
  type HuggingFaceFormModelId,
  type HuggingFaceRecommendedVersion,
  type HuggingFaceSearchResult,
  type LocalModel,
  type LocalModelPart,
  type LocalModelSyncOutcome,
  type ModelId,
  type UnsupportedReason,
  HUGGING_FACE_SEARCH_QUERY_MAXIMUM_BYTES,
} from "@magnitudedev/sdk"
import { Effect, Option, Schema, Stream } from "effect"
import { renderDrafterChoices } from "./drafter-output"
import { catalogProducts, knowsModel, readCatalog, readHardware, resolveExploreGroupModelId, resolveModelId, withClient, type CliModelsClient } from "./inference-client"
import { CandidateInspectionJsonSchema, HuggingFaceSearchResponseJsonSchema } from "./json-schemas"
import { formatContext, formatContextArgument } from "./inference-format"
import {
  absolutePath,
  huggingFaceFileOfModelId,
  ModelCommandError,
  parseContextArgument,
  parseDrafterArgument,
  parseHuggingFaceReference,
  parsePullReference,
  type DrafterArgument,
  type HuggingFaceReference,
  type PullReference,
} from "./model-references"
import { assessmentContext, assessmentPlacement, assessmentSpeed, fitDetailSections } from "./model-format"
import { ensureTrailingNewline, jsonDocument, renderTable, commandEffect, asJson, type JsonOption } from "./output"

const quoted = (value: string) => JSON.stringify(value)

export const formatDownloads = (count: number): string => {
  const compact = (value: number, suffix: string) => `${Number(value.toFixed(value < 10 ? 1 : 0))}${suffix}`
  if (count < 1_000) return String(count)
  if (count < 1_000_000) return compact(count / 1_000, "K")
  return compact(count / 1_000_000, "M")
}

const baseLabel = (result: HuggingFaceSearchResult): string => Option.match(result.base, {
  onNone: () => "—",
  onSome: ({ repository, relation }) => {
    switch (relation) {
      case "Quantized": return `Quant of ${repository}`
      case "Finetune": return `Finetune of ${repository}`
      case "Merge": return `Merge of ${repository}`
      case "Adapter": return `Adapter for ${repository}`
      case "Unknown": return `Based on ${repository}`
    }
  },
})

/**
 * A listed repository with what its check found: the catalog model it is a variant of, why it can't run, and the
 * version it would recommend; its header's architecture and base stand in for what Hugging Face left out. All three are
 * absent when the check couldn't be made.
 */
export interface CheckedSearchResult extends HuggingFaceSearchResult {
  readonly variantOf: Option.Option<HuggingFaceFormModelId>
  readonly unsupported: Option.Option<readonly [UnsupportedReason, ...UnsupportedReason[]]>
  readonly recommended: Option.Option<HuggingFaceRecommendedVersion>
}

export interface SearchView {
  readonly query: string
  readonly response: { readonly results: readonly CheckedSearchResult[]; readonly nextCursor: Option.Option<string> }
  readonly memory: ServingMemory
  readonly options?: { readonly limit: number | undefined; readonly sort: ExploreModelSort; readonly filter: ModelPerformanceFilter }
}

const reasonsLine = (reasons: readonly UnsupportedReason[]) => unsupportedReasonMessages(reasons).join(". ")

export const renderSearch = ({ query, response, memory, options }: SearchView): string => {
  const { limit, sort, filter } = options ?? { limit: undefined, sort: "default", filter: EMPTY_PERFORMANCE_FILTER }
  const supported = response.results.flatMap((result) => Option.isSome(result.unsupported) ? [] : Option.match(result.recommended, {
    onNone: () => [],
    onSome: (recommended) => [{ result, recommended }],
  }))
  const unchecked = response.results.filter((result) => Option.isNone(result.unsupported) && Option.isNone(result.recommended))
  const unsupported = response.results.flatMap((result) => Option.match(result.unsupported, {
    onNone: () => [],
    onSome: (reasons) => [{ result, reasons }],
  }))
  const emptyMessage = isPerformanceFilterActive(filter)
    ? "No models on this page match the selected filters."
    : `No Hugging Face models that run in Magnitude match ${quoted(query)}.`
  const supportedSection = supported.length === 0
    ? [unchecked.length === 0 ? emptyMessage : `Hugging Face models matching ${quoted(query)}`]
    : [
        `Hugging Face models matching ${quoted(query)}`,
        "",
        renderTable(supported, [
          { heading: "MODEL", value: ({ result: { displayName, gated } }) => gated ? `${displayName} · ${GATED_SEARCH_RESULT_LABEL}` : displayName },
          { heading: "BASE MODEL", value: ({ result }) => baseLabel(result) },
          { heading: "QUANT", value: ({ result, recommended }) => formatQuantLabel(recommended.label, Option.some(result.repository)) },
          { heading: "SIZE", value: ({ recommended }) => formatStorageSize(recommended.sizeBytes) },
          { heading: "SPEED", value: ({ recommended }) => assessmentSpeed(Option.some(recommended.assessment)) },
          { heading: "PLACEMENT", value: ({ recommended }) => assessmentPlacement(Option.some(recommended.assessment), memory) },
          { heading: "DOWNLOADS", value: ({ result }) => formatDownloads(result.downloads) },
          { heading: "REPOSITORY", value: ({ result }) => result.repository },
        ]).trimEnd(),
      ]
  const uncheckedSection = unchecked.length === 0 ? [] : [
    "",
    "Not checked in time",
    "",
    renderTable(unchecked, [
      { heading: "MODEL", value: ({ displayName }) => displayName },
      { heading: "BASE MODEL", value: baseLabel },
      { heading: "DOWNLOADS", value: ({ downloads }) => formatDownloads(downloads) },
      { heading: "REPOSITORY", value: ({ repository }) => repository },
    ]).trimEnd(),
  ]
  const unsupportedSection = unsupported.length === 0 ? [] : [
    "",
    "Can't run in Magnitude",
    "",
    renderTable(unsupported, [
      { heading: "MODEL", value: ({ result }) => result.displayName },
      { heading: "ARCHITECTURE", value: ({ result }) => Option.getOrElse(result.architecture, () => "—") },
      { heading: "REASON", value: ({ reasons }) => searchResultUnsupportedMessage(reasons) },
      { heading: "REPOSITORY", value: ({ result }) => result.repository },
    ]).trimEnd(),
  ]
  return ensureTrailingNewline([
    ...supportedSection,
    ...uncheckedSection,
    ...unsupportedSection,
    ...(supported.length + unchecked.length > 0 ? ["", "See every quant: magnitude models show <repository>"] : []),
    ...Option.toArray(Option.map(response.nextCursor, (cursor) => [
      "More results: magnitude models search",
      "--more", shellArgument(cursor, process.platform),
      ...(limit === undefined ? [] : ["--limit", String(limit)]),
      ...(sort === "default" ? [] : ["--sort", sort]),
      ...(filter.fitsOnly ? ["--fits"] : []),
      ...(filter.minSpeed === null ? [] : ["--min-speed", String(filter.minSpeed)]),
      "--", shellArgument(query, process.platform),
    ].join(" "))),
  ].join("\n"))
}

export const searchJson = jsonDocument(HuggingFaceSearchResponseJsonSchema, ({ response }: SearchView) => response)

export const SEARCH_LIMIT_MAXIMUM = 50

const parseSearchLimit = (input: string | undefined) => {
  if (input === undefined) return Effect.succeed(Option.none<number>())
  const limit = Number(input)
  return Number.isSafeInteger(limit) && limit >= 1 && limit <= SEARCH_LIMIT_MAXIMUM
    ? Effect.succeed(Option.some(limit))
    : Effect.fail(new ModelCommandError({ message: `Limit must be an integer from 1 to ${SEARCH_LIMIT_MAXIMUM}` }))
}

const parseSearchSort = (input: string | undefined): Effect.Effect<ExploreModelSort, ModelCommandError> => {
  if (input === undefined) return Effect.succeed("default")
  const normalized = input.trim().toLowerCase()
  return isExploreModelSort(normalized)
    ? Effect.succeed(normalized)
    : Effect.fail(new ModelCommandError({ message: `Sort must be one of: ${EXPLORE_MODEL_SORTS.join(", ")}` }))
}

const parseMinSpeed = (input: string | undefined): Effect.Effect<number | null, ModelCommandError> => {
  if (input === undefined) return Effect.succeed(null)
  const trimmed = input.trim()
  const value = Number(trimmed)
  return trimmed.length > 0 && Number.isFinite(value) && value >= 0
    ? Effect.succeed(value)
    : Effect.fail(new ModelCommandError({ message: "Minimum speed must be a non-negative number (tok/s)" }))
}

const checkedResultMetrics = (result: CheckedSearchResult) => {
  if (Option.isSome(result.unsupported)) return null
  return Option.match(result.recommended, {
    onNone: () => null,
    onSome: (recommended) => assessmentMetrics(recommended.assessment, false, recommended.sizeBytes, result.displayName),
  })
}

/** `result` as its check found it; unchecked when the check failed, and nothing for a repository that holds no model. */
const checkedResult = (client: CliModelsClient, result: HuggingFaceSearchResult) =>
  client.models.checkHuggingFaceRepository({ repository: result.repository, commit: result.commit, architecture: result.architecture, restricted: result.gated || result.private }).pipe(
    Effect.map((check): readonly CheckedSearchResult[] => check._tag === "NotAModel" ? [] : [{
      ...result,
      architecture: Option.orElse(check.architecture, () => result.architecture),
      developer: Option.orElse(check.developer, () => result.developer),
      base: Option.orElse(result.base, () => check.base),
      variantOf: check.variantOf,
      unsupported: check.unsupported,
      recommended: check.recommended,
    }]),
    Effect.orElseSucceed((): readonly CheckedSearchResult[] => [{
      ...result, variantOf: Option.none(), unsupported: Option.none(), recommended: Option.none(),
    }]),
  )

const HUGGING_FACE_SEARCH_FAILED_MESSAGE = "Hugging Face search failed. Check your connection and try again."

/** A page of search results, each checked, `QUICK_SEARCH_CHECKS` at a time: the page prints when every check is done. */
export const readSearch = (
  client: CliModelsClient,
  query: string,
  limit: Option.Option<number>,
  cursor: Option.Option<string>,
  options: { readonly sort?: ExploreModelSort; readonly filter?: ModelPerformanceFilter } = {},
) => Effect.all({
  page: client.models.searchHuggingFaceModels({ query, limit, cursor }).pipe(
    Effect.catchIf(
      (error): error is ModelSourceUnavailable => error instanceof ModelSourceUnavailable && error.reason !== "ServiceUnreachable",
      (error) => Effect.fail(new ModelSourceUnavailable({
        reason: error.reason,
        message: HUGGING_FACE_SEARCH_FAILED_MESSAGE,
        retryable: error.retryable,
      })),
    ),
  ),
  hardware: readHardware(client),
}).pipe(Effect.flatMap(({ page, hardware }) => Effect.forEach(page.results, (result) => checkedResult(client, result), { concurrency: QUICK_SEARCH_CHECKS }).pipe(
  Effect.map((checked): SearchView => {
    const sort = options.sort ?? "default"
    const filter = options.filter ?? EMPTY_PERFORMANCE_FILTER
    const results = filterAndSortModels(checked.flat(), filter, sort, checkedResultMetrics)
    return {
      query,
      response: { results, nextCursor: page.nextCursor },
      memory: deriveHardwareRoles(hardware).servingMemory,
      options: { limit: Option.getOrUndefined(limit), sort, filter },
    }
  }),
)))

export const searchHuggingFace = (
  query: string,
  options: JsonOption & { readonly limit?: string; readonly more?: string; readonly sort?: string; readonly fits?: boolean; readonly minSpeed?: string } = {},
) => commandEffect({
  effect: Effect.gen(function* () {
    const trimmed = query.trim()
    if (trimmed.length === 0) return yield* new ModelCommandError({ message: "Search query must not be empty" })
    if (new TextEncoder().encode(trimmed).length > HUGGING_FACE_SEARCH_QUERY_MAXIMUM_BYTES) {
      return yield* new ModelCommandError({ message: `Search query must be at most ${HUGGING_FACE_SEARCH_QUERY_MAXIMUM_BYTES} bytes` })
    }
    const limit = yield* parseSearchLimit(options.limit)
    const sort = yield* parseSearchSort(options.sort)
    const minSpeed = yield* parseMinSpeed(options.minSpeed)
    const filter: ModelPerformanceFilter = { fitsOnly: options.fits === true, minSpeed }
    const cursor = Option.fromNullable(options.more).pipe(Option.filter((value) => value.length > 0))
    return yield* withClient((client) => readSearch(client, trimmed, limit, cursor, { sort, filter }))
  }),
  render: renderSearch,
  json: asJson(options, searchJson),
})

/** The version a reference selected, or else the recommended one. */
export const chosenVersion = (inspection: CandidateInspection): Option.Option<CandidateVersion> =>
  Option.match(inspection.selectedVersion, {
    onSome: (label) => Option.fromNullable(inspection.versions.find((version) => version.label === label)),
    onNone: () => Option.fromNullable(inspection.versions.find(({ recommended }) => recommended)),
  })

const shortUnsupportedReason = (group: UnsupportedReasonGroup): string => {
  const { reason } = group
  switch (reason._tag) {
    case "WeightTypes": return `${reason.types.map(({ ggmlType }) => ggmlType).join(", ")} weights`
    case "Architecture": return `${reason.architecture} architecture`
    default: return unsupportedReasonGroupMessage(group)
  }
}

const isRunnable = (version: CandidateVersion) =>
  Option.exists(version.assessment, (assessment) => assessment._tag === "Fits")

const isUnassessed = (version: CandidateVersion) => Option.isNone(version.assessment)

/** A version's verdict and marks; a named version is marked selected only when it can run here, as pull would refuse it. */
export const versionVerdict = (version: CandidateVersion, selected: boolean): string => {
  const verdict = Option.match(version.assessment, {
    onNone: () => "Not assessed",
    onSome: (assessment) => {
      switch (assessment._tag) {
        case "Fits": return "Fits"
        case "DoesNotFit": return Option.match(assessment.tightFitContext, {
          onNone: () => "Too large",
          onSome: ({ tokens }) => `Fits at ${formatContext(tokens)}`,
        })
        case "Unsupported": return `Unsupported: ${[...new Set(unsupportedReasonGroups(assessment.reasons).map(shortUnsupportedReason))].join(", ")}`
      }
    },
  })
  const marks = [
    ...(version.recommended ? ["recommended"] : []),
    ...(selected && !version.recommended && isRunnable(version) ? ["selected"] : []),
  ]
  return [
    marks.length > 0 ? `${verdict} (${marks.join(", ")})` : verdict,
    ...(Option.isSome(version.onThisComputer) ? ["already on this computer"] : []),
  ].join(" · ")
}

export interface InspectionView {
  readonly inspection: CandidateInspection
  readonly drafters: readonly DrafterCandidate[]
  readonly models: readonly LocalModel[]
  readonly memory: ServingMemory
}

const variantOfLabel = (models: readonly LocalModel[], variantOf: HuggingFaceFormModelId): string =>
  Option.getOrElse(catalogVariantOfName(models, Option.some(variantOf)), () => variantOf)

const inspectionHeader = (inspection: CandidateInspection, models: readonly LocalModel[]): string[] => {
  const details = [
    ...Option.match(inspection.developer, {
      onNone: () => [],
      onSome: ({ name, country }) => [`${name} (${country})`],
    }),
    ...Option.match(inspection.variantOf, {
      onNone: () => [],
      onSome: (variantOf) => [`Variant of ${variantOfLabel(models, variantOf)}`],
    }),
    ...Option.toArray(inspection.license),
    ...(inspection.source._tag === "HuggingFace" ? [`pinned to ${inspection.source.commit.slice(0, 7)}`] : []),
  ]
  return [
    inspection.displayName,
    ...(details.length > 0 ? [details.join(" · ")] : []),
    ...(inspection.source._tag === "HuggingFace" ? [`https://huggingface.co/${inspection.source.repository}`] : []),
  ]
}

const acquireCommand = (repository: string, version: CandidateVersion, force = false): string =>
  `magnitude models pull ${repository}:${version.label}${force ? " --force" : ""}`

/** The repository a Hugging Face inspection pinned; the CLI inspects nothing else. */
const inspectedRepository = (inspection: CandidateInspection): string =>
  inspection.source._tag === "HuggingFace" ? inspection.source.repository : inspection.displayName

const acquireLine = (inspection: CandidateInspection, version: CandidateVersion): string =>
  `Download: ${acquireCommand(inspectedRepository(inspection), version)}`

/** Why the version a reference named doesn't run here: its own verdict, never a statement about the whole repository. */
const selectedVersionVerdict = (inspection: CandidateInspection, version: CandidateVersion): string =>
  Option.match(version.assessment, {
    onNone: () => `Magnitude couldn't assess ${version.label} on this computer. Download it anyway with: ${acquireCommand(inspectedRepository(inspection), version, true)}`,
    onSome: (assessment) => {
      switch (assessment._tag) {
        case "Fits": return ""
        case "DoesNotFit": {
          const refusal = modelVersionNotRunnableMessage({
            version: version.label,
            verdict: {
              _tag: "DoesNotFit",
              deficitBytes: assessment.deficitBytes,
              tightFitContextTokens: Option.map(assessment.tightFitContext, ({ tokens }) => tokens),
            },
          })
          return Option.match(assessment.tightFitContext, {
            onNone: () => `${refusal} Download it anyway with: ${acquireCommand(inspectedRepository(inspection), version, true)}`,
            onSome: ({ tokens }) => `${refusal} Download with: magnitude models pull ${inspectedRepository(inspection)}:${version.label} --context ${formatContextArgument(tokens)}`,
          })
        }
        case "Unsupported":
          return modelVersionNotRunnableMessage({ version: version.label, verdict: { _tag: "Unsupported", reasons: assessment.reasons } })
      }
    },
  })

export const acquisitionHint = (inspection: CandidateInspection): string => {
  const chosen = chosenVersion(inspection)
  if (Option.isSome(chosen) && isRunnable(chosen.value)) return acquireLine(inspection, chosen.value)
  const recommended = Option.filter(Option.fromNullable(inspection.versions.find(({ recommended }) => recommended)), isRunnable)
  const anyUnassessed = inspection.versions.some(isUnassessed)
  const allUnassessed = inspection.versions.length > 0 && inspection.versions.every(isUnassessed)
  const repository = inspectedRepository(inspection)
  if (Option.isSome(chosen) && Option.isSome(inspection.selectedVersion)) {
    return [
      selectedVersionVerdict(inspection, chosen.value),
      ...Option.match(recommended, {
        onNone: () => inspection.versions.some(isRunnable)
          ? ["Other versions run here; see the table above."]
          : anyUnassessed
            ? isUnassessed(chosen.value)
              ? []
              : ["Magnitude couldn't assess other versions of this model on this computer."]
            : ["No version of this model runs on this computer."],
        onSome: (version) => [`The recommended version is ${version.label}. ${acquireLine(inspection, version)}`],
      }),
    ].join("\n")
  }
  if (inspection.versions.some(isRunnable)) {
    return `Choose a version from the table: magnitude models pull ${repository}:<VERSION>`
  }
  if (anyUnassessed) {
    return `Magnitude couldn't assess ${allUnassessed ? "any version of this model" : "some versions of this model"} on this computer. Download a version anyway with: magnitude models pull ${repository}:<VERSION> --force`
  }
  return ["No version of this model runs on this computer.", ...Option.toArray(noRunnableVersionReason(inspection.versions))].join(" ")
}

/** "Download size: 3.7 GB (model 3.01 GB + projector 670 MB + drafter 685 MB)", omitting parts already here. */
export const downloadSizeLine = (
  inspection: CandidateInspection,
  version: CandidateVersion,
  drafters: readonly DrafterCandidate[],
): string => {
  const download = candidateDownloadBytes(version, inspection.projector, preselectedDrafterCandidate(drafters))
  if (download.totalBytes === 0) return "Download size: nothing to download, it's all on this computer."
  const parts = [
    ["model", download.modelBytes],
    ["projector", download.projectorBytes],
    ["drafter", download.drafterBytes],
  ] as const
  const present = parts.filter(([, bytes]) => bytes > 0)
  const total = `Download size: ${formatStorageSize(download.totalBytes)}`
  return present.length < 2
    ? `${total} (${present[0]![0]})`
    : `${total} (${present.map(([part, bytes]) => `${part} ${formatStorageSize(bytes)}`).join(" + ")})`
}

export const renderInspection = ({ inspection, drafters, models, memory }: InspectionView): string => {
  const header = inspectionHeader(inspection, models)
  if (Option.isSome(inspection.unsupportedArchitecture)) return ensureTrailingNewline([
    ...header,
    "",
    `Magnitude can't run this model: ${reasonsLine(inspection.unsupportedArchitecture.value)}.`,
  ].join("\n"))
  if (inspection.versions.length === 0) return ensureTrailingNewline([
    ...header,
    "",
    "This repository has no GGUF files Magnitude can use.",
  ].join("\n"))
  const chosen = Option.getOrUndefined(chosenVersion(inspection))
  const selectedLabel = Option.getOrUndefined(inspection.selectedVersion)
  const versions = renderTable([...inspection.versions].sort((left, right) => left.sizeBytes - right.sizeBytes), [
    { heading: "VERSION", value: ({ label }) => label },
    { heading: "BITS", value: ({ label }) => Option.match(quantBitWidth(label), { onNone: () => "—", onSome: (bits) => `${bits}-bit` }) },
    { heading: "SIZE", value: ({ sizeBytes }) => formatStorageSize(sizeBytes) },
    { heading: "SPEED", value: ({ assessment }) => assessmentSpeed(assessment) },
    { heading: "CONTEXT", value: ({ assessment }) => assessmentContext(assessment) },
    { heading: "PLACEMENT", value: ({ assessment }) => assessmentPlacement(assessment, memory) },
    { heading: "ON THIS COMPUTER", value: (version) => versionVerdict(version, version.label === selectedLabel) },
  ]).trimEnd()
  const runnable = chosen !== undefined && isRunnable(chosen)
  const drafterSection = !runnable ? [] : [
    "",
    renderDrafterChoices(drafters, Option.map(preselectedDrafterCandidate(drafters), ({ reference }) => reference)),
  ]
  const chosenFit = chosen === undefined ? [] : fitDetailSections(chosen.assessment, memory)
  const chosenSections = chosen === undefined || chosenFit.length === 0
    ? []
    : ["", `How ${chosen.label} runs on this computer`, ...chosenFit]
  return ensureTrailingNewline([
    ...header,
    "",
    versions,
    ...chosenSections,
    ...drafterSection,
    "",
    ...(runnable ? [downloadSizeLine(inspection, chosen, drafters)] : []),
    acquisitionHint(inspection),
  ].join("\n"))
}

export const InspectionJsonSchema = Schema.Struct({
  inspection: CandidateInspectionJsonSchema,
  drafters: Schema.Array(DrafterCandidateSchema),
})

export const inspectionJson = jsonDocument(InspectionJsonSchema, ({ inspection, drafters }: InspectionView) => ({
  inspection,
  drafters,
}))


const candidateDrafterTarget = (
  inspection: CandidateInspection,
  version: CandidateVersion,
  context: Option.Option<ContextChoice> = Option.none(),
): DrafterTarget => ({
  _tag: "Candidate",
  source: inspection.source,
  files: version.files,
  ...(Option.isSome(inspection.projector) ? { projector: inspection.projector.value } : {}),
  ...(Option.isSome(context) && context.value._tag === "Fixed" ? { context: context.value } : {}),
})

const listCandidateDrafters = (client: CliModelsClient, inspection: CandidateInspection) =>
  Option.match(Option.filter(chosenVersion(inspection), isRunnable), {
    onNone: () => Effect.succeed<readonly DrafterCandidate[]>([]),
    onSome: (version) => client.models.listDrafterCandidates({
      target: candidateDrafterTarget(inspection, version),
      other: Option.none(),
    }).pipe(Effect.map(({ candidates }) => candidates)),
  })

/** The candidate inspection's result: the subscription stays open after it, so its first `Inspected` update ends the read. */
const inspectCandidateReference = (client: CliModelsClient, reference: string) =>
  client.models.streamModelCandidateInspection({ reference }).pipe(
    Stream.filterMap((update) => update._tag === "Inspected" ? Option.some(update.inspection) : Option.none()),
    Stream.runHead,
    Effect.flatMap(Option.match({
      onNone: () => Effect.fail(new ModelCommandError({ message: `The inspection of ${reference} ended without a result.` })),
      onSome: Effect.succeed,
    })),
  )

export const readInspection = (client: CliModelsClient, reference: string) => Effect.gen(function* () {
  const [inspection, catalog, hardware] = yield* Effect.all([
    inspectCandidateReference(client, reference),
    readCatalog(client),
    readHardware(client),
  ])
  const drafters = yield* listCandidateDrafters(client, inspection)
  return {
    inspection,
    drafters,
    models: catalogProducts(catalog),
    memory: deriveHardwareRoles(hardware).servingMemory,
  } satisfies InspectionView
})

/** The drafter choice an argument names without asking the service. */
export const drafterChoice = (argument: Exclude<DrafterArgument, { readonly _tag: "Lookup" }>): DrafterChoice => {
  switch (argument._tag) {
    case "Auto": return { _tag: "Auto" }
    case "None": return { _tag: "None" }
    case "Reference": return { _tag: "Reference", reference: argument.reference }
  }
}

const HUB_URL = /^https?:\/\/(?:www\.)?(?:huggingface\.co|hf\.co)\/([^/]+\/[^/]+)\/(?:blob|resolve)\/[^/]+\/(.+)$/i
const HUB_REFERENCE = /^(?:hf:)?([^/@:\s]+\/[^/@:\s]+)(?:@[^:]+)?:(.+)$/i
const HUB_FILE = /^(?:hf:)?([^/@:\s]+\/[^/@:\s]+)\/([^:]+)$/i

const decodeUrlSegment = (value: string): string | undefined => {
  try {
    return decodeURIComponent(value)
  } catch (error) {
    if (!(error instanceof URIError)) throw error
    return undefined
  }
}

/** Whether a typed drafter reference names an already listed candidate: the same Hub file or the same local path. */
export const drafterReferenceMatches = (input: string, reference: DrafterCandidate["reference"]): boolean => {
  const typed = input.trim()
  switch (reference._tag) {
    case "HuggingFace": {
      const hub = HUB_URL.exec(typed) ?? HUB_REFERENCE.exec(typed) ?? HUB_FILE.exec(typed)
      return hub !== null
        && hub[1]!.toLowerCase() === reference.repository.toLowerCase()
        && decodeUrlSegment(hub[2]!) === reference.path
    }
    case "Local":
      return absolutePath(typed) === reference.path
    case "Embedded":
      return false
  }
}

const lookUpDrafter = (
  client: CliModelsClient,
  target: DrafterTarget,
  reference: string,
): Effect.Effect<DrafterChoice, unknown> => client.models.listDrafterCandidates({
  target,
  other: Option.some(reference),
}).pipe(Effect.flatMap(({ candidates, entered }) => {
  // The listed candidate the reference is (the catalog drafter's own file included), else its own row.
  const found = Option.getOrUndefined(entered)
    ?? candidates.find(({ category }) => category === "Other")
    ?? candidates.find((candidate) => drafterReferenceMatches(reference, candidate.reference))
  if (found === undefined) {
    return Effect.fail(new ModelCommandError({ message: `Magnitude couldn't find a drafter at ${reference}` }))
  }
  if (found.verdict._tag === "Rejected") {
    return Effect.fail(new ModelCommandError({
      message: `${reference} can't be used as a drafter for this model: ${reasonsLine(found.verdict.reasons)}.`,
    }))
  }
  return Effect.succeed<DrafterChoice>({ _tag: "Reference", reference: found.reference })
}))

/** Resolves a drafter argument for a target, refusing a looked-up drafter the engine rejects. */
export const resolveDrafterChoice = (
  client: CliModelsClient,
  target: DrafterTarget,
  argument: DrafterArgument,
): Effect.Effect<DrafterChoice, unknown> => argument._tag === "Lookup"
  ? lookUpDrafter(client, target, argument.reference)
  : Effect.succeed(drafterChoice(argument))

const AddedModelSchema = Models.addHuggingFaceModel.successSchema

export const PullResultSchema = Schema.Union(
  Schema.TaggedStruct("Model", {
    modelId: ModelIdSchema,
    outcome: LocalModelSyncOutcomeSchema,
  }),
  Schema.TaggedStruct("Part", {
    modelId: ModelIdSchema,
    part: LocalModelPartSchema,
    started: Schema.Boolean,
  }),
  Schema.TaggedStruct("HuggingFace", {
    repository: HuggingFaceRepositoryIdSchema,
    versionRequested: Schema.Boolean,
    added: AddedModelSchema,
  }),
)
export type PullResult = typeof PullResultSchema.Type

const syncStarted = (modelId: string, outcome: Exclude<LocalModelSyncOutcome, "AlreadyCurrent">): string => {
  const started = {
    Installing: `Downloading ${modelId}`,
    Updating: `Updating ${modelId}`,
    DownloadingDrafter: `Downloading the drafter for ${modelId}`,
  }[outcome]
  return `${started}\nCheck progress: magnitude models show ${modelId}\n`
}

export const renderPull = (result: PullResult): string => {
  if (result._tag === "Model") return result.outcome === "AlreadyCurrent"
    ? `${result.modelId} is already installed and up to date.\n`
    : syncStarted(result.modelId, result.outcome)
  if (result._tag === "Part") {
    const name = modelPartName(result.part).toLowerCase()
    return result.started
      ? `Downloading only the ${name} for ${result.modelId}\nCheck progress: magnitude models show ${result.modelId}\n`
      : `${result.modelId} already has its ${name}. Nothing to download.\n`
  }
  const { added } = result
  const name = `${result.repository}:${added.version}`
  const choice = result.versionRequested ? "" : " (the recommended version)"
  const drafter = `Drafter: ${Option.match(added.drafter, { onNone: () => "none", onSome: ({ name }) => name })}`
  const progress = `Check progress: magnitude models show ${added.modelId}`
  if (added.outcome === "Started") return ensureTrailingNewline([
    `Downloading ${name}${choice}`,
    drafter,
    `Model ID: ${added.modelId}`,
    progress,
  ].join("\n"))
  return ensureTrailingNewline([
    `${name}${choice} is already on this computer. ${added.drafterDownloadStarted ? "Downloading only the drafter." : "Nothing to download."}`,
    drafter,
    `Model ID: ${added.modelId}`,
    added.drafterDownloadStarted ? progress : `Load it: magnitude models load ${added.modelId}`,
  ].join("\n"))
}

export const pullJson = jsonDocument(PullResultSchema, (result: PullResult) => result)

/** A refused version in the CLI's words; one that fits at a smaller context suggests `--context`, otherwise `--force`. */
const versionRefusal = (error: ModelVersionNotRunnable): ModelCommandError => new ModelCommandError({
  message: error.verdict._tag === "DoesNotFit"
    ? Option.match(error.verdict.tightFitContextTokens, {
        onNone: () => `${modelVersionNotRunnableMessage(error)} Download it anyway with: magnitude models pull ${error.reference} --force`,
        onSome: (tokens) => `${modelVersionNotRunnableMessage(error)} Download with: magnitude models pull ${error.reference} --context ${formatContextArgument(tokens)}`,
      })
    : modelVersionNotRunnableMessage(error),
})

const addHuggingFaceModel = (
  client: CliModelsClient,
  input: string,
  reference: HuggingFaceReference,
  drafter: DrafterArgument,
  context: Option.Option<ContextChoice>,
  force: boolean,
  vision: Option.Option<VisionChoice> = Option.none(),
): Effect.Effect<PullResult, unknown> => Effect.gen(function* () {
  const versionRequested = Option.isSome(reference.version) || Option.isSome(reference.file)
  if (Option.isNone(reference.file) && drafter._tag !== "Lookup") {
    const added = yield* client.models.addHuggingFaceModel({
      repository: reference.repository,
      revision: reference.revision,
      version: reference.version,
      drafter: drafterChoice(drafter),
      context,
      vision,
      force,
    })
    return { _tag: "HuggingFace" as const, repository: reference.repository, versionRequested, added }
  }
  const inspection = yield* inspectCandidateReference(client, input)
  if (inspection.source._tag !== "HuggingFace") {
    return yield* new ModelCommandError({ message: `${input} is not a Hugging Face repository.` })
  }
  const version = yield* Option.match(chosenVersion(inspection), {
    onNone: () => Effect.fail(new ModelCommandError({
      message: inspection.versions.some(isUnassessed)
        ? `Magnitude couldn't assess ${reference.repository} on this computer. Name a version to download it anyway: magnitude models pull ${reference.repository}:<VERSION> --force`
        : `No version of ${reference.repository} runs on this computer. See: magnitude models show ${reference.repository}`,
    })),
    onSome: Effect.succeed,
  })
  const candidateTarget = candidateDrafterTarget(inspection, version, context)
  const targetForDrafter = Option.exists(vision, (choice) => choice._tag === "Disabled") && candidateTarget._tag === "Candidate"
    ? (({ projector: _projector, ...rest }) => rest)(candidateTarget)
    : candidateTarget
  const added = yield* client.models.addHuggingFaceModel({
    repository: inspection.source.repository,
    revision: Option.some(inspection.source.commit),
    version: Option.some(version.label),
    drafter: yield* resolveDrafterChoice(client, targetForDrafter, drafter),
    context,
    vision,
    force,
  })
  return { _tag: "HuggingFace" as const, repository: inspection.source.repository, versionRequested, added }
}).pipe(Effect.catchIf(
  (error): error is ModelVersionNotRunnable => error instanceof ModelVersionNotRunnable,
  (error) => Effect.fail(versionRefusal(error)),
))

export const pull = (
  client: CliModelsClient,
  input: string,
  reference: PullReference,
  drafter: DrafterArgument,
  force = false,
  context: Option.Option<ContextChoice> = Option.none(),
  vision: Option.Option<VisionChoice> = Option.none(),
): Effect.Effect<PullResult, unknown> => {
  switch (reference._tag) {
    case "Legacy":
      return resolveModelId(client, reference.alias).pipe(
        Effect.flatMap((modelId) => pull(client, input, { _tag: "Model", modelId }, drafter, force, context, vision)),
      )
    case "ExploreGroup":
      return resolveExploreGroupModelId(client, reference.groupId).pipe(
        Effect.flatMap((modelId) => pull(client, input, { _tag: "Model", modelId }, drafter, force, context, vision)),
      )
    case "Model": {
      const { modelId } = reference
      return Effect.gen(function* () {
        // A Hugging Face model's ID names its file, so one not known locally or in Explore is added from that file.
        const hubFile = huggingFaceFileOfModelId(modelId)
        if (Option.isSome(hubFile) && !(yield* knowsModel(client, modelId))) {
          const [owner, repository, ...path] = hubFile.value.split("/")
          return yield* Option.match(parseHuggingFaceReference(`${owner}/${repository}`), {
            onNone: () => Effect.fail(new ModelCommandError({ message: `Expected a model ID, a Hugging Face link, or owner/repo[:QUANT]: ${input}` })),
            onSome: (hub) => addHuggingFaceModel(client, hubFile.value, { ...hub, file: Option.some(path.join("/")) }, drafter, context, force, vision),
          })
        }
        const { outcome } = yield* client.models.syncLocalModel({
          modelId,
          context,
          vision,
        }).pipe(Effect.catchIf(
          (error): error is ModelVersionNotRunnable =>
            error instanceof ModelVersionNotRunnable && error.verdict._tag === "DoesNotFit" && Option.isSome(error.verdict.tightFitContextTokens),
          (error) => Effect.fail(versionRefusal(error)),
        ))
        return { _tag: "Model" as const, modelId, outcome }
      })
    }
    case "HuggingFace": return addHuggingFaceModel(client, input, reference.reference, drafter, context, force, vision)
  }
}

/** `--only projector|drafter`: the one part to download. */
export const parseModelPart = (value: string): Effect.Effect<LocalModelPart, ModelCommandError> => {
  switch (value.trim().toLowerCase()) {
    case "projector": return Effect.succeed("Projector")
    case "drafter": return Effect.succeed("Drafter")
    default: return Effect.fail(new ModelCommandError({ message: `--only takes projector or drafter, not ${value}.` }))
  }
}

/** Downloads only one part a model lacks, such as the projector its found target came without. */
export const pullPart = (
  client: CliModelsClient,
  modelId: ModelId,
  part: LocalModelPart,
): Effect.Effect<PullResult, unknown> => client.models.downloadModelPart({ modelId, part }).pipe(
  Effect.map(({ started }) => ({ _tag: "Part" as const, modelId, part, started })))

export const pullModel = (
  modelInput: string,
  options: JsonOption & { readonly drafter?: string; readonly context?: string; readonly vision?: boolean; readonly force?: boolean; readonly only?: string } = {},
) => commandEffect({
  effect: Effect.gen(function* () {
    const reference = yield* parsePullReference(modelInput.trim())
    const vision: Option.Option<VisionChoice> = options.vision === false
      ? Option.some({ _tag: "Disabled" as const })
      : Option.none()
    if (options.only !== undefined) {
      const part = yield* parseModelPart(options.only)
      if (reference._tag === "HuggingFace" || options.drafter !== undefined || options.context !== undefined || options.vision === false || options.force === true) {
        return yield* new ModelCommandError({ message: "--only applies only to a model ID, without --drafter, --context, --no-vision, or --force." })
      }
      return yield* withClient((client) => (
        reference._tag === "ExploreGroup"
          ? resolveExploreGroupModelId(client, reference.groupId)
          : resolveModelId(client, modelInput)
      ).pipe(Effect.flatMap((modelId) => pullPart(client, modelId, part))))
    }
    if (reference._tag !== "HuggingFace" && options.drafter !== undefined) {
      const id = reference._tag === "Model"
        ? reference.modelId
        : reference._tag === "Legacy"
          ? reference.alias
          : reference.groupId
      return yield* new ModelCommandError({
        message: `Change this model's drafter with: magnitude models drafter ${id} <auto | none | drafter>`,
      })
    }
    const drafter = yield* parseDrafterArgument(options.drafter ?? "auto")
    const context = options.context === undefined
      ? Option.none<ContextChoice>()
      : Option.some(yield* parseContextArgument(options.context))
    if (reference._tag !== "HuggingFace" && options.force === true) {
      return yield* new ModelCommandError({ message: "--force applies only to models from Hugging Face." })
    }
    return yield* withClient((client) => pull(client, modelInput.trim(), reference, drafter, options.force === true, context, vision))
  }),
  render: renderPull,
  json: asJson(options, pullJson),
})

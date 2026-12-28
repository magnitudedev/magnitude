import {
  deriveHardwareMemoryView,
  deriveHardwareRoles,
  formatLocalInferenceBackend,
  formatLocalModelDisplayName,
  formatMemoryCapacity,
  formatMemorySize,
  formatStorageSize,
  localModelAllocation,
  localModelExpertFacts,
  modelServingFacts,
  orderedHardwareDevices,
  orderedPhysicalMemoryDomains,
  resolveDiscreteGpuPhysicalDeviceId,
  resolveHardwareDevice,
} from "@magnitudedev/client-common"
import {
  CountryCodeSchema,
  LocalModelFamilySchema,
  TARGET_TOKENS_PER_SECOND,
  localModelIntelligence,
  localModelIsRecommended,
  type CountryCode,
  type LocalModelFamily,
  type RecommendedModel,
  type Recommendations,
  type LocalInferenceHardware,
  type LocalModel,
  type MemoryLimitsSettings,
  type ModelCatalogState,
  type StoreMemoryLimit,
} from "@magnitudedev/sdk"
import { normalizeMemoryLimitsConfig, parseMemorySizeBytes } from "@magnitudedev/storage"
import { Effect, Option, Schema } from "effect"
import {
  catalogProducts,
  knowsModel,
  readCatalog,
  readHardware,
  readRecommendations,
  resolveExploreGroupModelId,
  resolveModelId,
  withClient,
} from "./inference-client"
import { describeLocalHardware, formatContext, formatInterconnect } from "./inference-format"
import { inspectionJson, readInspection, renderInspection, type InspectionView } from "./hugging-face-runtime"
import { ExploreModelJsonSchema, LocalInferenceHardwareJsonSchema, LocalModelJsonSchema } from "./json-schemas"
import {
  huggingFaceFileOfModelId,
  ModelCommandError,
  parsePullReference,
} from "./model-references"
import {
  modelDetailResultJson,
  readModelDetail,
  renderModelDetailResult,
  type ModelDetailResult,
} from "./models-status-runtime"
import {
  ensureTrailingNewline,
  jsonDocument,
  renderTable,
  commandEffect,
  asJson,
  type JsonDocument,
  type JsonOption,
} from "./output"
import {
  optional,
  plural,
  residencyState,
  accelerationLabel,
  assessmentContext,
  assessmentPlacement,
  assessmentSpeed,
  assessmentSpeedKnown,
  capabilityLabels,
  modelAssessment,
  modelQuant,
  renderQuantLadder,
  residencyFailureReason,
  residencyLabel,
} from "./model-format"
export * from "./hugging-face-runtime"

/** Runs a command, whether it is an Effect or has already started. */
export const execute = (command: Effect.Effect<void> | Promise<void>): Promise<void> =>
  Effect.isEffect(command) ? Effect.runPromise(command) : command

export * from "./custom-models-runtime"
export * from "./models-status-runtime"

const exploreModels = (catalog: ModelCatalogState): readonly LocalModel[] =>
  catalogProducts(catalog).filter(localModelIsRecommended)

const failedCount = (models: readonly LocalModel[]): number => models.filter((model) =>
  model.servingState._tag === "Failed").length

/** Recommendations wait for each quant's speed measurement, which continues after the model itself is assessed. */
const assessmentNotice = (models: readonly LocalModel[], unmeasured: number): string[] => {
  const failed = failedCount(models)
  return [
    ...(unmeasured > 0 ? [`Measuring ${plural(unmeasured, "more quant")}; recommendations may change.`] : []),
    ...(failed > 0 ? [`Assessment failed for ${plural(failed, "model")}.`] : []),
  ]
}

const parseCountry = (input: string | undefined) => input === undefined
  ? Effect.succeed(Option.none<CountryCode>())
  : Schema.decodeUnknown(CountryCodeSchema)(input.toUpperCase()).pipe(
      Effect.map(Option.some),
      Effect.mapError(() => new ModelCommandError({
        message: "Country must be a two-letter ISO 3166-1 code, such as US",
      })),
    )

export const parseLimit = (input: string, maximum = Number.MAX_SAFE_INTEGER) => {
  const limit = Number(input)
  return Number.isSafeInteger(limit) && limit > 0 && limit <= maximum
    ? Effect.succeed(limit)
    : Effect.fail(new ModelCommandError({
        message: maximum === Number.MAX_SAFE_INTEGER
          ? "Limit must be a positive integer"
          : `Limit must be an integer from 1 to ${maximum}`,
      }))
}

/** A recommended model with its chosen rung and every rung of its ladder. */
export interface RecommendedCatalogModel {
  readonly recommendation: RecommendedModel
  readonly chosen: LocalModel
  readonly rungs: readonly LocalModel[]
}

const intelligenceLabel = (model: LocalModel): string =>
  Option.match(localModelIntelligence(model), { onNone: () => "not rated", onSome: (score) => `${score}%` })

const indent = (text: string, prefix: string): string =>
  text.trimEnd().split("\n").map((line) => `${prefix}${line}`).join("\n")

const renderRecommendation = (hardware: LocalInferenceHardware) => (
  { recommendation, chosen: model, rungs }: RecommendedCatalogModel,
  index: number,
): string => {
  const memory = deriveHardwareRoles(hardware).servingMemory
  const assessment = modelAssessment(model)
  const capabilities = capabilityLabels(model)
  const expertFields = localModelExpertFacts(model, Option.some(hardware))
  const { developer } = recommendation
  return [
    `${index + 1}. ${formatLocalModelDisplayName(model)} - ${developer.name} (${developer.country}) - Intelligence ${intelligenceLabel(model)}`,
    `   ${modelQuant(model)} - ${formatStorageSize(model.storageBytes)} - ${assessmentSpeed(assessment)} - ${assessmentContext(assessment)} context - ${assessmentPlacement(assessment, memory)}`,
    `   Model ID: ${model.modelId}${recommendation.meetsTarget || !assessmentSpeedKnown(assessment) ? "" : ` - below ${TARGET_TOKENS_PER_SECOND} tok/s on this computer`}`,
    ...(expertFields.length > 0 ? [`   ${expertFields.map(([label, value]) => `${label} ${value}`).join(" - ")}`] : []),
    `   Acceleration ${accelerationLabel(model)}${capabilities.length > 0 ? ` - ${capabilities.join(", ")}` : ""}`,
    indent(renderQuantLadder(rungs, Option.some(model.modelId), memory), "   "),
  ].join("\n")
}

export const HUGGING_FACE_HINT =
  "Looking for a specific version, finetune, or uncensored model? magnitude models search \"<model name>\""

export interface RecommendationsView {
  readonly catalog: ModelCatalogState
  readonly models: readonly LocalModel[]
  readonly hardware: LocalInferenceHardware
  readonly developerCountry: Option.Option<CountryCode>
  readonly recommended: readonly RecommendedCatalogModel[]
  readonly unmeasured: number
}

export const RecommendationsJsonSchema = Schema.Struct({
  initializing: Schema.Boolean,
  developerCountry: optional(Schema.String),
  models: Schema.Array(Schema.Struct({
    base: Schema.String,
    rungs: Schema.Array(Schema.String),
    meetsTarget: Schema.Boolean,
    model: ExploreModelJsonSchema,
  })),
})

export const recommendationsJson = jsonDocument(RecommendationsJsonSchema, (view: RecommendationsView) => ({
  initializing: view.catalog._tag === "Initializing",
  developerCountry: view.developerCountry,
  models: view.recommended.map(({ recommendation, chosen }) => ({
    base: recommendation.base,
    rungs: recommendation.rungs,
    meetsTarget: recommendation.meetsTarget,
    model: chosen,
  })),
}))

/** The recommendations with a chosen rung, in order, each with its chosen model and its ladder's. */
export const recommendedCatalogModels = (
  recommendations: Recommendations,
  models: readonly LocalModel[],
  limit: number,
): readonly RecommendedCatalogModel[] => {
  const byId = new Map(models.map((model) => [model.modelId as string, model] as const))
  return recommendations.models.flatMap((recommendation) => Option.match(
    Option.flatMap(recommendation.chosen, (id) => Option.fromNullable(byId.get(id))), {
      onNone: () => [],
      onSome: (chosen) => [{
        recommendation,
        chosen,
        rungs: recommendation.rungs.flatMap((id) => Option.toArray(Option.fromNullable(byId.get(id)))),
      }],
    })).slice(0, limit)
}

export const showRecommendations = (
  countryInput: string | undefined,
  limitInput: string,
  options: JsonOption = {},
) => commandEffect({
  effect: Effect.all([parseCountry(countryInput), parseLimit(limitInput)]).pipe(
    Effect.flatMap(([developerCountry, limit]) => withClient((client) => Effect.gen(function* () {
      const [catalog, hardware, recommendations] = yield* Effect.all([
        readCatalog(client),
        readHardware(client),
        readRecommendations(client, developerCountry),
      ])
      const models = exploreModels(catalog)
      return {
        catalog,
        models,
        hardware,
        developerCountry,
        recommended: recommendedCatalogModels(recommendations, models, limit),
        unmeasured: recommendations.rungs - recommendations.measured,
      }
    }))),
  ),
  render: renderRecommendations,
  json: asJson(options, recommendationsJson),
})

const catalogWarnings = (catalog: ModelCatalogState): string[] => catalog._tag === "Initializing"
  ? []
  : [...new Set(catalog.failures.map(({ message }) => message.trim()).filter(Boolean))].map((message) => `Model warning: ${message}`)

export function renderRecommendations({
  catalog,
  models,
  hardware,
  developerCountry,
  recommended,
  unmeasured,
}: RecommendationsView): string {
  if (catalog._tag === "Initializing") return "Magnitude is still preparing its recommendations.\n"
  const system = describeLocalHardware(hardware).system.name
  const notice = [...assessmentNotice(models, unmeasured), ...catalogWarnings(catalog)]
  const scope = Option.match(developerCountry, { onNone: () => "", onSome: (country) => ` from ${country} developers` })
  if (recommended.length === 0) return ensureTrailingNewline([
    unmeasured > 0
      ? `Magnitude is still measuring how models${scope} run on this computer.`
      : `No models${scope} run on this computer.`,
    ...notice,
    "",
    HUGGING_FACE_HINT,
  ].join("\n"))
  const hardwareMemory = hardware.unifiedGpuCapacityBytes !== undefined
    && hardware.unifiedGpuCapacityBytes < hardware.totalSystemMemoryBytes
    ? `${formatMemoryCapacity(hardware.totalSystemMemoryBytes)} (${formatMemoryCapacity(hardware.unifiedGpuCapacityBytes)} GPU)`
    : formatMemoryCapacity(hardware.totalSystemMemoryBytes)
  return ensureTrailingNewline([
    `Recommended for this computer${scope}`,
    `${system} - ${hardwareMemory}`,
    "",
    recommended.map(renderRecommendation(hardware)).join("\n\n"),
    ...(notice.length > 0 ? ["", ...notice] : []),
    "",
    "* the quant chosen for this computer. Speeds are estimates in a long agent conversation.",
    "Learn more: magnitude docs recommendations",
    HUGGING_FACE_HINT,
  ].join("\n"))
}

const familyStatus = (status: LocalModelFamily["status"]): string => status === "ComingSoon" ? "Coming soon" : "Supported"

export const renderFamilies = (families: readonly LocalModelFamily[]): string => families.length === 0
  ? "Magnitude lists no model families.\n"
  : ensureTrailingNewline([
      "Model families Magnitude runs; their finetunes run too",
      "",
      renderTable(families, [
        { heading: "FAMILY", value: ({ name }) => name },
        { heading: "DEVELOPER", value: ({ developer }) => developer.name },
        { heading: "COUNTRY", value: ({ developer }) => developer.country },
        { heading: "ARCHITECTURES", value: ({ architectures }) => architectures.join(", ") },
        { heading: "STATUS", value: ({ status }) => familyStatus(status) },
      ]).trimEnd(),
    ].join("\n"))

export const FamiliesJsonSchema = Schema.Struct({ families: Schema.Array(LocalModelFamilySchema) })

export const familiesJson = jsonDocument(FamiliesJsonSchema, (families: readonly LocalModelFamily[]) => ({ families }))

export const showFamilies = (options: JsonOption = {}) => commandEffect({
  effect: withClient((client) => readRecommendations(client, Option.none())).pipe(Effect.map(({ families }) => families)),
  render: renderFamilies,
  json: asJson(options, familiesJson),
})

/** What `models show` names: a model by ID, or a Hugging Face repository to inspect. */
export type ShowResult =
  | { readonly _tag: "Model"; readonly result: ModelDetailResult }
  | { readonly _tag: "Repository"; readonly view: InspectionView }

export const showResultJson: JsonDocument<ShowResult> = {
  encode: (result) => result._tag === "Model"
    ? modelDetailResultJson.encode(result.result)
    : inspectionJson.encode(result.view),
}

export const renderShowResult = (result: ShowResult): string => result._tag === "Model"
  ? renderModelDetailResult(result.result)
  : renderInspection(result.view)

export const showModel = (input: string, options: JsonOption = {}) => commandEffect({
  effect: Effect.gen(function* () {
    const reference = input.trim()
    const parsed = yield* parsePullReference(reference)
    switch (parsed._tag) {
      case "Model":
      case "Legacy":
        return yield* withClient((client) => Effect.gen(function* () {
          const modelId = yield* resolveModelId(client, reference)
          // A Hugging Face model's ID names its file, so one not on this computer is shown as that file in its repository.
          const hubFile = huggingFaceFileOfModelId(modelId)
          if (Option.isSome(hubFile) && !(yield* knowsModel(client, modelId))) {
            return { _tag: "Repository" as const, view: yield* readInspection(client, hubFile.value) }
          }
          return { _tag: "Model" as const, result: yield* readModelDetail(client, modelId) }
        }))
      case "ExploreGroup":
        return yield* withClient((client) => resolveExploreGroupModelId(client, parsed.groupId).pipe(
          Effect.flatMap((modelId) => readModelDetail(client, modelId)),
          Effect.map((result) => ({ _tag: "Model" as const, result })),
        ))
      case "HuggingFace":
        return { _tag: "Repository" as const, view: yield* withClient((client) => readInspection(client, reference)) }
    }
  }),
  render: renderShowResult,
  json: asJson(options, showResultJson),
})

const activePlan = (model: LocalModel) => {
  const residency = residencyState(model)
  if (residency?._tag === "Loading") return residency.plannedAllocation
  if (residency?._tag === "Stopping" && residency.allocation._tag === "Planned") {
    return residency.allocation.allocation
  }
  return Option.none()
}

export interface HardwareView {
  readonly hardware: LocalInferenceHardware
  readonly models: readonly LocalModel[]
}

const currentModel = (models: readonly LocalModel[]) => models.find((model) => {
  const state = residencyState(model)?._tag
  return state === "Requested" || state === "Loading" || state === "Ready" || state === "Stopping"
})

const currentModelPlacementLine = (model: LocalModel, hardware: LocalInferenceHardware): string | null => {
  const residency = residencyState(model)
  if (residency?._tag !== "Ready") return null
  const discreteCount = hardware.memoryDomains.filter((d) => d.kind === "PhysicalDevice").length
  if (discreteCount < 2) return null
  const mesh = residency.mesh
  const activeCount = residency.devices?.length ?? mesh?.gpuCount ?? 1
  if (activeCount > 1) {
    const parts = [`Across ${activeCount} GPUs`]
    if (mesh && mesh.splitPercents.length === activeCount) {
      parts.push(`${mesh.splitPercents.map((p) => `${p}%`).join(" / ")} split`)
    }
    const link = formatInterconnect(mesh?.interconnect ?? hardware.interconnect)
    if (link !== null) parts.push(link)
    return `  Placement: ${parts.join(" · ")}`
  }
  const suffix = mesh?.singleGpuReason ? ` (${mesh.singleGpuReason})` : ""
  return `  Placement: GPU 1 of ${discreteCount}${suffix}`
}

export const renderHardware = ({ hardware, models }: HardwareView): string => {
  const presentation = describeLocalHardware(hardware)
  const current = currentModel(models)
  const allocation = current === undefined ? Option.none() : localModelAllocation(current)
  const plan = current === undefined ? Option.none() : activePlan(current)
  const memory = deriveHardwareMemoryView(hardware, allocation)
  const placementLine = current === undefined ? null : currentModelPlacementLine(current, hardware)
  const sections = [
    presentation.system.name,
    `  ${presentation.system.details.join("\n  ")}`,
    ...presentation.accelerators.flatMap((accelerator) => ["", accelerator.name, `  ${accelerator.details}`]),
    "",
    "Memory",
    ...memory.domains.flatMap((domain) => {
      const hasModelBreakdown = domain.status !== "inconsistent"
        && domain.weightsBytes !== null
        && domain.kvCacheBytes !== null
        && domain.overheadBytes !== null
        && domain.systemAndAppsBytes !== null
        && domain.weightsBytes + domain.kvCacheBytes + domain.overheadBytes > 0
      const limitSummary = formatStoreLimit(domain.configuredLimit)
      return [
        `  ${domain.label}`,
        ...(domain.usedBytes === null || domain.freeBytes === null ? [
          ...(limitSummary !== null ? [`  Limit         ${limitSummary} (of ${formatMemoryCapacity(domain.totalBytes)})`] : []),
          `  ${domain.notice ?? "Current memory usage is unavailable."}`,
        ] : [
          `  ${formatMemoryCapacity(domain.usedBytes)} / ${formatMemoryCapacity(domain.totalBytes)} used`,
          ...(limitSummary !== null ? [`  Limit         ${limitSummary}`] : []),
          ...(domain.status === "inconsistent" && domain.notice !== null ? [`  ${domain.notice}`] : []),
          ...(hasModelBreakdown ? [
            `  Weights       ${formatMemoryCapacity(domain.weightsBytes)}`,
            `  Context       ${formatMemoryCapacity(domain.kvCacheBytes)}`,
            `  Overhead      ${formatMemoryCapacity(domain.overheadBytes)}`,
            `  System & apps ${formatMemoryCapacity(domain.systemAndAppsBytes)}`,
          ] : []),
          `  Free          ${formatMemoryCapacity(domain.freeBytes)}`,
        ]),
      ]
    }),
    "",
    "Current model",
    ...(current === undefined ? ["  None"] : [
      `  ${formatLocalModelDisplayName(current)} - ${residencyLabel(current)}`,
      ...(placementLine !== null ? [placementLine] : []),
      ...Option.match(residencyFailureReason(current), { onNone: () => [], onSome: (reason) => [`  Reason: ${reason}`] }),
      ...Option.match(allocation, {
        onSome: (value) => [`  Context ${formatContext(value.contextWindowTokens)}`],
        onNone: () => Option.match(plan, {
          onNone: () => [],
          onSome: (value) => [`  Context ${formatContext(value.contextWindowTokens)} - Device ${formatLocalInferenceBackend(value.device.backend)}`],
        }),
      }),
      ...Option.match(allocation, { onNone: () => [], onSome: (value) => modelServingFacts(value, Option.some(hardware)) })
        .map(([label, value]) => `  ${label}: ${value}`),
    ]),
  ]
  return ensureTrailingNewline(sections.join("\n"))
}

export const HardwareJsonSchema = Schema.Struct({
  hardware: LocalInferenceHardwareJsonSchema,
  currentModel: optional(LocalModelJsonSchema),
})

export const hardwareJson = jsonDocument(HardwareJsonSchema, ({ hardware, models }: HardwareView) => ({
  hardware,
  currentModel: Option.fromNullable(currentModel(models)),
}))

export const showHardware = (options: JsonOption = {}) => commandEffect({
  effect: withClient((client) => Effect.all({
    hardware: readHardware(client),
    catalog: readCatalog(client),
  })).pipe(Effect.map(({ hardware, catalog }) => ({ hardware, models: catalogProducts(catalog) }))),
  render: renderHardware,
  json: asJson(options, hardwareJson),
})

export interface DeviceEntryView {
  readonly index: number
  readonly name: string
  readonly vramBytes: number | null
  readonly backend: string
  readonly active: boolean
  readonly deviceId: string
}

export interface DevicesView {
  readonly mode: "automatic" | "custom"
  readonly interconnect: string | null
  readonly devices: readonly DeviceEntryView[]
}

export const devicesViewFromHardware = (hardware: LocalInferenceHardware): DevicesView => {
  const devices: DeviceEntryView[] = orderedHardwareDevices(hardware).map((device) => ({
    index: device.index,
    name: device.accelerator.name.trim() || "GPU",
    vramBytes: Option.getOrNull(device.dedicatedMemoryBytes),
    backend: device.primaryExecutor ? formatLocalInferenceBackend(device.primaryExecutor.backend) : "Unknown",
    active: device.active,
    deviceId: device.deviceId ?? "",
  }))
  return {
    mode: hardware.deviceSelectionMode ?? "automatic",
    interconnect: formatInterconnect(hardware.interconnect),
    devices,
  }
}

export const renderDevices = (view: DevicesView): string => {
  if (view.devices.length === 0) {
    return "No devices detected on this computer.\n"
  }
  const activeCount = view.devices.filter((d) => d.active).length
  const headerParts = [
    `Mode: ${view.mode}`,
    `${activeCount} of ${view.devices.length} active`,
    ...(activeCount > 1 && view.interconnect !== null ? [`Interconnect: ${view.interconnect}`] : []),
  ]
  return ensureTrailingNewline([
    headerParts.join(" · "),
    "",
    renderTable(view.devices, [
      { heading: "DEVICE", value: (device) => String(device.index) },
      { heading: "NAME", value: (device) => device.name },
      { heading: "MEMORY", value: (device) => device.vramBytes === null ? "Unified" : formatMemoryCapacity(device.vramBytes) },
      { heading: "BACKEND", value: (device) => device.backend },
      { heading: "STATUS", value: (device) => device.active ? "Active" : "Inactive" },
    ]).trimEnd(),
  ].join("\n"))
}

export const DevicesJsonSchema = Schema.Struct({
  mode: Schema.Literal("automatic", "custom"),
  interconnect: Schema.NullOr(Schema.String),
  devices: Schema.Array(Schema.Struct({
    index: Schema.Int,
    name: Schema.String,
    vramBytes: Schema.NullOr(Schema.Int),
    backend: Schema.String,
    active: Schema.Boolean,
  })),
})

export const devicesJson = jsonDocument(DevicesJsonSchema, (view: DevicesView) => ({
  mode: view.mode,
  interconnect: view.interconnect,
  devices: view.devices.map(({ index, name, vramBytes, backend, active }) => ({
    index,
    name,
    vramBytes,
    backend,
    active,
  })),
}))

export const listDevices = (options: JsonOption = {}) => commandEffect({
  effect: withClient((client) => readHardware(client)).pipe(Effect.map(devicesViewFromHardware)),
  render: renderDevices,
  json: asJson(options, devicesJson),
})

export const setDevices = (targets: readonly string[], options: JsonOption = {}) => commandEffect({
  effect: withClient((client) => Effect.gen(function* () {
    const tokens = targets
      .flatMap((token) => token.split(","))
      .map((token) => token.trim())
      .filter((token) => token.length > 0)
    if (tokens.length === 0) {
      return yield* new ModelCommandError({ message: "Specify 'auto' or one or more device numbers (for example: magnitude devices set 1 2)." })
    }
    const configuration = client.configuration
    if (!configuration) {
      return yield* new ModelCommandError({ message: "Device configuration is not available on this connection." })
    }
    const isAuto = tokens.length === 1 && (tokens[0]!.toLowerCase() === "auto" || tokens[0]!.toLowerCase() === "automatic")
    if (isAuto) {
      yield* configuration.setGpuDevices({ mode: "automatic", deviceIds: [] }).pipe(
        Effect.mapError((error) => new ModelCommandError({
          message: error instanceof Error ? error.message : String(error),
        })),
      )
    } else {
      const hardware = yield* readHardware(client)
      const current = orderedHardwareDevices(hardware)
      const deviceIds: string[] = []
      for (const token of tokens) {
        const match = Option.getOrUndefined(resolveHardwareDevice(hardware, token))
        if (!match || !match.deviceId) {
          return yield* new ModelCommandError({
            message: current.length === 0
              ? `Unknown device '${token}'. No devices detected on this computer.`
              : `Unknown device '${token}'. Run 'magnitude devices list' to see available devices (1-${current.length}).`,
          })
        }
        if (!deviceIds.includes(match.deviceId)) {
          deviceIds.push(match.deviceId)
        }
      }
      yield* configuration.setGpuDevices({ mode: "custom", deviceIds }).pipe(
        Effect.mapError((error) => new ModelCommandError({
          message: error instanceof Error ? error.message : String(error),
        })),
      )
    }
    const updated = yield* readHardware(client)
    return devicesViewFromHardware(updated)
  })),
  render: renderDevices,
  json: asJson(options, devicesJson),
})

const hasStoreLimit = (limit: StoreMemoryLimit | undefined): boolean =>
  limit !== undefined
  && (limit.maxBytes !== undefined || (limit.reserveBytes !== undefined && limit.reserveBytes > 0))

const formatStoreLimit = (limit: StoreMemoryLimit | undefined): string | null => {
  if (!limit) return null
  const parts: string[] = []
  if (limit.maxBytes !== undefined) parts.push(`max ${formatMemoryCapacity(limit.maxBytes)}`)
  if (limit.reserveBytes !== undefined && limit.reserveBytes > 0) {
    parts.push(`reserve ${formatMemoryCapacity(limit.reserveBytes)}`)
  }
  return parts.length > 0 ? parts.join(", ") : null
}

export const MemoryLimitSourceSchema = Schema.Literal("auto", "custom", "vram", "device")
export type MemoryLimitSource = typeof MemoryLimitSourceSchema.Type

const deriveMemoryLimitSource = (
  kind: "UnifiedMemory" | "System" | "PhysicalDevice",
  physicalDeviceId: string | undefined,
  limits: MemoryLimitsSettings,
  isCustom: boolean,
): MemoryLimitSource => {
  if (!isCustom) return "auto"
  if (kind !== "PhysicalDevice") return "custom"
  if (physicalDeviceId !== undefined && hasStoreLimit(limits.devices?.[physicalDeviceId])) {
    return "device"
  }
  return "vram"
}

const formatMemoryLimitSource = (source: MemoryLimitSource): string => {
  switch (source) {
    case "auto": return "Auto"
    case "custom": return "Custom"
    case "vram": return "VRAM default"
    case "device": return "Device override"
  }
}

export interface MemoryLimitRowView {
  readonly pool: string
  readonly kind: "UnifiedMemory" | "System" | "PhysicalDevice"
  readonly physicalBytes: number
  readonly effectiveBytes: number
  readonly maxBytes: number | null
  readonly reserveBytes: number | null
  readonly mode: "automatic" | "custom"
  readonly source: MemoryLimitSource
  readonly deviceIndex?: number
  readonly physicalDeviceId?: string
}

export interface MemoryLimitsView {
  readonly mode: "automatic" | "custom"
  readonly limits: MemoryLimitsSettings
  readonly pools: readonly MemoryLimitRowView[]
}

export const memoryLimitsViewFromState = (
  hardware: LocalInferenceHardware,
  limits: MemoryLimitsSettings,
): MemoryLimitsView => {
  const memory = deriveHardwareMemoryView(hardware, Option.none())
  const physicalByDomainId = new Map(
    orderedPhysicalMemoryDomains(hardware).map((entry) => [entry.domain.memoryDomainId, entry] as const),
  )
  const pools: MemoryLimitRowView[] = memory.domains.map((domain) => {
    const physical = physicalByDomainId.get(domain.id)
    const physicalDeviceId = physical?.physicalDeviceId ? (physical.physicalDeviceId as string) : undefined
    const configured = domain.configuredLimit
    const maxBytes = configured?.maxBytes ?? null
    const reserveBytes = configured?.reserveBytes !== undefined && configured.reserveBytes > 0
      ? configured.reserveBytes
      : null
    const isCustom = maxBytes !== null || reserveBytes !== null
    const source = deriveMemoryLimitSource(domain.kind, physicalDeviceId, limits, isCustom)
    return {
      pool: domain.label,
      kind: domain.kind,
      physicalBytes: domain.totalBytes,
      effectiveBytes: domain.allocationCapacityBytes ?? domain.totalBytes,
      maxBytes,
      reserveBytes,
      mode: isCustom ? "custom" : "automatic",
      source,
      ...(physical !== undefined ? { deviceIndex: physical.index } : {}),
      ...(physicalDeviceId !== undefined ? { physicalDeviceId } : {}),
    }
  })
  const hasAny = hasStoreLimit(limits.host)
    || hasStoreLimit(limits.vram)
    || Object.values(limits.devices ?? {}).some(hasStoreLimit)
    || pools.some((row) => row.mode === "custom")
  return {
    mode: hasAny ? "custom" : "automatic",
    limits,
    pools,
  }
}

const memoryLimitsFooterNotes = (view: MemoryLimitsView): readonly string[] => {
  const notes: string[] = []
  const vramSummary = formatStoreLimit(view.limits.vram)
  if (vramSummary !== null) {
    const physicalPools = view.pools.filter((row) => row.kind === "PhysicalDevice")
    if (physicalPools.length === 0) {
      const clearFlags = [
        ...(view.limits.vram?.maxBytes !== undefined ? ["--vram-max auto"] : []),
        ...(view.limits.vram?.reserveBytes !== undefined && view.limits.vram.reserveBytes > 0
          ? ["--vram-reserve auto"]
          : []),
      ].join(" ")
      notes.push(
        `Global VRAM default: ${vramSummary} (applies to discrete GPUs only; none detected — run 'magnitude memory set ${clearFlags}' to clear)`,
      )
    } else {
      const overriddenGpus = physicalPools.filter((row) => row.source === "device")
      if (overriddenGpus.length === 1) {
        const gpu = overriddenGpus[0]!
        const gpuLabel = gpu.deviceIndex !== undefined ? `GPU ${gpu.deviceIndex}` : gpu.pool
        const target = gpu.deviceIndex !== undefined ? String(gpu.deviceIndex) : gpu.physicalDeviceId
        notes.push(
          target !== undefined
            ? `Global VRAM default: ${vramSummary} (overridden on ${gpuLabel} — run 'magnitude memory reset --device ${target}' to inherit)`
            : `Global VRAM default: ${vramSummary} (overridden on ${gpuLabel})`,
        )
      } else if (overriddenGpus.length > 1) {
        const allIndexed = overriddenGpus.every((gpu) => gpu.deviceIndex !== undefined)
        const gpuList = allIndexed
          ? `GPUs ${overriddenGpus.map((gpu) => gpu.deviceIndex).join(", ")}`
          : overriddenGpus.map((gpu) => (gpu.deviceIndex !== undefined ? `GPU ${gpu.deviceIndex}` : gpu.pool)).join(", ")
        const placeholder = allIndexed ? "<n>" : "<device>"
        notes.push(
          `Global VRAM default: ${vramSummary} (overridden on ${gpuList} — run 'magnitude memory reset --device ${placeholder}' to inherit)`,
        )
      }
    }
  }

  const detectedPhysicalIds = new Set(
    view.pools.flatMap((row) => (row.physicalDeviceId !== undefined ? [row.physicalDeviceId] : [])),
  )
  const unmatchedDevices = Object.entries(view.limits.devices ?? {})
    .filter(([physicalId, limit]) => hasStoreLimit(limit) && !detectedPhysicalIds.has(physicalId))
  if (unmatchedDevices.length === 1) {
    const [physicalId, limit] = unmatchedDevices[0]!
    notes.push(
      `Unused device override: ${physicalId} (${formatStoreLimit(limit)}; GPU not currently detected — run 'magnitude memory reset --device ${physicalId}' to remove)`,
    )
  } else if (unmatchedDevices.length > 1) {
    const entries = unmatchedDevices
      .map(([physicalId, limit]) => `${physicalId} (${formatStoreLimit(limit)})`)
      .join(", ")
    notes.push(
      `Unused device overrides for GPUs not currently detected: ${entries} — run 'magnitude memory reset --device <id>' to remove`,
    )
  }
  return notes
}

export const renderMemoryLimits = (view: MemoryLimitsView): string => {
  const notes = memoryLimitsFooterNotes(view)
  const lines = [
    `Memory limits: ${view.mode === "custom" ? "Custom" : "Automatic"}`,
    "",
    renderTable(view.pools, [
      { heading: "POOL", value: (row) => row.pool },
      { heading: "PHYSICAL", value: (row) => formatMemoryCapacity(row.physicalBytes) },
      { heading: "EFFECTIVE", value: (row) => formatMemoryCapacity(row.effectiveBytes) },
      { heading: "MAX LIMIT", value: (row) => row.maxBytes === null ? "Auto" : formatMemoryCapacity(row.maxBytes) },
      { heading: "RESERVE", value: (row) => row.reserveBytes === null ? "Auto" : formatMemoryCapacity(row.reserveBytes) },
      { heading: "SOURCE", value: (row) => formatMemoryLimitSource(row.source) },
    ]).trimEnd(),
    ...(notes.length > 0 ? ["", ...notes] : []),
  ]
  return ensureTrailingNewline(lines.join("\n"))
}

const StoreMemoryLimitJsonSchema = Schema.Struct({
  maxBytes: Schema.optional(Schema.Int),
  reserveBytes: Schema.optional(Schema.Int),
})

export const MemoryLimitsJsonSchema = Schema.Struct({
  mode: Schema.Literal("automatic", "custom"),
  limits: Schema.Struct({
    host: Schema.optional(StoreMemoryLimitJsonSchema),
    vram: Schema.optional(StoreMemoryLimitJsonSchema),
    devices: Schema.optional(Schema.Record({ key: Schema.String, value: StoreMemoryLimitJsonSchema })),
  }),
  pools: Schema.Array(Schema.Struct({
    pool: Schema.String,
    kind: Schema.Literal("UnifiedMemory", "System", "PhysicalDevice"),
    physicalBytes: Schema.Int,
    effectiveBytes: Schema.Int,
    maxBytes: Schema.NullOr(Schema.Int),
    reserveBytes: Schema.NullOr(Schema.Int),
    mode: Schema.Literal("automatic", "custom"),
    source: MemoryLimitSourceSchema,
  })),
})

export const memoryLimitsJson = jsonDocument(MemoryLimitsJsonSchema, (view: MemoryLimitsView) => ({
  mode: view.mode,
  limits: view.limits,
  pools: view.pools.map(({ pool, kind, physicalBytes, effectiveBytes, maxBytes, reserveBytes, mode, source }) => ({
    pool,
    kind,
    physicalBytes,
    effectiveBytes,
    maxBytes,
    reserveBytes,
    mode,
    source,
  })),
}))

const parseLimitFlagValue = (
  flag: string,
  raw: string,
): Effect.Effect<number | null, ModelCommandError> => {
  const trimmed = raw.trim()
  const lower = trimmed.toLowerCase()
  if (lower === "auto" || lower === "automatic" || lower === "none" || lower === "reset") {
    return Effect.succeed(null)
  }
  const parsed = parseMemorySizeBytes(trimmed)
  if (Option.isNone(parsed)) {
    return Effect.fail(new ModelCommandError({
      message: `Invalid size for ${flag}: '${raw}'. Use a size such as 44G, 16GiB, 512M, or 'auto'.`,
    }))
  }
  return Effect.succeed(parsed.value)
}

const mergeStoreLimitField = (
  current: StoreMemoryLimit | undefined,
  field: "maxBytes" | "reserveBytes",
  value: number | null | undefined,
): StoreMemoryLimit | undefined => {
  if (value === undefined) return current
  const next: { maxBytes?: number; reserveBytes?: number } = { ...(current ?? {}) }
  if (value === null || (field === "reserveBytes" && value === 0)) {
    delete next[field]
  } else {
    next[field] = value
  }
  return next.maxBytes === undefined && next.reserveBytes === undefined ? undefined : next
}

export interface SetMemoryLimitsOptions extends JsonOption {
  readonly ramMax?: string
  readonly ramReserve?: string
  readonly vramMax?: string
  readonly vramReserve?: string
  readonly device?: string
}

export interface ResetMemoryLimitsOptions extends JsonOption {
  readonly device?: string
}

const resolveMemoryLimitDevice = (
  hardware: LocalInferenceHardware,
  rawDevice: string,
  configuredDeviceIds?: Readonly<Record<string, StoreMemoryLimit>>,
): Effect.Effect<string, ModelCommandError> => {
  const token = rawDevice.trim()
  const targetPhysicalId = Option.getOrUndefined(resolveDiscreteGpuPhysicalDeviceId(hardware, token))
  if (targetPhysicalId) return Effect.succeed(targetPhysicalId)
  if (configuredDeviceIds !== undefined && Object.prototype.hasOwnProperty.call(configuredDeviceIds, token)) {
    return Effect.succeed(token)
  }
  const discreteCount = orderedPhysicalMemoryDomains(hardware).length
  return Effect.fail(new ModelCommandError({
    message: discreteCount === 0
      ? `Unknown GPU device '${token}'. No discrete GPU devices detected on this computer.`
      : `Unknown GPU device '${token}'. Run 'magnitude devices list' to see available GPU numbers (1-${discreteCount}).`,
  }))
}

export const showMemoryLimits = (options: JsonOption = {}) => commandEffect({
  effect: withClient((client) => Effect.gen(function* () {
    const configuration = client.configuration
    if (!configuration) {
      return yield* new ModelCommandError({ message: "Memory limit configuration is not available on this connection." })
    }
    const [hardware, limits] = yield* Effect.all([
      readHardware(client),
      configuration.getMemoryLimits({}).pipe(
        Effect.mapError((error) => new ModelCommandError({
          message: error instanceof Error ? error.message : String(error),
        })),
      ),
    ])
    return memoryLimitsViewFromState(hardware, limits)
  })),
  render: renderMemoryLimits,
  json: asJson(options, memoryLimitsJson),
})

export const setMemoryLimits = (options: SetMemoryLimitsOptions) => commandEffect({
  effect: withClient((client) => Effect.gen(function* () {
    const configuration = client.configuration
    if (!configuration) {
      return yield* new ModelCommandError({ message: "Memory limit configuration is not available on this connection." })
    }
    const hasFlag = options.ramMax !== undefined
      || options.ramReserve !== undefined
      || options.vramMax !== undefined
      || options.vramReserve !== undefined
    if (!hasFlag) {
      return yield* new ModelCommandError({
        message: "Specify at least one limit flag (--ram-max, --ram-reserve, --vram-max, or --vram-reserve), or use `magnitude memory reset`.",
      })
    }
    if (options.device !== undefined && options.vramMax === undefined && options.vramReserve === undefined) {
      return yield* new ModelCommandError({
        message: "--device requires --vram-max or --vram-reserve.",
      })
    }
    const ramMax = options.ramMax !== undefined ? yield* parseLimitFlagValue("--ram-max", options.ramMax) : undefined
    const ramReserve = options.ramReserve !== undefined ? yield* parseLimitFlagValue("--ram-reserve", options.ramReserve) : undefined
    const vramMax = options.vramMax !== undefined ? yield* parseLimitFlagValue("--vram-max", options.vramMax) : undefined
    const vramReserve = options.vramReserve !== undefined ? yield* parseLimitFlagValue("--vram-reserve", options.vramReserve) : undefined

    const [hardware, current] = yield* Effect.all([
      readHardware(client),
      configuration.getMemoryLimits({}).pipe(
        Effect.mapError((error) => new ModelCommandError({
          message: error instanceof Error ? error.message : String(error),
        })),
      ),
    ])

    let nextHost = mergeStoreLimitField(current.host, "maxBytes", ramMax)
    nextHost = mergeStoreLimitField(nextHost, "reserveBytes", ramReserve)
    let nextVram = current.vram
    const nextDevices: Record<string, StoreMemoryLimit> = { ...(current.devices ?? {}) }

    if (options.device !== undefined) {
      const targetPhysicalId = yield* resolveMemoryLimitDevice(hardware, options.device)
      let nextDevice = mergeStoreLimitField(nextDevices[targetPhysicalId], "maxBytes", vramMax)
      nextDevice = mergeStoreLimitField(nextDevice, "reserveBytes", vramReserve)
      if (nextDevice === undefined) {
        delete nextDevices[targetPhysicalId]
      } else {
        nextDevices[targetPhysicalId] = nextDevice
      }
    } else {
      nextVram = mergeStoreLimitField(nextVram, "maxBytes", vramMax)
      nextVram = mergeStoreLimitField(nextVram, "reserveBytes", vramReserve)
    }

    const normalized = Option.getOrElse(
      normalizeMemoryLimitsConfig({
        ...(nextHost !== undefined ? { host: nextHost } : {}),
        ...(nextVram !== undefined ? { vram: nextVram } : {}),
        ...(Object.keys(nextDevices).length > 0 ? { devices: nextDevices } : {}),
      }),
      (): MemoryLimitsSettings => ({}),
    )

    const applied = yield* configuration.setMemoryLimits(normalized).pipe(
      Effect.mapError((error) => new ModelCommandError({
        message: error instanceof Error ? error.message : String(error),
      })),
    )
    const updatedHardware = yield* readHardware(client)
    return memoryLimitsViewFromState(updatedHardware, applied)
  })),
  render: renderMemoryLimits,
  json: asJson(options, memoryLimitsJson),
})

export const resetMemoryLimits = (options: ResetMemoryLimitsOptions = {}) => commandEffect({
  effect: withClient((client) => Effect.gen(function* () {
    const configuration = client.configuration
    if (!configuration) {
      return yield* new ModelCommandError({ message: "Memory limit configuration is not available on this connection." })
    }
    let nextLimits: MemoryLimitsSettings = {}
    if (options.device !== undefined) {
      const [hardware, current] = yield* Effect.all([
        readHardware(client),
        configuration.getMemoryLimits({}).pipe(
          Effect.mapError((error) => new ModelCommandError({
            message: error instanceof Error ? error.message : String(error),
          })),
        ),
      ])
      const targetPhysicalId = yield* resolveMemoryLimitDevice(hardware, options.device, current.devices)
      const nextDevices: Record<string, StoreMemoryLimit> = { ...(current.devices ?? {}) }
      delete nextDevices[targetPhysicalId]
      nextLimits = Option.getOrElse(
        normalizeMemoryLimitsConfig({
          ...(current.host !== undefined ? { host: current.host } : {}),
          ...(current.vram !== undefined ? { vram: current.vram } : {}),
          ...(Object.keys(nextDevices).length > 0 ? { devices: nextDevices } : {}),
        }),
        (): MemoryLimitsSettings => ({}),
      )
    }
    const applied = yield* configuration.setMemoryLimits(nextLimits).pipe(
      Effect.mapError((error) => new ModelCommandError({
        message: error instanceof Error ? error.message : String(error),
      })),
    )
    const updatedHardware = yield* readHardware(client)
    return memoryLimitsViewFromState(updatedHardware, applied)
  })),
  render: renderMemoryLimits,
  json: asJson(options, memoryLimitsJson),
})

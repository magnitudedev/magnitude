import {
  AutomaticModelLocationKindSchema,
  comparisonTokensPerSecond,
  ContextCandidatesResponseSchema,
  ContextChoiceSchema,
  EMPTY_SAMPLING_DEFAULTS,
  ENGINE_SAMPLING_DEFAULTS,
  isEmptySamplingDefaults,
  ImageTokensSchema,
  ModelIdSchema,
  ModelLocationSchema,
  Models,
  SAMPLING_DEFAULT_KEYS,
  SamplingDefaultsSchema,
  VisionChoiceSchema,
  type AutomaticModelLocationKind,
  type ContextCandidatesResponse,
  type ContextChoice,
  type ContextRungPreview,
  type ModelId,
  type ModelLocation,
  type ModelLocationKind,
  type ModelLocationState,
  type SamplingDefaultKey,
  type SamplingDefaults,
  type VisionChoice,
} from "@magnitudedev/sdk"
import {
  formatMemorySize,
  formatSpeculativeMethod,
  shownModelLocationPaths,
  unreadableModelLocationMessage,
} from "@magnitudedev/client-common"
import { Effect, Option, Schema } from "effect"
import { resolveDrafterChoice } from "./hugging-face-runtime"
import { addressableModels, readCatalog, withClient, withResolvedModelId, type CliModelsClient } from "./inference-client"
import { formatContext, formatContextArgument } from "./inference-format"
import {
  absolutePath,
  ModelCommandError,
  parseContextArgument,
  parseDrafterArgument,
  parseImageTokensArgument,
  type DrafterArgument,
} from "./model-references"
import { ensureTrailingNewline, jsonDocument, renderTable, commandEffect, asJson, type JsonOption } from "./output"

const requirePath = (input: string, what: string): Effect.Effect<string, ModelCommandError> => {
  const trimmed = input.trim()
  return trimmed.length === 0
    ? Effect.fail(new ModelCommandError({ message: `Expected ${what}` }))
    : Effect.succeed(absolutePath(trimmed))
}

export const SetDrafterResultSchema = Schema.extend(
  Schema.Struct({ modelId: ModelIdSchema }),
  Models.setModelDrafter.successSchema,
)
export type SetDrafterResult = typeof SetDrafterResultSchema.Type

export const renderSetDrafter = (result: SetDrafterResult, requested: DrafterArgument["_tag"] = "None"): string => Option.match(result.drafter, {
  onNone: () => requested === "None"
    ? `Turned off the drafter for ${result.modelId}\n`
    : result.withheldReason === "DoesNotFit"
      ? `A compatible drafter exists for ${result.modelId}, but it is turned off because it doesn't fit at the current context on this computer.\n`
      : `No drafter is known to work with ${result.modelId}, so it runs without one.\n`,
  onSome: (drafter) => ensureTrailingNewline([
    `Drafter for ${result.modelId}: ${drafter.name}`,
    ...(result.drafterDownloadStarted
      ? ["Downloading the drafter.", `Check progress: magnitude models show ${result.modelId}`]
      : []),
  ].join("\n")),
})

export const setDrafter = (client: CliModelsClient, modelId: ModelId, argument: DrafterArgument) =>
  Effect.gen(function* () {
    const drafter = yield* resolveDrafterChoice(client, { _tag: "Model", modelId }, argument)
    const result = yield* client.models.setModelDrafter({ modelId, drafter })
    return { modelId, ...result } satisfies SetDrafterResult
  })

export const setModelDrafter = (modelInput: string, drafterInput: string, options: JsonOption = {}) => commandEffect({
  effect: Effect.gen(function* () {
    const argument = yield* parseDrafterArgument(drafterInput)
    const result = yield* withResolvedModelId(modelInput, (client, modelId) => setDrafter(client, modelId, argument))
    return { result, requested: argument._tag }
  }),
  render: ({ result, requested }) => renderSetDrafter(result, requested),
  json: asJson(options, jsonDocument(SetDrafterResultSchema, ({ result }: { readonly result: SetDrafterResult }) => result)),
})

export const SetContextResultSchema = Schema.Struct({
  modelId: ModelIdSchema,
  context: ContextChoiceSchema,
})
export type SetContextResult = typeof SetContextResultSchema.Type

export const ContextRungsViewSchema = Schema.extend(
  Schema.Struct({
    modelId: ModelIdSchema,
    current: ContextChoiceSchema,
  }),
  ContextCandidatesResponseSchema,
)
export type ContextRungsView = typeof ContextRungsViewSchema.Type

const rungPlacementLabel = (rung: ContextRungPreview): string => Option.match(rung.residency, {
  onNone: () => "—",
  onSome: (residency) => {
    if (residency._tag === "Resident") return "All in memory"
    const pct = Math.round((residency.bank.slots / residency.bank.experts) * 100)
    return `Streamed (${pct}% in memory)`
  },
})

const rungSpeedLabel = (rung: ContextRungPreview): string => Option.match(rung.residency, {
  onNone: () => "—",
  onSome: (residency) => {
    if (residency.performance._tag === "Pending") return "Measuring…"
    return Option.match(comparisonTokensPerSecond(residency.performance, rung.tokens), {
      onNone: () => "—",
      onSome: (tps) => `~${Math.round(tps)} tok/s`,
    })
  },
})

const rungNotesLabel = (rung: ContextRungPreview, autoRung: Option.Option<number>): string => {
  const notes: string[] = []
  if (Option.contains(autoRung, rung.tokens)) notes.push("Auto")
  if (rung.isNative) notes.push("Native max")
  if (Option.isSome(rung.drafterEffect)) {
    const method = formatSpeculativeMethod(rung.drafterEffect.value.method)
    notes.push(rung.drafterEffect.value._tag === "Unlocks" ? `Unlocks ${method}` : `Without ${method}`)
  }
  return notes.length > 0 ? notes.join(" · ") : "—"
}

export const renderContextRungs = (view: ContextRungsView): string => {
  const firstFit = view.rungs.find((rung) => rung.fits)?.tokens
  const currentLabel = view.current._tag === "Auto"
    ? Option.match(view.autoRung, {
        onNone: () => firstFit !== undefined ? "Automatic (needs smaller context)" : "Automatic (doesn't fit)",
        onSome: (tokens) => `Automatic (${formatContext(tokens)})`,
      })
    : `${formatContext(view.current.tokens)} (custom)`
  const activeTokens = view.current._tag === "Fixed"
    ? Option.some(view.current.tokens)
    : view.autoRung
  const footer = firstFit !== undefined
    ? ["", `Change: magnitude models context ${view.modelId} <auto | ${formatContextArgument(firstFit)} | ...>`]
    : []
  return ensureTrailingNewline([
    `Context options for ${view.modelId}`,
    `Current: ${currentLabel} · Native max: ${formatContext(view.nativeLimit)}`,
    "",
    renderTable(view.rungs, [
      {
        heading: "CONTEXT",
        value: (rung) => `${formatContext(rung.tokens)}${Option.contains(activeTokens, rung.tokens) ? " *" : ""}`,
      },
      {
        heading: "FIT",
        value: (rung) => rung.fits
          ? "Fits"
          : `Needs ${formatMemorySize(Option.getOrElse(rung.shortfallBytes, () => 0), { rounding: "up" })} more`,
      },
      { heading: "MEMORY", value: (rung) => formatMemorySize(rung.memoryBytes) },
      { heading: "PLACEMENT", value: rungPlacementLabel },
      { heading: "SPEED", value: rungSpeedLabel },
      { heading: "NOTES", value: (rung) => rungNotesLabel(rung, view.autoRung) },
    ]).trimEnd(),
    ...footer,
  ].join("\n"))
}

export const renderSetContext = (result: SetContextResult): string =>
  result.context._tag === "Auto"
    ? `Context for ${result.modelId} set to automatic.\n`
    : `Context for ${result.modelId} set to ${formatContext(result.context.tokens)}.\n`

export const SetVisionResultSchema = Schema.Struct({
  modelId: ModelIdSchema,
  vision: VisionChoiceSchema,
  projectorDownloadStarted: Schema.Boolean,
})
export type SetVisionResult = typeof SetVisionResultSchema.Type

export const parseVisionArgument = (input: string): Effect.Effect<VisionChoice, ModelCommandError> => {
  switch (input.trim().toLowerCase()) {
    case "on":
    case "auto":
    case "true":
    case "enable":
    case "enabled":
      return Effect.succeed({ _tag: "Auto" as const })
    case "off":
    case "none":
    case "false":
    case "disable":
    case "disabled":
      return Effect.succeed({ _tag: "Disabled" as const })
    default:
      return Effect.fail(new ModelCommandError({
        message: `Vision must be on or off, not ${input}.`,
      }))
  }
}

export const renderSetVision = (result: SetVisionResult): string =>
  result.vision._tag === "Disabled"
    ? `Vision disabled for ${result.modelId}.\n`
    : ensureTrailingNewline([
        `Vision enabled for ${result.modelId}.`,
        ...(result.projectorDownloadStarted
          ? [`Downloading its vision projector. Check progress: magnitude models status ${result.modelId}`]
          : []),
      ].join("\n"))

export const setModelVision = (
  modelInput: string,
  stateInput: string,
  options: JsonOption = {},
) => commandEffect({
  effect: Effect.gen(function* () {
    const vision = yield* parseVisionArgument(stateInput)
    return yield* withResolvedModelId(modelInput, (client, modelId) =>
      client.models.setModelVision({ modelId, vision }).pipe(
        Effect.map(({ vision: saved, projectorDownloadStarted }): SetVisionResult => ({
          modelId,
          vision: saved,
          projectorDownloadStarted,
        })),
      ))
  }),
  render: renderSetVision,
  json: asJson(options, jsonDocument(SetVisionResultSchema, (result: SetVisionResult) => result)),
})

export const manageModelContext = (
  modelInput: string,
  contextInput: string | undefined,
  options: JsonOption = {},
) => {
  if (contextInput === undefined) {
    return commandEffect({
      effect: withResolvedModelId(modelInput, (client, modelId) => Effect.gen(function* () {
        const [catalog, response] = yield* Effect.all([
          readCatalog(client),
          client.models.listContextRungs({ target: { _tag: "Model", modelId } }),
        ])
        const model = catalog._tag === "Initializing"
          ? undefined
          : addressableModels(catalog).find((candidate) => candidate.modelId === modelId)
        const current: ContextChoice = model?.contextChoice ?? { _tag: "Auto" }
        return { modelId, current, ...response } satisfies ContextRungsView
      })),
      render: renderContextRungs,
      json: asJson(options, jsonDocument(ContextRungsViewSchema, (view: ContextRungsView) => view)),
    })
  }
  return commandEffect({
    effect: Effect.gen(function* () {
      const choice = yield* parseContextArgument(contextInput)
      return yield* withResolvedModelId(modelInput, (client, modelId) =>
        client.models.setModelContext({ modelId, context: choice }).pipe(
          Effect.map(({ context }): SetContextResult => ({ modelId, context })),
        ))
    }),
    render: renderSetContext,
    json: asJson(options, jsonDocument(SetContextResultSchema, (result: SetContextResult) => result)),
  })
}

export const SetImageTokensResultSchema = Schema.Struct({
  modelId: ModelIdSchema,
  imageTokens: Schema.NullOr(ImageTokensSchema),
})
export type SetImageTokensResult = typeof SetImageTokensResultSchema.Type

export const renderSetImageTokens = (result: SetImageTokensResult): string =>
  result.imageTokens === null
    ? `Images for ${result.modelId} use the model's own size.\n`
    : `Images for ${result.modelId} take at most ${result.imageTokens} tokens.\n`

export const setModelImageTokens = (
  modelInput: string,
  tokensInput: string,
  options: JsonOption = {},
) => commandEffect({
  effect: Effect.gen(function* () {
    const tokens = yield* parseImageTokensArgument(tokensInput)
    return yield* withResolvedModelId(modelInput, (client, modelId) =>
      client.models.setModelImageTokens({ modelId, imageTokens: tokens }).pipe(
        Effect.map(({ imageTokens }): SetImageTokensResult => ({
          modelId,
          imageTokens: Option.getOrNull(imageTokens),
        })),
      ))
  }),
  render: renderSetImageTokens,
  json: asJson(options, jsonDocument(SetImageTokensResultSchema, (result: SetImageTokensResult) => result)),
})

const ModelIdJsonSchema = Schema.Struct({ modelId: ModelIdSchema })
const modelIdJson = jsonDocument(ModelIdJsonSchema, (modelId: ModelId) => ({ modelId }))

/** Hides any model on this computer (downloaded or found) from selection without deleting its files. */
export const hideModel = (modelInput: string, options: JsonOption = {}) => commandEffect({
  effect: withResolvedModelId(modelInput, (client, modelId) =>
    client.models.hideModel({ modelId }).pipe(Effect.as(modelId)),
  ),
  render: (modelId) => `Hid ${modelId} from Magnitude. Its files are untouched.\nUnhide it: magnitude models unhide ${modelId}\n`,
  json: asJson(options, modelIdJson),
})

export const unhideModel = (modelInput: string, options: JsonOption = {}) => commandEffect({
  effect: withResolvedModelId(modelInput, (client, modelId) =>
    client.models.unhideModel({ modelId }).pipe(Effect.as(modelId)),
  ),
  render: (modelId) => `${modelId} is visible in Magnitude again.\n`,
  json: asJson(options, modelIdJson),
})

const LOCATION_NAMES: Record<ModelLocationKind, string> = {
  HuggingFaceCache: "Hugging Face cache",
  LmStudio: "LM Studio",
  LlamaCpp: "llama.cpp",
  Ollama: "Ollama",
  Folder: "Folder",
}

/** A directory's status as the person reads it. */
const LOCATION_STATES: Record<ModelLocationState, string> = {
  Found: "Found",
  NotFound: "Not found",
  Unreadable: "Can't read",
}

/** One table row per directory a location shows, so each directory carries its own status. */
interface LocationRow {
  readonly location: ModelLocation
  readonly path: string
  readonly state: ModelLocationState
}

const locationRows = (locations: readonly ModelLocation[]): readonly LocationRow[] =>
  locations.flatMap((location) => shownModelLocationPaths(location).map(({ path, state }): LocationRow => ({ location, path, state })))

const rowStatus = ({ location, state }: LocationRow): string => location.enabled ? LOCATION_STATES[state] : "Off"

const unreadableNotes = (locations: readonly ModelLocation[]): readonly string[] =>
  locations.filter(({ enabled }) => enabled).flatMap(({ kind, paths }) => paths
    .filter(({ state }) => state === "Unreadable")
    .flatMap(({ path }) => ["", `Can't read ${path}. ${unreadableModelLocationMessage(kind)}`]))

const folderPath = (folder: ModelLocation): string => folder.paths[0].path

export const renderModelLocations = (locations: readonly ModelLocation[]): string => {
  const automatic = locations.filter(({ automatic }) => automatic)
  const folders = locations.filter(({ automatic }) => !automatic)
    .sort((left, right) => folderPath(left).localeCompare(folderPath(right)))
  return ensureTrailingNewline([
    "Automatic locations",
    "",
    automatic.length === 0 ? "No automatic locations were found on this computer." : renderTable(locationRows(automatic), [
      { heading: "LOCATION", value: ({ location }) => LOCATION_NAMES[location.kind] },
      { heading: "STATUS", value: rowStatus },
      { heading: "PATH", value: ({ path }) => path },
    ]).trimEnd(),
    ...unreadableNotes(automatic),
    "",
    "Your folders",
    "",
    folders.length === 0 ? "No folders added. Add one: magnitude models folders add <path>" : renderTable(locationRows(folders), [
      { heading: "PATH", value: ({ path }) => path },
      { heading: "STATUS", value: rowStatus },
    ]).trimEnd(),
    ...unreadableNotes(folders),
  ].join("\n"))
}

export const ModelSamplingViewSchema = Schema.Struct({
  modelId: ModelIdSchema,
  sampling: SamplingDefaultsSchema,
  effective: Schema.Struct({
    temperature: Schema.Number,
    topP: Schema.Number,
    topK: Schema.Number,
    minP: Schema.Number,
    repetitionPenalty: Schema.Number,
    presencePenalty: Schema.Number,
    frequencyPenalty: Schema.Number,
  }),
})
export type ModelSamplingView = typeof ModelSamplingViewSchema.Type

export interface ManageModelSamplingOptions extends JsonOption {
  readonly temperature?: string
  readonly topP?: string
  readonly topK?: string
  readonly minP?: string
  readonly repetitionPenalty?: string
  readonly presencePenalty?: string
  readonly frequencyPenalty?: string
  readonly reset?: boolean
}

interface SamplingParameterSpec {
  readonly key: SamplingDefaultKey
  readonly flag: string
  readonly label: string
  readonly range: string
}

const SAMPLING_SPECS: readonly SamplingParameterSpec[] = [
  { key: "temperature", flag: "--temperature", label: "Temperature", range: "a number from 0 to 2" },
  { key: "topP", flag: "--top-p", label: "Top P", range: "a number greater than 0 and at most 1" },
  { key: "topK", flag: "--top-k", label: "Top K", range: "an integer from 0 to 16777216" },
  { key: "minP", flag: "--min-p", label: "Min P", range: "a number from 0 to 1" },
  { key: "repetitionPenalty", flag: "--repetition-penalty", label: "Repetition penalty", range: "a number greater than 0 and at most 100" },
  { key: "presencePenalty", flag: "--presence-penalty", label: "Presence penalty", range: "a number from -2 to 2" },
  { key: "frequencyPenalty", flag: "--frequency-penalty", label: "Frequency penalty", range: "a number from -2 to 2" },
]

const parseSamplingFlagValue = (
  spec: SamplingParameterSpec,
  raw: string,
): Effect.Effect<Option.Option<number>, ModelCommandError> => {
  const trimmed = raw.trim()
  const lower = trimmed.toLowerCase()
  if (lower === "default" || lower === "auto" || lower === "reset" || lower === "none") {
    return Effect.succeed(Option.none())
  }
  const numeric = Number(trimmed)
  const decoded = trimmed.length === 0 || !Number.isFinite(numeric)
    ? Option.none()
    : Schema.decodeUnknownOption(SamplingDefaultsSchema)({ [spec.key]: numeric })
  if (Option.isNone(decoded)) {
    return Effect.fail(new ModelCommandError({
      message: `Invalid value for ${spec.flag}: '${raw}'. Expected ${spec.range}, or 'default'.`,
    }))
  }
  return Effect.succeed(Option.some(numeric))
}

const effectiveSampling = (sampling: SamplingDefaults): ModelSamplingView["effective"] => ({
  temperature: Option.getOrElse(sampling.temperature, () => ENGINE_SAMPLING_DEFAULTS.temperature),
  topP: Option.getOrElse(sampling.topP, () => ENGINE_SAMPLING_DEFAULTS.topP),
  topK: Option.getOrElse(sampling.topK, () => ENGINE_SAMPLING_DEFAULTS.topK),
  minP: Option.getOrElse(sampling.minP, () => ENGINE_SAMPLING_DEFAULTS.minP),
  repetitionPenalty: Option.getOrElse(sampling.repetitionPenalty, () => ENGINE_SAMPLING_DEFAULTS.repetitionPenalty),
  presencePenalty: Option.getOrElse(sampling.presencePenalty, () => ENGINE_SAMPLING_DEFAULTS.presencePenalty),
  frequencyPenalty: Option.getOrElse(sampling.frequencyPenalty, () => ENGINE_SAMPLING_DEFAULTS.frequencyPenalty),
})

export const renderModelSampling = (view: ModelSamplingView, header?: string): string => {
  const lines = [
    header ?? `Sampling defaults for ${view.modelId}`,
    "Applied to Chat, the local API, and connected agents when a request omits a parameter.",
    "",
    renderTable(SAMPLING_SPECS, [
      { heading: "PARAMETER", value: (spec) => spec.label },
      { heading: "VALUE", value: (spec) => String(view.effective[spec.key]) },
      { heading: "SOURCE", value: (spec) => Option.isSome(view.sampling[spec.key]) ? "Custom" : "Default" },
      { heading: "FLAG", value: (spec) => spec.flag },
    ]).trimEnd(),
    "",
    isEmptySamplingDefaults(view.sampling)
      ? `Change: magnitude models sampling ${view.modelId} --temperature 0.7 --repetition-penalty 1.1`
      : `Reset: magnitude models sampling ${view.modelId} --reset`,
  ]
  return ensureTrailingNewline(lines.join("\n"))
}

export const manageModelSampling = (
  modelInput: string,
  options: ManageModelSamplingOptions = {},
) => {
  const providedFlags = SAMPLING_SPECS.filter((spec) => options[spec.key] !== undefined)
  const isReset = Boolean(options.reset)
  const isMutation = isReset || providedFlags.length > 0
  return commandEffect({
    effect: Effect.gen(function* () {
      if (isReset && providedFlags.length > 0) {
        return yield* new ModelCommandError({
          message: "Cannot combine --reset with individual sampling flags.",
        })
      }
      if (!isMutation) {
        const view = yield* withResolvedModelId(modelInput, (client, modelId) =>
          client.models.getModelSampling({ modelId }).pipe(
            Effect.map(({ sampling }): ModelSamplingView => ({
              modelId,
              sampling,
              effective: effectiveSampling(sampling),
            })),
          ))
        return { view, mode: "show" as const }
      }
      if (isReset) {
        const view = yield* withResolvedModelId(modelInput, (client, modelId) =>
          client.models.setModelSampling({ modelId, sampling: EMPTY_SAMPLING_DEFAULTS }).pipe(
            Effect.map(({ sampling }): ModelSamplingView => ({
              modelId,
              sampling,
              effective: effectiveSampling(sampling),
            })),
          ))
        return { view, mode: "reset" as const }
      }
      const updates: Partial<Record<SamplingDefaultKey, Option.Option<number>>> = {}
      for (const spec of providedFlags) {
        updates[spec.key] = yield* parseSamplingFlagValue(spec, options[spec.key]!)
      }
      const view = yield* withResolvedModelId(modelInput, (client, modelId) => Effect.gen(function* () {
        const current = yield* client.models.getModelSampling({ modelId })
        const next: SamplingDefaults = {
          ...current.sampling,
          ...updates,
        }
        const { sampling } = yield* client.models.setModelSampling({ modelId, sampling: next })
        return {
          modelId,
          sampling,
          effective: effectiveSampling(sampling),
        } satisfies ModelSamplingView
      }))
      return { view, mode: "update" as const }
    }),
    render: ({ view, mode }) => {
      if (mode === "reset") {
        return `Sampling defaults for ${view.modelId} reset to engine defaults.\n`
      }
      return renderModelSampling(
        view,
        mode === "update" ? `Updated sampling defaults for ${view.modelId}` : undefined,
      )
    },
    json: asJson(options, jsonDocument(ModelSamplingViewSchema, ({ view }: { readonly view: ModelSamplingView }) => view)),
  })
}

export const ModelLocationsJsonSchema = Schema.Struct({ locations: Schema.Array(ModelLocationSchema) })

export const listModelLocations = (options: JsonOption = {}) => commandEffect({
  effect: withClient((client) => client.models.listModelLocations({})).pipe(Effect.map(({ locations }) => locations)),
  render: renderModelLocations,
  json: asJson(options, jsonDocument(ModelLocationsJsonSchema, (locations: readonly ModelLocation[]) => ({ locations }))),
})

const FolderJsonSchema = Schema.Struct({ path: Schema.String })
const folderJson = jsonDocument(FolderJsonSchema, (path: string) => ({ path }))

export const addModelFolder = (pathInput: string, options: JsonOption = {}) => commandEffect({
  effect: requirePath(pathInput, "a folder path").pipe(Effect.flatMap((path) =>
    withClient((client) => client.models.addModelFolder({ path }).pipe(Effect.as(path))))),
  render: (path) => `Added ${path}. Magnitude watches it for GGUF files.\nSee them: magnitude models list\n`,
  json: asJson(options, folderJson),
})

export const removeModelFolder = (pathInput: string, options: JsonOption = {}) => commandEffect({
  effect: requirePath(pathInput, "a folder path").pipe(Effect.flatMap((path) =>
    withClient((client) => client.models.removeModelFolder({ path }).pipe(Effect.as(path))))),
  render: (path) => `Removed ${path} from Magnitude's folders. Its files are untouched.\n`,
  json: asJson(options, folderJson),
})

const AUTOMATIC_LOCATION_ARGUMENTS: Record<string, AutomaticModelLocationKind> = {
  "huggingface-cache": "HuggingFaceCache",
  "lm-studio": "LmStudio",
  "llama-cpp": "LlamaCpp",
  ollama: "Ollama",
}

export const parseAutomaticLocation = (input: string): Option.Option<AutomaticModelLocationKind> =>
  Option.fromNullable(AUTOMATIC_LOCATION_ARGUMENTS[input.trim().toLowerCase()])

const LocationEnabledJsonSchema = Schema.Struct({ location: AutomaticModelLocationKindSchema, enabled: Schema.Boolean })

export const setModelLocationEnabled = (locationInput: string, enabled: boolean, options: JsonOption = {}) => commandEffect({
  effect: Option.match(parseAutomaticLocation(locationInput), {
    onNone: () => Effect.fail(new ModelCommandError({ message: `Unknown location "${locationInput}". Use huggingface-cache, lm-studio, llama-cpp, or ollama.` })),
    onSome: (kind) => withClient((client) => client.models.setModelLocationEnabled({ kind, enabled }).pipe(Effect.as(kind))),
  }),
  render: (kind) => enabled
    ? `Magnitude scans ${LOCATION_NAMES[kind]} again.\n`
    : `Magnitude no longer scans ${LOCATION_NAMES[kind]}. Its files are untouched.\n`,
  json: asJson(options, jsonDocument(LocationEnabledJsonSchema, (kind: AutomaticModelLocationKind) => ({ location: kind, enabled }))),
})

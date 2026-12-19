import {
  AutomaticModelLocationKindSchema,
  comparisonTokensPerSecond,
  ContextCandidatesResponseSchema,
  ContextChoiceSchema,
  ImageTokensSchema,
  ModelIdSchema,
  ModelLocationSchema,
  Models,
  type AutomaticModelLocationKind,
  type ContextCandidatesResponse,
  type ContextChoice,
  type ContextRungPreview,
  type ModelId,
  type ModelLocation,
  type ModelLocationKind,
  type ModelLocationState,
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
